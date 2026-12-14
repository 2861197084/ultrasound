"""对比图像梯度、运动网格和替换几何观测后的响应。"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from maskecho.data.datasets import ThreeMaskDataset
from maskecho.data.geometry_cache import (
    GeometryCache,
    prototype_samples,
    select_exams,
    training_targets,
)
from maskecho.diagnostics.pairwise import predict_pair
from maskecho.evaluation.pairwise import point_metrics, validation_references
from maskecho.geometry.calibration import apply_geometry, observation_tensors
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import jacobian_determinant, track_points
from maskecho.geometry.observations import wall_observation
from maskecho.losses.motion import MotionLoss
from maskecho.models.tracker import MaskEchoTracker
from maskecho.training.pairwise_steps import training_inputs
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    verify_snapshot,
    write_json,
)


def vector_comparison(left, right):
    left, right = left.detach().flatten(), right.detach().flatten()
    a, b = float(left.norm()), float(right.norm())
    return dict(cosine=float(left @ right) / (a * b) if a and b else None, norm_ratio=b / a if a else None)


def loss_gradient_paths(initial, corrected, components):
    """同一 L 的位置变化与校正 VJP 分开测量；不更新参数或改写训练图。"""
    losses = {"direct": components(initial), "output": components(corrected)}
    for values in losses.values():
        values["total"] = sum(values.values())
    gradients, measurements = {}, {}
    for name in losses["direct"]:
        direct = torch.autograd.grad(losses["direct"][name] / 4, initial, retain_graph=True)[0]
        output = torch.autograd.grad(losses["output"][name] / 4, corrected, retain_graph=True)[0]
        through = torch.autograd.grad(losses["output"][name] / 4, initial, retain_graph=True)[0]
        paths = dict(direct=direct, output=output, through=through)
        if not all(torch.isfinite(g).all() for g in paths.values()):
            raise FloatingPointError(f"Nonfinite diagnostic gradient: {name}")
        gradients[name] = {key: value.detach() for key, value in paths.items()}
        measurements[name] = dict(
            weighted_loss_per_microbatch={
                key: float(value[name].detach() / 4) for key, value in losses.items()
            },
            paths={
                key: dict(l2=float(g.norm()), rms=float(g.square().mean().sqrt()), zero=bool((g == 0).all()))
                for key, g in paths.items()
            },
            comparisons={
                f"{a}_to_{b}": vector_comparison(paths[a], paths[b])
                for a, b in (("direct", "output"), ("output", "through"), ("direct", "through"))
            },
        )
    conflicts = {
        path: {
            f"{a}_{b}": vector_comparison(gradients[a][path], gradients[b][path])["cosine"]
            for a, b in (("image", "mask"), ("image", "boundary"), ("mask", "boundary"), ("image", "total"))
            if a in gradients and b in gradients
        }
        for path in ("direct", "output", "through")
    }
    return dict(components=measurements, component_cosines=conflicts), gradients


def grid_diagnostic(initial, current, sample):
    """折叠在 ED 域测量；校正幅度同时报告心肌内部的稠密位移。"""
    if not torch.isfinite(current).all():
        raise FloatingPointError("Nonfinite diagnostic grid")
    sector = torch.from_numpy(sample["sector_mask"]).bool()
    wall = torch.from_numpy(sample["masks"][0, 0]).bool()
    before = jacobian_determinant(initial, sector.shape)
    after = jacobian_determinant(current, sector.shape)
    delta = current - initial
    dense_delta = torch.nn.functional.interpolate(
        delta[None], size=sector.shape, mode="bilinear", align_corners=True
    )[0]
    amplitude = dense_delta.norm(dim=0)
    return dict(
        folding_fraction=float((after[wall] <= 0).float().mean()),
        myocardium_fold_pixels=int((after[wall] <= 0).sum()),
        sector_folding_fraction=float((after[sector] <= 0).float().mean()),
        new_sector_fold_pixels=int(((after <= 0) & (before > 0) & sector).sum()),
        myocardium_min_determinant=float(after[wall].min()),
        correction_control_rms_px=float(delta.square().mean().sqrt()),
        correction_control_max_px=float(delta.norm(dim=0).max()),
        correction_myocardium_mean_px=float(amplitude[wall].mean()),
        correction_myocardium_max_px=float(amplitude[wall].max()),
    )


def geometry_substitution(sample, observations, saved, reference, corrector, frames, use_reference):
    """四种几何均从同一缓存网格出发；参考几何只来自三张允许 mask。"""
    lookup = {} if reference is None else {int(t): i for i, t in enumerate(reference["frame_indices"])}
    queries = None if 0 not in lookup else torch.from_numpy(reference["points_px"][lookup[0]]).float()
    predicted_source = observation_tensors(observations[0], "cpu")
    true_geometries = {}
    if use_reference:
        true_geometries = {
            int(t): observation_tensors(wall_observation(m[0], sample["sector_mask"]), "cpu")
            for t, m in zip(sample["mask_frame_indices"], sample["masks"])
        }
    rows, arrays = [], {"frame_indices": np.asarray(frames)}
    grids = {key: [] for key in ("proposal", "pred_pred", "ref_pred", "pred_ref", "ref_ref")}
    for t in frames:
        initial = torch.from_numpy(saved["proposal_grids"][t]).float()
        base_hash = hashlib.sha256(initial.numpy().tobytes()).hexdigest()
        target = observation_tensors(observations[t], "cpu")
        combinations = [("pred_pred", predicted_source, target)]
        if use_reference:
            combinations += [
                ("ref_pred", true_geometries[0], target),
                ("pred_ref", predicted_source, true_geometries[t]),
                ("ref_ref", true_geometries[0], true_geometries[t]),
            ]
        outputs = {"proposal": (initial, dict(status="disabled", steps=[]))}
        for name, source, destination in combinations:
            current, status = apply_geometry(
                initial, source, destination, corrector, torch.from_numpy(sample["sector_mask"]), device="cpu"
            )
            outputs[name] = current, status
        for name, (current, status) in outputs.items():
            row = dict(
                id=sample["id"],
                exam_id=sample["exam_id"],
                frame=int(t),
                mode=name,
                initial_grid_sha256=base_hash,
                reference_geometry_diagnostic=name in ("ref_pred", "pred_ref", "ref_ref"),
                labeled_time=int(t) in sample["mask_frame_indices"],
                solver=status,
                **grid_diagnostic(initial, current, sample),
            )
            if queries is not None and t in lookup:
                points = track_points(current, queries).numpy()
                row.update(
                    point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], lookup[0]),
                    point_reference_status="ok",
                    query_sha256=hashlib.sha256(queries.numpy().tobytes()).hexdigest(),
                )
                if name == "proposal":
                    np.testing.assert_allclose(points, saved["proposal_points"][t], atol=1e-4, rtol=0)
            else:
                row.update(
                    point_reference_status="missing_ed" if queries is None else "missing_target",
                    **{
                        key: None
                        for key in (
                            "epe_mm",
                            "interior_epe_mm",
                            "boundary_epe_mm",
                            "normal_error_mm",
                            "tangential_error_mm",
                        )
                    },
                )
            if name == "pred_pred":
                difference = float(np.abs(current.numpy() - saved["safeguarded_grids"][t]).max())
                row["historical_corrected_grid_max_difference_px"] = difference
                np.testing.assert_allclose(current.numpy(), saved["safeguarded_grids"][t], atol=1e-4, rtol=0)
            rows.append(row)
            grids[name].append(current.numpy())
    arrays.update({name + "_grids": np.stack(value) for name, value in grids.items() if value})
    return rows, arrays


def mechanism_diagnostic(args):
    """固定权重的几何干预及控制网格梯度测量；汇总与绘图在本入口之外完成。"""
    if args.target_traversal < 1:
        raise ValueError("target-traversal is one-based and must be positive")
    started = time.monotonic()
    checkpoint, output = ROOT / args.checkpoint, ROOT / args.output_dir
    if output.exists():
        raise FileExistsError(output)
    checkpoint_hash = sha256(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg, global_step = state["config"], state.get("global_step")
    del state
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = ROOT / cfg["data_root"]
    selection_path = ROOT / args.selection_file
    selected = json.loads(selection_path.read_text())
    train = ThreeMaskDataset(root, "train")
    allowed_train = select_exams(
        train.records, "train", cfg["train_exams"], cfg.get("data_seed", cfg["seed"])
    )
    train.records = [r for r in allowed_train if r["exam_id"] in selected["selected_train_exams"]]
    if {r["exam_id"] for r in train.records} != set(selected["selected_train_exams"]):
        raise ValueError("Fixed diagnostic exams must be included in the checkpoint training split")
    training = [train[i] for i in range(len(train))] if "gradients" in args.tasks else []
    validation, records = [], []
    if set(args.tasks) & {"geometry", "failures"}:
        validation, records = prototype_samples(
            root, "validation", cfg["validation_exams"], cfg.get("data_seed", cfg["seed"])
        )
    failure_cases = []
    if "failures" in args.tasks:
        previous = json.loads((ROOT / args.failure_file).read_text())
        failure_cases = [
            dict(id=r["id"], frame=r["frame"], reason="D-full 4950 original myocardium fold")
            for r in previous["all_image_frame_folding"]["d_full_4950_proposal"]["nonzero_myocardium_frames"]
        ]
        worst = previous["regression_failure"]
        failure_cases.append(dict(id=worst["id"], frame=worst["frame"], reason=worst["rule"]))
        if not {r["id"] for r in failure_cases} <= {s["id"] for s in validation}:
            raise ValueError("Failure cases must be validation samples")
    cache = GeometryCache(cfg, root)
    samples = validation + training
    if any(not (cache.directory / f"{s['id']}.npz").is_file() for s in samples):
        raise FileNotFoundError("Mechanism diagnosis requires the existing frozen geometry cache")
    cache.prepare(samples, torch.device("cpu"))  # 已确认全部存在；仅核对缓存指纹，不运行几何预测器。
    prediction_dir = (
        ROOT / args.predictions_dir
        if args.predictions_dir
        else checkpoint.parent / "predictions" / checkpoint.stem
    )
    parent_run = json.loads((checkpoint.parent / "run.json").read_text())
    verify_snapshot(checkpoint.parent, parent_run, require_current=True)
    config = dict(
        checkpoint_config=cfg, diagnostic=vars(args), target_epoch_zero_based=args.target_traversal - 1
    )
    info = provenance(config, source_files())
    info.update(
        checkpoint_sha256=checkpoint_hash,
        global_step=global_step,
        parent_run_sha256=sha256(checkpoint.parent / "run.json"),
        selection_sha256=sha256(selection_path),
        data_fingerprint=json.loads((root / "manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root / "training" / f"{s['id']}.npz") for s in samples},
        geometry_fingerprint=cache.fingerprint,
        geometry_cache_sha256={s["id"]: sha256(cache.directory / f"{s['id']}.npz") for s in samples},
        predictions_sha256={s["id"]: sha256(prediction_dir / f"{s['id']}.npz") for s in validation},
        validation_reference_sha256={
            s["id"]: sha256(root / "evaluation" / f"{s['id']}.npz") for s in validation
        },
        supervision={s["id"]: s["mask_frame_indices"].tolist() for s in samples},
        train_records=train.records if training else [],
        validation_records=records,
        training_targets={
            s["id"]: training_targets(s, args.target_traversal - 1, cfg.get("target_seed", cfg["seed"]))
            for s in training
        },
        failure_cases=failure_cases,
        reference_use="验证点仅用于几何替换和失败评估；梯度任务不加载点参考",
        frozen_model=True,
        test_evaluated=False,
    )
    output.mkdir(parents=True)
    save_run(output, info)
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=True))
    geometry_rows, failure_rows, gradient_rows = [], [], []
    references = validation_references(root, [s["id"] for s in validation]) if validation else {}
    for sample in validation:
        observations = cache.load(sample)
        with np.load(prediction_dir / f"{sample['id']}.npz", allow_pickle=False) as data:
            saved = {key: data[key] for key in data.files}
        with torch.no_grad():
            if "geometry" in args.tasks and (
                args.scope == "validation" or sample["id"] in selected["preview_ids"]
            ):
                rows, arrays = geometry_substitution(
                    sample,
                    observations,
                    saved,
                    references.get(sample["id"]),
                    corrector,
                    sample["mask_frame_indices"][1:].tolist(),
                    True,
                )
                geometry_rows.extend(rows)
                (output / "geometry").mkdir(exist_ok=True)
                np.savez_compressed(output / "geometry" / f"{sample['id']}.npz", **arrays)
            frames = sorted({r["frame"] for r in failure_cases if r["id"] == sample["id"]})
            if frames:
                rows, arrays = geometry_substitution(
                    sample, observations, saved, references.get(sample["id"]), corrector, frames, False
                )
                failure_rows.extend(rows)
                (output / "failures").mkdir(exist_ok=True)
                np.savez_compressed(output / "failures" / f"{sample['id']}.npz", **arrays)
        print(
            json.dumps(
                dict(geometry_video=sample["id"], rows=len(geometry_rows), failure_frames=len(frames))
            ),
            flush=True,
        )
    if training:
        device = torch.device(args.device)
        tracker = MaskEchoTracker.from_checkpoint(checkpoint, device)
        model = tracker.motion

        def parameter_hash():
            digest = hashlib.sha256()
            for name, value in sorted(model.trainable_state().items()):
                digest.update(name.encode())
                digest.update(value.detach().cpu().numpy().tobytes())
            return digest.hexdigest()

        parameters_before = parameter_hash()
        loss_fn = MotionLoss(cfg["loss"])
        (output / "gradients").mkdir()
        for sample in training:
            images, sector, masks, roi, distance, geometry = training_inputs(
                sample, cache.load(sample), torch.device("cpu")
            )
            arrays = {}
            targets = info["training_targets"][sample["id"]]
            for position, t in enumerate(targets):
                predicted = predict_pair(
                    model,
                    images[:1].to(device),
                    images[t : t + 1].to(device),
                    sector.to(device),
                    device,
                    training_pair=True,
                )
                initial = predicted.cpu().detach().requires_grad_(True)
                corrected, status = apply_geometry(
                    initial, geometry[0], geometry[t], corrector, sector[0, 0], device="cpu"
                )

                def components(grid):
                    return loss_fn(
                        grid,
                        images[:1],
                        images[t : t + 1],
                        masks[0],
                        masks.get(t),
                        sector,
                        roi,
                        distance,
                        geometry[0],
                        geometry[t],
                        return_components=True,
                    )[1]

                measurements, gradients = loss_gradient_paths(initial, corrected, components)
                gradient_rows.append(
                    dict(
                        id=sample["id"],
                        exam_id=sample["exam_id"],
                        frame=int(t),
                        pair_position=position,
                        labeled_time=t in masks,
                        solver=status,
                        **measurements,
                        **grid_diagnostic(initial.detach(), corrected.detach(), sample),
                    )
                )
                arrays[f"{position}_initial"] = initial.detach().numpy()
                arrays[f"{position}_corrected"] = corrected.detach().numpy()
                for name, paths in gradients.items():
                    for path, value in paths.items():
                        arrays[f"{position}_{name}_{path}"] = value.cpu().numpy()
                del initial, corrected, predicted, gradients
            np.savez_compressed(output / "gradients" / f"{sample['id']}.npz", frames=targets, **arrays)
            print(
                json.dumps(dict(gradient_video=sample["id"], gradient_pairs=len(gradient_rows))), flush=True
            )
        if parameter_hash() != parameters_before:
            raise AssertionError("Diagnostic changed model parameters")
        info["parameter_sha256_before_and_after"] = parameters_before
    if sha256(checkpoint) != checkpoint_hash:
        raise AssertionError("Diagnostic changed source checkpoint")
    write_json(
        output / "diagnostics.json",
        dict(
            geometry_substitution=geometry_rows,
            gradient_paths=gradient_rows,
            failure_frames=failure_rows,
            elapsed_seconds=time.monotonic() - started,
            test_evaluated=False,
            checkpoint_unchanged=True,
            parameters_unchanged=True,
            geometry_residual_interpretation="仅比较同一几何组合的前后残差，不横向比较不同几何定义",
            gradient_interpretation="FP32；原始/校正输出/通过校正 VJP；按实际权重及每对 /4；步长与有效集条件化梯度",
        ),
    )
    write_json(output / "run.json", info)
    print(
        json.dumps(
            dict(
                completed=True,
                geometry_rows=len(geometry_rows),
                gradient_pairs=len(gradient_rows),
                failure_rows=len(failure_rows),
                elapsed_seconds=time.monotonic() - started,
            )
        ),
        flush=True,
    )
