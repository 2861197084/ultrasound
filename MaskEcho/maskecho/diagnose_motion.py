"""固定检查点的输入、几何、时序和可靠性聚合诊断；不训练模型。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time

import numpy as np
import torch

from .correction import GeometryCorrector, jacobian_determinant, track_points
from .dataset import ThreeMaskDataset
from .evaluate_motion import point_metrics, validation_references
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .motion import MaskEchoTracker, apply_geometry, observation_tensors
from .motion_data import GeometryCache, prototype_samples, training_targets
from .motion_loss import MotionLoss, dense_mapping, folding_fraction, image_coordinates
from .observations import select_exams, wall_observation
from .progress import Progress, add_progress_arguments
from .train_motion import training_inputs


@torch.no_grad()
def predict_pair(model, source, target, sector, device, training_pair=False):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if training_pair:
            return model(source, target, sector)[0].float()
        # 与验证器相同的逐帧编码；bf16 下拼成 batch=2 可能改变舍入结果。
        return model.decode(model.encode(source), model.encode(target), sector)[0].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_progress_arguments(parser)
    parser.add_argument("--checkpoint", default="runs/motion_prototype_seed0_fixed_init/best.pt")
    parser.add_argument("--output-dir", default="runs/motion_diagnostics_seed0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--protocol", choices=("legacy", "mechanism", "temporal", "aggregation", "paired_warp"),
                        default="legacy")
    parser.add_argument("--tasks", nargs="+", choices=("geometry", "gradients", "failures"),
                        default=["geometry", "gradients", "failures"])
    parser.add_argument("--scope", choices=("preview", "validation", "train"), default="validation")
    parser.add_argument("--selection-file", default="runs/motion_diagnostics_seed0/diagnostics.json")
    parser.add_argument("--failure-file", default="runs/motion_scale_comparison_seed0/comparison.json")
    parser.add_argument("--target-traversal", type=int, default=30,
                        help="从 1 开始计数；第 30 次遍历对应 training_targets 的索引 29")
    parser.add_argument("--predictions-dir", help="固定检查点已有的逐视频 proposal_grids")
    parser.add_argument("--comparison-checkpoint", default="runs/cycle3_p0_seed0/best.pt",
                        help="temporal的同预算P0，或aggregation的冻结v2基线检查点")
    args = parser.parse_args()
    if args.protocol == "paired_warp" or args.scope == "train":
        if args.protocol != "paired_warp" or args.scope != "train":
            parser.error("Use --protocol paired_warp --scope train to set the common training weight")
        paired_gradient_calibration(args)
        return
    if args.protocol == "aggregation":
        if args.scope != "validation":
            parser.error("Aggregation diagnosis requires the full validation split")
        aggregation_diagnostic(args)
        return
    if args.protocol == "temporal":
        temporal_diagnostic(args)
        return
    if args.protocol == "mechanism":
        mechanism_diagnostic(args)
        return
    device = torch.device(args.device)
    tracker = MaskEchoTracker.from_checkpoint(ROOT/args.checkpoint, device)
    model, cfg = tracker.motion, tracker.motion.cfg
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT/cfg["data_root"], ROOT/args.output_dir
    train, train_records = prototype_samples(root, "train", cfg["train_exams"], cfg["seed"])
    validation, validation_records = prototype_samples(root, "validation", cfg["validation_exams"], cfg["seed"])
    baseline = (ROOT/args.checkpoint).parent
    preview_ids = [s["id"] for s in json.loads((baseline/"review/selection.json").read_text())["samples"]]
    by_id = {s["id"]: s for s in validation}
    previews = [by_id[key] for key in preview_ids]
    exam_ids = sorted({s["exam_id"] for s in train})
    selected_exams = sorted(np.random.default_rng(0).choice(exam_ids, 8, replace=False).tolist())
    selected_train = [s for s in train if s["exam_id"] in selected_exams]
    samples = previews+selected_train
    cache = GeometryCache(cfg, root)
    cache.prepare(samples, device)
    geometries = {s["id"]: cache.load(s) for s in samples}
    info = provenance(cfg, [str(p.relative_to(ROOT)) for p in (ROOT/"maskecho").glob("*.py")])
    info.update(checkpoint_sha256=sha256(ROOT/args.checkpoint),
        backbone_sha256=sha256(ROOT/cfg["backbone_weights"]), geometry_sha256=sha256(ROOT/cfg["geometry_checkpoint"]),
        data_fingerprint=json.loads((root/"manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root/"training"/f'{s["id"]}.npz') for s in samples},
        geometry_fingerprint=cache.fingerprint, preview_ids=preview_ids, selected_train_exams=selected_exams,
        train_records=train_records, validation_records=validation_records, gradient_target_epoch_zero_based=29,
        supervision={s["id"]: s["mask_frame_indices"].tolist() for s in samples},
        reference_use="仅六段验证视频的点误差评估；梯度诊断不读取训练点参考")
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    references = validation_references(root, preview_ids)
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=False))
    coordinates = image_coordinates(448, device)
    sensitivity, geometry_rows, gradient_rows = [], [], []
    for sample in previews:
        images, sector, masks, roi, distance, geometry = training_inputs(sample, geometries[sample["id"]], device)
        reference = references[sample["id"]]
        lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        origin = lookup[0]
        queries = torch.from_numpy(reference["points_px"][origin]).to(device).float()
        same = predict_pair(model, images[:1], images[:1], sector, device)
        same_points = track_points(same, queries).cpu().numpy()
        true_geometry = {int(t): observation_tensors(wall_observation(mask[0], sample["sector_mask"]), device)
                         for t, mask in zip(sample["mask_frame_indices"], sample["masks"])}
        self_metrics = point_metrics(same_points, reference, origin, sample["pixel_to_mm"], origin)
        for t in sample["mask_frame_indices"][1:]:
            t = int(t)
            grid = predict_pair(model, images[:1], images[t:t+1], sector, device)
            points = track_points(grid, queries).cpu().numpy()
            difference = dense_mapping(grid-same, coordinates)-coordinates
            transform = torch.as_tensor(sample["pixel_to_mm"][:2, :2], device=device, dtype=torch.float32)
            millimeters = difference@transform.T
            response = torch.linalg.vector_norm(millimeters[masks[0][0, 0].bool()], dim=-1).mean().item()
            sensitivity.append(dict(id=sample["id"], exam_id=sample["exam_id"], frame=t,
                ed_self_epe_mm=self_metrics["epe_mm"], target_input_response_mm=response,
                actual_target=point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], origin),
                replaced_target_with_ed=point_metrics(same_points, reference, lookup[t], sample["pixel_to_mm"], origin)))
            geometry_rows.append(dict(id=sample["id"], exam_id=sample["exam_id"], frame=t, mode="proposal",
                **point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], origin),
                folding_fraction=folding_fraction(grid, masks[0])))
            for name, source, target in (("predicted_geometry", geometry[0], geometry[t]),
                                         ("three_true_masks_diagnostic", true_geometry[0], true_geometry[t])):
                with torch.no_grad():
                    corrected, status = apply_geometry(grid, source, target, corrector, sector[0, 0])
                geometry_rows.append(dict(id=sample["id"], exam_id=sample["exam_id"], frame=t, mode=name,
                    **point_metrics(track_points(corrected, queries).cpu().numpy(), reference, lookup[t], sample["pixel_to_mm"], origin),
                    folding_fraction=folding_fraction(corrected, masks[0]), solver=status))
        print(json.dumps(dict(diagnosed_preview=sample["id"], ed_self_epe_mm=self_metrics["epe_mm"])), flush=True)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    for sample in selected_train:
        images, sector, masks, roi, distance, geometry = training_inputs(sample, geometries[sample["id"]], device)
        for t in training_targets(sample, 29, cfg["seed"]):
            grid = predict_pair(model, images[:1], images[t:t+1], sector, device, training_pair=True).detach().requires_grad_(True)
            _, components = loss_fn(grid, images[:1], images[t:t+1], masks[0], masks.get(t), sector, roi,
                                    distance, geometry[0], geometry[t], return_components=True)
            # 每项包括实际权重和 /4 微批累积；比较对象为同一预测控制网格。
            gradients = {name: torch.autograd.grad(components[name]/4, grid, retain_graph=True)[0].detach().flatten()
                         for name in ("image", "mask", "boundary")}
            pairs = (("image", "mask"), ("image", "boundary"), ("mask", "boundary"))
            cosines = {}
            for left, right in pairs:
                denominator = gradients[left].norm()*gradients[right].norm()
                cosines[f"{left}_{right}"] = float(gradients[left]@gradients[right]/denominator) if denominator > 0 else None
            gradient_rows.append(dict(id=sample["id"], exam_id=sample["exam_id"], frame=t, labeled_time=t in masks,
                weighted_loss_per_microbatch={name: float(value.detach()/4) for name, value in components.items()},
                gradient_l2={name: float(value.norm()) for name, value in gradients.items()},
                gradient_rms={name: float(value.square().mean().sqrt()) for name, value in gradients.items()},
                gradient_cosine=cosines))
        print(json.dumps(dict(diagnosed_training_video=sample["id"])), flush=True)
    write_json(output/"diagnostics.json", dict(input_sensitivity=sensitivity, geometry_substitution=geometry_rows,
        weighted_grid_gradients=gradient_rows, test_evaluated=False,
        selected_train_exams=selected_exams, preview_ids=preview_ids,
        interpretation="真实 mask 几何替换仅限允许的锚点；输入替换衡量敏感性；梯度大小及夹角不单独证明因果"))
    print(json.dumps(dict(completed=True, previews=len(previews), gradient_exams=len(selected_exams),
                          gradient_videos=len(selected_train), gradient_pairs=len(gradient_rows))), flush=True)


def paired_gradient_calibration(args):
    """固定父模型，以续训顺序前 16 段训练视频的梯度范数中位数标定共同权重，不更新参数。"""
    from .dataset import SparseMaskDataset
    from .observations import sample_observations
    from .paired_warp import MODES, PAIRED_WARP, paired_warp_loss
    from .train_sequence import sequence_update

    checkpoint, output = ROOT/args.checkpoint, ROOT/args.output_dir
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    parent = json.loads((checkpoint.parent/"run.json").read_text())
    cfg, progress = saved["config"], saved["progress"]
    root, device = ROOT/cfg["data_root"], torch.device(args.device)
    train = SparseMaskDataset(root, "train")
    if (cfg != parent["config"] or parent.get("initialization") or parent.get("pretrained_initialization")
            or cfg["variant"] != "P0" or cfg["temporal_head"] != "none" or cfg.get("refinement_context", "ed") != "ed"
            or cfg.get("paired_warp", "none") != "none" or cfg.get("synthetic_correspondence_weight", 0.)
            or train.mask_count != 5 or len(train) < 16 or parent["train_records"] != train.records
            or progress["epoch"] != cfg["epochs"] or progress["position"] != len(train)
            or progress["global_step"] != len(train)*cfg["epochs"]
            or sha256(root/"manifest.json") != parent["manifest_sha256"]):
        raise ValueError("Calibration requires a completed, unaugmented five-mask common start")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MaskEchoTracker.from_checkpoint(checkpoint, device).motion
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["sample_rng"]
    first = rng.permutation(len(train))[:16]
    info = provenance(cfg, list(parent["source_sha256"]))
    info.update(checkpoint_sha256=sha256(checkpoint), parent_run_sha256=sha256(checkpoint.parent/"run.json"),
                manifest_sha256=parent["manifest_sha256"], paired_warp_settings=PAIRED_WARP, split="train")
    rows = []
    for offset, index in enumerate(first, 1):
        record = train.records[index]
        if sha256(root/record["training_file"]) != parent["training_file_sha256"][record["id"]]:
            raise ValueError("Calibration input differs from the common start")
        step = progress["global_step"]+offset
        sample = train[index]
        observations = sample_observations(sample)
        base = sequence_update(model, sample, cfg, None, loss_fn, device, observations,
                               update_index=step, backward_only=True)
        images = torch.as_tensor(sample["images"], device=device).float()/255
        sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
        row = dict(id=sample["id"], update=step, base_norm=base["gradient_norm"], frames=len(images))
        for mode in MODES:
            model.zero_grad(set_to_none=True)
            loss, stats = paired_warp_loss(model, teacher, images, sector, sample, observations,
                                           PAIRED_WARP, cfg["seed"], step, mode)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            row[mode] = dict(gradient_norm=float(norm), **stats)
        if len({(row[m]["frame"], row[m]["query_sha256"]) for m in MODES}) != 1:
            raise ValueError("Augmentation controls used different queries")
        rows.append(row)
        print(f'Calibration {offset}/{len(first)} {sample["id"]}', flush=True)
    if any(not torch.equal(a, b) for a, b in zip(model.parameters(), teacher.parameters())):
        raise ValueError("Parameters changed during gradient calibration")
    base_norm = float(np.median([r["base_norm"] for r in rows]))
    paired_norm = float(np.median([r[m]["gradient_norm"] for r in rows for m in MODES]))
    if not (0 < base_norm < np.inf and 0 < paired_norm < np.inf):
        raise ValueError("Expected nonzero finite median gradients for both losses")
    result = dict(base_median=base_norm, pooled_paired_median=paired_norm, target_fraction=.1,
                  paired_warp_weight=.1*base_norm/paired_norm)
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    write_json(output/"diagnostics.json", dict(**result, samples=rows))
    print(json.dumps(result), flush=True)


def vector_comparison(left, right):
    left, right = left.detach().flatten(), right.detach().flatten()
    a, b = float(left.norm()), float(right.norm())
    return dict(cosine=float(left@right)/(a*b) if a and b else None,
                norm_ratio=b/a if a else None)


def loss_gradient_paths(initial, corrected, components):
    """同一 L 的位置变化与校正 VJP 分开测量；不更新参数或改写训练图。"""
    losses = {"direct": components(initial), "output": components(corrected)}
    for values in losses.values():
        values["total"] = sum(values.values())
    gradients, measurements = {}, {}
    for name in losses["direct"]:
        direct = torch.autograd.grad(losses["direct"][name]/4, initial, retain_graph=True)[0]
        output = torch.autograd.grad(losses["output"][name]/4, corrected, retain_graph=True)[0]
        through = torch.autograd.grad(losses["output"][name]/4, initial, retain_graph=True)[0]
        paths = dict(direct=direct, output=output, through=through)
        if not all(torch.isfinite(g).all() for g in paths.values()):
            raise FloatingPointError(f"Nonfinite diagnostic gradient: {name}")
        gradients[name] = {key: value.detach() for key, value in paths.items()}
        measurements[name] = dict(
            weighted_loss_per_microbatch={key: float(value[name].detach()/4) for key, value in losses.items()},
            paths={key: dict(l2=float(g.norm()), rms=float(g.square().mean().sqrt()),
                             zero=bool((g == 0).all())) for key, g in paths.items()},
            comparisons={f"{a}_to_{b}": vector_comparison(paths[a], paths[b])
                         for a, b in (("direct", "output"), ("output", "through"), ("direct", "through"))})
    conflicts = {path: {f"{a}_{b}": vector_comparison(gradients[a][path], gradients[b][path])["cosine"]
        for a, b in (("image", "mask"), ("image", "boundary"), ("mask", "boundary"), ("image", "total"))
        if a in gradients and b in gradients} for path in ("direct", "output", "through")}
    return dict(components=measurements, component_cosines=conflicts), gradients


def grid_diagnostic(initial, current, sample):
    """折叠在 ED 域测量；校正幅度同时报告心肌内部的稠密位移。"""
    if not torch.isfinite(current).all():
        raise FloatingPointError("Nonfinite diagnostic grid")
    sector = torch.from_numpy(sample["sector_mask"]).bool()
    wall = torch.from_numpy(sample["masks"][0, 0]).bool()
    before = jacobian_determinant(initial, sector.shape)
    after = jacobian_determinant(current, sector.shape)
    delta = current-initial
    dense_delta = torch.nn.functional.interpolate(delta[None], size=sector.shape, mode="bilinear", align_corners=True)[0]
    amplitude = dense_delta.norm(dim=0)
    return dict(folding_fraction=float((after[wall] <= 0).float().mean()),
        myocardium_fold_pixels=int((after[wall] <= 0).sum()),
        sector_folding_fraction=float((after[sector] <= 0).float().mean()),
        new_sector_fold_pixels=int(((after <= 0) & (before > 0) & sector).sum()),
        myocardium_min_determinant=float(after[wall].min()),
        correction_control_rms_px=float(delta.square().mean().sqrt()),
        correction_control_max_px=float(delta.norm(dim=0).max()),
        correction_myocardium_mean_px=float(amplitude[wall].mean()),
        correction_myocardium_max_px=float(amplitude[wall].max()))


def geometry_substitution(sample, observations, saved, reference, corrector, frames, use_reference):
    """四种几何均从同一缓存网格出发；参考几何只来自三张允许 mask。"""
    lookup = {} if reference is None else {int(t): i for i, t in enumerate(reference["frame_indices"])}
    queries = None if 0 not in lookup else torch.from_numpy(reference["points_px"][lookup[0]]).float()
    predicted_source = observation_tensors(observations[0], "cpu")
    true_geometries = {}
    if use_reference:
        true_geometries = {int(t): observation_tensors(wall_observation(m[0], sample["sector_mask"]), "cpu")
                           for t, m in zip(sample["mask_frame_indices"], sample["masks"])}
    rows, arrays = [], {"frame_indices": np.asarray(frames)}
    grids = {key: [] for key in ("proposal", "pred_pred", "ref_pred", "pred_ref", "ref_ref")}
    for t in frames:
        initial = torch.from_numpy(saved["proposal_grids"][t]).float()
        base_hash = hashlib.sha256(initial.numpy().tobytes()).hexdigest()
        target = observation_tensors(observations[t], "cpu")
        combinations = [("pred_pred", predicted_source, target)]
        if use_reference:
            combinations += [("ref_pred", true_geometries[0], target),
                             ("pred_ref", predicted_source, true_geometries[t]),
                             ("ref_ref", true_geometries[0], true_geometries[t])]
        outputs = {"proposal": (initial, dict(status="disabled", steps=[]))}
        for name, source, destination in combinations:
            current, status = apply_geometry(initial, source, destination, corrector,
                                            torch.from_numpy(sample["sector_mask"]), device="cpu")
            outputs[name] = current, status
        for name, (current, status) in outputs.items():
            row = dict(id=sample["id"], exam_id=sample["exam_id"], frame=int(t), mode=name,
                initial_grid_sha256=base_hash, reference_geometry_diagnostic=name in ("ref_pred", "pred_ref", "ref_ref"),
                labeled_time=int(t) in sample["mask_frame_indices"], solver=status,
                **grid_diagnostic(initial, current, sample))
            if queries is not None and t in lookup:
                points = track_points(current, queries).numpy()
                row.update(point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], lookup[0]),
                           point_reference_status="ok",
                           query_sha256=hashlib.sha256(queries.numpy().tobytes()).hexdigest())
                if name == "proposal":
                    np.testing.assert_allclose(points, saved["proposal_points"][t], atol=1e-4, rtol=0)
            else:
                row.update(point_reference_status="missing_ed" if queries is None else "missing_target",
                    **{key: None for key in ("epe_mm", "interior_epe_mm", "boundary_epe_mm", "normal_error_mm", "tangential_error_mm")})
            if name == "pred_pred":
                difference = float(np.abs(current.numpy()-saved["safeguarded_grids"][t]).max())
                row["historical_corrected_grid_max_difference_px"] = difference
                np.testing.assert_allclose(current.numpy(), saved["safeguarded_grids"][t], atol=1e-4, rtol=0)
            rows.append(row)
            grids[name].append(current.numpy())
    arrays.update({name+"_grids": np.stack(value) for name, value in grids.items() if value})
    return rows, arrays


def mechanism_diagnostic(args):
    """固定权重的几何干预及控制网格梯度测量；汇总与绘图在本入口之外完成。"""
    if args.target_traversal < 1:
        raise ValueError("target-traversal is one-based and must be positive")
    started = time.monotonic()
    checkpoint, output = ROOT/args.checkpoint, ROOT/args.output_dir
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
    root = ROOT/cfg["data_root"]
    selection_path = ROOT/args.selection_file
    selected = json.loads(selection_path.read_text())
    train = ThreeMaskDataset(root, "train")
    allowed_train = select_exams(train.records, "train", cfg["train_exams"], cfg.get("data_seed", cfg["seed"]))
    train.records = [r for r in allowed_train if r["exam_id"] in selected["selected_train_exams"]]
    if {r["exam_id"] for r in train.records} != set(selected["selected_train_exams"]):
        raise ValueError("Fixed diagnostic exams must be included in the checkpoint training split")
    training = [train[i] for i in range(len(train))] if "gradients" in args.tasks else []
    validation, records = [], []
    if set(args.tasks) & {"geometry", "failures"}:
        validation, records = prototype_samples(root, "validation", cfg["validation_exams"], cfg.get("data_seed", cfg["seed"]))
    failure_cases = []
    if "failures" in args.tasks:
        previous = json.loads((ROOT/args.failure_file).read_text())
        failure_cases = [dict(id=r["id"], frame=r["frame"], reason="D-full 4950 original myocardium fold")
                         for r in previous["all_image_frame_folding"]["d_full_4950_proposal"]["nonzero_myocardium_frames"]]
        worst = previous["regression_failure"]
        failure_cases.append(dict(id=worst["id"], frame=worst["frame"], reason=worst["rule"]))
        if not {r["id"] for r in failure_cases} <= {s["id"] for s in validation}:
            raise ValueError("Failure cases must be validation samples")
    cache = GeometryCache(cfg, root)
    samples = validation+training
    if any(not (cache.directory/f'{s["id"]}.npz').is_file() for s in samples):
        raise FileNotFoundError("Mechanism diagnosis requires the existing frozen geometry cache")
    cache.prepare(samples, torch.device("cpu"))  # 已确认全部存在；仅核对缓存指纹，不运行几何预测器。
    prediction_dir = ROOT/args.predictions_dir if args.predictions_dir else checkpoint.parent/"predictions"/checkpoint.stem
    parent_run = json.loads((checkpoint.parent/"run.json").read_text())
    for name in ("motion.py", "motion_loss.py", "correction.py", "observations.py", "segmentation.py"):
        key = "maskecho/"+name
        if parent_run["source_sha256"][key] != sha256(ROOT/key):
            raise ValueError(f"Diagnostic computation differs from training source: {key}")
    config = dict(checkpoint_config=cfg, diagnostic=vars(args), target_epoch_zero_based=args.target_traversal-1)
    info = provenance(config, [str(p.relative_to(ROOT)) for p in (ROOT/"maskecho").glob("*.py")])
    info.update(checkpoint_sha256=checkpoint_hash, global_step=global_step,
        parent_run_sha256=sha256(checkpoint.parent/"run.json"), selection_sha256=sha256(selection_path),
        data_fingerprint=json.loads((root/"manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root/"training"/f'{s["id"]}.npz') for s in samples},
        geometry_fingerprint=cache.fingerprint,
        geometry_cache_sha256={s["id"]: sha256(cache.directory/f'{s["id"]}.npz') for s in samples},
        predictions_sha256={s["id"]: sha256(prediction_dir/f'{s["id"]}.npz') for s in validation},
        validation_reference_sha256={s["id"]: sha256(root/"evaluation"/f'{s["id"]}.npz') for s in validation},
        supervision={s["id"]: s["mask_frame_indices"].tolist() for s in samples},
        train_records=train.records if training else [], validation_records=records,
        training_targets={s["id"]: training_targets(s, args.target_traversal-1, cfg.get("target_seed", cfg["seed"])) for s in training},
        failure_cases=failure_cases, reference_use="验证点仅用于几何替换和失败评估；梯度任务不加载点参考",
        frozen_model=True, test_evaluated=False)
    output.mkdir(parents=True)
    save_run(output, info)
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=True))
    geometry_rows, failure_rows, gradient_rows = [], [], []
    references = validation_references(root, [s["id"] for s in validation]) if validation else {}
    for sample in validation:
        observations = cache.load(sample)
        with np.load(prediction_dir/f'{sample["id"]}.npz', allow_pickle=False) as data:
            saved = {key: data[key] for key in data.files}
        with torch.no_grad():
            if "geometry" in args.tasks and (args.scope == "validation" or sample["id"] in selected["preview_ids"]):
                rows, arrays = geometry_substitution(sample, observations, saved, references.get(sample["id"]),
                    corrector, sample["mask_frame_indices"][1:].tolist(), True)
                geometry_rows.extend(rows)
                (output/"geometry").mkdir(exist_ok=True)
                np.savez_compressed(output/"geometry"/f'{sample["id"]}.npz', **arrays)
            frames = sorted({r["frame"] for r in failure_cases if r["id"] == sample["id"]})
            if frames:
                rows, arrays = geometry_substitution(sample, observations, saved, references.get(sample["id"]),
                                                     corrector, frames, False)
                failure_rows.extend(rows)
                (output/"failures").mkdir(exist_ok=True)
                np.savez_compressed(output/"failures"/f'{sample["id"]}.npz', **arrays)
        print(json.dumps(dict(geometry_video=sample["id"], rows=len(geometry_rows), failure_frames=len(frames))), flush=True)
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
        (output/"gradients").mkdir()
        for sample in training:
            images, sector, masks, roi, distance, geometry = training_inputs(sample, cache.load(sample), torch.device("cpu"))
            arrays = {}
            targets = info["training_targets"][sample["id"]]
            for position, t in enumerate(targets):
                predicted = predict_pair(model, images[:1].to(device), images[t:t+1].to(device),
                                         sector.to(device), device, training_pair=True)
                initial = predicted.cpu().detach().requires_grad_(True)
                corrected, status = apply_geometry(initial, geometry[0], geometry[t], corrector, sector[0, 0], device="cpu")
                def components(grid):
                    return loss_fn(grid, images[:1], images[t:t+1], masks[0], masks.get(t), sector,
                                   roi, distance, geometry[0], geometry[t], return_components=True)[1]
                measurements, gradients = loss_gradient_paths(initial, corrected, components)
                gradient_rows.append(dict(id=sample["id"], exam_id=sample["exam_id"], frame=int(t),
                    pair_position=position, labeled_time=t in masks, solver=status, **measurements,
                    **grid_diagnostic(initial.detach(), corrected.detach(), sample)))
                arrays[f"{position}_initial"] = initial.detach().numpy()
                arrays[f"{position}_corrected"] = corrected.detach().numpy()
                for name, paths in gradients.items():
                    for path, value in paths.items():
                        arrays[f"{position}_{name}_{path}"] = value.cpu().numpy()
                del initial, corrected, predicted, gradients
            np.savez_compressed(output/"gradients"/f'{sample["id"]}.npz', frames=targets, **arrays)
            print(json.dumps(dict(gradient_video=sample["id"], gradient_pairs=len(gradient_rows))), flush=True)
        if parameter_hash() != parameters_before:
            raise AssertionError("Diagnostic changed model parameters")
        info["parameter_sha256_before_and_after"] = parameters_before
    if sha256(checkpoint) != checkpoint_hash:
        raise AssertionError("Diagnostic changed source checkpoint")
    write_json(output/"diagnostics.json", dict(geometry_substitution=geometry_rows, gradient_paths=gradient_rows,
        failure_frames=failure_rows, elapsed_seconds=time.monotonic()-started, test_evaluated=False,
        checkpoint_unchanged=True, parameters_unchanged=True,
        geometry_residual_interpretation="仅比较同一几何组合的前后残差，不横向比较不同几何定义",
        gradient_interpretation="FP32；原始/校正输出/通过校正 VJP；按实际权重及每对 /4；步长与有效集条件化梯度"))
    write_json(output/"run.json", info)
    print(json.dumps(dict(completed=True, geometry_rows=len(geometry_rows), gradient_pairs=len(gradient_rows),
                          failure_rows=len(failure_rows), elapsed_seconds=time.monotonic()-started)), flush=True)



def temporal_interventions(head, components, sample_id, seed=0):
    """只干预时序头，图像编码和帧对网格固定；乱序结果映回原帧号。"""
    pairwise, inputs = components["pairwise_grids"], components["temporal_inputs"]
    residual = components["temporal_residual"]
    outputs = dict(p1=components["grids"], p1_without_temporal=pairwise,
                   p1_temporal_025=pairwise+.25*residual, p1_temporal_050=pairwise+.5*residual)
    length = len(pairwise)
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    orders = dict(p1_temporal_reversed=np.arange(length-1, -1, -1),
                  p1_temporal_shuffled=rng.permutation(length))
    for name, order in orders.items():
        permutation = torch.as_tensor(order.copy(), device=inputs.device)
        delta = head(inputs[permutation])[torch.argsort(permutation)]
        outputs[name] = torch.cat((pairwise[:1]*0, pairwise[1:]+delta[1:]))
    return outputs


def temporal_gradient_probe(model, components, sample, cfg, device):
    """按实际三mask整周期目标测量头部梯度；不更新参数，不读取点参考。"""
    from scipy.ndimage import distance_transform_edt
    images = torch.as_tensor(sample["images"], device=device).float()/255
    sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
    indices = [int(t) for t in sample["mask_frame_indices"]]
    masks = {t: torch.as_tensor(mask, device=device).float()[None]
             for t, mask in zip(indices, sample["masks"])}
    geometry = {t: observation_tensors(wall_observation(mask[0], sample["sector_mask"]), device)
                for t, mask in zip(indices, sample["masks"])}
    roi = torch.as_tensor((distance_transform_edt(~sample["masks"][0, 0]) <= 16)
                         & sample["sector_mask"], device=device)[None, None].float()
    distance = torch.as_tensor(distance_transform_edt(~sample["sector_mask"]).astype(np.float32),
                               device=device)[None, None]
    auxiliary_weight = float(cfg.get("pairwise_auxiliary_weight", 0.))
    if auxiliary_weight < 0:
        raise ValueError("Pairwise auxiliary weight must be nonnegative")
    criterion = MotionLoss(cfg["loss"], size=images.shape[-1]).to(device)
    total, objectives, grid_gradients = 0., {}, {}
    branches = [("post", components["grids"], 1/(1+auxiliary_weight))]
    if auxiliary_weight:
        branches.append(("pairwise", components["pairwise_grids"], auxiliary_weight/(1+auxiliary_weight)))
    for name, proposal, branch_weight in branches:
        fields = proposal.detach().float().requires_grad_(True)
        objectives[name] = 0.
        for t in range(1, len(images)):
            _, values = criterion(fields[t], images[:1], images[t:t+1], masks[0], masks.get(t), sector,
                roi, distance, geometry[0], geometry.get(t, {"status": "unlabeled"}), return_components=True)
            weights = dict(image=1/(len(images)-1), mask=1/(2*(len(indices)-1)), boundary=1/(len(indices)-1),
                           bending=1/(len(images)-1), outside=1/(len(images)-1))
            loss = branch_weight*sum(values[key]*weight for key, weight in weights.items())
            loss.backward()
            objectives[name] += float(loss.detach())
        total += objectives[name]
        grid_gradients[name] = fields.grad.detach()
    gradient = grid_gradients["post"]
    direct = gradient+grid_gradients.get("pairwise", 0.)
    head_inputs = components["temporal_inputs"].detach().float().requires_grad_(True)
    head_output = model.temporal(head_inputs)
    parameters = [p for p in model.temporal.parameters() if p.requires_grad]
    paths = torch.autograd.grad((head_output*gradient).sum(), [head_inputs, *parameters])
    indirect = paths[0][:, 128:130]/447
    return dict(id=sample["id"], exam_id=sample["exam_id"], weighted_objective=total,
        weighted_objective_by_branch=objectives, pairwise_auxiliary_weight=auxiliary_weight,
        finite=all(bool(torch.isfinite(value).all()) for value in [gradient, direct, *paths]),
        direct_grid_gradient_l2=float(direct.norm()),
        temporal_input_gradient_l2=float(paths[0].norm()),
        temporal_feature_input_gradient_l2=float(paths[0][:, :128].norm()),
        temporal_parameter_gradient_l2=float(torch.stack([value.square().sum() for value in paths[1:]]).sum().sqrt()),
        indirect_pair_grid=vector_comparison(direct, indirect),
        residual_directional_derivative=float((gradient*components["temporal_residual"]).sum()),
        precision="FP32 head VJP; full-cycle training objective; fixed model; no point-reference gradient")


def temporal_diagnostic(args):
    """验证集固定权重的时序因果干预，不通过重新训练混入额外变量。"""
    from .cycle_metrics import aggregate_videos, cycle_metrics, paired_intervals
    from .dataset import ReferenceDataset
    checkpoint = ROOT/args.checkpoint
    comparison = ROOT/args.comparison_checkpoint
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.09, device)
    tracker = MaskEchoTracker.from_checkpoint(checkpoint, device)
    model, cfg = tracker.motion, tracker.motion.cfg
    if not cfg.get("sequence_mode") or model.temporal is None:
        raise ValueError("Temporal diagnosis requires a sequence checkpoint with an active temporal head")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model.eval()
    root, output = ROOT/cfg["data_root"], ROOT/args.output_dir
    dataset, references = ThreeMaskDataset(root, "validation"), ReferenceDataset(root, "validation")
    lookup = {record["id"]: i for i, record in enumerate(references.records)}
    comparison_run = json.loads((comparison.parent/"run.json").read_text())
    current_run = json.loads((checkpoint.parent/"run.json").read_text())
    for key in ("data_fingerprint", "initial_shared_parameter_sha256"):
        if comparison_run[key] != current_run[key]:
            raise ValueError(f"P0/P1 protocol mismatch: {key}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    info = provenance(cfg, [str(p.relative_to(ROOT)) for p in (ROOT/"maskecho").glob("*.py")])
    info.update(checkpoint_sha256=sha256(checkpoint), comparison_checkpoint_sha256=sha256(comparison),
                data_fingerprint=current_run["data_fingerprint"], device=str(device),
                intervention="Only temporal head inputs/order or output scale changed; pairwise outputs fixed",
                order_seed=0, split="validation", test_evaluated=False)
    save_run(output, info)
    names = ("p0", "p1", "p1_without_temporal", "p1_temporal_025", "p1_temporal_050",
             "p1_temporal_reversed", "p1_temporal_shuffled")
    rows, amplitudes, gradients = {name: [] for name in names}, [], []
    selected = set(sorted((r["id"] for r in dataset.records),
                          key=lambda value: hashlib.sha256(value.encode()).hexdigest())[:4])
    prediction_hashes, maximum_replay_difference = {}, 0.
    for sample in dataset:
        reference = references[lookup[sample["id"]]]
        origin = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
        queries = torch.as_tensor(reference["points_px"][origin], device=device).float()
        images = torch.as_tensor(sample["images"], device=device).float()/255
        sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
        timestamps = torch.as_tensor(sample["timestamps"], device=device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            components = model.forward_sequence(images, sector, timestamps, encode_chunk_size=cfg["encode_chunk_size"],
                                                return_components=True)
            outputs = temporal_interventions(model.temporal, components, sample["id"])
        p0_path = comparison.parent/"predictions"/f'{sample["id"]}.npz'
        p1_path = checkpoint.parent/"predictions"/f'{sample["id"]}.npz'
        with np.load(p0_path, allow_pickle=False) as p0, np.load(p1_path, allow_pickle=False) as p1:
            if not np.array_equal(p0["raw_frame_indices"], sample["raw_frame_indices"]):
                raise ValueError("P0 prediction video frame mismatch")
            rows["p0"].append(cycle_metrics(p0["proposal_points"], reference, sample))
            replay_difference = float(np.max(np.abs(components["grids"].cpu().numpy()-p1["proposal_grids"])))
            maximum_replay_difference = max(maximum_replay_difference, replay_difference)
            if replay_difference > 2e-5:
                raise ValueError(f"P1 replay differs from selected checkpoint prediction: {replay_difference}")
        prediction_hashes[sample["id"]] = dict(p0=sha256(p0_path), p1=sha256(p1_path))
        with torch.no_grad():
            predicted = {}
            for name, grids in outputs.items():
                points = torch.stack([track_points(grid.float(), queries) for grid in grids]).cpu().numpy()
                predicted[name] = points
                rows[name].append(cycle_metrics(points, reference, sample))
            transform = sample["pixel_to_mm"][:2, :2]
            residual_mm = (predicted["p1"]-predicted["p1_without_temporal"])@transform.T
            valid = reference["in_sector"][origin].astype(bool)
            midwall = valid & (reference["wall_layer"] == 2)
            es = int(reference["phase_frame_indices"][1])
            magnitude = np.linalg.norm(residual_mm[:, midwall], axis=-1)
            amplitudes.append(dict(id=sample["id"], exam_id=sample["exam_id"],
                residual_mm_mean=float(magnitude[1:].mean()), residual_systole_mm_mean=float(magnitude[1:es+1].mean()),
                residual_diastole_mm_mean=float(magnitude[es+1:].mean()), residual_mm_max=float(magnitude.max())))
        if sample["id"] in selected:
            gradients.append(temporal_gradient_probe(model, components, sample, cfg, device))
        print(json.dumps(dict(temporal_video=sample["id"], completed_videos=len(rows["p1"]), total_videos=len(dataset),
            p0_epe_mm=rows["p0"][-1]["strata"]["full/midwall"]["epe_mm"],
            p1_epe_mm=rows["p1"][-1]["strata"]["full/midwall"]["epe_mm"],
            without_temporal_epe_mm=rows["p1_without_temporal"][-1]["strata"]["full/midwall"]["epe_mm"])), flush=True)
        del components, outputs
    aggregated = {name: aggregate_videos(value) for name, value in rows.items()}
    result = dict(modes=aggregated, residual_amplitude=amplitudes, gradient_probes=gradients,
        p1_to_intervention={name: paired_intervals(aggregated["p1"], aggregated[name]) for name in names if name != "p1"},
        p0_to_p1_pairwise=paired_intervals(aggregated["p0"], aggregated["p1_without_temporal"]),
        elapsed_seconds=time.monotonic()-started, maximum_replay_grid_difference_px=maximum_replay_difference,
        test_evaluated=False, video_count=len(dataset), temporal_parameter_l2={name: float(value.norm())
            for name, value in model.temporal.named_parameters()},
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else None)
    write_json(output/"diagnostics.json", result)
    info.update(prediction_sha256=prediction_hashes, gradient_video_ids=sorted(selected))
    write_json(output/"run.json", info)
    print(json.dumps(dict(completed=True, video_count=len(dataset), elapsed_seconds=result["elapsed_seconds"],
        summary={name: value["summary"]["full/midwall"]["epe_mm"] for name, value in aggregated.items()})), flush=True)


@torch.no_grad()
def refinement_predictions(model, sample, reference, device, *, capture_entropy=False, intervention=False):
    """逐帧编码与正式评测一致；仅在输出后读取ED点以评价四个阶段。"""
    if (model.refinement_steps != 3 or model.temporal is not None
            or model.cfg.get("refinement_context", "ed") != "ed"
            or model.cfg.get("refinement_features", "stride8") != "stride8"
            or model.cfg.get("refinement_matching", "point") != "point"
            or model.cfg.get("encode_chunk_size", 1) != 1):
        raise ValueError("Aggregation diagnosis requires three stride8 ED point refinements and per-frame encoding")
    frames = reference["frame_indices"].astype(int)
    if frames[0] != 0:
        raise ValueError("Aggregation diagnosis requires ordered references beginning at ED")
    images = torch.as_tensor(sample["images"], device=device).float()/255
    sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
    queries = torch.as_tensor(reference["points_px"][0], device=device).float()
    names = ("normal", "aggregation_disabled") if intervention else ("normal",)
    predicted = {name: np.empty((4, len(images), len(queries), 2), np.float32) for name in names}
    for value in predicted.values():
        value[:, 0] = queries.cpu().numpy()
    entropy = np.zeros((len(images), len(queries)), np.float32) if capture_entropy else None
    fraction = np.zeros_like(entropy) if capture_entropy else None
    aggregation = getattr(model.refinement, "aggregation", None)
    if intervention and aggregation is None:
        raise ValueError("The intervention checkpoint has no reliability aggregation module")
    original_enabled = aggregation.enabled if aggregation is not None else None
    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            source = model.encode(images[:1])
            for t in range(1, len(images)):
                target = model.encode(images[t:t+1])
                for name in names:
                    if aggregation is not None:
                        aggregation.enabled = name != "aggregation_disabled"
                    stages = model.decode(source, target, sector, return_stages=True)
                    for index, grid in enumerate(stages):
                        predicted[name][index, t] = track_points(grid[0].float(), queries).cpu().numpy()
                    if capture_entropy:
                        correlation, valid, *_ = model.refinement.matching_volume(
                            source[1], target[1], model.nodes, stages[0], sector)
                        statistics = model.refinement.matching_statistics(correlation, valid)
                        sampled = torch.nn.functional.grid_sample(statistics[:, 5:7].float(),
                            (queries/447*2-1)[None, None], align_corners=True, padding_mode="border")[0, :, 0]
                        entropy[t], fraction[t] = sampled.cpu().numpy()
    finally:
        if aggregation is not None:
            aggregation.enabled = original_enabled
    if not all(np.isfinite(value).all() for value in predicted.values()):
        raise FloatingPointError("Nonfinite frozen refinement prediction")
    return predicted, entropy, fraction


def entropy_stage_metrics(predicted, reference, sample, fixed_groups):
    """既有完整指标加固定熵组；运动幅度仍以ED参考为共同原点。"""
    from .cycle_metrics import cycle_metrics, directional_metrics, error_metrics
    row = cycle_metrics(predicted, reference, sample, complete_metrics=True)
    frames = reference["frame_indices"].astype(int)
    transform = sample["pixel_to_mm"]
    prediction = predicted[frames] @ transform[:2, :2].T+transform[:2, 2]
    truth = reference["points_mm"]
    valid = reference["in_sector"].astype(bool) & reference["in_sector"][:1].astype(bool)
    valid[0] = False
    directional, support = directional_metrics(prediction, truth, valid, reference["wall_layer"], fixed_groups)
    row["directional"].update(directional)
    row["directional_support"].update(support)
    target, estimated = truth-truth[:1], prediction-prediction[:1]
    magnitude = np.linalg.norm(target, axis=-1)
    for name, selected in fixed_groups.items():
        row["strata"][name] = error_metrics(prediction, truth, selected, row["physical_side_mm"])
        moving = selected & (magnitude > 0)
        row["deformation_support"][name] = dict(positions=int(selected.sum()), moving_positions=int(moving.sum()),
            identity=hashlib.sha256(np.ascontiguousarray(moving).tobytes()).hexdigest())
        if not moving.any():
            row["deformation"][name] = None
            continue
        actual, estimate = target[moving], estimated[moving]
        unit = actual/magnitude[moving, None]
        error = estimate-actual
        along = np.sum(error*unit, axis=-1)
        row["deformation"][name] = dict(motion_gain=float(np.sum(estimate*actual)/np.sum(actual**2)),
            amplitude_ratio=float(np.linalg.norm(estimate, axis=-1).sum()/magnitude[moving].sum()),
            along_motion_error_mm=float(along.mean()),
            transverse_error_mm=float(np.linalg.norm(error-along[:, None]*unit, axis=-1).mean()))
    return row


@torch.no_grad()
def aggregation_diagnostic(args):
    """完整验证集、v2固定熵分组、v3聚合开关；权重和选模记录只读。"""
    from .cycle_metrics import aggregate_videos, paired_intervals
    from .dataset import ReferenceDataset, SparseMaskDataset
    started = time.monotonic()
    device = torch.device(args.device)
    candidate_path, baseline_path = ROOT/args.checkpoint, ROOT/args.comparison_checkpoint
    baseline = MaskEchoTracker.from_checkpoint(baseline_path, device).motion.eval().requires_grad_(False)
    cfg = baseline.cfg
    if cfg.get("refinement_aggregation", "none") != "none":
        raise ValueError("Fixed entropy groups require a baseline without reliability aggregation")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT/cfg["data_root"], ROOT/args.output_dir
    dataset, references = SparseMaskDataset(root, "validation"), ReferenceDataset(root, "validation")
    reference_index = {record["id"]: i for i, record in enumerate(references.records)}
    info = provenance(cfg, [str(path.relative_to(ROOT)) for path in sorted((ROOT/"maskecho").glob("*.py"))])
    info.update(protocol="reliability_aggregation", split="validation", reference_use="evaluation_only",
        baseline_checkpoint=str(baseline_path.resolve()), baseline_checkpoint_sha256=sha256(baseline_path),
        checkpoint=str(candidate_path.resolve()), checkpoint_sha256=sha256(candidate_path),
        manifest_sha256=sha256(root/"manifest.json"))
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    cached, values = {}, []
    with Progress(len(dataset), "Frozen v2 entropy", mode=args.progress,
                  interval=args.progress_interval) as display:
        for sample in dataset:
            reference = references[reference_index[sample["id"]]]
            prediction, entropy, fraction = refinement_predictions(baseline, sample, reference, device,
                                                                   capture_entropy=True)
            frames = reference["frame_indices"].astype(int)
            valid = (reference["in_sector"].astype(bool) & reference["in_sector"][:1].astype(bool)
                     & (frames != 0)[:, None] & (reference["wall_layer"] == 2)[None])
            if not valid.any() or not np.isfinite(entropy[frames][valid]).all():
                raise ValueError("Fixed entropy groups require finite evaluated middle-wall positions")
            cached[sample["id"]] = dict(prediction=prediction["normal"], entropy=entropy[frames],
                fraction=fraction[frames], valid=valid, reference=reference)
            values.append(entropy[frames][valid & (fraction[frames] > 0)])
            display.update()
    if not any(len(value) for value in values):
        raise ValueError("No valid local candidates at the evaluated middle-wall positions")
    thresholds = np.quantile(np.concatenate(values), [.25, .5, .75])
    del baseline
    model = MaskEchoTracker.from_checkpoint(candidate_path, device).motion.eval().requires_grad_(False)
    if (model.cfg["data_root"] != cfg["data_root"]
            or model.cfg.get("refinement_aggregation") != "reliability_attention"):
        raise ValueError("Candidate requires reliability attention and the identical validation data root")
    stage_names = ("coarse", "refine1", "refine2", "refine3")
    rows = {name: {stage: [] for stage in stage_names} for name in ("v2", "v3", "v3_aggregation_disabled")}
    grouping = []
    with Progress(len(dataset), "Frozen aggregation intervention", mode=args.progress,
                  interval=args.progress_interval) as display:
        for sample in dataset:
            saved = cached.pop(sample["id"])
            reference, valid, entropy = saved["reference"], saved["valid"], saved["entropy"]
            quartile = np.searchsorted(thresholds, entropy, side="right")+1
            available = valid & (saved["fraction"] > 0)
            groups = {f"entropy_q{number}/midwall": available & (quartile == number) for number in range(1, 5)}
            groups["entropy_unavailable/midwall"] = valid & ~available
            grouping.append(dict(id=sample["id"], exam_id=sample["exam_id"],
                reference_frames=reference["frame_indices"].tolist(),
                evaluated_positions=int(valid.sum()), group_positions={key: int(value.sum()) for key, value in groups.items()},
                no_valid_candidate_positions=int((valid & (saved["fraction"] <= 0)).sum()),
                entropy_sha256=hashlib.sha256(np.ascontiguousarray(entropy).tobytes()).hexdigest(),
                group_sha256=hashlib.sha256(np.ascontiguousarray(np.where(valid, quartile, 0), dtype=np.uint8).tobytes()).hexdigest()))
            prediction, _, _ = refinement_predictions(model, sample, reference, device, intervention=True)
            modes = dict(v2=saved["prediction"], v3=prediction["normal"],
                         v3_aggregation_disabled=prediction["aggregation_disabled"])
            if not np.array_equal(modes["v3"][0], modes["v3_aggregation_disabled"][0]):
                raise ValueError("Disabling local aggregation changed the coarse prediction")
            for name, stages in modes.items():
                for stage, points in zip(stage_names, stages):
                    rows[name][stage].append(entropy_stage_metrics(points, reference, sample, groups))
            display.update()
    modes = {name: {stage: aggregate_videos(videos) for stage, videos in stages.items()}
             for name, stages in rows.items()}
    comparisons = {}
    for name, left, right in (("v3_minus_v2", "v2", "v3"),
                              ("disabled_minus_enabled", "v3", "v3_aggregation_disabled")):
        comparisons[name] = {stage: {
            "position": paired_intervals(modes[left][stage], modes[right][stage]),
            **{block: paired_intervals(modes[left][stage][block], modes[right][stage][block])
               for block in ("directional", "deformation")}} for stage in stage_names}
    result = dict(protocol="reliability_aggregation", split="validation", test_evaluated=False,
        checkpoint_sha256=info["checkpoint_sha256"], baseline_checkpoint_sha256=info["baseline_checkpoint_sha256"],
        video_count=len(dataset), modes=modes, comparisons=comparisons,
        fixed_entropy_groups=dict(source="v2 first local matching before refine1; bilinear sample at ED queries",
            channel="normalized matching entropy", thresholds=thresholds.tolist(),
            population="valid nonquery validation target-frame/middle-wall-point pairs with local candidates, pooled across videos",
            unavailable="zero candidate fraction excluded from quartiles and reported as entropy_unavailable/midwall",
            ties="equal to threshold belongs to upper quartile", available_positions=sum(map(len, values)),
            evaluated_positions=sum(row["evaluated_positions"] for row in grouping),
            aggregation="video_then_exam_equal_weight", videos=grouping),
        evaluation_seconds=time.monotonic()-started, optimization_steps=0,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else None)
    write_json(output/"diagnostics.json", result)
    print(json.dumps(dict(completed=True, video_count=len(dataset), elapsed_seconds=result["evaluation_seconds"],
        final_epe_mm={name: stages["refine3"]["summary"]["full/midwall"]["epe_mm"]
                      for name, stages in modes.items()})), flush=True)


if __name__ == "__main__":
    main()
