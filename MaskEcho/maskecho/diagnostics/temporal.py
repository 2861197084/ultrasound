"""时间顺序干预与时序头梯度诊断。"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from maskecho.data.datasets import ReferenceDataset, ThreeMaskDataset
from maskecho.diagnostics.mechanism import vector_comparison
from maskecho.evaluation.cycle import cycle_metrics
from maskecho.evaluation.statistics import aggregate_videos, paired_intervals
from maskecho.geometry.calibration import observation_tensors
from maskecho.geometry.grid import track_points
from maskecho.geometry.observations import wall_observation
from maskecho.losses.motion import MotionLoss
from maskecho.models.tracker import MaskEchoTracker
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)


def temporal_interventions(head, components, sample_id, seed=0):
    """只干预时序头，图像编码和帧对网格固定；乱序结果映回原帧号。"""
    pairwise, inputs = components["pairwise_grids"], components["temporal_inputs"]
    residual = components["temporal_residual"]
    outputs = dict(
        p1=components["grids"],
        p1_without_temporal=pairwise,
        p1_temporal_025=pairwise + 0.25 * residual,
        p1_temporal_050=pairwise + 0.5 * residual,
    )
    length = len(pairwise)
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    orders = dict(
        p1_temporal_reversed=np.arange(length - 1, -1, -1), p1_temporal_shuffled=rng.permutation(length)
    )
    for name, order in orders.items():
        permutation = torch.as_tensor(order.copy(), device=inputs.device)
        delta = head(inputs[permutation])[torch.argsort(permutation)]
        outputs[name] = torch.cat((pairwise[:1] * 0, pairwise[1:] + delta[1:]))
    return outputs


def temporal_gradient_probe(model, components, sample, cfg, device):
    """按实际三mask整周期目标测量头部梯度；不更新参数，不读取点参考。"""
    from scipy.ndimage import distance_transform_edt

    images = torch.as_tensor(sample["images"], device=device).float() / 255
    sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
    indices = [int(t) for t in sample["mask_frame_indices"]]
    masks = {
        t: torch.as_tensor(mask, device=device).float()[None] for t, mask in zip(indices, sample["masks"])
    }
    geometry = {
        t: observation_tensors(wall_observation(mask[0], sample["sector_mask"]), device)
        for t, mask in zip(indices, sample["masks"])
    }
    roi = torch.as_tensor(
        (distance_transform_edt(~sample["masks"][0, 0]) <= 16) & sample["sector_mask"], device=device
    )[None, None].float()
    distance = torch.as_tensor(
        distance_transform_edt(~sample["sector_mask"]).astype(np.float32), device=device
    )[None, None]
    auxiliary_weight = float(cfg.get("pairwise_auxiliary_weight", 0.0))
    if auxiliary_weight < 0:
        raise ValueError("Pairwise auxiliary weight must be nonnegative")
    criterion = MotionLoss(cfg["loss"], size=images.shape[-1]).to(device)
    total, objectives, grid_gradients = 0.0, {}, {}
    branches = [("post", components["grids"], 1 / (1 + auxiliary_weight))]
    if auxiliary_weight:
        branches.append(("pairwise", components["pairwise_grids"], auxiliary_weight / (1 + auxiliary_weight)))
    for name, proposal, branch_weight in branches:
        fields = proposal.detach().float().requires_grad_(True)
        objectives[name] = 0.0
        for t in range(1, len(images)):
            _, values = criterion(
                fields[t],
                images[:1],
                images[t : t + 1],
                masks[0],
                masks.get(t),
                sector,
                roi,
                distance,
                geometry[0],
                geometry.get(t, {"status": "unlabeled"}),
                return_components=True,
            )
            weights = dict(
                image=1 / (len(images) - 1),
                mask=1 / (2 * (len(indices) - 1)),
                boundary=1 / (len(indices) - 1),
                bending=1 / (len(images) - 1),
                outside=1 / (len(images) - 1),
            )
            loss = branch_weight * sum(values[key] * weight for key, weight in weights.items())
            loss.backward()
            objectives[name] += float(loss.detach())
        total += objectives[name]
        grid_gradients[name] = fields.grad.detach()
    gradient = grid_gradients["post"]
    direct = gradient + grid_gradients.get("pairwise", 0.0)
    head_inputs = components["temporal_inputs"].detach().float().requires_grad_(True)
    head_output = model.temporal(head_inputs)
    parameters = [p for p in model.temporal.parameters() if p.requires_grad]
    paths = torch.autograd.grad((head_output * gradient).sum(), [head_inputs, *parameters])
    indirect = paths[0][:, 128:130] / 447
    return dict(
        id=sample["id"],
        exam_id=sample["exam_id"],
        weighted_objective=total,
        weighted_objective_by_branch=objectives,
        pairwise_auxiliary_weight=auxiliary_weight,
        finite=all(bool(torch.isfinite(value).all()) for value in [gradient, direct, *paths]),
        direct_grid_gradient_l2=float(direct.norm()),
        temporal_input_gradient_l2=float(paths[0].norm()),
        temporal_feature_input_gradient_l2=float(paths[0][:, :128].norm()),
        temporal_parameter_gradient_l2=float(
            torch.stack([value.square().sum() for value in paths[1:]]).sum().sqrt()
        ),
        indirect_pair_grid=vector_comparison(direct, indirect),
        residual_directional_derivative=float((gradient * components["temporal_residual"]).sum()),
        precision="FP32 head VJP; full-cycle training objective; fixed model; no point-reference gradient",
    )


def temporal_diagnostic(args):
    """验证集固定权重的时序因果干预，不通过重新训练混入额外变量。"""

    checkpoint = ROOT / args.checkpoint
    comparison = ROOT / args.comparison_checkpoint
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.09, device)
    tracker = MaskEchoTracker.from_checkpoint(checkpoint, device)
    model, cfg = tracker.motion, tracker.motion.cfg
    if not cfg.get("sequence_mode") or cfg.get("temporal_head") != "bidirectional_gru":
        raise ValueError("The 128-channel temporal gradient probe requires a bidirectional GRU checkpoint")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model.eval()
    root, output = ROOT / cfg["data_root"], ROOT / args.output_dir
    dataset, references = ThreeMaskDataset(root, "validation"), ReferenceDataset(root, "validation")
    lookup = {record["id"]: i for i, record in enumerate(references.records)}
    comparison_run = json.loads((comparison.parent / "run.json").read_text())
    current_run = json.loads((checkpoint.parent / "run.json").read_text())
    for key in ("data_fingerprint", "initial_shared_parameter_sha256"):
        if comparison_run[key] != current_run[key]:
            raise ValueError(f"P0/P1 protocol mismatch: {key}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(checkpoint),
        comparison_checkpoint_sha256=sha256(comparison),
        data_fingerprint=current_run["data_fingerprint"],
        device=str(device),
        intervention="Only temporal head inputs/order or output scale changed; pairwise outputs fixed",
        order_seed=0,
        split="validation",
        test_evaluated=False,
    )
    save_run(output, info)
    names = (
        "p0",
        "p1",
        "p1_without_temporal",
        "p1_temporal_025",
        "p1_temporal_050",
        "p1_temporal_reversed",
        "p1_temporal_shuffled",
    )
    rows, amplitudes, gradients = {name: [] for name in names}, [], []
    selected = set(
        sorted(
            (r["id"] for r in dataset.records), key=lambda value: hashlib.sha256(value.encode()).hexdigest()
        )[:4]
    )
    prediction_hashes, maximum_replay_difference = {}, 0.0
    for sample in dataset:
        reference = references[lookup[sample["id"]]]
        origin = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
        queries = torch.as_tensor(reference["points_px"][origin], device=device).float()
        images = torch.as_tensor(sample["images"], device=device).float() / 255
        sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
        timestamps = torch.as_tensor(sample["timestamps"], device=device)
        with (
            torch.no_grad(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            components = model.forward_sequence(
                images, sector, timestamps, encode_chunk_size=cfg["encode_chunk_size"], return_components=True
            )
            outputs = temporal_interventions(model.temporal, components, sample["id"])
        p0_path = comparison.parent / "predictions" / f"{sample['id']}.npz"
        p1_path = checkpoint.parent / "predictions" / f"{sample['id']}.npz"
        with np.load(p0_path, allow_pickle=False) as p0, np.load(p1_path, allow_pickle=False) as p1:
            if not np.array_equal(p0["raw_frame_indices"], sample["raw_frame_indices"]):
                raise ValueError("P0 prediction video frame mismatch")
            rows["p0"].append(cycle_metrics(p0["proposal_points"], reference, sample))
            replay_difference = float(
                np.max(np.abs(components["grids"].cpu().numpy() - p1["proposal_grids"]))
            )
            maximum_replay_difference = max(maximum_replay_difference, replay_difference)
            if replay_difference > 2e-5:
                raise ValueError(
                    f"P1 replay differs from selected checkpoint prediction: {replay_difference}"
                )
        prediction_hashes[sample["id"]] = dict(p0=sha256(p0_path), p1=sha256(p1_path))
        with torch.no_grad():
            predicted = {}
            for name, grids in outputs.items():
                points = torch.stack([track_points(grid.float(), queries) for grid in grids]).cpu().numpy()
                predicted[name] = points
                rows[name].append(cycle_metrics(points, reference, sample))
            transform = sample["pixel_to_mm"][:2, :2]
            residual_mm = (predicted["p1"] - predicted["p1_without_temporal"]) @ transform.T
            valid = reference["in_sector"][origin].astype(bool)
            midwall = valid & (reference["wall_layer"] == 2)
            es = int(reference["phase_frame_indices"][1])
            magnitude = np.linalg.norm(residual_mm[:, midwall], axis=-1)
            amplitudes.append(
                dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    residual_mm_mean=float(magnitude[1:].mean()),
                    residual_systole_mm_mean=float(magnitude[1 : es + 1].mean()),
                    residual_diastole_mm_mean=float(magnitude[es + 1 :].mean()),
                    residual_mm_max=float(magnitude.max()),
                )
            )
        if sample["id"] in selected:
            gradients.append(temporal_gradient_probe(model, components, sample, cfg, device))
        print(
            json.dumps(
                dict(
                    temporal_video=sample["id"],
                    completed_videos=len(rows["p1"]),
                    total_videos=len(dataset),
                    p0_epe_mm=rows["p0"][-1]["strata"]["full/midwall"]["epe_mm"],
                    p1_epe_mm=rows["p1"][-1]["strata"]["full/midwall"]["epe_mm"],
                    without_temporal_epe_mm=rows["p1_without_temporal"][-1]["strata"]["full/midwall"][
                        "epe_mm"
                    ],
                )
            ),
            flush=True,
        )
        del components, outputs
    aggregated = {name: aggregate_videos(value) for name, value in rows.items()}
    result = dict(
        modes=aggregated,
        residual_amplitude=amplitudes,
        gradient_probes=gradients,
        p1_to_intervention={
            name: paired_intervals(aggregated["p1"], aggregated[name]) for name in names if name != "p1"
        },
        p0_to_p1_pairwise=paired_intervals(aggregated["p0"], aggregated["p1_without_temporal"]),
        elapsed_seconds=time.monotonic() - started,
        maximum_replay_grid_difference_px=maximum_replay_difference,
        test_evaluated=False,
        video_count=len(dataset),
        temporal_parameter_l2={
            name: float(value.norm()) for name, value in model.temporal.named_parameters()
        },
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else None,
    )
    write_json(output / "diagnostics.json", result)
    info.update(prediction_sha256=prediction_hashes, gradient_video_ids=sorted(selected))
    write_json(output / "run.json", info)
    print(
        json.dumps(
            dict(
                completed=True,
                video_count=len(dataset),
                elapsed_seconds=result["elapsed_seconds"],
                summary={
                    name: value["summary"]["full/midwall"]["epe_mm"] for name, value in aggregated.items()
                },
            )
        ),
        flush=True,
    )
