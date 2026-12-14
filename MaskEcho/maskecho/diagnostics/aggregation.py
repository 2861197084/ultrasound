"""冻结对照模型的匹配熵分组，评估可靠性聚合与关闭聚合的差异。"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from maskecho.data.datasets import ReferenceDataset, SparseMaskDataset
from maskecho.evaluation.cycle import cycle_metrics
from maskecho.evaluation.metrics import directional_metrics, error_metrics
from maskecho.evaluation.statistics import aggregate_videos, paired_intervals
from maskecho.geometry.grid import track_points
from maskecho.models.tracker import MaskEchoTracker
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import Progress


@torch.no_grad()
def refinement_predictions(model, sample, reference, device, *, capture_entropy=False, intervention=False):
    """逐帧编码与正式评测一致；仅在输出后读取ED点以评价四个阶段。"""
    if (
        model.refinement_steps != 3
        or model.temporal is not None
        or model.cfg.get("refinement_context", "ed") != "ed"
        or model.cfg.get("refinement_features", "stride8") != "stride8"
        or model.cfg.get("refinement_matching", "point") != "point"
        or model.cfg.get("encode_chunk_size", 1) != 1
    ):
        raise ValueError(
            "Aggregation diagnosis requires three stride8 ED point refinements and per-frame encoding"
        )
    frames = reference["frame_indices"].astype(int)
    if frames[0] != 0:
        raise ValueError("Aggregation diagnosis requires ordered references beginning at ED")
    images = torch.as_tensor(sample["images"], device=device).float() / 255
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
                target = model.encode(images[t : t + 1])
                for name in names:
                    if aggregation is not None:
                        aggregation.enabled = name != "aggregation_disabled"
                    stages = model.decode(source, target, sector, return_stages=True)
                    for index, grid in enumerate(stages):
                        predicted[name][index, t] = track_points(grid[0].float(), queries).cpu().numpy()
                    if capture_entropy:
                        correlation, valid, *_ = model.refinement.matching_volume(
                            source[1], target[1], model.nodes, stages[0], sector
                        )
                        statistics = model.refinement.matching_statistics(correlation, valid)
                        sampled = torch.nn.functional.grid_sample(
                            statistics[:, 5:7].float(),
                            (queries / 447 * 2 - 1)[None, None],
                            align_corners=True,
                            padding_mode="border",
                        )[0, :, 0]
                        entropy[t], fraction[t] = sampled.cpu().numpy()
    finally:
        if aggregation is not None:
            aggregation.enabled = original_enabled
    if not all(np.isfinite(value).all() for value in predicted.values()):
        raise FloatingPointError("Nonfinite frozen refinement prediction")
    return predicted, entropy, fraction


def entropy_stage_metrics(predicted, reference, sample, fixed_groups):
    """既有完整指标加固定熵组；运动幅度仍以ED参考为共同原点。"""

    row = cycle_metrics(predicted, reference, sample, complete_metrics=True)
    frames = reference["frame_indices"].astype(int)
    transform = sample["pixel_to_mm"]
    prediction = predicted[frames] @ transform[:2, :2].T + transform[:2, 2]
    truth = reference["points_mm"]
    valid = reference["in_sector"].astype(bool) & reference["in_sector"][:1].astype(bool)
    valid[0] = False
    directional, support = directional_metrics(
        prediction, truth, valid, reference["wall_layer"], fixed_groups
    )
    row["directional"].update(directional)
    row["directional_support"].update(support)
    target, estimated = truth - truth[:1], prediction - prediction[:1]
    magnitude = np.linalg.norm(target, axis=-1)
    for name, selected in fixed_groups.items():
        row["strata"][name] = error_metrics(prediction, truth, selected, row["physical_side_mm"])
        moving = selected & (magnitude > 0)
        row["deformation_support"][name] = dict(
            positions=int(selected.sum()),
            moving_positions=int(moving.sum()),
            identity=hashlib.sha256(np.ascontiguousarray(moving).tobytes()).hexdigest(),
        )
        if not moving.any():
            row["deformation"][name] = None
            continue
        actual, estimate = target[moving], estimated[moving]
        unit = actual / magnitude[moving, None]
        error = estimate - actual
        along = np.sum(error * unit, axis=-1)
        row["deformation"][name] = dict(
            motion_gain=float(np.sum(estimate * actual) / np.sum(actual**2)),
            amplitude_ratio=float(np.linalg.norm(estimate, axis=-1).sum() / magnitude[moving].sum()),
            along_motion_error_mm=float(along.mean()),
            transverse_error_mm=float(np.linalg.norm(error - along[:, None] * unit, axis=-1).mean()),
        )
    return row


@torch.no_grad()
def aggregation_diagnostic(args):
    """完整验证集、baseline固定熵分组、aggregation聚合开关；权重和选模记录只读。"""

    started = time.monotonic()
    device = torch.device(args.device)
    candidate_path, baseline_path = ROOT / args.checkpoint, ROOT / args.comparison_checkpoint
    baseline = MaskEchoTracker.from_checkpoint(baseline_path, device).motion.eval().requires_grad_(False)
    cfg = baseline.cfg
    if cfg.get("refinement_aggregation", "none") != "none":
        raise ValueError("Fixed entropy groups require a baseline without reliability aggregation")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT / cfg["data_root"], ROOT / args.output_dir
    dataset, references = SparseMaskDataset(root, "validation"), ReferenceDataset(root, "validation")
    reference_index = {record["id"]: i for i, record in enumerate(references.records)}
    info = provenance(cfg, source_files())
    info.update(
        protocol="reliability_aggregation",
        split="validation",
        reference_use="evaluation_only",
        baseline_checkpoint=str(baseline_path.resolve()),
        baseline_checkpoint_sha256=sha256(baseline_path),
        checkpoint=str(candidate_path.resolve()),
        checkpoint_sha256=sha256(candidate_path),
        manifest_sha256=sha256(root / "manifest.json"),
    )
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    cached, values = {}, []
    with Progress(
        len(dataset), "Frozen baseline entropy", mode=args.progress, interval=args.progress_interval
    ) as display:
        for sample in dataset:
            reference = references[reference_index[sample["id"]]]
            prediction, entropy, fraction = refinement_predictions(
                baseline, sample, reference, device, capture_entropy=True
            )
            frames = reference["frame_indices"].astype(int)
            valid = (
                reference["in_sector"].astype(bool)
                & reference["in_sector"][:1].astype(bool)
                & (frames != 0)[:, None]
                & (reference["wall_layer"] == 2)[None]
            )
            if not valid.any() or not np.isfinite(entropy[frames][valid]).all():
                raise ValueError("Fixed entropy groups require finite evaluated middle-wall positions")
            cached[sample["id"]] = dict(
                prediction=prediction["normal"],
                entropy=entropy[frames],
                fraction=fraction[frames],
                valid=valid,
                reference=reference,
            )
            values.append(entropy[frames][valid & (fraction[frames] > 0)])
            display.update()
    if not any(len(value) for value in values):
        raise ValueError("No valid local candidates at the evaluated middle-wall positions")
    thresholds = np.quantile(np.concatenate(values), [0.25, 0.5, 0.75])
    del baseline
    model = MaskEchoTracker.from_checkpoint(candidate_path, device).motion.eval().requires_grad_(False)
    if (
        model.cfg["data_root"] != cfg["data_root"]
        or model.cfg.get("refinement_aggregation") != "reliability_attention"
    ):
        raise ValueError("Candidate requires reliability attention and the identical validation data root")
    stage_names = ("coarse", "refine1", "refine2", "refine3")
    rows = {
        name: {stage: [] for stage in stage_names}
        for name in ("baseline", "aggregation", "aggregation_disabled")
    }
    grouping = []
    with Progress(
        len(dataset), "Frozen aggregation intervention", mode=args.progress, interval=args.progress_interval
    ) as display:
        for sample in dataset:
            saved = cached.pop(sample["id"])
            reference, valid, entropy = saved["reference"], saved["valid"], saved["entropy"]
            quartile = np.searchsorted(thresholds, entropy, side="right") + 1
            available = valid & (saved["fraction"] > 0)
            groups = {
                f"entropy_q{number}/midwall": available & (quartile == number) for number in range(1, 5)
            }
            groups["entropy_unavailable/midwall"] = valid & ~available
            grouping.append(
                dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    reference_frames=reference["frame_indices"].tolist(),
                    evaluated_positions=int(valid.sum()),
                    group_positions={key: int(value.sum()) for key, value in groups.items()},
                    no_valid_candidate_positions=int((valid & (saved["fraction"] <= 0)).sum()),
                    entropy_sha256=hashlib.sha256(np.ascontiguousarray(entropy).tobytes()).hexdigest(),
                    group_sha256=hashlib.sha256(
                        np.ascontiguousarray(np.where(valid, quartile, 0), dtype=np.uint8).tobytes()
                    ).hexdigest(),
                )
            )
            prediction, _, _ = refinement_predictions(model, sample, reference, device, intervention=True)
            modes = dict(
                baseline=saved["prediction"],
                aggregation=prediction["normal"],
                aggregation_disabled=prediction["aggregation_disabled"],
            )
            if not np.array_equal(modes["aggregation"][0], modes["aggregation_disabled"][0]):
                raise ValueError("Disabling local aggregation changed the coarse prediction")
            for name, stages in modes.items():
                for stage, points in zip(stage_names, stages):
                    rows[name][stage].append(entropy_stage_metrics(points, reference, sample, groups))
            display.update()
    modes = {
        name: {stage: aggregate_videos(videos) for stage, videos in stages.items()}
        for name, stages in rows.items()
    }
    comparisons = {}
    for name, left, right in (
        ("aggregation_minus_baseline", "baseline", "aggregation"),
        ("disabled_minus_enabled", "aggregation", "aggregation_disabled"),
    ):
        comparisons[name] = {
            stage: {
                "position": paired_intervals(modes[left][stage], modes[right][stage]),
                **{
                    block: paired_intervals(modes[left][stage][block], modes[right][stage][block])
                    for block in ("directional", "deformation")
                },
            }
            for stage in stage_names
        }
    result = dict(
        protocol="reliability_aggregation",
        split="validation",
        test_evaluated=False,
        checkpoint_sha256=info["checkpoint_sha256"],
        baseline_checkpoint_sha256=info["baseline_checkpoint_sha256"],
        video_count=len(dataset),
        modes=modes,
        comparisons=comparisons,
        fixed_entropy_groups=dict(
            source="baseline first local matching before refine1; bilinear sample at ED queries",
            channel="normalized matching entropy",
            thresholds=thresholds.tolist(),
            population="valid nonquery validation target-frame/middle-wall-point pairs with local candidates, pooled across videos",
            unavailable="zero candidate fraction excluded from quartiles and reported as entropy_unavailable/midwall",
            ties="equal to threshold belongs to upper quartile",
            available_positions=sum(map(len, values)),
            evaluated_positions=sum(row["evaluated_positions"] for row in grouping),
            aggregation="video_then_exam_equal_weight",
            videos=grouping,
        ),
        evaluation_seconds=time.monotonic() - started,
        optimization_steps=0,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else None,
    )
    write_json(output / "diagnostics.json", result)
    print(
        json.dumps(
            dict(
                completed=True,
                video_count=len(dataset),
                elapsed_seconds=result["evaluation_seconds"],
                final_epe_mm={
                    name: stages["refine3"]["summary"]["full/midwall"]["epe_mm"]
                    for name, stages in modes.items()
                },
            )
        ),
        flush=True,
    )
