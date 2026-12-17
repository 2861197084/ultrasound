"""用给定 ED 起点做整周期推理，按时相和心肌层区分有效计分位置。"""

from __future__ import annotations

import json
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch

from maskecho.data.datasets import ReferenceDataset, SparseMaskDataset
from maskecho.evaluation.metrics import (
    _array_identity,
    deformation_metrics,
    directional_metrics,
    displacement_quartile,
    error_metrics,
)
from maskecho.evaluation.statistics import aggregate_videos, factorial_interaction, paired_intervals
from maskecho.geometry.calibration import constraint_inputs
from maskecho.geometry.grid import jacobian_determinant, track_sequence
from maskecho.geometry.observations import wall_observation
from maskecho.geometry.trajectory import TrajectoryCorrector
from maskecho.losses.motion import dense_mapping, image_coordinates, sample_image
from maskecho.utils.progress import ExamMean, Progress


def cycle_metrics(
    predicted_px, reference, sample, *, common_unlabeled_frame_indices=None, complete_metrics=False
):
    """只用参考有效性筛选；共同未标注集合由各选帧方案的标注并集外确定。"""
    frames = reference["frame_indices"].astype(int)
    source = np.flatnonzero(frames == 0)
    if len(source) != 1 or len(predicted_px) != len(sample["images"]):
        raise ValueError("Evaluation requires a unique ED reference and full-length prediction")
    transform = sample["pixel_to_mm"]
    predicted_mm = np.asarray(predicted_px)[frames] @ transform[:2, :2].T + transform[:2, 2]
    side = float(np.linalg.norm(transform[:2, 0]) * (sample["images"].shape[-1] - 1))
    valid = reference["in_sector"].astype(bool) & reference["in_sector"][int(source[0])].astype(bool)[None]
    valid &= (frames != 0)[:, None]
    es = int(reference["phase_frame_indices"][1])
    phase = dict(
        full=frames > 0,
        systole=(frames > 0) & (frames <= es),
        diastole=frames > es,
        unlabeled=~np.isin(frames, sample["mask_frame_indices"]) & (frames > 0),
    )
    common = None
    if common_unlabeled_frame_indices is not None:
        common = np.asarray(common_unlabeled_frame_indices)
        if (
            common.ndim != 1
            or (common.size and common.dtype.kind not in "iu")
            or len(np.unique(common)) != len(common)
            or not np.isin(common, frames[frames > 0]).all()
            or np.isin(common, sample["mask_frame_indices"]).any()
        ):
            raise ValueError(
                "Common unlabeled indices must be distinct available nonquery reference frames without labels"
            )
        common = np.sort(common.astype(np.int64))
        phase["common_unlabeled"] = np.isin(frames, common)
    layer = reference["wall_layer"]
    groups = dict(
        midwall=layer == 2,
        all=np.ones_like(layer, dtype=bool),
        boundary=(layer == 0) | (layer == 4),
        interior=(layer > 0) & (layer < 4),
    )
    strata = {}
    for period, time_valid in phase.items():
        for group, point_valid in groups.items():
            strata[f"{period}/{group}"] = error_metrics(
                predicted_mm, reference["points_mm"], valid & time_valid[:, None] & point_valid[None], side
            )
    if complete_metrics:
        q4_valid, q4_threshold = displacement_quartile(reference["points_mm"], valid, layer, int(source[0]))
        strata["displacement_q4/midwall"] = error_metrics(
            predicted_mm, reference["points_mm"], q4_valid, side
        )
    # 指纹不含预测或标注位置；检查点/选帧改变时仍可核验相同参考、有效位置和物理网格。
    identity = dict(
        reference_sha256=_array_identity(
            frames.astype("<i8"),
            np.asarray(reference["points_mm"], dtype="<f8"),
            valid,
            np.asarray(layer, dtype="<i8"),
        ),
        physical_grid_sha256=_array_identity(
            np.asarray(transform, dtype="<f8"), np.asarray(sample["images"].shape[-2:], dtype="<i8")
        ),
        video_frames=len(sample["images"]),
    )
    for key, dtype in (("raw_frame_indices", "<i8"), ("timestamps", "<f8")):
        if key in sample:
            identity[f"{key}_sha256"] = _array_identity(np.asarray(sample[key], dtype=dtype))
    result = dict(
        id=sample["id"],
        exam_id=sample["exam_id"],
        strata=strata,
        reference_frames=frames.tolist(),
        mask_frame_indices=sample["mask_frame_indices"].tolist(),
        phase_frame_indices=reference["phase_frame_indices"].tolist(),
        physical_side_mm=side,
        evaluation_identity=identity,
    )
    if common is not None:
        result["common_unlabeled_frame_indices"] = common.tolist()
    if complete_metrics:
        result["q4_displacement_threshold_mm"] = q4_threshold
        if int(source[0]) != 0:
            raise ValueError("Deformation evaluation requires ED as the first ordered reference")
        result["deformation"], result["deformation_support"] = deformation_metrics(
            predicted_mm,
            reference["points_mm"],
            reference["in_sector"],
            layer,
            np.asarray(sample["timestamps"])[frames],
        )
        direction_groups = {
            f"{period}/{group}": valid & time_valid[:, None] & point_valid[None]
            for period, time_valid in phase.items()
            for group, point_valid in groups.items()
        }
        direction_groups["displacement_q4/midwall"] = q4_valid
        result["directional"], result["directional_support"] = directional_metrics(
            predicted_mm, reference["points_mm"], valid, layer, direction_groups
        )
    return result


def common_unlabeled_frames(sample, reference, label_datasets):
    """在已冻结的各选帧数据上核对相同视频/参考，排除全部标注位置的并集。"""
    labels = set(map(int, sample["mask_frame_indices"]))
    for dataset, records in label_datasets:
        record = records[sample["id"]]
        if record["exam_id"] != sample["exam_id"]:
            raise ValueError("Label-position datasets disagree on exam identity")
        with np.load(dataset.root / record["training_file"], allow_pickle=False) as other:
            for field in ("images", "raw_frame_indices", "timestamps", "pixel_to_mm", "sector_mask"):
                if not np.array_equal(other[field], sample[field]):
                    raise ValueError(f"Label-position datasets disagree on {sample['id']}/{field}")
            indices = other["mask_frame_indices"]
            if (
                indices.shape != (dataset.mask_count,)
                or indices.dtype.kind not in "iu"
                or indices[0] != 0
                or not (np.diff(indices) > 0).all()
            ):
                raise ValueError("Label datasets must match their fixed mask budget and begin at ED")
            labels.update(map(int, indices))
        with np.load(dataset.root / "evaluation" / f"{sample['id']}.npz", allow_pickle=False) as other:
            for field in ("frame_indices", "points_mm", "in_sector", "wall_layer", "phase_frame_indices"):
                if not np.array_equal(other[field], reference[field]):
                    raise ValueError(f"Label-position datasets disagree on reference {sample['id']}/{field}")
    frames = reference["frame_indices"]
    return frames[(frames > 0) & ~np.isin(frames, list(labels))]


@torch.no_grad()
def patch_stage_metrics(stages, reference, sample):
    """用同一批中层起点检查各阶段剩余误差。阈值针对插值后的点，不代表网格的匹配置信度。"""
    frames = reference["frame_indices"].astype(int)
    origin = int(np.flatnonzero(frames == 0)[0])
    layer = reference["wall_layer"]
    middle = (layer == 2) & reference["in_sector"][origin].astype(bool)
    valid = reference["in_sector"][:, middle].astype(bool) & (frames > 0)[:, None]
    truth = reference["points_mm"][:, middle]
    q4, _ = displacement_quartile(truth, valid, layer[middle], origin)
    transform = sample["pixel_to_mm"]
    strata = {}
    for stage, grids in stages.items():
        queries = torch.as_tensor(reference["points_px"][origin, middle], device=grids.device).float()
        points = track_sequence(grids.float(), queries, sample["images"].shape[-1]).cpu().numpy()[frames]
        if not np.isfinite(points).all():
            raise ValueError(f"Invalid patch prediction at {stage}")
        axis_error = np.abs(points - reference["points_px"][:, middle]).max(-1)
        epe = np.linalg.norm(points @ transform[:2, :2].T + transform[:2, 2] - truth, axis=-1)
        for group, mask in (("full", valid), ("displacement_q4", q4), ("remaining", valid & ~q4)):
            strata[f"{stage}/{group}"] = (
                dict(
                    positions=int(mask.sum()),
                    epe_mm=float(epe[mask].mean()),
                    outside_6px=float((axis_error[mask] > 6).mean()),
                    outside_12px=float((axis_error[mask] > 12).mean()),
                )
                if mask.any()
                else None
            )
    return dict(id=sample["id"], exam_id=sample["exam_id"], strata=strata)


@torch.no_grad()
def evaluate_sequence(
    model,
    dataset,
    cfg,
    device,
    output_dir=None,
    calibration_diagnostic=False,
    calibration_temporal_links=True,
    calibration_device=None,
    calibration_time_ablation=False,
    calibration_factorial=False,
    common_label_roots=None,
    *,
    progress="auto",
    progress_interval=30.0,
    progress_desc=None,
    complete_metrics=False,
):
    """整周期正常推理只取图像；真实 mask 校准结果必须显式选择诊断模式。"""

    began = time.monotonic()
    model.eval()
    split = dataset.records[0]["split"]
    if split not in ("validation", "test") or (calibration_diagnostic and split != "validation"):
        raise ValueError(
            "Point-reference evaluation requires validation/test; calibration diagnosis uses validation"
        )
    references = ReferenceDataset(dataset.root, split)
    index = {record["id"]: i for i, record in enumerate(references.records)}
    # 名称、求解模式、时间连接、目标mask残差。ED采样与局部结构在全部条件下保持一致。
    calibration_modes = [
        ("independent", "independent", calibration_temporal_links, True),
        ("joint", "joint", calibration_temporal_links, True),
    ]
    if calibration_time_ablation:
        calibration_modes.append(("disconnected", "joint", False, True))
    if calibration_factorial:
        if (
            not calibration_diagnostic
            or calibration_time_ablation
            or cfg["trajectory_correction"].get("normalization") != "initial"
        ):
            raise ValueError("Factorial calibration requires diagnostic mode and fixed initial normalization")
        calibration_modes = [
            ("mask_off_time_off", "joint", False, False),
            ("mask_on_time_off", "joint", False, True),
            ("mask_off_time_on", "joint", True, False),
            ("mask_on_time_on", "joint", True, True),
            ("block_mask_on_time_on", "block_diagonal", True, True),
        ]
    phase_mode = cfg.get("calibration_mode")
    if phase_mode in ("cardiac_basis", "anchor_interpolation", "anchor_only"):
        calibration_modes.append((phase_mode, phase_mode, calibration_temporal_links, True))
    label_datasets = []
    if common_label_roots:
        roots = [Path(root).resolve() for root in common_label_roots]
        if len(roots) < 2 or len(set(roots)) != len(roots) or dataset.root.resolve() not in roots:
            raise ValueError("Common label roots require distinct datasets including the evaluated one")
        for root in roots:
            other = SparseMaskDataset(root, split)
            records = {record["id"]: record for record in other.records}
            if other.schema != 2 or set(records) != {record["id"] for record in dataset.records}:
                raise ValueError("Label-position datasets must have the same full-cycle cohort")
            label_datasets.append((other, records))
    modes = ("identity", "proposal") + (
        tuple(f"{name}_mask_diagnostic" for name, *_ in calibration_modes) if calibration_diagnostic else ()
    )
    videos, diagnostics, solver = {mode: [] for mode in modes}, {mode: [] for mode in modes}, []
    inspect_patch = (
        complete_metrics and split == "validation" and cfg.get("temporal_head") == "patch_correlation"
    )
    patch_rows = []
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    desc = progress_desc or f"{'Calibrate' if calibration_diagnostic else 'Evaluate'} {split}"
    running = ExamMean()
    with Progress(len(dataset), desc, mode=progress, interval=progress_interval, multiline=True) as display:
        for sample_number, sample in enumerate(dataset, 1):
            reference = references[index[sample["id"]]]
            common = common_unlabeled_frames(sample, reference, label_datasets) if label_datasets else None
            source = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
            queries = torch.as_tensor(reference["points_px"][source], device=device).float()
            main = (reference["wall_layer"] == 2) & reference["in_sector"][source].astype(bool)
            if not main.any():
                raise ValueError(f"No valid initial midwall queries: {sample['id']}")
            mid = torch.as_tensor(main, device=device)
            images = torch.as_tensor(sample["images"], device=device).float() / 255
            sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
            times = torch.as_tensor(sample["timestamps"], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model.forward_sequence(
                    images,
                    sector,
                    times,
                    encode_chunk_size=cfg["encode_chunk_size"],
                    return_features=calibration_diagnostic,
                    return_components=inspect_patch,
                )
            grids = output["grids"].float()
            if len(grids) != len(images) or not torch.isfinite(grids).all() or grids[0].count_nonzero():
                raise ValueError("Invalid full-cycle prediction")
            if inspect_patch:
                stages = dict(pairwise=output["pairwise_grids"])
                if cfg.get("patch_pyramid"):
                    stages["coarse"] = output["patch_coarse_grids"]
                if "network_grids" in output:
                    stages["network"] = output["network_grids"]
                if "texture_grids" in output:
                    stages["texture"] = output["texture_grids"]
                if "forward_grids" in output:
                    stages["forward"] = output["forward_grids"]
                stages["final"] = grids
                patch_rows.append(patch_stage_metrics(stages, reference, sample))
            outputs = dict(identity=torch.zeros_like(grids), proposal=grids)
            if calibration_diagnostic:
                observations = [wall_observation(m[0], sample["sector_mask"]) for m in sample["masks"]]
                solver_device = torch.device(calibration_device) if calibration_device is not None else device
                constraints = constraint_inputs(
                    sample, output["local_features"].to(solver_device), cfg, observations
                )
                corrector = TrajectoryCorrector(**cfg["trajectory_correction"])
                for mode, solver_mode, time_links, target_masks in calibration_modes:
                    current_constraints = constraints
                    if not target_masks:
                        current_constraints = copy(constraints)
                        current_constraints.weights = {
                            **constraints.weights,
                            "region": 0.0,
                            "boundary": 0.0,
                            "relative": 0.0,
                        }
                    result = corrector(
                        grids.to(solver_device),
                        current_constraints,
                        mode=solver_mode,
                        temporal_links=time_links,
                        timestamps=sample["timestamps"],
                        phase_frame_indices=sample.get("phase_frame_indices"),
                    )
                    outputs[f"{mode}_mask_diagnostic"] = result.corrected.to(device)
                    solver.append(
                        dict(
                            id=sample["id"],
                            mode=mode,
                            solver_mode=solver_mode,
                            temporal_links=time_links,
                            target_mask_residuals=target_masks,
                            constraints_before=result.before,
                            constraints_after=result.after,
                            steps=result.steps,
                        )
                    )
            predictions = {}
            ed_mask = torch.as_tensor(sample["masks"][0, 0], device=device)
            coordinates = image_coordinates(images.shape[-1], device)
            for mode, current in outputs.items():
                # 位移场仅由图像生成。中层起点单独插值，其他层只用于诊断。
                tracks = queries.new_empty((len(current), len(queries), 2))
                tracks[:, mid] = track_sequence(current, queries[mid])
                tracks[:, ~mid] = track_sequence(current, queries[~mid])
                predicted = tracks.cpu().numpy()
                predictions[mode] = predicted
                videos[mode].append(
                    cycle_metrics(
                        predicted,
                        reference,
                        sample,
                        common_unlabeled_frame_indices=common,
                        complete_metrics=complete_metrics,
                    )
                )
                fold = [
                    float((jacobian_determinant(grid, images.shape[-2:])[ed_mask] <= 0).float().mean())
                    for grid in current[1:]
                ]
                dice = []
                for t, mask in zip(sample["mask_frame_indices"][1:], sample["masks"][1:]):
                    target_mask = torch.as_tensor(mask, device=device)[None].float()
                    pulled = (
                        sample_image(target_mask, dense_mapping(current[int(t)], coordinates))[0, 0]
                        * sector[0, 0]
                    )
                    dice.append(
                        float((2 * (pulled * ed_mask).sum() + 1e-6) / (pulled.sum() + ed_mask.sum() + 1e-6))
                    )
                diagnostics[mode].append(
                    dict(
                        id=sample["id"],
                        exam_id=sample["exam_id"],
                        folding_fraction=float(np.mean(fold)),
                        anchor_mask_pullback_dice=float(np.mean(dice)),
                        predicted_outside_image_fraction=float(
                            ((predicted[1:] < 0) | (predicted[1:] > images.shape[-1] - 1)).any(-1).mean()
                        ),
                    )
                )
            if output_dir is not None:
                np.savez_compressed(
                    output_dir / f"{sample['id']}.npz",
                    **{f"{mode}_points": value for mode, value in predictions.items()},
                    proposal_grids=grids.cpu().numpy(),
                    main_point_indices=np.flatnonzero(main),
                    timestamps=sample["timestamps"],
                    raw_frame_indices=sample["raw_frame_indices"],
                    pixel_to_mm=sample["pixel_to_mm"],
                )
            if calibration_diagnostic and progress == "off":
                print(
                    json.dumps(
                        dict(
                            calibration_video=sample_number,
                            total_videos=len(dataset),
                            id=sample["id"],
                            elapsed_seconds=time.monotonic() - began,
                        )
                    ),
                    flush=True,
                )
            display.update(**running.midwall(videos["proposal"][-1]))
        result = {
            mode: aggregate_videos(rows, bootstrap_replicates=5000 if complete_metrics else 0)
            for mode, rows in videos.items()
        }
        result.update(
            split=split,
            test_evaluated=split == "test",
            evaluation_seconds=time.monotonic() - began,
            metric_protocol=dict(
                coordinates="physical FOV side maps to 256",
                query_frame_excluded=True,
                delta_comparison="strict_less_than",
                delta_units="proportion",
                mte="per_point_temporal_median_then_point_mean",
                aggregation="video_then_exam_equal_weight",
                reference="software contour at available timestamps",
            ),
            calibration_uses_true_masks=calibration_diagnostic,
            diagnostics=diagnostics,
            solver=solver,
        )
        if inspect_patch:
            result["patch_stages"] = aggregate_videos(patch_rows, bootstrap_replicates=5000)
        if complete_metrics:
            result["metric_protocol"]["displacement_q4"] = (
                "per_video_valid_midwall_reference_displacement_ge_75th_percentile"
            )
        if calibration_diagnostic:
            result["calibration_temporal_links"] = calibration_temporal_links
            result["calibration_time_ablation"] = calibration_time_ablation
            result["calibration_factorial"] = calibration_factorial
            result["calibration_device"] = str(solver_device)
            result["calibration_configuration"] = dict(
                constraints=cfg["trajectory_constraints"], correction=cfg["trajectory_correction"]
            )
            result["paired_intervals"] = {
                mode: paired_intervals(result["proposal"], result[mode])
                for mode in modes
                if mode.endswith("_mask_diagnostic")
            }
            if calibration_factorial:
                conditions = {name: result[f"{name}_mask_diagnostic"] for name, *_ in calibration_modes}
                pairs = dict(
                    mask_effect_without_time=("mask_off_time_off", "mask_on_time_off"),
                    mask_effect_with_time=("mask_off_time_on", "mask_on_time_on"),
                    time_effect_without_masks=("mask_off_time_off", "mask_off_time_on"),
                    time_effect_with_masks=("mask_on_time_off", "mask_on_time_on"),
                    joint_minus_block=("block_mask_on_time_on", "mask_on_time_on"),
                )
                result["calibration_comparisons"] = {
                    name: paired_intervals(conditions[left], conditions[right])
                    for name, (left, right) in pairs.items()
                }
                result["mask_time_interaction"] = factorial_interaction(
                    *(
                        conditions[name]
                        for name in (
                            "mask_off_time_off",
                            "mask_on_time_off",
                            "mask_off_time_on",
                            "mask_on_time_on",
                        )
                    )
                )
                result["mask_factor_definition"] = (
                    "target region/boundary/relative-distance residuals; all conditions retain ED sampling and local structure"
                )
        return result
