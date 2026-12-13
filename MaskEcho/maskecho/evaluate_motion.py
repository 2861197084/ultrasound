"""独立验证参考读取、毫米制材料点指标与预测动态预览。"""
from __future__ import annotations

import json
import time
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
import torch

from .correction import GeometryCorrector, jacobian_determinant, observe_boundary, track_points
from .dataset import ReferenceDataset, SparseMaskDataset
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .motion import apply_geometry, observation_tensors
from .motion_loss import dense_mapping, image_coordinates, sample_image
from .train_geometry import aggregate


def validation_references(root, ids):
    """只有验证器可调用；训练样本不携带本接口返回的对象。"""
    dataset = ReferenceDataset(root, "validation")
    dataset.records = [r for r in dataset.records if r["id"] in set(ids)]
    return {sample["id"]: sample for sample in (dataset[i] for i in range(len(dataset)))}


def point_metrics(predicted_px, reference, row_index, pixel_to_mm, source_index):
    truth = reference["points_mm"][row_index]
    predicted = predicted_px @ pixel_to_mm[:2, :2].T + pixel_to_mm[:2, 2]
    error = predicted-truth
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite point prediction or reference")
    valid = reference["in_sector"][source_index] & reference["in_sector"][row_index]
    if not valid.any():
        raise ValueError("No in-sector reference points in validation frame")
    layer = reference["wall_layer"]
    boundary = (layer == 0) | (layer == 4)
    epe = np.linalg.norm(error, axis=-1)
    tangent = np.empty_like(truth)
    for index in range(5):
        selected = layer == index
        direction = np.gradient(truth[selected], axis=0)
        tangent[selected] = direction/np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=-1)
    def mean(values, keep):
        return float(values[keep].mean()) if keep.any() else None
    return dict(epe_mm=mean(epe, valid), interior_epe_mm=mean(epe, valid & ~boundary),
        boundary_epe_mm=mean(epe, valid & boundary),
        normal_error_mm=mean(np.abs((error*normal).sum(-1)), valid & boundary),
        tangential_error_mm=mean(np.abs((error*tangent).sum(-1)), valid & boundary),
        evaluated_points=int(valid.sum()))


def paired_bootstrap(left, right, metric, seed=0, replicates=5000):
    """同一检查上的 right-left；只覆盖检查抽样，不覆盖训练种子不确定性。"""
    exams = sorted({r["exam_id"] for r in left})
    if set(exams) != {r["exam_id"] for r in right}:
        raise ValueError("Paired evaluation requires identical exams")
    if {(r["id"], r["frame"]) for r in left} != {(r["id"], r["frame"]) for r in right}:
        raise ValueError("Paired evaluation requires identical reference frames")
    delta = np.array([aggregate([r for r in right if r["exam_id"] == e], metric)
                      -aggregate([r for r in left if r["exam_id"] == e], metric) for e in exams])
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(len(exams), size=(replicates, len(exams)))].mean(1)
    return dict(difference=float(delta.mean()), ci95=np.quantile(means, [.025, .975]).tolist(),
                improved_exams=int((delta < 0).sum()), worsened_exams=int((delta > 0).sum()),
                exams=len(exams), seed=seed, replicates=replicates)


def common_unlabeled_frames(sample, reference, label_datasets):
    """在已冻结的各选帧数据上核对相同视频/参考，排除全部标注位置的并集。"""
    labels = set(map(int, sample["mask_frame_indices"]))
    for dataset, records in label_datasets:
        record = records[sample["id"]]
        if record["exam_id"] != sample["exam_id"]:
            raise ValueError("Label-position datasets disagree on exam identity")
        with np.load(dataset.root/record["training_file"], allow_pickle=False) as other:
            for field in ("images", "raw_frame_indices", "timestamps", "pixel_to_mm", "sector_mask"):
                if not np.array_equal(other[field], sample[field]):
                    raise ValueError(f'Label-position datasets disagree on {sample["id"]}/{field}')
            indices = other["mask_frame_indices"]
            if (indices.shape != (dataset.mask_count,) or indices.dtype.kind not in "iu"
                    or indices[0] != 0 or not (np.diff(indices) > 0).all()):
                raise ValueError("Label datasets must match their fixed mask budget and begin at ED")
            labels.update(map(int, indices))
        with np.load(dataset.root/"evaluation"/f'{sample["id"]}.npz', allow_pickle=False) as other:
            for field in ("frame_indices", "points_mm", "in_sector", "wall_layer", "phase_frame_indices"):
                if not np.array_equal(other[field], reference[field]):
                    raise ValueError(f'Label-position datasets disagree on reference {sample["id"]}/{field}')
    frames = reference["frame_indices"]
    return frames[(frames > 0) & ~np.isin(frames, list(labels))]


@torch.no_grad()
def evaluate_sequence(model, dataset, cfg, device, output_dir=None, calibration_diagnostic=False,
                      calibration_temporal_links=True, calibration_device=None, calibration_time_ablation=False,
                      calibration_factorial=False, common_label_roots=None, *,
                      progress="auto", progress_interval=30., progress_desc=None, complete_metrics=False):
    """整周期正常推理只取图像；真实 mask 校准结果必须显式选择诊断模式。"""
    from .cycle_metrics import aggregate_videos, cycle_metrics, factorial_interaction, paired_intervals
    from .observations import wall_observation
    from .progress import Progress
    from .trajectory import TrajectoryCorrector
    from .train_sequence import constraint_inputs
    began = time.monotonic()
    model.eval()
    split = dataset.records[0]["split"]
    if split not in ("validation", "test") or (calibration_diagnostic and split != "validation"):
        raise ValueError("Point-reference evaluation requires validation/test; calibration diagnosis uses validation")
    references = ReferenceDataset(dataset.root, split)
    index = {record["id"]: i for i, record in enumerate(references.records)}
    # 名称、求解模式、时间连接、目标mask残差。ED采样与局部结构在全部条件下保持一致。
    calibration_modes = [("independent", "independent", calibration_temporal_links, True),
                         ("joint", "joint", calibration_temporal_links, True)]
    if calibration_time_ablation:
        calibration_modes.append(("disconnected", "joint", False, True))
    if calibration_factorial:
        if not calibration_diagnostic or calibration_time_ablation or cfg["trajectory_correction"].get("normalization") != "initial":
            raise ValueError("Factorial calibration requires diagnostic mode and fixed initial normalization")
        calibration_modes = [("mask_off_time_off", "joint", False, False),
                             ("mask_on_time_off", "joint", False, True),
                             ("mask_off_time_on", "joint", True, False),
                             ("mask_on_time_on", "joint", True, True),
                             ("block_mask_on_time_on", "block_diagonal", True, True)]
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
    modes = ("identity", "proposal") + (tuple(f"{name}_mask_diagnostic" for name, *_ in calibration_modes)
                                       if calibration_diagnostic else ())
    videos, diagnostics, solver = {mode: [] for mode in modes}, {mode: [] for mode in modes}, []
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    desc = progress_desc or f'{"Calibrate" if calibration_diagnostic else "Evaluate"} {split}'
    with Progress(len(dataset), desc, mode=progress, interval=progress_interval) as display:
        for sample_number, sample in enumerate(dataset, 1):
            reference = references[index[sample["id"]]]
            common = common_unlabeled_frames(sample, reference, label_datasets) if label_datasets else None
            source = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
            queries = torch.as_tensor(reference["points_px"][source], device=device).float()
            images = torch.as_tensor(sample["images"], device=device).float()/255
            sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
            times = torch.as_tensor(sample["timestamps"], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model.forward_sequence(images, sector, times, encode_chunk_size=cfg["encode_chunk_size"],
                                                return_features=calibration_diagnostic)
            grids = output["grids"].float()
            if len(grids) != len(images) or not torch.isfinite(grids).all() or grids[0].count_nonzero():
                raise ValueError("Invalid full-cycle prediction")
            outputs = dict(identity=torch.zeros_like(grids), proposal=grids)
            if calibration_diagnostic:
                observations = [wall_observation(m[0], sample["sector_mask"]) for m in sample["masks"]]
                solver_device = torch.device(calibration_device) if calibration_device is not None else device
                constraints = constraint_inputs(sample, output["local_features"].to(solver_device), cfg, observations)
                corrector = TrajectoryCorrector(**cfg["trajectory_correction"])
                for mode, solver_mode, time_links, target_masks in calibration_modes:
                    current_constraints = constraints
                    if not target_masks:
                        current_constraints = copy(constraints)
                        current_constraints.weights = {**constraints.weights, "region": 0., "boundary": 0., "relative": 0.}
                    result = corrector(grids.to(solver_device), current_constraints,
                                       mode=solver_mode, temporal_links=time_links,
                                       timestamps=sample["timestamps"],
                                       phase_frame_indices=sample.get("phase_frame_indices"))
                    outputs[f"{mode}_mask_diagnostic"] = result.corrected.to(device)
                    solver.append(dict(id=sample["id"], mode=mode, solver_mode=solver_mode,
                        temporal_links=time_links, target_mask_residuals=target_masks,
                        constraints_before=result.before, constraints_after=result.after, steps=result.steps))
            predictions = {}
            ed_mask = torch.as_tensor(sample["masks"][0, 0], device=device)
            coordinates = image_coordinates(images.shape[-1], device)
            for mode, current in outputs.items():
                predicted = torch.stack([track_points(grid, queries) for grid in current]).cpu().numpy()
                predictions[mode] = predicted
                videos[mode].append(cycle_metrics(predicted, reference, sample, common_unlabeled_frame_indices=common,
                                                  complete_metrics=complete_metrics))
                fold = [float((jacobian_determinant(grid, images.shape[-2:])[ed_mask] <= 0).float().mean())
                        for grid in current[1:]]
                dice = []
                for t, mask in zip(sample["mask_frame_indices"][1:], sample["masks"][1:]):
                    target_mask = torch.as_tensor(mask, device=device)[None].float()
                    pulled = sample_image(target_mask, dense_mapping(current[int(t)], coordinates))[0, 0]*sector[0, 0]
                    dice.append(float((2*(pulled*ed_mask).sum()+1e-6)/(pulled.sum()+ed_mask.sum()+1e-6)))
                diagnostics[mode].append(dict(id=sample["id"], exam_id=sample["exam_id"],
                    folding_fraction=float(np.mean(fold)), anchor_mask_pullback_dice=float(np.mean(dice)),
                    predicted_outside_image_fraction=float(((predicted[1:] < 0) | (predicted[1:] > images.shape[-1]-1)).any(-1).mean())))
            if output_dir is not None:
                np.savez_compressed(output_dir/f'{sample["id"]}.npz',
                    **{f"{mode}_points": value for mode, value in predictions.items()},
                    proposal_grids=grids.cpu().numpy(), timestamps=sample["timestamps"],
                    raw_frame_indices=sample["raw_frame_indices"], pixel_to_mm=sample["pixel_to_mm"])
            if calibration_diagnostic and progress == "off":
                print(json.dumps(dict(calibration_video=sample_number, total_videos=len(dataset), id=sample["id"],
                                      elapsed_seconds=time.monotonic()-began)), flush=True)
            display.update()
        result = {mode: aggregate_videos(rows, bootstrap_replicates=5000 if complete_metrics else 0)
                  for mode, rows in videos.items()}
        result.update(split=split, test_evaluated=split == "test", evaluation_seconds=time.monotonic()-began,
            metric_protocol=dict(coordinates="physical FOV side maps to 256", query_frame_excluded=True,
                delta_comparison="strict_less_than", delta_units="proportion", mte="per_point_temporal_median_then_point_mean",
                aggregation="video_then_exam_equal_weight", reference="software contour at available timestamps"),
            calibration_uses_true_masks=calibration_diagnostic, diagnostics=diagnostics, solver=solver)
        if complete_metrics:
            result["metric_protocol"]["displacement_q4"] = "per_video_valid_midwall_reference_displacement_ge_75th_percentile"
        if calibration_diagnostic:
            result["calibration_temporal_links"] = calibration_temporal_links
            result["calibration_time_ablation"] = calibration_time_ablation
            result["calibration_factorial"] = calibration_factorial
            result["calibration_device"] = str(solver_device)
            result["calibration_configuration"] = dict(constraints=cfg["trajectory_constraints"],
                                                       correction=cfg["trajectory_correction"])
            result["paired_intervals"] = {mode: paired_intervals(result["proposal"], result[mode])
                for mode in modes if mode.endswith("_mask_diagnostic")}
            if calibration_factorial:
                conditions = {name: result[f"{name}_mask_diagnostic"] for name, *_ in calibration_modes}
                pairs = dict(mask_effect_without_time=("mask_off_time_off", "mask_on_time_off"),
                             mask_effect_with_time=("mask_off_time_on", "mask_on_time_on"),
                             time_effect_without_masks=("mask_off_time_off", "mask_off_time_on"),
                             time_effect_with_masks=("mask_on_time_off", "mask_on_time_on"),
                             joint_minus_block=("block_mask_on_time_on", "mask_on_time_on"))
                result["calibration_comparisons"] = {name: paired_intervals(conditions[left], conditions[right])
                                                     for name, (left, right) in pairs.items()}
                result["mask_time_interaction"] = factorial_interaction(*(conditions[name] for name in
                    ("mask_off_time_off", "mask_on_time_off", "mask_off_time_on", "mask_on_time_on")))
                result["mask_factor_definition"] = "target region/boundary/relative-distance residuals; all conditions retain ED sampling and local structure"
        return result


@torch.no_grad()
def evaluate_landmarks(tracker, dataset, initialization, device, output_dir=None, *,
                       progress="auto", progress_interval=30.):
    """共同检测器的ED预测初始化，10帧三点自动定位与传播副表。"""
    from .progress import Progress
    from .cycle_metrics import error_metrics
    with np.load(initialization, allow_pickle=False) as saved:
        names = saved["patient_name"].astype(str).tolist()
        initial_predictions = saved["pred"][:, 0].copy()
        input_to_mm = saved["input_to_mm"].copy()
        raw_frames = saved["frame_indices"].copy()
        timestamps = saved["timestamps_seconds"].copy()
    if len(set(names)) != len(names):
        raise ValueError("Duplicate detector initialization ids")
    lookup = {name: i for i, name in enumerate(names)}
    references = ReferenceDataset(dataset.root, dataset.records[0]["split"])
    reference_lookup = {r["id"]: i for i, r in enumerate(references.records)}
    rows, predicted_all, used = [], [], []
    skipped = 0
    with Progress(len(dataset), f'Landmarks {dataset.records[0]["split"]}',
                  mode=progress, interval=progress_interval, skipped=0) as display:
        for sample in dataset:
            reference = references[reference_lookup[sample["id"]]]
            local = reference["landmark_frame_indices"].astype(int)
            if not len(local):
                skipped += 1
                display.update(skipped=skipped)
                continue
            if sample["id"] not in lookup:
                raise ValueError(f'Missing common ED detector initialization: {sample["id"]}')
            i = lookup[sample["id"]]
            if not np.array_equal(sample["raw_frame_indices"][local], raw_frames[i]) or not np.allclose(
                    sample["timestamps"][local], timestamps[i], atol=1e-8, rtol=0):
                raise ValueError("Detector and tracker must evaluate identical ten frames")
            query_mm = initial_predictions[i] @ input_to_mm[i, :2, :2].T + input_to_mm[i, :2, 2]
            query_px = query_mm @ sample["mm_to_pixel"][:2, :2].T + sample["mm_to_pixel"][:2, 2]
            output = tracker(torch.as_tensor(sample["images"][local], device=device),
                torch.as_tensor(query_px, device=device).float(), torch.as_tensor(sample["sector_mask"], device=device),
                timestamps=torch.as_tensor(sample["timestamps"][local], device=device))
            prediction = output["points"].cpu().numpy()
            prediction_mm = prediction @ sample["pixel_to_mm"][:2, :2].T + sample["pixel_to_mm"][:2, 2]
            errors = np.linalg.norm(prediction_mm-reference["landmark_points_mm"], axis=-1)
            valid = reference["landmark_in_sector"].astype(bool)
            if not np.isfinite(errors[valid]).all():
                raise FloatingPointError("Nonfinite landmark prediction")
            groups = dict(all=(np.arange(10), np.arange(3)), endpoints=(np.array([0, 9]), np.arange(3)),
                          intermediate=(np.arange(1, 9), np.arange(3)),
                          **{f"point_{p}": (np.arange(10), np.array([p])) for p in range(3)})
            metrics = {}
            side = float(np.linalg.norm(sample["pixel_to_mm"][:2, 0])*(sample["images"].shape[-1]-1))
            for name, (frames, points) in groups.items():
                selected = np.zeros_like(valid)
                selected[np.ix_(frames, points)] = True
                selected &= valid
                e = errors[selected]
                measured = error_metrics(prediction_mm, reference["landmark_points_mm"], selected, side)
                metrics[name] = dict(**measured, mre_mm=float(e.mean()), std_mm=float(e.std(ddof=0)),
                                     query_points=int(selected.any(0).sum()))
            rows.append(dict(id=sample["id"], exam_id=sample["exam_id"], metrics=metrics))
            predicted_all.append(prediction_mm)
            used.append(sample["id"])
            display.update()
        if set(used) != set(names):
            raise ValueError("Detector initialization cohort differs from landmark evaluation cohort")
        # 论文副表保留位置等权的MRE/SDR；主表检查等权口径另行定义。
        summary = {}
        for group in ("all", "endpoints", "intermediate", "point_0", "point_1", "point_2"):
            members = [r["metrics"][group] for r in rows]
            counts = np.array([m["positions"] for m in members])
            summary[group] = {key: float(np.average([m[key] for m in members],
                                weights=[m["query_points"] for m in members] if key.endswith("_mte") else counts))
                              for key in members[0] if key not in ("positions", "query_points", "std_mm")}
            second_moment = np.average([m["std_mm"]**2+m["mre_mm"]**2 for m in members], weights=counts)
            summary[group]["std_mm"] = float(np.sqrt(max(0., second_moment-summary[group]["mre_mm"]**2)))
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(output_dir)/"landmarks.npz", id=np.asarray(used), points_mm=np.stack(predicted_all))
        return dict(method="共同检测器初始化＋MaskEcho", initialization_sha256=sha256(initialization),
                    summary=summary, videos=rows, frames_per_video=10)


@torch.no_grad()
def evaluate_external(tracker, dataset, device, output_dir=None, *, progress="auto", progress_interval=30.,
                      complete_metrics=False):
    """Synthetic CAMUS已知运动；完整提供序列，不假定末帧是下一ED。"""
    from .cycle_metrics import aggregate_videos, deformation_metrics, displacement_quartile, error_metrics
    from .progress import Progress
    began = time.monotonic()
    videos = {"identity": [], "proposal": []}
    preprocessing = []
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    with Progress(len(dataset), f"Synthetic {dataset.variant}", mode=progress, interval=progress_interval) as display:
        for sample in dataset:
            query = torch.as_tensor(sample["points_px"][0], device=device).float()
            output = tracker(torch.as_tensor(sample["images"], device=device), query,
                torch.as_tensor(sample["sector_mask"], device=device),
                timestamps=torch.as_tensor(sample["timestamps"], device=device))
            predicted_px = output["points"].cpu().numpy()
            transform = sample["pixel_to_mm"]
            predicted_mm = predicted_px @ transform[:2, :2].T + transform[:2, 2]
            truth = sample["points_mm"]
            length = len(truth)
            side = float(np.linalg.norm(transform[:2, 0])*(sample["images"].shape[-1]-1))
            valid = sample["in_sector"] & sample["in_sector"][:1]
            valid[0] = False
            times, layers = np.arange(length), sample["wall_layer"]
            periods = dict(full=times > 0, systole=(times > 0) & (times <= sample["es_index"]),
                           post_es=times > sample["es_index"])
            groups = dict(midwall=layers == 2, all=np.ones_like(layers, dtype=bool),
                          boundary=(layers == 0) | (layers == 4), interior=(layers > 0) & (layers < 4))
            if complete_metrics:
                q4_valid, q4_threshold = displacement_quartile(truth, valid, layers)
            for mode, prediction in (("proposal", predicted_mm), ("identity", np.broadcast_to(truth[:1], truth.shape))):
                strata = {f"{period}/{group}": error_metrics(prediction, truth,
                    valid & t[:, None] & p[None], side) for period, t in periods.items() for group, p in groups.items()}
                if complete_metrics:
                    strata["displacement_q4/midwall"] = error_metrics(prediction, truth, q4_valid, side)
                row = dict(id=sample["id"], exam_id=sample["exam_id"], strata=strata,
                    reference_frames=times.tolist(), mask_frame_indices=[], physical_side_mm=side)
                if complete_metrics:
                    row["q4_displacement_threshold_mm"] = q4_threshold
                    row["deformation"], row["deformation_support"] = deformation_metrics(
                        prediction, truth, sample["in_sector"], layers, sample["timestamps"])
                videos[mode].append(row)
            preprocessing.append(dict(id=sample["id"], **sample["preprocessing"]))
            if output_dir is not None:
                np.savez_compressed(output_dir/f'{sample["id"]}.npz', points_mm=predicted_mm,
                    timestamps=sample["timestamps"], pixel_to_mm=transform)
            display.update()
        return dict(**{mode: aggregate_videos(rows, bootstrap_replicates=5000 if complete_metrics else 0)
                       for mode, rows in videos.items()},
            dataset="Synthetic CAMUS", variant=dataset.variant, evaluation_seconds=time.monotonic()-began,
            time_basis="normalized provided sequence; no measured FPS or ED2 field", preprocessing=preprocessing,
            masks_used_at_inference=False, external_test=True)


@torch.inference_mode()
def evaluate(model, samples, references, geometries, cfg, device, paired=False, output_dir=None, safeguard=False,
             modes=None):
    began = time.monotonic()
    model.eval()
    if references is None:
        references = validation_references(ROOT/cfg["data_root"], [s["id"] for s in samples])
    if modes is None:
        modes = ("identity", "proposal", "corrected") if paired else ("identity", "proposal")
        if safeguard:
            if not paired:
                raise ValueError("Safeguard comparison requires paired evaluation")
            modes += ("safeguarded",)
    modes = tuple(modes)
    if ("proposal" not in modes or len(set(modes)) != len(modes)
            or set(modes)-{"identity", "proposal", "corrected", "safeguarded"}):
        raise ValueError("Evaluation requires proposal and distinct supported modes")
    paired = any(m in modes for m in ("corrected", "safeguarded"))
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=False)) if "corrected" in modes else None
    guarded = GeometryCorrector(**dict(cfg["correction"], step_safeguard=True)) if "safeguarded" in modes else None
    rows, statuses, matching = {mode: [] for mode in modes}, [], []
    coordinates = image_coordinates(448, device)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        reference = references[sample["id"]]
        frame_lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        if 0 not in frame_lookup:
            raise ValueError(f'{sample["id"]}: no ED reference')
        origin = frame_lookup[0]
        queries = torch.from_numpy(reference["points_px"][origin]).to(device).float()
        images = torch.from_numpy(sample["images"]).to(device).float()/255
        sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device)
        ed_mask = torch.from_numpy(sample["masks"][0])[None].to(device).float()
        observations = geometries[sample["id"]]
        source_geo = observation_tensors(observations[0], device)
        labels = {int(t): torch.from_numpy(m)[None].to(device).float()
                  for t, m in zip(sample["mask_frame_indices"], sample["masks"])}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            source_features = model.encode(images[:1])
        trajectories = {mode: [queries.cpu().numpy()] for mode in modes}
        saved_grids = {mode: [np.zeros((2, 29, 29), np.float32)] for mode in modes if mode != "identity"}
        for t in range(1, len(images)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                grid = model.decode(source_features, model.encode(images[t:t+1]), sector)[0].float()
            if not torch.isfinite(grid).all():
                raise FloatingPointError(f'{sample["id"]} frame {t}: nonfinite motion')
            if model.last_matching_status:
                matching.append(dict(id=sample["id"], frame=t, **model.last_matching_status))
            target_geo = observation_tensors(observations[t], device)
            grids = {mode: torch.zeros_like(grid) if mode == "identity" else grid
                     for mode in modes if mode in ("identity", "proposal")}
            if corrector is not None:
                grids["corrected"], status = apply_geometry(grid, source_geo, target_geo, corrector, sector[0, 0],
                                                           device=cfg.get("correction_device"))
                statuses.append(dict(id=sample["id"], frame=t, mode="corrected", **status))
            if guarded is not None:
                grids["safeguarded"], status = apply_geometry(grid, source_geo, target_geo, guarded, sector[0, 0],
                                                             device=cfg.get("correction_device"))
                statuses.append(dict(id=sample["id"], frame=t, mode="safeguarded", **status))
            proposal_folds = jacobian_determinant(grid, (448, 448)) <= 0
            for mode, current in grids.items():
                predicted = track_points(current, queries).cpu().numpy()
                trajectories[mode].append(predicted)
                if mode != "identity":
                    saved_grids[mode].append(current.cpu().numpy())
                if t not in frame_lookup:
                    continue
                folds = jacobian_determinant(current, (448, 448)) <= 0
                row = dict(id=sample["id"], exam_id=sample["exam_id"], frame=t,
                    labeled_time=t in labels, **point_metrics(predicted, reference, frame_lookup[t],
                        sample["pixel_to_mm"], origin),
                    folding_fraction=float(folds[ed_mask[0, 0].bool()].float().mean()),
                    sector_folding_fraction=float(folds[sector[0, 0]].float().mean()),
                    new_sector_fold_pixels=int((folds & ~proposal_folds & sector[0, 0]).sum()),
                    predicted_outside_image_fraction=float(((predicted < 0) | (predicted > 447)).any(-1).mean()))
                row["mask_pullback_dice"] = None
                if t in labels:
                    pulled = sample_image(labels[t], dense_mapping(current, coordinates))*sector
                    row["mask_pullback_dice"] = float((2*(pulled*ed_mask).sum()+1e-6)/(pulled.sum()+ed_mask.sum()+1e-6))
                row["boundary_rms_px"], row["active_boundary_points"] = None, 0
                if source_geo["status"] == "ok" and target_geo["status"] == "ok":
                    residual, _, valid = observe_boundary(current, source_geo["boundary"], target_geo["distance"],
                                                          source_geo["valid"], target_geo["target_valid"])
                    row["active_boundary_points"] = int(valid.sum())
                    if valid.any():
                        row["boundary_rms_px"] = float(residual[valid].square().mean().sqrt())
                rows[mode].append(row)
        if output_dir is not None:
            np.savez_compressed(output_dir/f'{sample["id"]}.npz',
                **{f'{mode}_points': np.stack(value) for mode, value in trajectories.items()},
                **{f'{mode}_grids': np.stack(value) for mode, value in saved_grids.items()})
    metric_names = ("epe_mm", "interior_epe_mm", "boundary_epe_mm", "normal_error_mm", "tangential_error_mm",
                    "folding_fraction", "sector_folding_fraction", "predicted_outside_image_fraction",
                    "mask_pullback_dice", "boundary_rms_px")
    summary = {}
    for mode, items in rows.items():
        summary[mode] = {key: aggregate(items, key) for key in metric_names}
        summary[mode].update(videos=len({r["id"] for r in items}), exams=len({r["exam_id"] for r in items}),
            frames=len(items), labeled_epe_mm=aggregate([r for r in items if r["labeled_time"]], "epe_mm"),
            unlabeled_epe_mm=aggregate([r for r in items if not r["labeled_time"]], "epe_mm"))
    result = dict(summary=summary, frames=rows, solver=statuses, matching=matching, test_evaluated=False,
        geometry_unavailable_frames=sum(r["status"] == "geometry_unavailable" for r in statuses),
        no_valid_boundary_frames=sum(r["status"] == "no_valid_boundary" for r in statuses),
        solver_iteration_limits=sum(s["status"] == "iteration_limit" for r in statuses for s in r["steps"]))
    if paired:
        result["paired_intervals"] = {
            mode: {metric: paired_bootstrap(rows["proposal"], rows[mode], metric)
                   for metric in ("epe_mm", "interior_epe_mm", "tangential_error_mm", "normal_error_mm")}
            for mode in modes if mode not in ("identity", "proposal")}
        result["solver_summary"] = {}
        for mode in modes:
            selected = [r for r in statuses if r["mode"] == mode]
            if not selected:
                continue
            steps = [s for r in selected for s in r["steps"]]
            result["solver_summary"][mode] = dict(frames=len(selected),
                geometry_unavailable_frames=sum(r["status"] == "geometry_unavailable" for r in selected),
                no_valid_boundary_frames=sum(r["status"] == "no_valid_boundary" for r in selected),
                iteration_limits=sum(s["status"] == "iteration_limit" for s in steps),
                rejected_steps=sum(s.get("update_status") == "rejected" for s in steps),
                shortened_steps=sum(0 < s.get("step_scale", 1.) < 1 for s in steps),
                new_sector_fold_pixels=sum(r["new_sector_fold_pixels"] for r in rows[mode]))
        result["per_exam"] = {}
        for exam in sorted({r["exam_id"] for r in rows["proposal"]}):
            values = {mode: aggregate([r for r in rows[mode] if r["exam_id"] == exam], "epe_mm") for mode in modes}
            for mode in modes:
                if mode not in ("identity", "proposal"):
                    values[f"{mode}_minus_proposal_mm"] = values[mode]-values["proposal"]
            result["per_exam"][exam] = values
    result["evaluation_seconds"] = time.monotonic()-began
    return result


def render_tracking(samples, references, prediction_dir, run, seed=0, count=6, comparisons=None):
    """直接展示本次原始点预测；不是由日志拼接实验报告。"""
    directory = Path(run)/"review"
    directory.mkdir(exist_ok=True)
    if comparisons is None:
        comparisons = {"原始运动": (prediction_dir, "proposal"), "同权重＋校正": (prediction_dir, "corrected")}
    by_exam = {}
    for sample in sorted(samples, key=lambda s: s["id"]):
        by_exam.setdefault(sample["exam_id"], sample)
    chosen = np.random.default_rng(seed).choice(sorted(by_exam), count, replace=False)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    selection = []
    for number, exam in enumerate(chosen, 1):
        sample = by_exam[str(exam)]
        reference = references[sample["id"]]
        lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        points_to_show = np.flatnonzero(reference["wall_layer"] == 2)[::3]
        labels = {int(t): mask[0] for t, mask in zip(sample["mask_frame_indices"], sample["masks"])}
        predictions = {}
        for label, (path, mode) in comparisons.items():
            with np.load(Path(path)/f'{sample["id"]}.npz', allow_pickle=False) as saved:
                predictions[label] = saved[f'{mode}_points']
        frames = []
        for t, image in enumerate(sample["images"][:, 0]):
            panel = Image.new("RGB", (448*len(comparisons), 514), "white")
            draw = ImageDraw.Draw(panel)
            for column, mode in enumerate(comparisons):
                rgb = np.repeat(image[..., None], 3, axis=-1)
                if t in labels:
                    edge = labels[t] & ~binary_erosion(labels[t])
                    rgb[edge] = [255, 210, 30]
                panel.paste(Image.fromarray(rgb), (column*448, 66))
                draw.text((column*448+8, 2), f'{number:02d} · 帧 {t}/{len(sample["images"])-1} · '
                    + mode, font=font, fill="black")
                draw.text((column*448+8, 24), "青点：预测；白叉：软件点参考", font=font, fill="black")
                draw.text((column*448+8, 44), "黄线：真实 mask，仅三个时刻", font=font, fill="black")
                for point in points_to_show:
                    xy = predictions[mode][t, point]+[column*448, 66]
                    x, y = xy.tolist()
                    if column*448 <= x < (column+1)*448 and 66 <= y < 514:
                        draw.ellipse((x-2, y-2, x+2, y+2), fill=(30, 230, 250))
                    if t in lookup and reference["in_sector"][lookup[t], point]:
                        x, y = (reference["points_px"][lookup[t], point]+[column*448, 66]).tolist()
                        draw.line((x-3, y-3, x+3, y+3), fill="white", width=1)
                        draw.line((x-3, y+3, x+3, y-3), fill="white", width=1)
            frames.append(panel)
        intervals = np.diff(sample["timestamps"])*4000
        durations = np.r_[intervals, intervals[-1]].clip(40, 1000).astype(int).tolist()
        frames[0].save(directory/f'{number:02d}.gif', save_all=True, append_images=frames[1:], duration=durations, loop=0)
        poster = Image.new("RGB", (1344, 514*len(comparisons)), "white")
        for col, t in enumerate(sample["mask_frame_indices"]):
            for row in range(len(comparisons)):
                poster.paste(frames[int(t)].crop((row*448, 0, (row+1)*448, 514)), (col*448, row*514))
        poster.save(directory/f'{number:02d}.png')
        selection.append(dict(id=sample["id"], exam_id=sample["exam_id"], points=points_to_show.tolist()))
    write_json(directory/"selection.json", dict(seed=seed, samples=selection))


def render_geometry_review(samples, geometries, run):
    """三锚点上的封口候选与有效边界；不读取软件轮廓端点。"""
    directory = Path(run)/"review_geometry"
    directory.mkdir(exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    records = []
    for number, sample in enumerate(samples, 1):
        poster = Image.new("RGB", (1344, 500), "white")
        for column, t in enumerate(sample["mask_frame_indices"]):
            observation = geometries[sample["id"]][int(t)]
            rgb = np.repeat(sample["images"][t, 0, :, :, None], 3, axis=-1)
            mask = sample["masks"][column, 0]
            rgb[mask & ~binary_erosion(mask)] = [255, 210, 30]
            poster.paste(Image.fromarray(rgb), (column*448, 52))
            draw = ImageDraw.Draw(poster)
            draw.text((column*448+6, 2), f'{number:02d} · {int(t)} · {observation["status"]}', font=font, fill="black")
            draw.text((column*448+6, 25), f'绿：有效边界；红：排除；比例 {float(observation["valid_fraction"]):.2f}', font=font, fill="black")
            n = int(observation["boundary_count"])
            for xy, valid in zip(observation["boundary"][:n], observation["valid"][:n]):
                x, y = (xy+[column*448, 52]).tolist()
                draw.ellipse((x-1, y-1, x+1, y+1), fill=(30, 230, 80) if valid else (250, 50, 70))
            if observation["status"] == "ok":
                for xy, radius in zip(observation["endpoints"], observation["cap_radii"]):
                    x, y = (xy+[column*448, 52]).tolist()
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=(240, 90, 230), width=2)
            records.append(dict(id=sample["id"], frame=int(t), status=str(observation["status"]),
                                valid_fraction=float(observation["valid_fraction"])))
        poster.save(directory/f'{number:02d}.png')
    write_json(directory/"selection.json", dict(frames=records))


@torch.inference_mode()
def benchmark_sequence(tracker, dataset, device, initialization=None, *, progress="auto", progress_interval=30.):
    """原生CPU输入到CPU轨迹；中层查询，前三视频预热，完整划分三遍。"""
    from .progress import Progress
    split = dataset.records[0]["split"]
    references = ReferenceDataset(dataset.root, split)
    lookup = {r["id"]: i for i, r in enumerate(references.records)}
    order = sorted(range(len(dataset)), key=lambda i: dataset.records[i]["id"])
    initial = None
    if initialization:
        with np.load(initialization, allow_pickle=False) as data:
            ids = data["patient_name"].astype(str)
            initial = {sid: dict(query_mm=data["pred"][i, 0] @ data["input_to_mm"][i, :2, :2].T
                                + data["input_to_mm"][i, :2, 2],
                                raw_frames=data["frame_indices"][i], times=data["timestamps_seconds"][i])
                       for i, sid in enumerate(ids)}
        if len(initial) != len(ids) or set(initial) != set(lookup):
            raise ValueError("Common detector predictions must cover the exact split")

    def prepare(index):
        sample = dataset[index]
        reference = references[lookup[sample["id"]]]
        if initial is None:
            source = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
            keep = (reference["wall_layer"] == 2) & reference["in_sector"][source].astype(bool)
            keep &= reference["in_sector"][reference["frame_indices"] != 0].any(0)
            query = reference["points_px"][source, keep]
            selected = np.arange(len(sample["images"]))
        else:
            selected = reference["landmark_frame_indices"].astype(int)
            supplied = initial[sample["id"]]
            if (not np.array_equal(sample["raw_frame_indices"][selected], supplied["raw_frames"])
                    or not np.allclose(sample["timestamps"][selected], supplied["times"], atol=1e-8, rtol=0)):
                raise ValueError("Detector and tracker frames differ")
            query = supplied["query_mm"] @ sample["mm_to_pixel"][:2, :2].T + sample["mm_to_pixel"][:2, 2]
        return (torch.as_tensor(sample["images"][selected]), torch.as_tensor(query).float(),
                torch.as_tensor(sample["sector_mask"]), torch.as_tensor(sample["timestamps"][selected]))

    def infer(video, query, sector, timestamps):
        output = tracker(video, query, sector, timestamps=timestamps.to(device))
        return output["points"].cpu().numpy()

    rows = {i: dict(id=dataset.records[i]["id"], seconds=[]) for i in order}
    with Progress(len(order[:3])+3*len(order), "Native benchmark", mode=progress,
                  interval=progress_interval) as display:
        for index in order[:3]:
            infer(*prepare(index))
            display.update(phase="warmup")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for repeat in range(3):
            for index in order:
                inputs = prepare(index)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                prediction = infer(*inputs)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter()-started
                if not np.isfinite(prediction).all() or not np.allclose(prediction[0], inputs[1].numpy(), atol=1e-5, rtol=0):
                    raise ValueError("Nonfinite prediction or nonidentity query frame")
                rows[index].update(frames=len(inputs[0]), query_points=len(inputs[1]))
                rows[index]["seconds"].append(elapsed)
                display.update(phase=f"pass{repeat+1}")
            message = json.dumps(dict(benchmark_pass=repeat+1, videos=len(order)))
            if progress == "off":
                print(message, flush=True)
            else:
                display.write(message)
    rows = list(rows.values())
    for row in rows:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    props = torch.cuda.get_device_properties(device)
    return dict(split=split, task="landmarks" if initial else "cycle_midwall", repeats=3, batch_size=1,
        warmup_ids=[dataset.records[i]["id"] for i in order[:3]], videos=rows,
        timing="prepared CPU native input to CPU prediction; includes transfers/features/tracking; excludes disk and metrics",
        ait_seconds=float(np.mean([r["mean_seconds"] for r in rows])),
        milliseconds_per_frame=1000*sum(r["mean_seconds"] for r in rows)/sum(r["frames"] for r in rows),
        peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
        gpu=dict(name=props.name, uuid=str(props.uuid)), torch_version=torch.__version__,
        resolution=448, precision="native BF16 autocast / FP32 coordinates",
        encode_chunk_size=tracker.motion.cfg.get("encode_chunk_size", 1))


def main():
    """独立重新推理与校正对照，不改写训练运行及历史验证结果。"""
    import argparse
    from .motion import MaskEchoTracker
    from .motion_data import GeometryCache, prototype_samples
    from .progress import add_progress_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    add_progress_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--safeguard", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=("identity", "proposal", "corrected", "safeguarded"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--calibration-diagnostic", action="store_true")
    parser.add_argument("--calibration-time-links", choices=("on", "off", "both"), default="on")
    parser.add_argument("--calibration-device", choices=("cpu",), help="忙碌GPU上的校准求解可独立转到CPU")
    parser.add_argument("--calibration-factorial", action="store_true",
                        help="固定提议的目标mask残差×时间连接四格对照，另含匹配的分块求解")
    parser.add_argument("--calibration-normalization", choices=("legacy", "initial"))
    parser.add_argument("--calibration-lambda-d", type=float,
                        help="仅校准诊断使用的近端权重；不改变检查点中的训练配置")
    parser.add_argument("--landmark-initialization")
    parser.add_argument("--benchmark", action="store_true", help="Three-pass native inference timing, separate from metrics")
    parser.add_argument("--complete-metrics", action="store_true",
                        help="任意点/外部评测增加参考位移Q4分层及5000次检查bootstrap绝对区间")
    parser.add_argument("--compare", help="另一次整周期评测JSON；计算本次减去该次的检查级配对区间")
    parser.add_argument("--common-label-roots", nargs="+", metavar="DATA_ROOT",
                        help="至少两个已冻结数据根目录；共同未标注帧排除所有标注并集")
    comparison_kind = parser.add_mutually_exclusive_group()
    comparison_kind.add_argument("--label-position-comparison", action="store_true",
                        help="允许--compare两组标注位置不同，强制核对共同未标注集合")
    comparison_kind.add_argument("--label-budget-comparison", action="store_true",
                        help="比较三张与保留原三张的五张mask，强制核对共同未标注集合")
    parser.add_argument("--external-synthetic", choices=("clean", "artifact"))
    parser.add_argument("--synthetic-root", default="/root/ultrasound/data/synthetic_camus")
    args = parser.parse_args()
    if (args.calibration_time_links != "on" or args.calibration_lambda_d is not None or args.calibration_device
            or args.calibration_factorial or args.calibration_normalization) and not args.calibration_diagnostic:
        parser.error("Calibration overrides require --calibration-diagnostic")
    if args.calibration_factorial and (args.calibration_time_links != "on" or args.calibration_normalization != "initial"):
        parser.error("Factorial comparison requires --calibration-normalization initial and no time-links override")
    if (args.label_position_comparison or args.label_budget_comparison) and not (args.compare and args.common_label_roots):
        parser.error("Label comparison requires --compare and --common-label-roots")
    if args.common_label_roots and (args.landmark_initialization or args.external_synthetic):
        parser.error("Label-position comparison is defined for the full-cycle arbitrary-point task")
    if args.benchmark and (args.calibration_diagnostic or args.external_synthetic or args.compare):
        parser.error("Benchmark measures normal image-only inference")
    if args.complete_metrics and (args.benchmark or args.landmark_initialization):
        parser.error("Complete arbitrary-point metrics are separate from benchmark/landmark evaluation")
    device = torch.device(args.device)
    tracker = MaskEchoTracker.from_checkpoint(ROOT/args.checkpoint, device)
    cfg = deepcopy(tracker.motion.cfg)
    if args.calibration_lambda_d is not None:
        cfg["trajectory_correction"]["lambda_d"] = args.calibration_lambda_d
    if args.calibration_normalization:
        cfg["trajectory_correction"]["normalization"] = args.calibration_normalization
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT/cfg["data_root"], ROOT/args.output_dir
    if cfg.get("sequence_mode", False):
        info = provenance(cfg, [str(p.relative_to(ROOT)) for p in sorted((ROOT/"maskecho").glob("*.py"))])
        info.update(checkpoint_sha256=sha256(ROOT/args.checkpoint), split=args.split,
                    manifest_sha256=sha256(root/"manifest.json"), calibration_diagnostic=args.calibration_diagnostic,
                    calibration_temporal_links=args.calibration_time_links != "off",
                    calibration_time_ablation=args.calibration_time_links == "both",
                    calibration_factorial=args.calibration_factorial,
                    calibration_device=args.calibration_device or str(device), complete_metrics=args.complete_metrics)
        if args.common_label_roots:
            info["common_label_datasets"] = [{"root": str((ROOT/p).resolve()),
                "manifest_sha256": sha256(ROOT/p/"manifest.json")} for p in args.common_label_roots]
        if args.external_synthetic:
            if args.calibration_diagnostic or args.landmark_initialization:
                raise ValueError("External motion evaluation is separate from mask/landmark diagnosis")
            from .synthetic_camus import SyntheticCAMUSDataset
            dataset = SyntheticCAMUSDataset(args.synthetic_root, variant=args.external_synthetic)
            info.update(dataset="Synthetic CAMUS", variant=args.external_synthetic,
                        external_manifest_sha256=sha256(Path(args.synthetic_root)/"manifest.json"))
            output.mkdir(parents=True, exist_ok=False)
            save_run(output, info)
            result = evaluate_external(tracker, dataset, device, output/"predictions",
                                       progress=args.progress, progress_interval=args.progress_interval,
                                       complete_metrics=args.complete_metrics)
            if args.compare:
                from .cycle_metrics import paired_intervals
                other = json.loads((ROOT/args.compare).read_text())
                result["comparison"] = paired_intervals(other["proposal"], result["proposal"])
                result["comparison_source_sha256"] = sha256(ROOT/args.compare)
            result["checkpoint_sha256"] = info["checkpoint_sha256"]
            write_json(output/f"synthetic_{args.external_synthetic}.json", result)
            print(json.dumps(result["proposal"]["summary"]), flush=True)
            return
        phase_calibration = (args.calibration_diagnostic and
                             cfg.get("calibration_mode") in ("cardiac_basis", "anchor_interpolation", "anchor_only"))
        dataset = SparseMaskDataset(root, args.split, include_phase_indices=phase_calibration)
        if phase_calibration:
            info["phase_indices_sha256"] = sha256(root/"phase_indices.json")
        if args.landmark_initialization:
            info["landmark_initialization_sha256"] = sha256(ROOT/args.landmark_initialization)
        output.mkdir(parents=True, exist_ok=False)
        save_run(output, info)
        if args.benchmark:
            result = benchmark_sequence(tracker, dataset, device,
                ROOT/args.landmark_initialization if args.landmark_initialization else None,
                progress=args.progress, progress_interval=args.progress_interval)
            result.update(checkpoint_sha256=info["checkpoint_sha256"], manifest_sha256=info["manifest_sha256"],
                          initialization_sha256=info.get("landmark_initialization_sha256"))
            write_json(output/"benchmark.json", result)
            print(json.dumps({k:v for k,v in result.items() if k != "videos"}), flush=True)
            return
        if args.landmark_initialization:
            if args.calibration_diagnostic or args.compare:
                raise ValueError("Landmark evaluation is separate from mask calibration and arbitrary-point comparison")
            result = evaluate_landmarks(tracker, dataset, ROOT/args.landmark_initialization, device, output/"predictions",
                                        progress=args.progress, progress_interval=args.progress_interval)
        else:
            result = evaluate_sequence(tracker.motion, dataset, cfg, device, output_dir=output/"predictions",
                                       calibration_diagnostic=args.calibration_diagnostic,
                                       calibration_temporal_links=args.calibration_time_links != "off",
                                       calibration_device=args.calibration_device,
                                       calibration_time_ablation=args.calibration_time_links == "both",
                                       calibration_factorial=args.calibration_factorial,
                                       common_label_roots=[ROOT/p for p in args.common_label_roots] if args.common_label_roots else None,
                                       progress=args.progress, progress_interval=args.progress_interval,
                                       complete_metrics=args.complete_metrics)
            if args.compare:
                from .cycle_metrics import paired_intervals
                other = json.loads((ROOT/args.compare).read_text())
                result["comparison"] = paired_intervals(other["proposal"], result["proposal"],
                    label_position_comparison=args.label_position_comparison,
                    label_budget_comparison=args.label_budget_comparison)
                result["comparison_source_sha256"] = sha256(ROOT/args.compare)
        result["checkpoint_sha256"] = info["checkpoint_sha256"]
        write_json(output/f"{args.split}.json", result)
        print(json.dumps(result.get("summary", result.get("proposal", {}).get("summary"))), flush=True)
        return
    if args.split != "validation" or args.calibration_diagnostic or args.landmark_initialization or args.compare or args.external_synthetic or args.common_label_roots or args.complete_metrics:
        raise ValueError("These evaluation options require a sequence checkpoint")
    samples, records = prototype_samples(root, "validation", cfg["validation_exams"], cfg.get("data_seed", cfg["seed"]))
    cache = GeometryCache(cfg, root)
    cache.prepare(samples, device)
    geometries = {s["id"]: cache.load(s) for s in samples}
    info = provenance(cfg, [str(p.relative_to(ROOT)) for p in (ROOT/"maskecho").glob("*.py")])
    info.update(checkpoint_sha256=sha256(ROOT/args.checkpoint), validation_records=records,
                geometry_fingerprint=cache.fingerprint, safeguard=args.safeguard, modes=args.modes,
                data_fingerprint=json.loads((root/"manifest.json").read_text())["fingerprint"],
                data_sha256={s["id"]: sha256(root/"training"/f'{s["id"]}.npz') for s in samples})
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    result = evaluate(tracker.motion, samples, None, geometries, cfg, device, paired=True,
                      output_dir=output/"predictions", safeguard=args.safeguard, modes=args.modes)
    result.update(checkpoint_sha256=info["checkpoint_sha256"])
    write_json(output/"validation.json", result)
    print(json.dumps(dict(summary=result["summary"], solver_summary=result.get("solver_summary", {}))), flush=True)


if __name__ == "__main__":
    main()
