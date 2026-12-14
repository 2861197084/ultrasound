"""整周期的物理误差、论文阈值指标及检查级配对统计。"""
from __future__ import annotations

import hashlib

import numpy as np


def error_metrics(predicted_mm, reference_mm, valid, physical_side_mm):
    """同一物理视野边长映射为256；MTE先对每点取时间中位数。"""
    predicted_mm, reference_mm = np.asarray(predicted_mm), np.asarray(reference_mm)
    valid = np.asarray(valid, dtype=bool)
    if predicted_mm.shape != reference_mm.shape or predicted_mm.shape != (*valid.shape, 2):
        raise ValueError("Prediction/reference/valid shape mismatch")
    if physical_side_mm <= 0 or not np.isfinite(physical_side_mm):
        raise ValueError("Physical field of view must be finite and positive")
    if not np.isfinite(predicted_mm[valid]).all() or not np.isfinite(reference_mm[valid]).all():
        raise FloatingPointError("Nonfinite position at an evaluated reference")
    if not valid.any():
        return None
    error = predicted_mm-reference_mm
    l2_mm = np.linalg.norm(error, axis=-1)
    l1 = np.abs(error).sum(-1)*256/physical_side_mm
    l2 = l2_mm*256/physical_side_mm
    result = dict(epe_mm=float(l2_mm[valid].mean()), positions=int(valid.sum()))
    for threshold in (2, 3, 4):
        result[f"sdr_{threshold}_mm"] = float((l2_mm[valid] <= threshold).mean())
    for norm, distances, thresholds in (("l1", l1, (1, 2, 4)), ("l2", l2, (1, 2, 4, 8, 16))):
        values = []
        for threshold in thresholds:
            value = float((distances[valid] < threshold).mean())
            result[f"{norm}_delta_{threshold}"] = value
            values.append(value)
        result[f"{norm}_delta_avg"] = float(np.mean(values))
        result[f"{norm}_mean_error"] = float(distances[valid].mean())
        # References can be missing at different times for different points.
        medians = [np.median(distances[valid[:, n], n]) for n in range(valid.shape[1]) if valid[:, n].any()]
        result[f"{norm}_mte"] = float(np.mean(medians))
    return result


def displacement_quartile(reference_mm, valid, wall_layer, source_index=0):
    """每视频有效中层位置的参考位移Q4；阈值相等时归入最高组。"""
    displacement = np.linalg.norm(reference_mm-reference_mm[source_index], axis=-1)
    middle_valid = valid & (wall_layer == 2)[None]
    if not middle_valid.any():
        raise ValueError("Displacement quartile requires valid middle-wall references")
    threshold = float(np.quantile(displacement[middle_valid], .75))
    return middle_valid & (displacement >= threshold), threshold


def _array_identity(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def deformation_metrics(predicted_mm, reference_mm, valid, wall_layer, timestamps):
    """参考材料边的应变与运动幅度；所有边由参考有效性确定，时间归一化到[0,1]。"""
    prediction, reference = (np.asarray(value, dtype=np.float64) for value in (predicted_mm, reference_mm))
    valid, layers = np.asarray(valid, dtype=bool), np.asarray(wall_layer)
    times = np.asarray(timestamps, dtype=np.float64)
    if (prediction.shape != reference.shape or reference.shape != (*valid.shape, 2)
            or layers.shape != (valid.shape[1],) or times.shape != (len(reference),)
            or len(times) < 3 or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("Deformation metrics require matching trajectories and strictly increasing timestamps")
    if not np.isfinite(prediction[valid]).all() or not np.isfinite(reference[valid]).all():
        raise FloatingPointError("Nonfinite position at an evaluated reference")
    times = (times-times[0])/(times[-1]-times[0])
    intervals = np.diff(times)
    weights = (intervals[1:]+intervals[:-1])/2
    indices = [np.flatnonzero(layers == layer) for layer in range(5)]
    if len({len(index) for index in indices}) != 1:
        raise ValueError("Radial material edges require equally sampled, ordered contours in all five layers")
    middle = indices[2]
    edges = {"longitudinal/midwall": np.stack((middle[:-1], middle[1:]), axis=-1),
             "radial/all": np.stack((np.concatenate(indices[:-1]), np.concatenate(indices[1:])), axis=-1)}
    strata, support = {}, {}

    def acceleration(strain):
        velocity = np.diff(strain, axis=0)/intervals[:, None]
        return 2*np.diff(velocity, axis=0)/(intervals[1:]+intervals[:-1])[:, None]

    def rms(value):
        return float(np.sqrt(np.average(np.mean(value**2, axis=1), weights=weights)))

    for name, pairs in edges.items():
        # 先建立原轮廓邻接，再筛选两端全程有效的边，不能跨越无效节点重新连线。
        initial = np.linalg.norm(reference[0, pairs[:, 1]]-reference[0, pairs[:, 0]], axis=-1)
        active = valid[:, pairs].all(axis=(0, 2)) & (initial > 0)
        pairs, initial = pairs[active], initial[active]
        support[name] = dict(edges=len(pairs), reference_frames=len(times),
            identity=_array_identity(pairs, times, reference[:, pairs]))
        if not len(pairs):
            strata[name] = None
            continue
        lengths = [np.linalg.norm(value[:, pairs[:, 1]]-value[:, pairs[:, 0]], axis=-1)
                   for value in (prediction, reference)]
        strains = [length/initial-1 for length in lengths]
        accelerations = [acceleration(strain) for strain in strains]
        curves = [length.sum(axis=1)/initial.sum()-1 for length in lengths]
        peak = np.min if name.startswith("longitudinal") else np.max
        peak_error = float(100*(peak(curves[0])-peak(curves[1])))
        strata[name] = dict(strain_mae_pp=float(100*np.abs(strains[0][1:]-strains[1][1:]).mean()),
            predicted_acceleration_rms=rms(accelerations[0]), reference_acceleration_rms=rms(accelerations[1]),
            acceleration_error_rms=rms(accelerations[0]-accelerations[1]),
            peak_strain_error_pp=peak_error, peak_strain_absolute_error_pp=abs(peak_error))

    evaluated = valid & valid[:1]
    evaluated[0] = False
    q4, _ = displacement_quartile(reference, evaluated, layers)
    predicted_displacement = prediction-prediction[:1]
    reference_displacement = reference-reference[:1]
    reference_norm = np.linalg.norm(reference_displacement, axis=-1)
    error = predicted_displacement-reference_displacement
    for name, positions in (("motion/midwall", evaluated & (layers == 2)[None]),
                            ("motion_q4/midwall", q4)):
        moving = positions & (reference_norm > 0)
        support[name] = dict(positions=int(positions.sum()), moving_positions=int(moving.sum()),
            identity=_array_identity(moving, reference[moving], reference[0]))
        if not moving.any():
            strata[name] = None
            continue
        target, estimated = reference_displacement[moving], predicted_displacement[moving]
        unit = target/reference_norm[moving, None]
        along = np.sum(error[moving]*unit, axis=-1)
        perpendicular = error[moving]-along[:, None]*unit
        strata[name] = dict(motion_gain=float(np.sum(estimated*target)/np.sum(target**2)),
            amplitude_ratio=float(np.linalg.norm(estimated, axis=-1).sum()/reference_norm[moving].sum()),
            along_motion_error_mm=float(along.mean()), transverse_error_mm=float(np.linalg.norm(perpendicular, axis=-1).mean()))
    return strata, support


def directional_metrics(predicted_mm, reference_mm, valid, wall_layer, groups):
    """按各层开放轮廓的当前参考切线分解误差，不跨越无效邻点。"""
    prediction, reference = (np.asarray(value, np.float64) for value in (predicted_mm, reference_mm))
    valid, layer = np.asarray(valid, bool), np.asarray(wall_layer)
    if prediction.shape != reference.shape or reference.shape != (*valid.shape, 2):
        raise ValueError("Directional metrics require matching trajectory arrays")
    tangent = np.zeros_like(reference)
    available = np.zeros_like(valid)
    for value in np.unique(layer):
        ids = np.flatnonzero(layer == value)
        if len(ids) < 2:
            continue
        before, after = np.r_[ids[0], ids[:-1]], np.r_[ids[1:], ids[-1]]
        direction = reference[:, after]-reference[:, before]
        length = np.linalg.norm(direction, axis=-1)
        available[:, ids] = valid[:, ids] & valid[:, before] & valid[:, after] & (length > 1e-12)
        tangent[:, ids] = direction/np.maximum(length[..., None], 1e-12)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    error = prediction-reference
    along, across = np.sum(error*tangent, axis=-1), np.sum(error*normal, axis=-1)
    strata, support = {}, {}
    for name, selected in groups.items():
        active = np.asarray(selected, bool) & available
        support[name] = dict(positions=int(active.sum()), identity=_array_identity(active, reference[active], tangent[active]))
        if not active.any():
            strata[name] = None
            continue
        t, n = along[active], across[active]
        if not np.isfinite(t).all() or not np.isfinite(n).all():
            raise FloatingPointError("Nonfinite directional error at a valid contour position")
        energy = float(np.sum(t*t+n*n))
        strata[name] = dict(tangential_mae_mm=float(np.abs(t).mean()), normal_mae_mm=float(np.abs(n).mean()),
            tangential_rmse_mm=float(np.sqrt(np.mean(t*t))), normal_rmse_mm=float(np.sqrt(np.mean(n*n))),
            tangential_squared_fraction=float(np.sum(t*t)/energy) if energy else 0., positions=int(active.sum()))
    return strata, support


def cycle_metrics(predicted_px, reference, sample, *, common_unlabeled_frame_indices=None, complete_metrics=False):
    """只用参考有效性筛选；共同未标注集合由各选帧方案的标注并集外确定。"""
    frames = reference["frame_indices"].astype(int)
    source = np.flatnonzero(frames == 0)
    if len(source) != 1 or len(predicted_px) != len(sample["images"]):
        raise ValueError("Evaluation requires a unique ED reference and full-length prediction")
    transform = sample["pixel_to_mm"]
    predicted_mm = np.asarray(predicted_px)[frames] @ transform[:2, :2].T + transform[:2, 2]
    side = float(np.linalg.norm(transform[:2, 0])*(sample["images"].shape[-1]-1))
    valid = reference["in_sector"].astype(bool) & reference["in_sector"][int(source[0])].astype(bool)[None]
    valid &= (frames != 0)[:, None]
    es = int(reference["phase_frame_indices"][1])
    phase = dict(full=frames > 0, systole=(frames > 0) & (frames <= es), diastole=frames > es,
                 unlabeled=~np.isin(frames, sample["mask_frame_indices"]) & (frames > 0))
    common = None
    if common_unlabeled_frame_indices is not None:
        common = np.asarray(common_unlabeled_frame_indices)
        if (common.ndim != 1 or (common.size and common.dtype.kind not in "iu")
                or len(np.unique(common)) != len(common)
                or not np.isin(common, frames[frames > 0]).all()
                or np.isin(common, sample["mask_frame_indices"]).any()):
            raise ValueError("Common unlabeled indices must be distinct available nonquery reference frames without labels")
        common = np.sort(common.astype(np.int64))
        phase["common_unlabeled"] = np.isin(frames, common)
    layer = reference["wall_layer"]
    groups = dict(midwall=layer == 2, all=np.ones_like(layer, dtype=bool),
                  boundary=(layer == 0) | (layer == 4), interior=(layer > 0) & (layer < 4))
    strata = {}
    for period, time_valid in phase.items():
        for group, point_valid in groups.items():
            strata[f"{period}/{group}"] = error_metrics(predicted_mm, reference["points_mm"],
                valid & time_valid[:, None] & point_valid[None], side)
    if complete_metrics:
        q4_valid, q4_threshold = displacement_quartile(reference["points_mm"], valid, layer, int(source[0]))
        strata["displacement_q4/midwall"] = error_metrics(predicted_mm, reference["points_mm"], q4_valid, side)
    # 指纹不含预测或标注位置；检查点/选帧改变时仍可核验相同参考、有效位置和物理网格。
    identity = dict(reference_sha256=_array_identity(frames.astype("<i8"),
        np.asarray(reference["points_mm"], dtype="<f8"), valid, np.asarray(layer, dtype="<i8")),
        physical_grid_sha256=_array_identity(np.asarray(transform, dtype="<f8"),
            np.asarray(sample["images"].shape[-2:], dtype="<i8")), video_frames=len(sample["images"]))
    for key, dtype in (("raw_frame_indices", "<i8"), ("timestamps", "<f8")):
        if key in sample:
            identity[f"{key}_sha256"] = _array_identity(np.asarray(sample[key], dtype=dtype))
    result = dict(id=sample["id"], exam_id=sample["exam_id"], strata=strata,
        reference_frames=frames.tolist(), mask_frame_indices=sample["mask_frame_indices"].tolist(),
        phase_frame_indices=reference["phase_frame_indices"].tolist(), physical_side_mm=side,
        evaluation_identity=identity)
    if common is not None:
        result["common_unlabeled_frame_indices"] = common.tolist()
    if complete_metrics:
        result["q4_displacement_threshold_mm"] = q4_threshold
        if int(source[0]) != 0:
            raise ValueError("Deformation evaluation requires ED as the first ordered reference")
        result["deformation"], result["deformation_support"] = deformation_metrics(
            predicted_mm, reference["points_mm"], reference["in_sector"], layer,
            np.asarray(sample["timestamps"])[frames])
        direction_groups = {f"{period}/{group}": valid & time_valid[:, None] & point_valid[None]
                            for period, time_valid in phase.items() for group, point_valid in groups.items()}
        direction_groups["displacement_q4/midwall"] = q4_valid
        result["directional"], result["directional_support"] = directional_metrics(
            predicted_mm, reference["points_mm"], valid, layer, direction_groups)
    return result


def aggregate_videos(videos, *, bootstrap_replicates=0, seed=0):
    """视频→检查→总体；不让视频多的检查或点多的病例得到额外权重。"""
    if not videos or len({v["id"] for v in videos}) != len(videos):
        raise ValueError("Expected nonempty, distinct video results")
    strata = sorted(videos[0]["strata"])
    if any(sorted(v["strata"]) != strata for v in videos):
        raise ValueError("Inconsistent metric strata")
    exams = {}
    for exam in sorted({v["exam_id"] for v in videos}):
        members = [v for v in videos if v["exam_id"] == exam]
        exams[exam] = {}
        for name in strata:
            available = [v["strata"][name] for v in members if v["strata"][name] is not None]
            exams[exam][name] = ({key: float(np.mean([r[key] for r in available]))
                                  for key in available[0] if key != "positions"} if available else None)
    summary = {}
    for name in strata:
        available = [r[name] for r in exams.values() if r[name] is not None]
        summary[name] = ({key: float(np.mean([r[key] for r in available])) for key in available[0]}
                         if available else None)
    result = dict(summary=summary, per_exam=exams, videos=videos, video_count=len(videos), exam_count=len(exams))
    if bootstrap_replicates:
        intervals, counts = {}, {}
        for name in strata:
            available = [r[name] for r in exams.values() if r[name] is not None]
            counts[name] = len(available)
            if not available:
                intervals[name] = None
                continue
            keys = list(summary[name])
            values = np.array([[row[key] for key in keys] for row in available])
            sampled = np.random.default_rng(seed).integers(len(values), size=(bootstrap_replicates, len(values)))
            bounds = np.quantile(values[sampled].mean(axis=1), [.025, .975], axis=0)
            intervals[name] = {key: bounds[:, index].tolist() for index, key in enumerate(keys)}
        result.update(ci95=intervals, bootstrap=dict(unit="examination", replicates=bootstrap_replicates,
            seed=seed, interval="percentile 95%", available_exams=counts))
    for block in ("deformation", "directional"):
        if any(block in video for video in videos):
            if not all(block in video for video in videos):
                raise ValueError(f"{block} metrics must be present for all videos")
            rows = [{**{key: value for key, value in video.items() if key not in ("deformation", "directional")},
                     "strata": video[block]} for video in videos]
            result[block] = aggregate_videos(rows, bootstrap_replicates=bootstrap_replicates, seed=seed)
    return result


def _require_three_masks(video):
    masks = np.asarray(video["mask_frame_indices"])
    if (masks.shape != (3,) or masks.dtype.kind not in "iu" or masks[0] != 0
            or not (np.diff(masks) > 0).all()):
        raise ValueError("Label-position and factorial comparisons require exactly three distinct masks beginning at ED")


def _validate_comparison(left, right, label_position_comparison=False, label_budget_comparison=False):
    if label_position_comparison and label_budget_comparison:
        raise ValueError("Choose either a fixed-budget label-position or a label-budget comparison")
    changed_labels = label_position_comparison or label_budget_comparison
    left_ids, right_ids = ({v["id"]: v for v in result["videos"]} for result in (left, right))
    if (left_ids.keys() != right_ids.keys() or len(left_ids) != len(left["videos"])
            or len(right_ids) != len(right["videos"])):
        raise ValueError("Paired statistics require identical distinct videos")
    for key, a in left_ids.items():
        b = right_ids[key]
        if a["exam_id"] != b["exam_id"] or a["reference_frames"] != b["reference_frames"]:
            raise ValueError("Paired statistics require identical exams and reference frames")
        if label_position_comparison:
            _require_three_masks(a)
            _require_three_masks(b)
        elif label_budget_comparison:
            masks = [np.asarray(video["mask_frame_indices"]) for video in (a, b)]
            if any(m.ndim != 1 or m.dtype.kind not in "iu" or len(m) not in (3, 5)
                   or m[0] != 0 or not (np.diff(m) > 0).all() for m in masks):
                raise ValueError("Label-budget comparison requires fixed three- and five-mask sets")
            small, large = sorted(masks, key=len)
            if len(small) != 3 or len(large) != 5 or not np.isin(small, large).all():
                raise ValueError("Five-mask comparison must retain all three original label positions")
        elif a["mask_frame_indices"] != b["mask_frame_indices"]:
            raise ValueError("Paired statistics require identical label positions; enable the appropriate label comparison explicitly")
        for field in ("phase_frame_indices", "physical_side_mm", "evaluation_identity", "common_unlabeled_frame_indices",
                      "deformation_support"):
            if changed_labels and field != "deformation_support" and (field not in a or field not in b):
                raise ValueError(f"Label comparison requires {field}; re-evaluate with a common unlabeled set")
            # 旧结果没有新增指纹时保留原普通配对接口；显式选帧比较必须有完整身份。
            if field in a and field in b and a[field] != b[field]:
                raise ValueError(f"Paired statistics require identical {field}")
        # 方向分解另排除了切线不可用的位置。即使两组视频、时间戳与点数相同，也需核对这些位置。
        if "directional_support" in a or "directional_support" in b:
            if "directional_support" not in a or "directional_support" not in b:
                raise ValueError("Missing directional_support in paired results")
            supports = [{k: v for k, v in row["directional_support"].items()
                         if not (changed_labels and k.startswith("unlabeled/"))} for row in (a, b)]
            if supports[0] != supports[1]:
                raise ValueError("Paired statistics require identical directional_support")
        if changed_labels:
            for video in (a, b):
                identity = video["evaluation_identity"]
                if not isinstance(identity, dict) or not {"reference_sha256", "physical_grid_sha256", "video_frames"} <= identity.keys():
                    raise ValueError("Label-position comparison requires complete evaluation_identity")
            common = a["common_unlabeled_frame_indices"]
            if np.isin(common, a["mask_frame_indices"] + b["mask_frame_indices"]).any():
                raise ValueError("Common unlabeled frames overlap a compared label position")
    exams = sorted(left["per_exam"])
    if exams != sorted(right["per_exam"]):
        raise ValueError("Paired statistics require identical exams")
    if left["summary"].keys() != right["summary"].keys():
        raise ValueError("Paired statistics require identical metric strata")
    if changed_labels and not any(name.startswith("common_unlabeled/") for name in left["summary"]):
        raise ValueError("Label comparison requires common_unlabeled metrics")
    return exams


def paired_intervals(left, right, seed=0, replicates=5000, *, label_position_comparison=False,
                     label_budget_comparison=False):
    """检查配对bootstrap，right-left；标注位置/数量比较使用共同未标注帧。"""
    exams = _validate_comparison(left, right, label_position_comparison, label_budget_comparison)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(exams), size=(replicates, len(exams)))
    results, skipped = {}, {}
    for name in left["summary"]:
        if (label_position_comparison or label_budget_comparison) and name.startswith("unlabeled/"):
            skipped[name] = "Configuration-specific unlabeled positions are not paired; use common_unlabeled instead."
            continue
        pairs = [(left["per_exam"][e][name], right["per_exam"][e][name]) for e in exams]
        if any(a is None or b is None for a, b in pairs):
            results[name] = None
            continue
        results[name] = {}
        for metric in left["summary"][name]:
            difference = np.array([b[metric]-a[metric] for a, b in pairs])
            bootstrap = difference[sampled].mean(1)
            results[name][metric] = dict(difference=float(difference.mean()),
                ci95=np.quantile(bootstrap, [.025, .975]).tolist())
    result = dict(direction="right_minus_left", exams=len(exams), seed=seed, replicates=replicates, strata=results)
    if "directional" in left and "directional" in right:
        result["directional"] = paired_intervals(left["directional"], right["directional"], seed, replicates,
            label_position_comparison=label_position_comparison, label_budget_comparison=label_budget_comparison)
    if label_position_comparison:
        result.update(label_position_comparison=True, skipped_strata=skipped)
    if label_budget_comparison:
        result.update(label_budget_comparison=True, skipped_strata=skipped)
    return result


def factorial_interaction(mask_off_time_off, mask_on_time_off, mask_off_time_on, mask_on_time_on,
                          seed=0, replicates=5000):
    """检查内先算(E11−E01)−(E10−E00)，再bootstrap；只报告EPE交互项。"""
    conditions = (mask_off_time_off, mask_on_time_off, mask_off_time_on, mask_on_time_on)
    for result in conditions:
        for video in result["videos"]:
            _require_three_masks(video)
        exams = _validate_comparison(mask_off_time_off, result)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(exams), size=(replicates, len(exams)))
    strata = {}
    for name in mask_off_time_off["summary"]:
        values = [[result["per_exam"][exam][name] for result in conditions] for exam in exams]
        if any(value is None for row in values for value in row):
            strata[name] = None
            continue
        if any("epe_mm" not in value for row in values for value in row):
            raise ValueError("Factorial interaction requires epe_mm in each stratum")
        errors = np.array([[value["epe_mm"] for value in row] for row in values])
        difference = (errors[:, 3]-errors[:, 2])-(errors[:, 1]-errors[:, 0])
        bootstrap = difference[sampled].mean(1)
        strata[name] = dict(epe_mm=dict(difference=float(difference.mean()),
            ci95=np.quantile(bootstrap, [.025, .975]).tolist()))
    return dict(direction="(mask_on_time_on - mask_off_time_on) - (mask_on_time_off - mask_off_time_off)",
        interpretation="negative_means_the_mask_effect_on_EPE_is_more_favorable_with_time_links",
        exams=len(exams), seed=seed, replicates=replicates, strata=strata)
