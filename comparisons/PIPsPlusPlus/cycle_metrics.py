"""物理轨迹误差与视频后检查等权汇总。"""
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

def _array_identity(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()

def aggregate_videos(videos):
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
    return dict(summary=summary, per_exam=exams, videos=videos, video_count=len(videos), exam_count=len(exams))


def score_record(record, sample, tracks, main_tracks, point_indices, *, external=False):
    """全层与独立中层前向，按共同真实参考时刻和有效位置评分。"""
    grid = record["grid"]
    scale = grid["side_m"] * 1000 / (sample["frames"].shape[-1]-1)
    origin = np.asarray(grid["origin_m"]) * 1000
    truth = sample["points_m"][:, point_indices] * 1000
    predicted = tracks * scale + origin
    valid = sample["valid"][:, point_indices].astype(bool)
    valid &= valid[:1]
    valid[0] = False
    layer = sample["wall_layer"][point_indices] if "wall_layer" in sample else point_indices % 5
    middle = layer == 2
    primary = predicted.copy()
    primary[:, middle] = main_tracks * scale + origin
    frames = np.arange(len(truth))
    phases = dict(whole=frames>0, systole=(frames>0)&(frames<=record["es_index"]),
        **{"post_es" if external else "diastole":frames>record["es_index"]})
    if not external:
        phases["unlabelled"] = (frames>0)&~np.isin(frames,record["common_anchor_indices"])
    groups = dict(midwall=middle, all_layers=np.ones_like(middle),
        boundary=(layer==0)|(layer==4), internal=(layer>0)&(layer<4))
    strata = {f"{period}/{group}":error_metrics(primary if group=="midwall" else predicted,
        truth,valid&t[:,None]&p[None],grid["side_m"]*1000)
        for period,t in phases.items() for group,p in groups.items()}
    displacement = np.linalg.norm(truth-truth[:1],axis=-1)
    middle_valid = valid & middle[None]
    q75 = float(np.quantile(displacement[middle_valid],.75))
    strata["displacement_q4/midwall"] = error_metrics(primary,truth,
        middle_valid & (displacement>=q75),grid["side_m"]*1000)
    reference_frames = np.flatnonzero(sample["valid"].any(1))
    return dict(id=record["id"],exam_id=record["exam_id"],strata=strata,
        reference_frames=reference_frames.tolist(),
        phase_frame_indices=[0,record["es_index"],len(frames)-1] if not external else [0,record["es_index"]],
        common_anchor_indices=record.get("common_anchor_indices",[]),
        common_unlabeled_frame_indices=[int(t) for t in reference_frames if t>0 and t not in record.get("common_anchor_indices",[])],
        physical_side_mm=grid["side_m"]*1000,q4_displacement_threshold_mm=q75,
        primary_query_context="middle-wall-only",diagnostic_query_context="all-five-layers",
        evaluation_identity=dict(reference_sha256=_array_identity(sample["points_m"],sample["valid"],sample["contour_indices"]),
            timestamps_sha256=_array_identity(sample["timestamps"]),
            raw_frame_indices_sha256=_array_identity(sample["frame_indices"])))


def aggregate_with_ci(videos, replicates=5000):
    result = aggregate_videos(videos)
    exams = list(result["per_exam"].values())
    bootstrap = np.random.default_rng(0).integers(0,len(exams),(replicates,len(exams)))
    intervals = {}
    for name in result["summary"]:
        if result["summary"][name] is None:
            intervals[name] = None
            continue
        keys = list(result["summary"][name])
        values = np.array([[r[name][key] if r[name] is not None else np.nan for key in keys] for r in exams])
        means = np.nanmean(values[bootstrap],axis=1)
        intervals[name] = {key:np.quantile(means[:,j],[.025,.975]).tolist() for j,key in enumerate(keys)}
    result["ci95"] = intervals
    result["bootstrap"] = dict(unit="examination",replicates=replicates,seed=0,interval="percentile 95%")
    return result
