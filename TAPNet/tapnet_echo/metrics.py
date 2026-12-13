"""完整轨迹指标：原始位置→视频→检查等权，并保留配对单位。"""
from __future__ import annotations

import hashlib
import numpy as np


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def error_metrics(predicted_mm, reference_mm, valid, physical_side_mm):
    valid = np.asarray(valid, bool)
    if predicted_mm.shape != reference_mm.shape or predicted_mm.shape != (*valid.shape, 2):
        raise ValueError("Prediction/reference/valid shape mismatch")
    if not valid.any():
        return None
    if not np.isfinite(predicted_mm[valid]).all() or not np.isfinite(reference_mm[valid]).all():
        raise FloatingPointError("Nonfinite evaluated position")
    differences = np.asarray(predicted_mm, np.float64) - reference_mm
    distance_mm = np.linalg.norm(differences, axis=-1)
    result = dict(epe_mm=float(distance_mm[valid].mean()), evaluated_positions=int(valid.sum()),
                  query_points=int(valid.any(0).sum()))
    for threshold in (2, 3, 4):
        result[f"sdr_{threshold}_mm"] = float((distance_mm[valid] <= threshold).mean())
    for norm, distance, thresholds in (("l1", np.abs(differences).sum(-1), (1, 2, 4)),
                                       ("l2", distance_mm, (1, 2, 4, 8, 16))):
        canonical = distance * 256 / physical_side_mm
        values = []
        for threshold in thresholds:
            value = float((canonical[valid] < threshold).mean())
            result[f"{norm}_delta_{threshold}"] = value
            values.append(value)
        result[f"{norm}_delta_avg"] = float(np.mean(values))
        medians = [np.median(canonical[valid[:, point], point]) for point in range(valid.shape[1]) if valid[:, point].any()]
        result[f"{norm}_mte"] = float(np.mean(medians))
        result[f"{norm}_mean_error"] = float(canonical[valid].mean())
    return result


def video_metrics(sample, main_tracks, all_tracks=None, *, external=False):
    """中层主表只读取单独中层查询预测，其他层读取独立五层查询预测。"""
    reference = sample["reference_mm"]
    transform = sample["pixel_to_mm"]
    length, points = reference.shape[:2]
    if main_tracks.shape != (length, int((sample["wall_layer"] == 2).sum()), 2):
        raise ValueError("Middle-wall predictions must have their own query set")
    valid = sample["valid"].copy() & sample["valid"][0][None]
    valid[0] = False
    layer = sample["wall_layer"]
    midwall = layer == 2
    mid_predicted = main_tracks @ transform[:2, :2].T + transform[:2, 2]
    all_predicted = None if all_tracks is None else all_tracks @ transform[:2, :2].T + transform[:2, 2]
    side = float(np.linalg.norm(transform[:2, 0])*255)
    times = np.arange(length)
    es = int(sample["phase_indices"][1])
    phases = dict(whole=times > 0, systole=(times > 0) & (times <= es), diastole=times > es)
    if not external:
        phases["unlabelled"] = (times > 0) & ~np.isin(times, sample["five_anchor_indices"])
    groups = dict(midwall=midwall)
    if all_tracks is not None:
        groups.update(all_layers=np.ones(points, bool), boundary=(layer == 0) | (layer == 4), internal=(layer > 0) & (layer < 4))
    strata = {}
    for phase, time_mask in phases.items():
        for group, point_mask in groups.items():
            selected = mid_predicted if group == "midwall" else all_predicted[:, point_mask]
            strata[f"{phase}/{group}"] = error_metrics(selected, reference[:, point_mask],
                                                       valid[:, point_mask] & time_mask[:, None], side)
    displacement = np.linalg.norm(reference[:, midwall] - reference[:1, midwall], axis=-1)
    thresholds = np.quantile(displacement[valid[:, midwall]], [.25, .5, .75])
    q4 = valid[:, midwall] & (displacement >= thresholds[2])
    strata["displacement_q4/midwall"] = error_metrics(mid_predicted, reference[:, midwall], q4, side)
    result = dict(id=sample["id"], exam_id=sample["exam_id"], strata=strata,
                  displacement_thresholds_mm=thresholds.tolist(),
                  reference_frame_indices=np.flatnonzero(sample["valid"].any(1)).tolist(),
                  phase_frame_indices=sample["phase_indices"].tolist(),
                  physical_side_mm=side,
                  evaluation_identity=dict(reference_sha256=array_hash(reference, valid, layer),
                                           physical_grid_sha256=array_hash(transform),
                                           frame_indices_sha256=array_hash(sample["raw_frame_indices"]),
                                           timestamps_sha256=array_hash(sample["timestamps"]), video_frames=length))
    if not external:
        result["common_excluded_frame_indices"] = sample["five_anchor_indices"].tolist()
    return result


def aggregate(videos, *, bootstrap=0, seed=0):
    if not videos or len({v["id"] for v in videos}) != len(videos):
        raise ValueError("Expected nonempty distinct video results")
    strata = sorted(videos[0]["strata"])
    if any(sorted(v["strata"]) != strata for v in videos):
        raise ValueError("Inconsistent result strata")
    exams = {}
    for exam in sorted({v["exam_id"] for v in videos}):
        members = [v for v in videos if v["exam_id"] == exam]
        exams[exam] = {}
        for name in strata:
            available = [v["strata"][name] for v in members if v["strata"][name] is not None]
            exams[exam][name] = ({key: float(np.mean([row[key] for row in available])) for key in available[0]
                                  if key not in ("evaluated_positions", "query_points")} if available else None)
    summary, intervals = {}, {}
    rng = np.random.default_rng(seed)
    for name in strata:
        rows = [value[name] for value in exams.values() if value[name] is not None]
        summary[name] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]} if rows else None
        if bootstrap and rows:
            draws = rng.integers(len(rows), size=(bootstrap, len(rows)))
            intervals[name] = {key: np.quantile(np.asarray([row[key] for row in rows])[draws].mean(1), [.025, .975]).tolist()
                               for key in rows[0]}
    return dict(status="complete", summary=dict(metrics=summary, ci95=intervals, exams=exams,
                                                videos=len(videos), examinations=len(exams)), videos=videos)
