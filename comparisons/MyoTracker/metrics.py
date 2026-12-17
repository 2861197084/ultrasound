"""统一物理误差、相位分层和检查等权统计。"""
from __future__ import annotations

import hashlib
import numpy as np


def array_sha(*values):
    digest = hashlib.sha256()
    for value in values:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def errors(predicted_mm, target_mm, valid, side_mm):
    if predicted_mm.shape != target_mm.shape or valid.shape != predicted_mm.shape[:-1]:
        raise ValueError("Prediction/reference shape mismatch")
    if not valid.any():
        return None
    difference = predicted_mm - target_mm
    if not np.isfinite(difference[valid]).all():
        raise FloatingPointError("Nonfinite prediction at an evaluated point")
    l2_mm = np.linalg.norm(difference, axis=-1)
    result = dict(epe_mm=float(l2_mm[valid].mean()), evaluated_positions=int(valid.sum()),
                  query_points=int(valid.any(0).sum()))
    for threshold in (2, 3, 4):
        result[f"sdr_{threshold}_mm"] = float((l2_mm[valid] <= threshold).mean())
    for name, distance, thresholds in (("l1", np.abs(difference).sum(-1) * 256 / side_mm, (1, 2, 4)),
                                        ("l2", l2_mm * 256 / side_mm, (1, 2, 4, 8, 16))):
        for threshold in thresholds:
            result[f"{name}_delta_{threshold}"] = float((distance[valid] < threshold).mean())
        result[f"{name}_delta_avg"] = float(np.mean([result[f"{name}_delta_{t}"] for t in thresholds]))
        result[f"{name}_mte"] = float(np.mean([np.median(distance[valid[:, n], n])
                                              for n in range(valid.shape[1]) if valid[:, n].any()]))
        result[f"{name}_mean_error"] = float(distance[valid].mean())
    return result


def cycle(sample, predictions, query_ids, main_predictions, main_ids, external=False):
    side = sample["grid"]["side_m"] * 1000
    origin = np.array(sample["grid"]["origin_m"]) * 1000
    size = sample["images"].shape[-1]
    pred_mm = predictions.astype(np.float64) * side / (size - 1) + origin
    main_mm = main_predictions.astype(np.float64) * side / (size - 1) + origin
    valid = sample["valid"] & sample["valid"][0:1]
    valid[0] = False
    frames = np.arange(len(sample["images"]))
    es = int(sample["phase_frame_indices"][1])
    periods = dict(whole=frames > 0, systole=(frames > 0) & (frames <= es),
                   **{("post_es" if external else "diastole"): frames > es})
    if not external:
        periods["unlabelled"] = (frames > 0) & ~np.isin(frames, sample["mask_frame_indices"])
    layers = sample["layers"][query_ids]
    groups = dict(all_layers=np.ones(len(query_ids), bool), boundary=(layers == 0) | (layers == 4),
                  internal=(layers > 0) & (layers < 4))
    strata = {}
    for period, time_mask in periods.items():
        strata[f"{period}/midwall"] = errors(main_mm, sample["points_mm"][:, main_ids],
                                             valid[:, main_ids] & time_mask[:, None], side)
        for group, point_mask in groups.items():
            strata[f"{period}/{group}"] = errors(pred_mm, sample["points_mm"][:, query_ids],
                                                 valid[:, query_ids] & time_mask[:, None] & point_mask[None], side)
    displacement = np.linalg.norm(sample["points_mm"][:, main_ids] - sample["points_mm"][0, main_ids], axis=-1)
    threshold = float(np.quantile(displacement[valid[:, main_ids]], .75))
    strata["displacement_q4/midwall"] = errors(main_mm, sample["points_mm"][:, main_ids],
                                               valid[:, main_ids] & (displacement >= threshold), side)
    return dict(id=sample["id"], exam_id=sample["exam_id"], strata=strata,
                q4_threshold_mm=threshold, frames=len(frames), physical_side_mm=side,
                mask_frame_indices=sample["mask_frame_indices"].tolist(),
                phase_frame_indices=sample["phase_frame_indices"].tolist(),
                evaluation_identity=dict(reference_sha256=array_sha(sample["points_mm"], valid, sample["layers"]),
                    raw_frame_indices_sha256=array_sha(sample["raw_frame_indices"]),
                    timestamps_sha256=array_sha(sample["timestamps"]),
                    physical_grid_sha256=array_sha(np.array([*sample["grid"]["origin_m"], sample["grid"]["side_m"]])),
                    main_query_ids=main_ids.tolist(), all_query_ids=query_ids.tolist()))


def aggregate(videos, bootstrap=0):
    if not videos or len({v["id"] for v in videos}) != len(videos):
        raise ValueError("Expected unique nonempty videos")
    exams = {}
    names = sorted(videos[0]["strata"])
    for exam in sorted({v["exam_id"] for v in videos}):
        rows = [v for v in videos if v["exam_id"] == exam]
        exams[exam] = {}
        for name in names:
            values = [v["strata"][name] for v in rows if v["strata"][name] is not None]
            exams[exam][name] = ({key: float(np.mean([v[key] for v in values])) for key in values[0]
                                 if key not in ("evaluated_positions", "query_points")} if values else None)
    summary, intervals = {}, {}
    rng = np.random.default_rng(0)
    for name in names:
        values = [v[name] for v in exams.values() if v[name] is not None]
        summary[name] = {key: float(np.mean([v[key] for v in values])) for key in values[0]} if values else None
        if bootstrap and values:
            selections = rng.integers(len(values), size=(bootstrap, len(values)))
            intervals[name] = {key: np.quantile(np.array([v[key] for v in values])[selections].mean(1), [.025, .975]).tolist()
                               for key in values[0]}
    return dict(summary=summary, ci95=intervals, per_exam=exams, videos=videos,
                video_count=len(videos), exam_count=len(exams))


def timing_summary(videos, bootstrap=5000):
    """AIT按视频平均；重采样检查时保留其视频数和帧数权重。"""
    clusters = []
    for exam in sorted({v["exam_id"] for v in videos}):
        rows = [v for v in videos if v["exam_id"] == exam]
        clusters.append([sum(np.mean(v["seconds"]) for v in rows),
                         sum(v["frames"] for v in rows), len(rows)])
    clusters = np.asarray(clusters, dtype=np.float64)
    total = clusters.sum(0)
    selections = np.random.default_rng(0).integers(len(clusters), size=(bootstrap, len(clusters)))
    draws = clusters[selections].sum(1)
    return dict(mean_seconds=float(total[0] / total[2]),
                milliseconds_per_frame=float(1000 * total[0] / total[1]),
                ci95=dict(mean_seconds=np.quantile(draws[:, 0] / draws[:, 2], [.025, .975]).tolist(),
                          milliseconds_per_frame=np.quantile(1000 * draws[:, 0] / draws[:, 1], [.025, .975]).tolist()),
                bootstrap=dict(repeats=bootstrap, seed=0, unit="examination clusters retaining video and frame weights"))
