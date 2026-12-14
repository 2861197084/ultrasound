"""轮廓与超声视频时间对齐，按心动周期选取监督时相。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from maskecho.geometry.coordinates import polygon_area


class InvalidSample(ValueError):
    """不能形成合法样本的数据问题；写入 exclusions，不静默丢弃。"""

    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence


def check_times(times):
    if times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise InvalidSample("timestamps_not_finite_strictly_increasing_or_too_short")


def align_times(contour_times, video_times, cfg):
    check_times(contour_times)
    check_times(video_times)
    tolerance = (
        cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
    )
    distance = np.abs(contour_times[:, None] - video_times[None, :])
    nearest = distance.argmin(axis=1)
    errors = distance[np.arange(len(contour_times)), nearest]
    # 多个轮廓落在同一视频帧时，保留误差最小者，平局保留较早轮廓。
    best = {}
    for c, (v, error) in enumerate(zip(nearest, errors)):
        if error <= tolerance and (int(v) not in best or error < best[int(v)][1]):
            best[int(v)] = (c, float(error))
    frames = sorted(best)
    contours = [best[v][0] for v in frames]
    return (
        np.array(contours, dtype=np.int64),
        np.array(frames, dtype=np.int64),
        dict(
            tolerance_seconds=float(tolerance),
            outside_tolerance=int((errors > tolerance).sum()),
            duplicate_matches=int((errors <= tolerance).sum()) - len(frames),
            max_error_seconds=max((best[v][1] for v in frames), default=0.0),
        ),
    )


def select_phases(points, contour_times, video_times, matched_contours, matched_frames, qrs, cfg):
    """全轮廓仅推导时相；中点选择只基于原始视频时间戳。"""
    if (
        points.ndim != 3
        or points.shape[-1] != 2
        or points.shape[1] % 5
        or points.shape[1] < 15
        or points.shape[0] != len(contour_times)
        or not np.isfinite(points).all()
    ):
        raise InvalidSample("invalid_five_layer_contour")
    area = polygon_area(points[:, ::5])
    if (area <= 0).any():
        raise InvalidSample("nonpositive_cavity_area")
    smooth = median_filter(area, size=3, mode="nearest")
    es = int(np.argmin(smooth))
    if es < 2:
        raise InvalidSample("ES_has_fewer_than_two_preceding_contour_frames")
    ed = int(np.argmax(smooth[:es]))
    # 时相候选先固定，再独立对齐；不能让邻近轮廓的去重挤掉合法端点。
    endpoint_distance = np.abs(contour_times[[ed, es], None] - video_times[None, :])
    ev, sv = endpoint_distance.argmin(axis=1).tolist()
    tolerance = (
        cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
    )
    if (endpoint_distance[np.arange(2), [ev, sv]] > tolerance).any():
        raise InvalidSample("ED_or_ES_cannot_align_to_video")
    mapping = dict(zip(matched_contours.tolist(), matched_frames.tolist()))
    middle = [(c, v) for c, v in mapping.items() if ed < c < es and ev < v < sv]
    if not middle:
        raise InvalidSample("no_distinct_alignable_middle_frame")
    target = (video_times[ev] + video_times[sv]) / 2
    distances = np.array([abs(video_times[v] - target) for _, v in middle])
    tied = np.flatnonzero(np.isclose(distances, distances.min(), atol=1e-9, rtol=0))
    mid, mv = min((middle[i] for i in tied), key=lambda item: video_times[item[1]])
    selected_c, selected_v = [ed, mid, es], [ev, mv, sv]
    qa, flags = cfg["qa"], []
    ratio = float(smooth[es] / smooth[ed])
    interval = float(video_times[sv] - video_times[ev])
    if ratio > qa["weak_contraction_ratio"]:
        flags.append("weak_area_change")
    if smooth[ed] < qa["ed_global_max_ratio"] * smooth.max():
        flags.append("preceding_ED_below_cycle_max")
    if es == len(area) - 1:
        flags.append("ES_at_contour_endpoint")
    es_fraction = float((contour_times[es] - contour_times[0]) / np.ptp(contour_times))
    if not 0.1 <= es_fraction <= 0.8:
        flags.append("ES_outside_central_cycle_window")
    if interval < qa["minimum_systole_seconds"]:
        flags.append("short_ED_ES_interval")
    qrs = np.unique(np.asarray(qrs, dtype=np.float64))
    if not np.isfinite(qrs).all():
        raise ValueError("Nonfinite QRS metadata")
    rr = float(np.median(np.diff(qrs))) if len(qrs) > 1 else None
    offset = float(np.abs(qrs - contour_times[ed]).min()) if len(qrs) else None
    if rr is None:
        flags.append("QRS_cycle_unavailable")
    else:
        if offset > qa["maximum_qrs_offset_rr"] * rr:
            flags.append("ED_far_from_QRS")
        if np.ptp(contour_times) > qa["maximum_coverage_rr"] * rr:
            flags.append("contour_coverage_exceeds_one_RR")
        if interval > qa["maximum_systole_rr"] * rr:
            flags.append("ED_ES_interval_near_or_above_RR")
        # ED 并非 QRS 的同义词；仅明显远离 ED 的区间内部 QRS 触发核查。
        margin = float(np.median(np.diff(video_times)))
        if (
            (qrs > video_times[ev] + max(margin, qa["maximum_qrs_offset_rr"] * rr))
            & (qrs < video_times[sv] - margin)
        ).any():
            flags.append("QRS_deep_inside_ED_ES")
    dt = np.diff(video_times[ev : sv + 1])
    if dt.max() > qa["maximum_gap_median_dt"] * np.median(np.diff(video_times)):
        flags.append("video_timestamp_gap")
    return dict(
        phase_source="full_software_contours_median3_cavity_area; not_clinical_phase_truth",
        contour_indices=selected_c,
        video_indices=selected_v,
        contour_times_seconds=contour_times.tolist(),
        cavity_area_m2=area.tolist(),
        smoothed_cavity_area_m2=smooth.tolist(),
        mask_contour_timestamps=contour_times[selected_c].tolist(),
        mask_video_timestamps=video_times[selected_v].tolist(),
        midpoint_target_seconds=float(target),
        mask_alignment_error_seconds=np.abs(contour_times[selected_c] - video_times[selected_v]).tolist(),
        midpoint_error_seconds=float(abs(video_times[mv] - target)),
        ES_ED_area_ratio=ratio,
        ED_ES_seconds=interval,
        median_RR_seconds=rr,
        ED_nearest_QRS_seconds=offset,
        qrs_timestamps_seconds=qrs.tolist(),
        flags=flags,
    )


def select_cycle_phases(points, contour_times, video_times, matched_contours, matched_frames, qrs, cfg):
    """面积峰定义 ED 代理，连续 QRS 核对心搏；完整轮廓只用于冻结时相。"""
    if (
        points.ndim != 3
        or points.shape[-1] != 2
        or points.shape[1] % 5
        or points.shape[1] < 15
        or points.shape[0] != len(contour_times)
        or not np.isfinite(points).all()
    ):
        raise InvalidSample("invalid_five_layer_contour")
    area = polygon_area(points[:, ::5])
    if (area <= 0).any():
        raise InvalidSample("nonpositive_cavity_area")
    smooth = median_filter(area, size=3, mode="nearest")
    es = int(np.argmin(smooth))
    if not 0 < es < len(area) - 1:
        raise InvalidSample("ES_not_between_two_ED_candidates")
    ed1, ed2 = int(np.argmax(smooth[:es])), es + 1 + int(np.argmax(smooth[es + 1 :]))
    qrs = np.unique(np.asarray(qrs, dtype=np.float64))
    if not np.isfinite(qrs).all():
        raise ValueError("Nonfinite QRS metadata")
    evidence = dict(
        contour_times_seconds=contour_times.tolist(),
        cavity_area_m2=area.tolist(),
        smoothed_cavity_area_m2=smooth.tolist(),
        cycle_contour_indices=[ed1, es, ed2],
        qrs_timestamps_seconds=qrs.tolist(),
    )
    if len(qrs) < 2:
        raise InvalidSample("consecutive_QRS_unavailable", evidence)
    qi = int(np.argmin(np.abs(qrs - contour_times[ed1])))
    if qi + 1 >= len(qrs):
        raise InvalidSample("QRS_after_ED1_unavailable", evidence)
    rr = float(qrs[qi + 1] - qrs[qi])
    offsets = contour_times[[ed1, ed2]] - qrs[[qi, qi + 1]]
    # 沿用既有 0.2 RR 核查范围作为相位代理的入组条件，不作为生理正常阈值。
    failures = []
    for name, offset in zip(("ED1", "ED2"), offsets):
        if abs(offset) > cfg["qa"]["maximum_qrs_offset_rr"] * rr:
            failures.append(f"{name}_area_peak_QRS_mismatch")
    descending_observed = bool((smooth[ed2 + 1 :] < smooth[ed2]).any())
    coverage_tolerance = 0.5 * float(np.median(np.diff(contour_times))) + cfg["alignment_epsilon_seconds"]
    covers_next_qrs = bool(contour_times[-1] >= qrs[qi + 1] - coverage_tolerance)
    if not descending_observed and not covers_next_qrs:
        failures.append("unbracketed_ED2_without_next_QRS_coverage")
    evidence.update(
        cycle_qrs_indices=[qi, qi + 1],
        cycle_RR_seconds=rr,
        ED_QRS_signed_offsets_seconds=offsets.tolist(),
        ED2_right_descent_observed=descending_observed,
        ED2_at_contour_endpoint=bool(ed2 == len(area) - 1),
        contour_covers_next_QRS=covers_next_qrs,
        coverage_tolerance_seconds=coverage_tolerance,
        exclusion_reasons=failures,
    )
    if failures:
        raise InvalidSample("cycle_phase_evidence_inconsistent", evidence)
    cycle_c = [ed1, es, ed2]
    distance = np.abs(contour_times[cycle_c, None] - video_times[None, :])
    cycle_v = distance.argmin(axis=1)
    tolerance = (
        cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
    )
    if (distance[np.arange(3), cycle_v] > tolerance).any():
        raise InvalidSample("cycle_anchor_cannot_align_to_video", evidence)
    if not (np.diff(cycle_v) > 0).all():
        raise InvalidSample("cycle_anchors_not_distinct_video_frames", evidence)

    def midpoint(left, right):
        target = float((video_times[cycle_v[left]] + video_times[cycle_v[right]]) / 2)
        candidates = [
            (int(c), int(v))
            for c, v in zip(matched_contours, matched_frames)
            if cycle_c[left] < c < cycle_c[right] and cycle_v[left] < v < cycle_v[right]
        ]
        if not candidates:
            raise InvalidSample("no_distinct_alignable_cycle_midpoint", evidence)
        errors = np.array([abs(video_times[v] - target) for _, v in candidates])
        tied = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-9, rtol=0))
        c, v = min((candidates[i] for i in tied), key=lambda item: video_times[item[1]])
        return c, v, target

    selection = cfg["mask_selection"]
    midpoint_target = None
    if selection == "ED_ES_ED2":
        selected_c, selected_v, labels = cycle_c, cycle_v.tolist(), ["ED₁", "ES₁", "ED₂"]
    elif selection == "ED_systolemid_ES":
        c, v, midpoint_target = midpoint(0, 1)
        selected_c, selected_v, labels = (
            [ed1, c, es],
            [int(cycle_v[0]), v, int(cycle_v[1])],
            ["ED₁", "收缩时间中点", "ES₁"],
        )
    elif selection == "ED_ES_diastolemid":
        c, v, midpoint_target = midpoint(1, 2)
        selected_c, selected_v, labels = (
            [ed1, es, c],
            [int(cycle_v[0]), int(cycle_v[1]), v],
            ["ED₁", "ES₁", "舒张时间中点"],
        )
    elif selection == "ED_systolemid_ES_diastolemid_ED2":
        sc, sv, systole_target = midpoint(0, 1)
        dc, dv, diastole_target = midpoint(1, 2)
        selected_c = [ed1, sc, es, dc, ed2]
        selected_v = [int(cycle_v[0]), sv, int(cycle_v[1]), dv, int(cycle_v[2])]
        labels = ["ED₁", "收缩时间中点", "ES₁", "舒张时间中点", "ED₂"]
        midpoint_target = [systole_target, diastole_target]
    else:
        raise ValueError(f"Unsupported cycle mask selection: {selection}")
    qa, flags = cfg["qa"], []
    systole = float(video_times[cycle_v[1]] - video_times[cycle_v[0]])
    ratio = float(smooth[es] / smooth[ed1])
    if ratio > qa["weak_contraction_ratio"]:
        flags.append("weak_area_change")
    if smooth[ed1] < qa["ed_global_max_ratio"] * smooth.max():
        flags.append("preceding_ED_below_cycle_max")
    if systole < qa["minimum_systole_seconds"]:
        flags.append("short_ED_ES_interval")
    if systole > qa["maximum_systole_rr"] * rr:
        flags.append("ED_ES_interval_near_or_above_RR")
    if np.ptp(contour_times) > qa["maximum_coverage_rr"] * rr:
        flags.append("contour_coverage_exceeds_one_RR")
    if not descending_observed:
        flags.append("ED2_unbracketed_peak_with_QRS_coverage")
    dt = np.diff(video_times[cycle_v[0] : cycle_v[-1] + 1])
    if dt.max() > qa["maximum_gap_median_dt"] * np.median(np.diff(video_times)):
        flags.append("video_timestamp_gap")
    return dict(
        **evidence,
        phase_source="full_software_contours_median3_area_peaks_checked_against_consecutive_QRS; not_clinical_phase_truth",
        phase_method=cfg["phase_method"],
        mask_selection=selection,
        mask_labels=labels,
        contour_indices=selected_c,
        video_indices=selected_v,
        cycle_video_indices=cycle_v.tolist(),
        mask_contour_timestamps=contour_times[selected_c].tolist(),
        mask_video_timestamps=video_times[selected_v].tolist(),
        mask_alignment_error_seconds=np.abs(contour_times[selected_c] - video_times[selected_v]).tolist(),
        midpoint_target_seconds=midpoint_target,
        ES_ED_area_ratio=ratio,
        ED_ES_seconds=systole,
        ED_ED_seconds=float(video_times[cycle_v[-1]] - video_times[cycle_v[0]]),
        ED2_evidence="area_peak_with_right_descent_and_QRS"
        if descending_observed
        else "terminal_peak_or_plateau_with_next_QRS_coverage",
        flags=flags,
    )
