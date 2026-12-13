"""独立构建 EchoXFlow A4C 固定稀疏 mask 监督缓存与核查示例。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.ndimage import median_filter
import zarr

from .geometry import (in_sector, make_grid, m_to_pixels, m_to_raw, pixels_to_m,
                       polygon_area, raw_to_m, scan_convert, wall_mask)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1


class InvalidSample(ValueError):
    """不能形成合法样本的数据问题；写入 exclusions，不静默丢弃。"""

    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_array(root, recording, name, arrays):
    meta = arrays[(recording, name)]
    values = np.asarray(zarr.open_group(str(root / recording), mode="r")[name][:])
    if list(values.shape) != meta["arrays/shape"] or str(values.dtype) != meta["arrays/dtype"]:
        raise ValueError(f"Array schema mismatch: {recording}/{name}")
    digest = hashlib.sha256(str(values.dtype).encode())
    digest.update(json.dumps(list(values.shape)).encode())
    digest.update(np.ascontiguousarray(values).tobytes())
    # Croissant 的时间戳哈希可能留空；原始 Zarr 的 arrays 元数据保存了它。
    attrs = json.loads((root / recording / ".zattrs").read_text())
    local_meta = next(r for r in attrs["arrays"] if r["name"] == name)
    expected = meta["arrays/data_sha256"] or local_meta["data_sha256"]
    if not expected or digest.hexdigest() != expected or digest.hexdigest() != local_meta["data_sha256"]:
        raise ValueError(f"Array checksum mismatch: {recording}/{name}")
    return values


def check_times(times):
    if (times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()):
        raise InvalidSample("timestamps_not_finite_strictly_increasing_or_too_short")


def align_times(contour_times, video_times, cfg):
    check_times(contour_times)
    check_times(video_times)
    tolerance = cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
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
    return np.array(contours, dtype=np.int64), np.array(frames, dtype=np.int64), dict(
        tolerance_seconds=float(tolerance), outside_tolerance=int((errors > tolerance).sum()),
        duplicate_matches=int((errors <= tolerance).sum()) - len(frames),
        max_error_seconds=max((best[v][1] for v in frames), default=0.0))


def select_phases(points, contour_times, video_times, matched_contours, matched_frames, qrs, cfg):
    """全轮廓仅推导时相；中点选择只基于原始视频时间戳。"""
    if (points.ndim != 3 or points.shape[-1] != 2 or points.shape[1] % 5
            or points.shape[1] < 15 or points.shape[0] != len(contour_times)
            or not np.isfinite(points).all()):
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
    tolerance = cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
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
        if ((qrs > video_times[ev] + max(margin, qa["maximum_qrs_offset_rr"] * rr))
                & (qrs < video_times[sv] - margin)).any():
            flags.append("QRS_deep_inside_ED_ES")
    dt = np.diff(video_times[ev:sv + 1])
    if dt.max() > qa["maximum_gap_median_dt"] * np.median(np.diff(video_times)):
        flags.append("video_timestamp_gap")
    return dict(
        phase_source="full_software_contours_median3_cavity_area; not_clinical_phase_truth",
        contour_indices=selected_c, video_indices=selected_v,
        contour_times_seconds=contour_times.tolist(), cavity_area_m2=area.tolist(),
        smoothed_cavity_area_m2=smooth.tolist(), mask_contour_timestamps=contour_times[selected_c].tolist(),
        mask_video_timestamps=video_times[selected_v].tolist(), midpoint_target_seconds=float(target),
        mask_alignment_error_seconds=np.abs(contour_times[selected_c] - video_times[selected_v]).tolist(),
        midpoint_error_seconds=float(abs(video_times[mv] - target)), ES_ED_area_ratio=ratio,
        ED_ES_seconds=interval, median_RR_seconds=rr, ED_nearest_QRS_seconds=offset,
        qrs_timestamps_seconds=qrs.tolist(), flags=flags)


def select_cycle_phases(points, contour_times, video_times, matched_contours, matched_frames, qrs, cfg):
    """面积峰定义 ED 代理，连续 QRS 核对心搏；完整轮廓只用于冻结时相。"""
    if (points.ndim != 3 or points.shape[-1] != 2 or points.shape[1] % 5
            or points.shape[1] < 15 or points.shape[0] != len(contour_times)
            or not np.isfinite(points).all()):
        raise InvalidSample("invalid_five_layer_contour")
    area = polygon_area(points[:, ::5])
    if (area <= 0).any():
        raise InvalidSample("nonpositive_cavity_area")
    smooth = median_filter(area, size=3, mode="nearest")
    es = int(np.argmin(smooth))
    if not 0 < es < len(area) - 1:
        raise InvalidSample("ES_not_between_two_ED_candidates")
    ed1, ed2 = int(np.argmax(smooth[:es])), es + 1 + int(np.argmax(smooth[es + 1:]))
    qrs = np.unique(np.asarray(qrs, dtype=np.float64))
    if not np.isfinite(qrs).all():
        raise ValueError("Nonfinite QRS metadata")
    evidence = dict(contour_times_seconds=contour_times.tolist(), cavity_area_m2=area.tolist(),
        smoothed_cavity_area_m2=smooth.tolist(), cycle_contour_indices=[ed1, es, ed2],
        qrs_timestamps_seconds=qrs.tolist())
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
    descending_observed = bool((smooth[ed2 + 1:] < smooth[ed2]).any())
    coverage_tolerance = 0.5 * float(np.median(np.diff(contour_times))) + cfg["alignment_epsilon_seconds"]
    covers_next_qrs = bool(contour_times[-1] >= qrs[qi + 1] - coverage_tolerance)
    if not descending_observed and not covers_next_qrs:
        failures.append("unbracketed_ED2_without_next_QRS_coverage")
    evidence.update(cycle_qrs_indices=[qi, qi + 1], cycle_RR_seconds=rr,
        ED_QRS_signed_offsets_seconds=offsets.tolist(),
        ED2_right_descent_observed=descending_observed,
        ED2_at_contour_endpoint=bool(ed2 == len(area) - 1),
        contour_covers_next_QRS=covers_next_qrs,
        coverage_tolerance_seconds=coverage_tolerance, exclusion_reasons=failures)
    if failures:
        raise InvalidSample("cycle_phase_evidence_inconsistent", evidence)
    cycle_c = [ed1, es, ed2]
    distance = np.abs(contour_times[cycle_c, None] - video_times[None, :])
    cycle_v = distance.argmin(axis=1)
    tolerance = cfg["alignment_tolerance_frames"] * np.median(np.diff(video_times)) + cfg["alignment_epsilon_seconds"]
    if (distance[np.arange(3), cycle_v] > tolerance).any():
        raise InvalidSample("cycle_anchor_cannot_align_to_video", evidence)
    if not (np.diff(cycle_v) > 0).all():
        raise InvalidSample("cycle_anchors_not_distinct_video_frames", evidence)

    def midpoint(left, right):
        target = float((video_times[cycle_v[left]] + video_times[cycle_v[right]]) / 2)
        candidates = [(int(c), int(v)) for c, v in zip(matched_contours, matched_frames)
                      if cycle_c[left] < c < cycle_c[right] and cycle_v[left] < v < cycle_v[right]]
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
        selected_c, selected_v, labels = [ed1, c, es], [int(cycle_v[0]), v, int(cycle_v[1])], ["ED₁", "收缩时间中点", "ES₁"]
    elif selection == "ED_ES_diastolemid":
        c, v, midpoint_target = midpoint(1, 2)
        selected_c, selected_v, labels = [ed1, es, c], [int(cycle_v[0]), int(cycle_v[1]), v], ["ED₁", "ES₁", "舒张时间中点"]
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
    dt = np.diff(video_times[cycle_v[0]:cycle_v[-1] + 1])
    if dt.max() > qa["maximum_gap_median_dt"] * np.median(np.diff(video_times)):
        flags.append("video_timestamp_gap")
    return dict(**evidence,
        phase_source="full_software_contours_median3_area_peaks_checked_against_consecutive_QRS; not_clinical_phase_truth",
        phase_method=cfg["phase_method"], mask_selection=selection, mask_labels=labels,
        contour_indices=selected_c, video_indices=selected_v, cycle_video_indices=cycle_v.tolist(),
        mask_contour_timestamps=contour_times[selected_c].tolist(),
        mask_video_timestamps=video_times[selected_v].tolist(),
        mask_alignment_error_seconds=np.abs(contour_times[selected_c] - video_times[selected_v]).tolist(),
        midpoint_target_seconds=midpoint_target, ES_ED_area_ratio=ratio,
        ED_ES_seconds=systole, ED_ED_seconds=float(video_times[cycle_v[-1]] - video_times[cycle_v[0]]),
        ED2_evidence="area_peak_with_right_descent_and_QRS" if descending_observed else "terminal_peak_or_plateau_with_next_QRS_coverage",
        flags=flags)


def index_sources(cfg):
    raw = Path(cfg["raw_root"])
    catalog = json.loads((raw / "croissant.json").read_text())
    if cfg["data_revision"] not in catalog["description"]:
        raise ValueError("Configured data revision not present in source metadata")
    sets = {r["name"]: r["data"] for r in catalog["recordSet"]}
    arrays = {(r["arrays/recording_zarr_path"], r["arrays/array_path"]): r for r in sets["arrays"]}
    recordings = {r["recordings/zarr_path"]: r for r in sets["recordings"]}
    with (raw / "splits.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    folds = {r["exam_id"]: int(r["five_fold_split"]) for r in rows}
    if len(folds) != len(rows):
        raise ValueError("Repeated exam in official splits")
    if cfg["folds"] != {"train": [0, 1, 2], "validation": [3], "test": [4]}:
        raise ValueError("This protocol fixes official folds 0–2 / 3 / 4")
    partition = {f: split for split, values in cfg["folds"].items() for f in values}
    grouped, exclusions, hash_folds = defaultdict(list), [], {}
    for link in sorted(sets["recording_links"], key=lambda r: r["recording_links/link_id"]):
        if link["recording_links/panel_role_id"] != cfg["view"]:
            continue
        source, video = (link[f"recording_links/{k}_recording_zarr_path"] for k in ("source", "linked"))
        frame_path = link["recording_links/linked_frames_array_path"]
        identity = dict(link_id=link["recording_links/link_id"], source=source, video=video)
        if (video, frame_path) not in arrays:
            exclusions.append(dict(**identity, reason="unresolved_multiplane_frame_array"))
            continue
        exam = recordings[video]["recordings/exam_id"]
        annotation_exam = recordings[source]["recordings/exam_id"]
        fold = folds[exam]
        if folds[annotation_exam] != fold:
            raise ValueError(f"Linked annotation crosses official split: {identity}")
        digest = arrays[(video, frame_path)]["arrays/data_sha256"]
        if not digest or (digest in hash_folds and hash_folds[digest] != fold):
            raise ValueError(f"Missing content hash or duplicate video across folds: {identity}")
        hash_folds[digest] = fold
        contour_path = f'data/{cfg["view"]}_contour'
        if (source, contour_path) not in arrays or not arrays[(source, contour_path)]["arrays/shape"][0]:
            exclusions.append(dict(**identity, reason="empty_contour"))
            continue
        time_path = link["recording_links/linked_timestamps_array_path"]
        ct = checked_array(raw, source, f'timestamps/{cfg["view"]}_contour', arrays)
        vt = checked_array(raw, video, time_path, arrays)
        try:
            ci, vi, alignment = align_times(ct, vt, cfg)
        except InvalidSample as exc:
            exclusions.append(dict(**identity, reason=str(exc)))
            continue
        grouped[digest].append(dict(**identity, exam_id=exam, annotation_exam_id=annotation_exam,
            fold=fold, split=partition[fold], video_sha256=digest, frame_path=frame_path,
            time_path=time_path, contour_path=contour_path, ci=ci, vi=vi, ct=ct, vt=vt, alignment=alignment))
    chosen = []
    for digest, group in sorted(grouped.items()):
        # 同一视频只选一套参考；按对齐覆盖数、再按 link_id，均不读取模型表现。
        group.sort(key=lambda r: (-len(r["vi"]), r["link_id"]))
        chosen.append(group[0])
        for entry in group[1:]:
            exclusions.append(dict(link_id=entry["link_id"], source=entry["source"], video=entry["video"],
                reason="duplicate_video_content", retained_link_id=group[0]["link_id"]))
    chosen.sort(key=lambda r: (r["exam_id"], r["video_sha256"]))
    return chosen, exclusions, arrays


def landmark_reference(points, contour_times, video_times, phase, grid, cfg):
    """副表使用同一 ED→ES 十帧和固定解剖点；与任意点的时间匹配分开。"""
    ed, es, _ = phase["cycle_video_indices"]
    ed_c, es_c, _ = phase["cycle_contour_indices"]
    if es - ed + 1 < 10:
        phase["flags"].append("landmark_systole_fewer_than_10_frames")
        return dict(landmark_frame_indices=np.empty(0, np.int64),
            landmark_points_mm=np.empty((0, 3, 2), np.float64),
            landmark_in_sector=np.empty((0, 3), bool),
            landmark_point_indices=np.empty(0, np.int64),
            landmark_reference_contour_indices=np.empty(0, np.int64))
    frames = np.rint(np.linspace(ed, es, 10)).astype(np.int64)
    distance = np.abs(video_times[frames, None] - contour_times[None, :])
    contours = distance.argmin(axis=1)
    contours[0], contours[-1] = ed_c, es_c
    tolerance = 0.5 * float(np.median(np.diff(contour_times))) + cfg["alignment_epsilon_seconds"]
    if (distance[np.arange(10), contours] > tolerance).any():
        raise ValueError("The ten-frame landmark protocol has an unaligned reference")
    endo = points[ed_c, ::5]
    bases = sorted((0, len(endo) - 1), key=lambda i: endo[i, 0])
    apex = int(np.argmax(np.linalg.norm(endo - endo[bases].mean(0), axis=-1)))
    if apex in bases:
        raise ValueError("The apex proxy coincides with a base landmark")
    indices = np.asarray([apex, *bases], dtype=np.int64) * 5
    selected = points[contours][:, indices].astype(np.float64)
    return dict(landmark_frame_indices=frames - ed, landmark_points_mm=selected * 1000,
        landmark_in_sector=in_sector(selected, grid), landmark_point_indices=indices,
        landmark_reference_contour_indices=contours)


def build_sample(entry, arrays, cfg, output):
    raw, size = Path(cfg["raw_root"]), cfg["image_size"]
    points = checked_array(raw, entry["source"], entry["contour_path"], arrays)
    source_attrs = json.loads((raw / entry["source"] / ".zattrs").read_text())
    video_attrs = json.loads((raw / entry["video"] / ".zattrs").read_text())
    vm = video_attrs["recording_manifest"]
    select = select_cycle_phases if cfg["phase_method"] == "median3_area_peaks_consecutive_QRS" else select_phases
    phase = select(points, entry["ct"], entry["vt"], entry["ci"], entry["vi"],
                   vm.get("ecg", {}).get("qrs_trigger_times", []), cfg)
    raw_frames = checked_array(raw, entry["video"], entry["frame_path"], arrays)
    if raw_frames.ndim != 3 or raw_frames.dtype != np.uint8 or len(raw_frames) != len(entry["vt"]):
        raise ValueError(f"Unexpected video layout: {entry['video']}")
    geometry = vm["metadata"]["bmode_geometry"]
    panel = next(p for p in source_attrs["recording_manifest"]["linked_panels"] if p["semantic_id"] == cfg["view"])
    for key in ("depth_start_m", "depth_end_m", "tilt_rad", "width_rad", "grid_size"):
        if not np.allclose(panel["geometry"][key], geometry[key], atol=1e-9, rtol=0):
            raise ValueError(f"Annotation/video geometry mismatch: {entry['link_id']} {key}")
    if panel["linked_recording"]["recording_zarr_path"] != entry["video"]:
        raise ValueError("Catalog and annotation manifest links disagree")
    grid = make_grid(geometry, size, raw_frames.shape[1:])
    begin, _, end = phase.get("cycle_video_indices", phase["video_indices"])
    images, sector = scan_convert(raw_frames[begin:end + 1], grid)
    selected = points[phase["contour_indices"]]
    selected_px = m_to_pixels(selected, grid)
    masks = np.stack([wall_mask(p, size, sector) for p in selected_px])
    if not masks.any(axis=(1, 2)).all():
        raise InvalidSample("empty_rasterized_mask")
    flags = phase["flags"]
    outside = float((~in_sector(selected, grid)).mean())
    if outside:
        flags.append("label_contour_outside_sector")
    walls = selected.reshape(len(selected), -1, 5, 2)
    outlines = np.concatenate((walls[:, :, 0], walls[:, ::-1, 4]), axis=1)
    expected_area = polygon_area(outlines)
    mask_area = masks.sum(axis=(1, 2)) * grid["spacing_m"] ** 2
    area_error = np.abs(mask_area - expected_area) / np.maximum(expected_area, 1e-12)
    if (area_error > cfg["qa"]["mask_area_relative_error"]).any():
        flags.append("rasterized_wall_area_discrepancy")
    # 三种坐标转换均做实际样本往返检查，毫米误差用于核查，不参与模型评分。
    px_error = float(np.abs(pixels_to_m(selected_px, grid) - selected).max() * 1000)
    raw_error = float(np.abs(raw_to_m(m_to_raw(selected, grid), grid) - selected).max() * 1000)
    if max(px_error, raw_error) > 1e-6:
        raise ValueError("Coordinate round trip failed")
    record_id = f'{entry["exam_id"]}_4ch_{entry["video_sha256"][:16]}'
    train_path = f"training/{record_id}.npz"
    train_values = dict(images=images[:, None], timestamps=entry["vt"][begin:end + 1],
        masks=masks[:, None], mask_frame_indices=np.asarray(phase["video_indices"], dtype=np.int64) - begin,
        raw_frame_indices=np.arange(begin, end + 1, dtype=np.int64), sector_mask=sector,
        pixel_to_mm=np.asarray(grid["pixel_to_mm"]), mm_to_pixel=np.asarray(grid["mm_to_pixel"]),
        raw_shape=np.array(grid["raw_shape"]), sector_depth_m=np.array(grid["depth_m"]),
        sector_angles_rad=np.array(grid["angles_rad"]))
    np.savez_compressed(output / train_path, **train_values)
    correspondence = {int(v): int(c) for c, v in zip(entry["ci"], entry["vi"]) if begin <= v <= end}
    # 与固定 mask 保持同一套参考，不把端点换回全局最近的另一条轮廓。
    for c, v in zip(phase["contour_indices"], phase["video_indices"]):
        correspondence[v] = c
    for c, v in zip(phase.get("cycle_contour_indices", []), phase.get("cycle_video_indices", [])):
        correspondence[v] = c
    vi = np.array(sorted(correspondence), dtype=np.int64)
    ci = np.array([correspondence[v] for v in vi], dtype=np.int64)
    reference_m = points[ci].astype(np.float64)
    # 五层点均保留在独立评估文件中；不把未匹配帧插值为真值。
    cycle_reference = ({"phase_frame_indices": np.asarray(phase["cycle_video_indices"], dtype=np.int64) - begin}
                       if "cycle_video_indices" in phase else {})
    if cycle_reference:
        cycle_reference.update(landmark_reference(points, entry["ct"], entry["vt"], phase, grid, cfg))
    np.savez_compressed(output / "evaluation" / f"{record_id}.npz",
        points_px=m_to_pixels(reference_m, grid).astype(np.float32), points_mm=reference_m * 1000,
        frame_indices=vi - begin, raw_frame_indices=vi, contour_indices=ci,
        contour_timestamps=entry["ct"][ci], video_timestamps=entry["vt"][vi],
        in_sector=in_sector(reference_m, grid), wall_layer=np.arange(points.shape[1]) % 5, **cycle_reference)
    public = dict(id=record_id, exam_id=entry["exam_id"], fold=entry["fold"], split=entry["split"],
                  training_file=train_path, num_frames=len(images), video_sha256=entry["video_sha256"])
    audit = dict(**public, annotation_exam_id=entry["annotation_exam_id"], link_id=entry["link_id"],
        source=entry["source"], video=entry["video"], phase=phase, grid=grid, alignment=entry["alignment"],
        frame_path=entry["frame_path"], video_timestamps_path=entry["time_path"], contour_path=entry["contour_path"],
        reference_contour_indices=ci.tolist(), reference_video_indices=vi.tolist(),
        source_attrs_sha256=sha_file(raw / entry["source"] / ".zattrs"),
        video_attrs_sha256=sha_file(raw / entry["video"] / ".zattrs"),
        selected_contour_outside_sector_fraction=outside, mask_area_relative_error=area_error.tolist(),
        coordinate_roundtrip_max_mm=max(px_error, raw_error),
        # 核查时标出两侧壁的人为封口；不提供给训练接口。
        basal_caps_px=selected_px.reshape(len(selected), -1, 5, 2)[:, [0, -1]][:, :, [0, 4]].tolist())
    return public, audit


def export_phase_indices(output):
    """从冻结核查元数据单独导出时相索引，训练不读取面积曲线或点参考。"""
    output = Path(output)
    manifest = json.loads((output/"manifest.json").read_text())
    if manifest["schema"] != 2:
        raise ValueError("Phase metadata requires a completed full-cycle cache")
    audits = {r["id"]: r for r in json.loads((output/"audit.json").read_text())["records"]}
    records = []
    for record in manifest["records"]:
        audit = audits[record["id"]]
        if any(audit[k] != record[k] for k in ("training_file", "num_frames", "video_sha256")):
            raise ValueError(f'Phase metadata disagrees with manifest: {record["id"]}')
        raw = np.asarray(audit["phase"]["cycle_video_indices"], dtype=np.int64)
        phases = raw-raw[0]
        if phases.shape != (3,) or not (0 < phases[1] < phases[2] == record["num_frames"]-1):
            raise ValueError(f'Invalid full-cycle phase metadata: {record["id"]}')
        records.append(dict(id=record["id"], phase_frame_indices=phases.tolist()))
    result = dict(schema=1, manifest_sha256=sha_file(output/"manifest.json"),
                  audit_sha256=sha_file(output/"audit.json"), records=records)
    destination = output/"phase_indices.json"
    if destination.exists() and json.loads(destination.read_text()) != result:
        raise ValueError("Existing phase metadata disagrees with its frozen sources")
    if not destination.exists():
        write_json(destination, result)
    return destination


def run(config_path):
    cfg = json.loads(config_path.read_text())
    legacy = (cfg["phase_method"] == "median3_cavity_area_preceding_max"
              and cfg["mask_selection"] == "ED_timestamp_midpoint_ES")
    cycle = (cfg["phase_method"] == "median3_area_peaks_consecutive_QRS"
             and cfg["mask_selection"] in ("ED_ES_ED2", "ED_systolemid_ES", "ED_ES_diastolemid",
                                           "ED_systolemid_ES_diastolemid_ED2"))
    if cfg["view"] != "4ch" or cfg["image_size"] != 448 or not (legacy or cycle):
        raise ValueError("Unsupported configuration for the fixed A4C sparse-mask protocol")
    expected_masks = 5 if cfg["mask_selection"] == "ED_systolemid_ES_diastolemid_ED2" else 3
    if cfg.get("mask_count", 3) != expected_masks:
        raise ValueError("Configured mask count disagrees with the fixed selection policy")
    schema = 2 if cycle else SCHEMA
    output = (ROOT / cfg["output_dir"]).resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError("Derived output must be inside MaskEcho")
    provenance = dict(schema=schema, config=cfg,
        source_files={f: sha_file(Path(cfg["raw_root"]) / f) for f in ("croissant.json", "splits.csv")},
        code_files={f: sha_file(ROOT / f) for f in ("maskecho/prepare.py", "maskecho/geometry.py", "maskecho/dataset.py")},
        packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "zarr", "pillow", "matplotlib")})
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    if output.exists():
        manifest = output / "manifest.json"
        if not manifest.exists() or json.loads(manifest.read_text())["fingerprint"] != fingerprint:
            raise ValueError(f"Incomplete or incompatible cache; choose a new output_dir or explicitly remove this project's old cache: {output}")
        from .preview import render_previews
        render_previews(output, cfg["preview"])
        print(f"Using matching completed cache: {output}", flush=True)
        return
    output.mkdir(parents=True)
    for directory in ("training", "evaluation"):
        (output / directory).mkdir()
    entries, exclusions, arrays = index_sources(cfg)
    print(f"Resolved unique A4C videos: {len(entries)}; excluded links: {len(exclusions)}", flush=True)
    records, audits = [], []
    for i, entry in enumerate(entries):
        try:
            public, audit = build_sample(entry, arrays, cfg, output)
        except InvalidSample as exc:
            exclusions.append(dict(link_id=entry["link_id"], exam_id=entry["exam_id"],
                split=entry["split"], source=entry["source"], video=entry["video"], reason=str(exc),
                **({"phase_evidence": exc.evidence} if exc.evidence is not None else {})))
        else:
            records.append(public)
            audits.append(audit)
        if (i + 1) % 20 == 0 or i + 1 == len(entries):
            print(f"Prepared {i + 1}/{len(entries)} videos; valid samples: {len(records)}", flush=True)
    counts = dict(Counter(r["split"] for r in records))
    if not records:
        write_json(output / "audit.json", dict(records=[], exclusions=exclusions))
        raise ValueError("No valid sparse-mask samples; inspect audit.json")
    write_json(output / "audit.json", dict(records=audits, exclusions=exclusions,
        flags_by_split={s: dict(Counter(f for a in audits if a["split"] == s for f in a["phase"]["flags"])) for s in cfg["folds"]}))
    # manifest 标记图像/mask 缓存完整；独立时相索引随后导出，训练不读取 audit.json。
    from .dataset import TRAINING_FIELDS
    write_json(output / "manifest.json", dict(schema=schema, fingerprint=fingerprint, provenance=provenance,
        python=platform.python_version(), command=sys.argv, records=records, counts=counts,
        exclusions_by_reason=dict(Counter(r["reason"] for r in exclusions)),
        training_fields=sorted(TRAINING_FIELDS)))
    if cycle:
        export_phase_indices(output)
    from .preview import render_previews
    render_previews(output, cfg["preview"])
    print(json.dumps(dict(output=str(output), samples=counts,
        exclusions=Counter(r["reason"] for r in exclusions)), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/echoxflow_a4c_k1.json")
    parser.add_argument("--export-phase-indices", type=Path,
                        help="仅从已有完整周期缓存导出时相索引，不重建图像、mask 或参考")
    args = parser.parse_args()
    if args.export_phase_indices:
        print(export_phase_indices((ROOT/args.export_phase_indices).resolve()), flush=True)
    else:
        run(args.config.resolve())


if __name__ == "__main__":
    main()
