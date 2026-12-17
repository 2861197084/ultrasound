"""核对 EchoXFlow 来源、生成隔离缓存并导出整周期时相。"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import zarr

from maskecho.data.datasets import PROTOCOL, TRAINING_FIELDS, SparseMaskDataset
from maskecho.data.phases import (
    InvalidSample,
    align_times,
    select_cycle_phases,
    select_phases,
)
from maskecho.geometry.coordinates import (
    in_sector,
    m_to_pixels,
    m_to_raw,
    make_grid,
    pixels_to_m,
    polygon_area,
    raw_to_m,
    scan_convert,
    wall_mask,
)
from maskecho.utils.experiment import ROOT, module_hashes, sha256, write_json

SCHEMA = 1
SOURCE_FILES = ("croissant.json", "splits.csv", "view_classifier_probabilities.csv")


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


def is_consensus_a4c(row):
    """仅使用官方随附的两套切面预测。seq01 等编号表示面板顺序。"""
    return (
        not row["skip_reason"] and row["echoprime_top1"] == "A4C" and row["echofine_top1"].startswith("a4ch-")
    )


def contour_paths(manifest, document, role, frame, timestamps):
    """由文档、面板和实际录像共同确定轮廓，保留导出时已规范化的物理坐标。"""
    annotations = [
        a
        for a in manifest["annotations"]
        if a["kind"] == "aps_contour" and a["target"]["semantic_id"] == role
    ]
    if manifest["annotation_document_id"] != document or len(annotations) != 1:
        raise ValueError(f"Ambiguous contour for {document}/{role}")
    annotation = annotations[0]
    expected = {
        "recording_id": frame["arrays/recording_id"],
        "recording_zarr_path": frame["arrays/recording_zarr_path"],
        "array_path": frame["arrays/array_path"],
        "timestamps_array_path": timestamps["arrays/array_path"],
    }
    if any(annotation["target_data"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Contour targets a different frame or timestamp array: {document}/{role}")
    if annotation["links"]["point_correspondence"] != "same_sample_index":
        raise ValueError(f"Undefined point correspondence for {document}/{role}")
    return annotation["value"]["zarr_path"], annotation["time"]["zarr_path"]


def index_sources(cfg):
    raw = ROOT / cfg["raw_root"]
    catalog = json.loads((raw / "croissant.json").read_bytes())
    if catalog["version"] != "1.0.0" or not any(
        event.get("schema_version") == "EchoXFlow-2" for event in catalog["prov:wasGeneratedBy"]
    ):
        raise ValueError("Expected the EchoXFlow 1.0.0 release (EchoXFlow-2)")
    sets = {r["name"]: r["data"] for r in catalog["recordSet"]}
    arrays = {(r["arrays/recording_zarr_path"], r["arrays/array_path"]): r for r in sets["arrays"]}
    by_id = {r["arrays/array_id"]: r for r in sets["arrays"]}
    recordings = {r["recordings/recording_id"]: r for r in sets["recordings"]}
    with (raw / "splits.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    folds = {r["exam_id"]: int(r["five_fold_split"]) for r in rows}
    with (raw / "view_classifier_probabilities.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    views = {r["recording_id"]: r for r in predictions}
    if len(folds) != len(rows) or len(views) != len(predictions):
        raise ValueError("Duplicate exam or recording in EchoXFlow metadata")
    if cfg["folds"] != {"train": [0, 1, 2], "validation": [3], "test": [4]}:
        raise ValueError("This protocol fixes official folds 0–2 / 3 / 4")
    partition = {f: split for split, values in cfg["folds"].items() for f in values}
    grouped, exclusions, hash_folds = defaultdict(list), [], {}
    for link in sets["recording_links"]:
        source_id = link["recording_links/source_recording_id"]
        document = link["recording_links/annotation_document_id"]
        role = link["recording_links/panel_role_id"]
        source = recordings[source_id]["recordings/zarr_path"]
        frame = by_id[link["recording_links/linked_frame_array_id"]]
        times = by_id[link["recording_links/linked_timestamp_array_id"]]
        video_id = frame["arrays/recording_id"]
        video = frame["arrays/recording_zarr_path"]
        identity = dict(link_id=f"{source_id}/{document}/{role}", source=source, video=video)
        exam = recordings[video_id]["recordings/exam_id"]
        fold = folds[exam]
        if (
            recordings[source_id]["recordings/exam_id"] != exam
            or recordings[video_id]["recordings/zarr_path"] != video
            or times["arrays/recording_zarr_path"] != video
            or times["arrays/recording_id"] != video_id
        ):
            raise ValueError(f"Mismatched examination or recording: {identity}")
        frame_path = frame["arrays/array_path"]
        if frame_path != "data/2d_brightness_mode":
            exclusions.append(dict(**identity, reason="not_single_plane_bmode"))
            continue
        view = views[video_id]
        if (
            view["exam_id"] != exam
            or view["zarr_path"] != video
            or int(view["five_fold_split"]) != fold
            or int(view["n_frames"]) != frame["arrays/shape"][0]
        ):
            raise ValueError(f"View prediction refers to a different video: {video_id}")
        if not is_consensus_a4c(view):
            exclusions.append(dict(**identity, reason="no_a4c_consensus"))
            continue
        digest = frame["arrays/data_sha256"]
        if not digest or hash_folds.setdefault(digest, fold) != fold:
            raise ValueError(f"Missing content hash or duplicate video across folds: {identity}")
        manifest = json.loads((raw / source / ".zattrs").read_bytes())["recording_manifest"]
        contour_path, ct_path = contour_paths(manifest, document, role, frame, times)
        contour = arrays[(source, contour_path)]
        if contour["arrays/coordinate_system"] != "physical_xy_m":
            raise ValueError(f"Unknown contour coordinates: {identity}")
        if not contour["arrays/shape"][0]:
            exclusions.append(dict(**identity, reason="empty_contour"))
            continue
        time_path = times["arrays/array_path"]
        ct = checked_array(raw, source, ct_path, arrays)
        vt = checked_array(raw, video, time_path, arrays)
        try:
            ci, vi, alignment = align_times(ct, vt, cfg)
            if not len(vi):
                raise InvalidSample("no_aligned_contour")
        except InvalidSample as exc:
            exclusions.append(dict(**identity, reason=str(exc)))
            continue
        grouped[digest].append(
            dict(
                **identity,
                exam_id=exam,
                annotation_exam_id=exam,
                annotation_document_id=document,
                panel_role_id=role,
                fold=fold,
                split=partition[fold],
                video_sha256=digest,
                frame_path=frame_path,
                time_path=time_path,
                contour_path=contour_path,
                contour_timestamps_path=ct_path,
                ci=ci,
                vi=vi,
                ct=ct,
                vt=vt,
                alignment=alignment,
            )
        )
    chosen = []
    for digest, group in sorted(grouped.items()):
        # 同一视频只选一套参考；按对齐覆盖数、再按 link_id，均不读取模型表现。
        group.sort(key=lambda r: (-len(r["vi"]), r["link_id"]))
        chosen.append(group[0])
        for entry in group[1:]:
            exclusions.append(
                dict(
                    link_id=entry["link_id"],
                    source=entry["source"],
                    video=entry["video"],
                    reason="duplicate_video_content",
                    retained_link_id=group[0]["link_id"],
                )
            )
    chosen.sort(key=lambda r: (r["exam_id"], r["video_sha256"]))
    return chosen, exclusions, arrays


def phase_inputs(entry, arrays, cfg):
    raw = ROOT / cfg["raw_root"]
    points = checked_array(raw, entry["source"], entry["contour_path"], arrays)
    source_attrs = json.loads((raw / entry["source"] / ".zattrs").read_text())
    video_attrs = json.loads((raw / entry["video"] / ".zattrs").read_text())
    vm = video_attrs["recording_manifest"]
    select = (
        select_cycle_phases if cfg["phase_method"] == "median3_area_peaks_consecutive_QRS" else select_phases
    )
    phase = select(
        points,
        entry["ct"],
        entry["vt"],
        entry["ci"],
        entry["vi"],
        checked_array(raw, entry["video"], vm["ecg"]["qrs_events"]["times"]["zarr_path"], arrays),
        cfg,
    )
    geometry = vm["metadata"]["bmode_geometry"]
    panel = next(
        p
        for p in source_attrs["recording_manifest"]["linked_panels"]
        if p["semantic_id"] == entry["panel_role_id"]
    )
    for key in ("depth_start_m", "depth_end_m", "tilt_rad", "width_rad", "grid_size"):
        if not np.allclose(panel["geometry"][key], geometry[key], atol=1e-9, rtol=0):
            raise ValueError(f"Annotation/video geometry mismatch: {entry['link_id']} {key}")
    if panel["linked_recording"]["recording_zarr_path"] != entry["video"]:
        raise ValueError("Catalog and annotation manifest links disagree")
    shape = arrays[(entry["video"], entry["frame_path"])]["arrays/shape"]
    grid = make_grid(geometry, cfg["image_size"], shape[1:])
    return points, phase, grid


def reference_indices(entry, phase):
    begin, _, end = phase.get("cycle_video_indices", phase["video_indices"])
    correspondence = {int(v): int(c) for c, v in zip(entry["ci"], entry["vi"]) if begin <= v <= end}
    # 与固定 mask 保持同一套参考，不把端点换回全局最近的另一条轮廓。
    for c, v in zip(phase["contour_indices"], phase["video_indices"]):
        correspondence[v] = c
    for c, v in zip(phase.get("cycle_contour_indices", []), phase.get("cycle_video_indices", [])):
        correspondence[v] = c
    vi = np.array(sorted(correspondence), dtype=np.int64)
    ci = np.array([correspondence[v] for v in vi], dtype=np.int64)
    return ci, vi


def build_sample(entry, arrays, cfg, output):
    raw, size = ROOT / cfg["raw_root"], cfg["image_size"]
    points, phase, grid = phase_inputs(entry, arrays, cfg)
    raw_frames = checked_array(raw, entry["video"], entry["frame_path"], arrays)
    if raw_frames.ndim != 3 or raw_frames.dtype != np.uint8 or len(raw_frames) != len(entry["vt"]):
        raise ValueError(f"Unexpected video layout: {entry['video']}")
    begin, _, end = phase.get("cycle_video_indices", phase["video_indices"])
    images, sector = scan_convert(raw_frames[begin : end + 1], grid)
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
    record_id = f"{entry['exam_id']}_4ch_{entry['video_sha256'][:16]}"
    train_path = f"training/{record_id}.npz"
    train_values = dict(
        images=images[:, None],
        timestamps=entry["vt"][begin : end + 1],
        masks=masks[:, None],
        mask_frame_indices=np.asarray(phase["video_indices"], dtype=np.int64) - begin,
        raw_frame_indices=np.arange(begin, end + 1, dtype=np.int64),
        sector_mask=sector,
        pixel_to_mm=np.asarray(grid["pixel_to_mm"]),
        mm_to_pixel=np.asarray(grid["mm_to_pixel"]),
        raw_shape=np.array(grid["raw_shape"]),
        sector_depth_m=np.array(grid["depth_m"]),
        sector_angles_rad=np.array(grid["angles_rad"]),
    )
    np.savez_compressed(output / train_path, **train_values)
    ci, vi = reference_indices(entry, phase)
    reference_m = points[ci].astype(np.float64)
    # 五层点均保留在独立评估文件中；不把未匹配帧插值为真值。
    cycle_reference = (
        {"phase_frame_indices": np.asarray(phase["cycle_video_indices"], dtype=np.int64) - begin}
        if "cycle_video_indices" in phase
        else {}
    )
    np.savez_compressed(
        output / "evaluation" / f"{record_id}.npz",
        points_px=m_to_pixels(reference_m, grid).astype(np.float32),
        points_mm=reference_m * 1000,
        frame_indices=vi - begin,
        raw_frame_indices=vi,
        contour_indices=ci,
        contour_timestamps=entry["ct"][ci],
        video_timestamps=entry["vt"][vi],
        in_sector=in_sector(reference_m, grid),
        wall_layer=np.arange(points.shape[1]) % 5,
        **cycle_reference,
    )
    public = dict(
        id=record_id,
        exam_id=entry["exam_id"],
        fold=entry["fold"],
        split=entry["split"],
        training_file=train_path,
        num_frames=len(images),
        video_sha256=entry["video_sha256"],
    )
    audit = dict(
        **public,
        annotation_exam_id=entry["annotation_exam_id"],
        link_id=entry["link_id"],
        source=entry["source"],
        video=entry["video"],
        phase=phase,
        grid=grid,
        alignment=entry["alignment"],
        frame_path=entry["frame_path"],
        video_timestamps_path=entry["time_path"],
        contour_path=entry["contour_path"],
        contour_timestamps_path=entry["contour_timestamps_path"],
        annotation_document_id=entry["annotation_document_id"],
        panel_role_id=entry["panel_role_id"],
        reference_contour_indices=ci.tolist(),
        reference_video_indices=vi.tolist(),
        source_attrs_sha256=sha256(raw / entry["source"] / ".zattrs"),
        video_attrs_sha256=sha256(raw / entry["video"] / ".zattrs"),
        selected_contour_outside_sector_fraction=outside,
        mask_area_relative_error=area_error.tolist(),
        coordinate_roundtrip_max_mm=max(px_error, raw_error),
        # 核查时标出两侧壁的人为封口；不提供给训练接口。
        basal_caps_px=selected_px.reshape(len(selected), -1, 5, 2)[:, [0, -1]][:, :, [0, 4]].tolist(),
    )
    return public, audit


def export_phase_indices(output):
    """从冻结核查元数据单独导出时相索引，训练不读取面积曲线或点参考。"""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["schema"] != 2:
        raise ValueError("Phase metadata requires a completed full-cycle cache")
    audits = {r["id"]: r for r in json.loads((output / "audit.json").read_text())["records"]}
    records = []
    for record in manifest["records"]:
        audit = audits[record["id"]]
        if any(audit[k] != record[k] for k in ("training_file", "num_frames", "video_sha256")):
            raise ValueError(f"Phase metadata disagrees with manifest: {record['id']}")
        raw = np.asarray(audit["phase"]["cycle_video_indices"], dtype=np.int64)
        phases = raw - raw[0]
        if phases.shape != (3,) or not (0 < phases[1] < phases[2] == record["num_frames"] - 1):
            raise ValueError(f"Invalid full-cycle phase metadata: {record['id']}")
        records.append(dict(id=record["id"], phase_frame_indices=phases.tolist()))
    result = dict(
        schema=1,
        manifest_sha256=sha256(output / "manifest.json"),
        audit_sha256=sha256(output / "audit.json"),
        records=records,
    )
    destination = output / "phase_indices.json"
    if destination.exists() and json.loads(destination.read_text()) != result:
        raise ValueError("Existing phase metadata disagrees with its frozen sources")
    if not destination.exists():
        write_json(destination, result)
    return destination


def verify_cohort(records, audits, protocol, cycle):
    """逐条核对本项目划分、参考帧和时相，不用总数代替视频身份。"""
    expected = protocol["records"]
    if [r["id"] for r in records] != [r["id"] for r in expected] or len(audits) != len(expected):
        raise ValueError("EchoXFlow cohort differs from the frozen comparison list")
    keys = ("id", "exam_id", "fold", "split", "video_sha256")
    paths = (
        "source",
        "video",
        "link_id",
        "contour_path",
        "contour_timestamps_path",
        "frame_path",
        "video_timestamps_path",
        "source_attrs_sha256",
        "video_attrs_sha256",
    )
    for record, audit, fixed in zip(records, audits, expected, strict=True):
        if any(record[k] != fixed[k] for k in keys) or any(audit[k] != fixed[k] for k in keys + paths):
            raise ValueError(f"EchoXFlow source or split changed: {record['id']}")
        if cycle:
            for key in ("video_indices", "contour_indices"):
                if (
                    audit["phase"]["cycle_" + key] != fixed["phase"]["cycle_" + key]
                    or audit["reference_" + key] != fixed["reference_" + key]
                ):
                    raise ValueError(f"Cycle correspondence changed: {record['id']} {key}")


def _verify_cache(output, fingerprint, protocol):
    manifest = output / "manifest.json"
    metadata = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if metadata.get("fingerprint") != fingerprint or not metadata.get("records"):
        raise ValueError(f"Incomplete or incompatible cache at {output}. Choose another --output.")
    for row in metadata["records"]:
        for path in (output / row["training_file"], output / "evaluation" / f"{row['id']}.npz"):
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Incomplete EchoXFlow cache: missing or empty {path}")
    audits = json.loads((output / "audit.json").read_bytes())["records"]
    verify_cohort(metadata["records"], audits, protocol, metadata["schema"] == 2)
    if metadata["schema"] == 2:
        export_phase_indices(output)


def prepare_echoxflow(config_path, output_dir=None):
    cfg = json.loads(config_path.read_text())
    if output_dir is not None:
        cfg["output_dir"] = str(output_dir)
    legacy = (
        cfg["phase_method"] == "median3_cavity_area_preceding_max"
        and cfg["mask_selection"] == "ED_timestamp_midpoint_ES"
    )
    cycle = cfg["phase_method"] == "median3_area_peaks_consecutive_QRS" and cfg["mask_selection"] in (
        "ED_ES_ED2",
        "ED_systolemid_ES",
        "ED_ES_diastolemid",
        "ED_systolemid_ES_diastolemid_ED2",
    )
    if cfg["view"] != "4ch" or cfg["image_size"] != 448 or not (legacy or cycle):
        raise ValueError("Unsupported configuration for the fixed A4C sparse-mask protocol")
    expected_masks = 5 if cfg["mask_selection"] == "ED_systolemid_ES_diastolemid_ED2" else 3
    if cfg.get("mask_count", 3) != expected_masks:
        raise ValueError("Configured mask count disagrees with the fixed selection policy")
    schema = 2 if cycle else SCHEMA
    output = (ROOT / cfg["output_dir"]).resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError("Derived output must be inside MaskEcho")
    protocol = json.loads(PROTOCOL.read_bytes())
    source_files = {f: sha256(ROOT / cfg["raw_root"] / f) for f in SOURCE_FILES}
    if (
        cfg["data_revision"] != protocol["data_revision"]
        or cfg["folds"] != protocol["folds"]
        or source_files != protocol["source_files_sha256"]
    ):
        raise ValueError("EchoXFlow release, folds or view metadata differs from the frozen cohort")
    provenance = dict(
        schema=schema,
        config=cfg,
        source_files=source_files,
        protocol_sha256=sha256(PROTOCOL),
        split_ids_sha256=protocol["split_ids_sha256"],
        code_files=module_hashes(
            prepare_echoxflow, select_cycle_phases, make_grid, SparseMaskDataset, write_json
        ),
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "zarr", "pillow", "matplotlib")
        },
    )
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    if output.exists():
        _verify_cache(output, fingerprint, protocol)
        from maskecho.data.preview import render_previews

        render_previews(output, cfg["preview"])
        print(f"Using matching completed cache: {output}", flush=True)
        return
    output.mkdir(parents=True)
    for directory in ("training", "evaluation"):
        (output / directory).mkdir()
    entries, exclusions, arrays = index_sources(cfg)
    if legacy:
        included = {r["link_id"] for r in protocol["records"]}
        entries = [r for r in entries if r["link_id"] in included]
    print(f"Resolved unique A4C videos: {len(entries)}; excluded links: {len(exclusions)}", flush=True)
    records, audits = [], []
    for i, entry in enumerate(entries):
        try:
            public, audit = build_sample(entry, arrays, cfg, output)
        except InvalidSample as exc:
            exclusions.append(
                dict(
                    link_id=entry["link_id"],
                    exam_id=entry["exam_id"],
                    split=entry["split"],
                    source=entry["source"],
                    video=entry["video"],
                    reason=str(exc),
                    **({"phase_evidence": exc.evidence} if exc.evidence is not None else {}),
                )
            )
        else:
            records.append(public)
            audits.append(audit)
        if (i + 1) % 20 == 0 or i + 1 == len(entries):
            print(f"Prepared {i + 1}/{len(entries)} videos; valid samples: {len(records)}", flush=True)
    counts = dict(Counter(r["split"] for r in records))
    if not records:
        write_json(output / "audit.json", dict(records=[], exclusions=exclusions))
        raise ValueError("No valid sparse-mask samples; inspect audit.json")
    write_json(
        output / "audit.json",
        dict(
            records=audits,
            exclusions=exclusions,
            flags_by_split={
                s: dict(Counter(f for a in audits if a["split"] == s for f in a["phase"]["flags"]))
                for s in cfg["folds"]
            },
        ),
    )
    verify_cohort(records, audits, protocol, cycle)
    # manifest 标记图像/mask 缓存完整；独立时相索引随后导出，训练不读取 audit.json。

    write_json(
        output / "manifest.json",
        dict(
            schema=schema,
            fingerprint=fingerprint,
            provenance=provenance,
            python=platform.python_version(),
            command=sys.argv,
            records=records,
            counts=counts,
            exclusions_by_reason=dict(Counter(r["reason"] for r in exclusions)),
            training_fields=sorted(TRAINING_FIELDS),
        ),
    )
    if cycle:
        export_phase_indices(output)
    from maskecho.data.preview import render_previews

    render_previews(output, cfg["preview"])
    print(
        json.dumps(
            dict(output=str(output), samples=counts, exclusions=Counter(r["reason"] for r in exclusions)),
            ensure_ascii=False,
        ),
        flush=True,
    )
