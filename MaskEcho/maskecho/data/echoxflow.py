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

from maskecho.data.datasets import TRAINING_FIELDS, SparseMaskDataset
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
        contour_path = f"data/{cfg['view']}_contour"
        if (source, contour_path) not in arrays or not arrays[(source, contour_path)]["arrays/shape"][0]:
            exclusions.append(dict(**identity, reason="empty_contour"))
            continue
        time_path = link["recording_links/linked_timestamps_array_path"]
        ct = checked_array(raw, source, f"timestamps/{cfg['view']}_contour", arrays)
        vt = checked_array(raw, video, time_path, arrays)
        try:
            ci, vi, alignment = align_times(ct, vt, cfg)
        except InvalidSample as exc:
            exclusions.append(dict(**identity, reason=str(exc)))
            continue
        grouped[digest].append(
            dict(
                **identity,
                exam_id=exam,
                annotation_exam_id=annotation_exam,
                fold=fold,
                split=partition[fold],
                video_sha256=digest,
                frame_path=frame_path,
                time_path=time_path,
                contour_path=contour_path,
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


def build_sample(entry, arrays, cfg, output):
    raw, size = Path(cfg["raw_root"]), cfg["image_size"]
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
        vm.get("ecg", {}).get("qrs_trigger_times", []),
        cfg,
    )
    raw_frames = checked_array(raw, entry["video"], entry["frame_path"], arrays)
    if raw_frames.ndim != 3 or raw_frames.dtype != np.uint8 or len(raw_frames) != len(entry["vt"]):
        raise ValueError(f"Unexpected video layout: {entry['video']}")
    geometry = vm["metadata"]["bmode_geometry"]
    panel = next(
        p for p in source_attrs["recording_manifest"]["linked_panels"] if p["semantic_id"] == cfg["view"]
    )
    for key in ("depth_start_m", "depth_end_m", "tilt_rad", "width_rad", "grid_size"):
        if not np.allclose(panel["geometry"][key], geometry[key], atol=1e-9, rtol=0):
            raise ValueError(f"Annotation/video geometry mismatch: {entry['link_id']} {key}")
    if panel["linked_recording"]["recording_zarr_path"] != entry["video"]:
        raise ValueError("Catalog and annotation manifest links disagree")
    grid = make_grid(geometry, size, raw_frames.shape[1:])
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


def _verify_cache(output, fingerprint):
    manifest = output / "manifest.json"
    metadata = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if metadata.get("fingerprint") != fingerprint or not metadata.get("records"):
        raise ValueError(f"Incomplete or incompatible cache at {output}. Choose another --output.")
    for row in metadata["records"]:
        for path in (output / row["training_file"], output / "evaluation" / f"{row['id']}.npz"):
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Incomplete EchoXFlow cache: missing or empty {path}")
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
    provenance = dict(
        schema=schema,
        config=cfg,
        source_files={f: sha256(Path(cfg["raw_root"]) / f) for f in ("croissant.json", "splits.csv")},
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
        _verify_cache(output, fingerprint)
        from maskecho.data.preview import render_previews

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
