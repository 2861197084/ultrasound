"""全来源 A4C 的真实帧及稀疏区域/开放轮廓缓存，不保存网格点或对应轨迹。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from xml.etree import ElementTree

import av
import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.io import loadmat

from .prepare_pretraining import (POLICY, choose_frames, echonet_contour,
    image_sector, sha256, square_stack, write_sample)
from .pretraining_data import resize_planes

V2_POLICY = dict(POLICY, masks_per_video="all_usable_selected_frames_2_to_16",
    frame_selection="annotated_frames_first_then_uniform_real_frames; endpoints_annotated",
    source_splits="all_original_splits_used_for_pretraining; original_split_preserved",
    fixed_two_endpoint_sources=["echonet_dynamic", "camus", "synthetic_camus"],
    contour_semantics="open_endocardial_path; no_region_truth; exterior_16px_texture_band_no_base_cap")
BASE_SOURCES = frozenset(("echonet_dynamic", "camus", "cardiacudc", "synthetic_camus", "segrwma"))


def annotated_selection(available, max_frames=16):
    """优先标注真实帧，超预算均匀选标注；余量在两端之间补真实帧。"""
    available = np.unique(np.asarray(available, np.int64))
    if len(available) < 2:
        raise ValueError("At least two distinct usable annotations are required")
    if len(available) > max_frames:
        available = available[np.rint(np.linspace(0, len(available)-1, max_frames)).astype(int)]
    capacity = min(max_frames, int(available[-1]-available[0]+1))
    selected = set(available.tolist())
    for frame in np.rint(np.linspace(available[0], available[-1], capacity)).astype(int):
        if len(selected) < capacity:
            selected.add(int(frame))
    for frame in range(int(available[0]), int(available[-1])+1):
        if len(selected) == capacity:
            break
        selected.add(frame)
    indices = np.array(sorted(selected), np.int64)
    return indices, np.searchsorted(indices, available)


def reused_record(record, reuse_root, output, original_split):
    result = dict(record, split="train", original_split=record.get("original_split", original_split),
                  sampling_group=record.get("sampling_group", record["id"]))
    result["training_file"] = os.path.relpath(reuse_root/record["training_file"], output)
    result["cache_reused_from"] = os.path.relpath(reuse_root/"manifest.json", output)
    if sha256(output/result["training_file"]) != result["sha256"]:
        raise ValueError(f"Reused cache checksum mismatch: {record['id']}")
    return result


def prepare_echonet(args, previous):
    raw, output = args.raw, args.output
    archive = raw/"EchoNet-Dynamic.zip"
    old_source = previous["sources"]["echonet_dynamic"]
    if sha256(archive) != old_source["sha256"]:
        raise ValueError("EchoNet archive differs from the verified v1 source")
    reuse = {r["id"]: r for r in previous["records"] if r["dataset_id"] == "echonet_dynamic"}
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        table = list(csv.DictReader(io.StringIO(source.read(next(n for n in names if n.endswith("FileList.csv"))).decode())))
        traces = {}
        for row in csv.DictReader(io.StringIO(source.read(next(n for n in names if n.endswith("VolumeTracings.csv"))).decode())):
            traces.setdefault(Path(row["FileName"]).stem, {}).setdefault(int(row["Frame"]), []).append(
                [float(row[key]) for key in ("X1", "Y1", "X2", "Y2")])
        videos = {Path(n).stem: n for n in names if n.endswith(".avi")}
    audit = {r["id"]: dict(r) for r in old_source["audit"]}
    groups = {}
    for r in audit.values():
        groups.setdefault(r["decoded_sha256"], []).append(r["id"])
    duplicates = {name: min(group) for group in groups.values() for name in group if name != min(group)}

    def process(row):
        name = Path(row["FileName"]).stem
        rid = f"echonet_{name}"
        original_split = row["Split"].lower().replace("val", "validation")
        base = dict(id=rid, exam_id=rid, sampling_group=rid, dataset_id="echonet_dynamic",
            split="train", original_split=original_split, mask_semantics="lv_cavity", raw_file=videos[name],
            raw_sha256=audit[rid]["raw_sha256"], decoded_sha256=audit[rid]["decoded_sha256"],
            raw_frames=int(row["NumberOfFrames"]), fps=float(row["FPS"]))
        if rid in duplicates:
            return None, dict(base, excluded_reason="duplicate_decoded_video", duplicate_of=duplicates[rid])
        if rid in reuse:
            result = reused_record(reuse[rid], args.reuse_root, output, original_split)
            return result, dict(base, excluded_reason=None)
        annotations = traces.get(name, {})
        if len(annotations) != 2:
            return None, dict(base, excluded_reason="missing_two_distinct_traced_frames")
        frames = sorted(annotations)
        indices = choose_frames(*frames)
        selected = []
        with zipfile.ZipFile(archive) as source:
            payload = source.read(videos[name])
        if hashlib.sha256(payload).hexdigest() != base["raw_sha256"]:
            raise ValueError(f"EchoNet video bytes changed: {rid}")
        with av.open(io.BytesIO(payload)) as container:
            for count, frame in enumerate(container.decode(video=0)):
                if count in indices:
                    selected.append(frame.to_ndarray(format="gray"))
        if count+1 != base["raw_frames"] or len(selected) != len(indices):
            raise ValueError(f"EchoNet frame count mismatch: {rid}")
        masks, valid = zip(*(echonet_contour(annotations[f], selected[0].shape) for f in frames))
        if any(m.sum() < 20 for m in masks):
            return None, dict(base, excluded_reason="degenerate_cavity_mask")
        result = write_sample(output, base, np.stack(selected), np.stack(masks), indices,
                              base["fps"], np.stack(valid))
        return result, dict(base, excluded_reason=None)

    records, rows = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (record, row) in enumerate(pool.map(process, table)):
            rows.append(row)
            if record is not None:
                records.append(record)
            if (i+1) % 250 == 0:
                print(f"EchoNet {i+1}/{len(table)}, accepted before coverage {len(records)}", flush=True)
    return records, dict(raw_archive=str(archive.resolve()), sha256=old_source["sha256"],
        official_counts=old_source["official_counts"], audit=rows,
        trace_ids_absent_from_filelist=old_source["trace_ids_absent_from_filelist"],
        license="EchoNet-Dynamic Research Use Agreement; original archive retained")


def prepare_camus(args, previous):
    import pyarrow.parquet as pq
    raw, output = args.raw, args.output
    catalog = json.loads((raw/"source_catalog.json").read_text())
    isolation = json.loads((args.reuse_root/"source_isolation.json").read_text())
    if isolation["camus_catalog_sha256"] != sha256(raw/"source_catalog.json"):
        raise ValueError("CAMUS source mapping belongs to another catalog")
    groups = {s: set((raw/f"subgroup_{f}.txt").read_text().split()) for s, f in
              (("train", "training"), ("validation", "validation"), ("test", "testing"))}
    original_split = {name: s for s, names in groups.items() for name in names}
    if len(original_split) != sum(map(len, groups.values())) or len(original_split) != 500:
        raise ValueError("CAMUS original patient splits overlap or are incomplete")
    ages = [int(dict(line.split(":", 1) for line in p["info"].splitlines())["Age"]) for p in catalog["patients"]]
    if min(ages) < 18:
        raise ValueError("CAMUS adult-only protocol contains a patient younger than 18")
    mirror = raw/"mirror"
    source = json.loads((mirror/"source.json").read_text())
    verified = isolation["camus_mirror_verification"]
    if source["revision"] != verified["revision"] or sha256(mirror/"manifest.csv") != verified["source_manifest_sha256"]:
        raise ValueError("CAMUS mirror provenance changed")
    for item in source["files"]:
        path = mirror/item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["lfs"]["oid"]:
            raise ValueError(f"CAMUS parquet checksum mismatch: {path}")
    original_files = {Path(r["relative_path"]).name: r for r in csv.DictReader((mirror/"manifest.csv").open())}
    reuse = {r["source_patient"]: r for r in previous["records"] if r["dataset_id"] == "camus"}
    source_mapping = {p["camus_id"]: p["ted_id"] for p in isolation["pairs"]}

    def decode(row, key):
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            values = np.asarray(image)
        if values.dtype != np.uint8 or values.shape != (row["height"], row["width"]):
            raise ValueError(f"Invalid CAMUS PNG layout: {row['patient_id']}")
        return values.T.copy()

    endpoints = {}
    for path in sorted((mirror/"ed_es").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["view"] != "4CH":
                    continue
                name, phase = row["patient_id"], row["phase"]
                if (not row["gt_manual"] or row["source"] != "endpoint" or not row["cfg_phase_reliable"]
                        or phase not in ("ED", "ES") or original_split.get(name) != row["split"]
                        or phase in endpoints.get(name, {})):
                    raise ValueError(f"CAMUS endpoint is not a verified manual annotation: {name}")
                image, mask = decode(row, "image"), decode(row, "mask")
                if phase == "ED":
                    official = raw/name/f"{name}_4CH_ED.nii.gz"
                    if sha256(official) != original_files[official.name]["sha256"] or not np.array_equal(np.asarray(nib.load(official).dataobj).T, image):
                        raise ValueError(f"CAMUS mirror differs from original ED: {name}")
                endpoints.setdefault(name, {})[phase] = (row, image, mask)
    if len(endpoints) != 500 or any(set(v) != {"ED", "ES"} for v in endpoints.values()):
        raise ValueError("All 500 CAMUS manual endpoint pairs are required")
    cines = {name: {} for name in groups["train"] if name not in reuse}
    for path in sorted((mirror/"half_sequence").glob("train-*.parquet")):
        columns = [n for n in pq.ParquetFile(path).schema_arrow.names if n != "mask"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                name = row["patient_id"]
                if name not in cines or row["view"] != "4CH" or row["source"] != "half_sequence":
                    continue
                if row["gt_manual"] or row["source"] != "half_sequence" or row["split"] != "train":
                    raise ValueError(f"Invalid CAMUS cine metadata: {name}")
                cines[name][row["frame_index"]] = row

    def process(patient):
        name = patient["name"]
        info = dict(line.split(":", 1) for line in patient["info"].splitlines())
        extras = dict(original_split=original_split[name], source_synthetic_patient=source_mapping.get(name),
                      available_image_frames="full_ED_ES_cine" if name in groups["train"] else "manual_ED_ES_endpoints_only")
        if name in reuse:
            record = reused_record(reuse[name], args.reuse_root, output, original_split[name])
            return dict(record, **extras), dict(id=record["id"], **extras, excluded_reason=None)
        ed, es = int(info["ED"])-1, int(info["ES"])-1
        phases = ("ED", "ES") if ed < es else ("ES", "ED")
        indices = choose_frames(min(ed, es), max(ed, es)) if name in cines else np.array(sorted((ed, es)), np.int64)
        masks = np.stack([endpoints[name][phase][2] == 2 for phase in phases])
        if name in cines:
            rows = cines[name]
            if sorted(rows) != list(range(int(info["NbFrame"]))):
                raise ValueError(f"Incomplete CAMUS real cine: {name}")
            values = np.stack([decode(rows[i], "image") for i in range(len(rows))])
            for phase, frame in zip(phases, indices[[0, -1]]):
                if not np.array_equal(values[frame], endpoints[name][phase][1]):
                    raise ValueError(f"CAMUS endpoint/cine pixel mismatch: {name}")
            selected = values[indices]
        else:
            values = selected = np.stack([endpoints[name][phase][1] for phase in phases])
        row = endpoints[name][phases[0]][0]
        record = dict(id=f"camus_{name}", exam_id=f"camus_{name}", sampling_group=f"camus_{name}",
            dataset_id="camus", split="train", mask_semantics="myocardium", source_patient=name,
            source_folder_id=patient["id"], phase_order=list(phases), source_nifti_manifest={kind:
            original_files[f"{name}_4CH_{kind}.nii.gz"] for kind in ("half_sequence", "ED", "ES", "ED_gt", "ES_gt")},
            original_shape=list(values.shape), pixel_spacing_mm=[row["spacing_x"], row["spacing_y"]],
            display_transform="transpose original NIfTI x/y for both image and mask",
            decoded_sha256=hashlib.sha256(values.tobytes()).hexdigest(), **extras)
        record = write_sample(output, record, square_stack(selected), square_stack(masks, nearest=True),
            indices, float(info["FrameRate"]), np.zeros((2, 448, 448), bool))
        return record, dict(id=record["id"], **extras, excluded_reason=None)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, catalog["patients"]))
    return [r for r, _ in results], dict(catalog_sha256=sha256(raw/"source_catalog.json"),
        source_mapping_file=os.path.relpath(args.reuse_root/"source_isolation.json", output),
        source_mapping_sha256=sha256(args.reuse_root/"source_isolation.json"),
        source_mapping_policy="CAMUS/Synthetic relationship retained; neither source is excluded",
        official_counts={k: len(v) for k, v in groups.items()}, adult_age_range=[min(ages), max(ages)], available_cine_cases=400,
        available_endpoint_only_cases=100, mirror_revision=source["revision"],
        official_ed_pixel_and_source_sha256_verified=500, audit=[r for _, r in results],
        label_selection="Only manual ED/ES myocardium=2; interpolated cine masks are never read",
        license_file=str((raw/"LICENSE_TERMS.md").resolve()), license_sha256=sha256(raw/"LICENSE_TERMS.md"))


def prepare_cardiac(args, previous):
    raw, output = args.raw, args.output
    paths = sorted((raw/"cardiacUDC_dataset").rglob("*_image.nii.gz"))
    old = previous["sources"]["cardiacudc"]
    known = {r["raw_file"]: r for r in old["audit"]}
    # 全帧标注目录与其它目录中的相同影像保留全帧版本；旧核查提供逐像素组织区证据。
    aliases = {r["duplicate"]: r["heldout"] for r in old["dense_duplicates"]}
    full_groups = {}
    for r in old["audit"]:
        full_groups.setdefault(r["decoded_sha256"], []).append(r["id"])
    for group in full_groups.values():
        canonical = min(group, key=lambda rid: ("label_all_frame" not in rid, rid))
        aliases.update({rid: canonical for rid in group if rid != canonical})

    def process(path):
        previous_record = known[str(path.relative_to(raw))]
        rid = previous_record["id"]
        record = {k: v for k, v in previous_record.items() if k not in ("split", "excluded_reason", "training_file", "sha256",
            "frames", "annotated_frames", "masks", "mask_sector_coverage", "native_cache_shape", "duplicate_of")}
        record.update(split="train", original_split="not_released", sampling_group=rid)
        if rid in aliases:
            return None, dict(record, excluded_reason="duplicate_video", duplicate_of=aliases[rid])
        if sha256(path) != record["raw_sha256"]:
            raise ValueError(f"CardiacUDC original video changed: {rid}")
        label_path = raw/record["raw_mask_file"]
        if not label_path.exists():
            return None, dict(record, excluded_reason="missing_mask_file")
        try:
            image_obj, label_obj = nib.load(path), nib.load(label_path)
            images, labels = np.asarray(image_obj.dataobj), np.asarray(label_obj.dataobj)
        except (OSError, ValueError, EOFError) as error:
            return None, dict(record, excluded_reason="unreadable_mask_file", read_error=str(error))
        if images.shape != labels.shape or not np.allclose(image_obj.affine, label_obj.affine):
            return None, dict(record, excluded_reason="mask_image_geometry_mismatch")
        candidates, rejected = [], []
        frames = images.transpose(2, 1, 0)[:, ::-1, ::-1]
        candidate_masks = {}
        for frame in np.flatnonzero(np.any(labels == 1, axis=(0, 1))):
            mask = binary_fill_holes(labels[..., frame] == 1).T[::-1, ::-1]
            if mask.sum() < 400 or distance_transform_edt(mask).max() < 3:
                rejected.append(dict(frame=int(frame), reason="degenerate_lv_mask"))
            else:
                candidate_masks[int(frame)] = mask
        if len(candidate_masks) < 2:
            return None, dict(record, excluded_reason="fewer_than_two_usable_lv_masks", rejected_annotations=rejected)
        # 覆盖规则在与训练相同的方形448网格上，检查全部可用标注再选帧。
        all_indices = sorted(candidate_masks)
        initial, _ = annotated_selection(all_indices)
        sector = image_sector(square_stack(frames[initial])[:, None])
        for frame, mask in candidate_masks.items():
            m = square_stack(mask, nearest=True)
            coverage = float((m & sector).sum()/m.sum())
            if coverage >= .95:
                candidates.append(frame)
            else:
                rejected.append(dict(frame=frame, reason="insufficient_image_support", coverage=coverage))
        if len(candidates) < 2:
            return None, dict(record, excluded_reason="fewer_than_two_supported_lv_masks", rejected_annotations=rejected)
        indices, positions = annotated_selection(candidates)
        chosen = indices[positions]
        masks = square_stack(np.stack([candidate_masks[int(f)] for f in chosen]), nearest=True)
        record.update(raw_mask_sha256=sha256(label_path), available_lv_mask_frames=candidates,
                      rejected_annotations=rejected)
        result = write_sample(output, record, square_stack(frames[indices]), masks, indices, 1.,
            np.zeros((len(masks), 448, 448), bool), sector=sector, mask_frame_indices=positions)
        return result, dict(id=rid, original_split="not_released", excluded_reason=None,
                            rejected_annotations=rejected, available_annotation_count=len(candidates))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, entry in enumerate(pool.map(process, paths)):
            results.append(entry)
            if (i+1) % 30 == 0:
                print(f"CardiacUDC {i+1}/{len(paths)}", flush=True)
    return [r for r, _ in results if r is not None], dict(raw_metadata_sha256=sha256(raw/"source_metadata.json"),
        raw_records=len(paths), audit=[a for _, a in results], dense_duplicates=old["dense_duplicates"],
        label_definition=old["label_definition"], label_budget="all selected usable real LV masks; maximum 16 frames",
        split_rule="all released records; no custom patient holdout", license="CC BY-NC 4.0",
        archive_sha256=old["archive_sha256"])


def prepare_synthetic(args, previous):
    from .synthetic_camus import SyntheticCAMUSDataset
    from .geometry import wall_mask
    isolation = json.loads((args.reuse_root/"source_isolation.json").read_text())
    mapping = {p["ted_id"]: p for p in isolation["pairs"]}
    camus_splits = {name: split for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing"))
                    for name in (args.raw.parent/"camus"/f"subgroup_{filename}.txt").read_text().split()}
    datasets = {v: SyntheticCAMUSDataset(args.raw, variant=v) for v in ("clean", "artifact")}
    if len(mapping) != 98 or any(len(d) != 98 for d in datasets.values()):
        raise ValueError("SyntheticCAMUS requires all 98 mapped cases in both variants")
    jobs = [(v, i) for i in range(98) for v in datasets]

    def process(job):
        variant, i = job
        data = datasets[variant][i]
        name = data["id"]
        indices = choose_frames(0, data["es_index"])
        # 原网格是五个连续的36点层；只栅格化两个端点，随即丢弃全部点坐标。
        masks = np.stack([wall_mask(data["points_px"][frame].reshape(5, 36, 2).transpose(1, 0, 2).reshape(-1, 2),
                         448, np.ones((448, 448), bool)) for frame in indices[[0, -1]]])
        record = dict(id=f"synthetic_camus_{name}_{variant}", exam_id=f"synthetic_camus_{name}",
            sampling_group=f"synthetic_camus_{name}", variant=variant, dataset_id="synthetic_camus", split="train",
            original_split="not_released", source_camus_patient=mapping[name]["camus_id"],
            source_camus_original_split=camus_splits[mapping[name]["camus_id"]], mask_semantics="myocardium",
            raw_file=datasets[variant].records[i]["name"], raw_sha256=data["preprocessing"]["source_sha256"],
            decoded_sha256=hashlib.sha256(data["images"].tobytes()).hexdigest(),
            preprocessing=dict(data["preprocessing"], time_axis="native_frame_index_unknown_fps"),
            time_basis="native_frame_index_unknown_fps", phase_order=["ED", "ES"],
            endpoint_mask_origin="rasterized_ED_ES_mesh_layers; intermediate_mesh_and_correspondence_discarded")
        # 原Cartesian有效域保留；灰阶非零扇区规则仍适用于实际图像覆盖。
        sector = image_sector(data["images"][indices]) & data["sector_mask"]
        result = write_sample(args.output, record, data["images"][indices], masks, indices, 1.,
            np.zeros((2, 448, 448), bool), sector=sector)
        return result

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, record in enumerate(pool.map(process, jobs)):
            records.append(record)
            if (i+1) % 20 == 0:
                print(f"SyntheticCAMUS {i+1}/{len(jobs)}", flush=True)
    return records, dict(raw_manifest_sha256=sha256(args.raw/"manifest.json"), cases=98, variants=["clean", "artifact"],
        source_mapping_file=os.path.relpath(args.reuse_root/"source_isolation.json", args.output),
        source_mapping_sha256=sha256(args.reuse_root/"source_isolation.json"),
        license="Original Human Heart Project database terms; source_items.json and raw MAT files retained",
        audit=[dict(id=r["id"], excluded_reason=None) for r in records])


def prepare_segrwma(args, previous):
    from .observations import open_contour_path
    raw_manifest = json.loads((args.raw/"manifest.json").read_text())
    if not raw_manifest["complete"] or len(raw_manifest["sequences"]) != 187:
        raise ValueError("SegRWMA requires all 187 verified A4C pairs")
    file_hashes = {f["path"]: f["sha256"] for f in raw_manifest["files"]}
    grouped, audit = {}, []
    for row in raw_manifest["sequences"]:
        if row["image_equals_label"] or row["image_issue"]:
            audit.append(dict(id=row["id"], excluded_reason="image_equals_label_binary_volume"))
        else:
            grouped.setdefault(row["decoded_sha256"], []).append(row)

    def process(members):
        members = sorted(members, key=lambda r: r["id"])
        first = members[0]
        image_path = args.raw/first["image"]
        if sha256(image_path) != file_hashes[first["image"]]:
            raise ValueError(f"SegRWMA image bytes changed: {first['id']}")
        volume = np.asarray(nib.load(image_path).dataobj)
        images = volume.transpose(2, 1, 0)[:, ::-1, ::-1]
        candidates, origins, rejected = {}, {}, []
        for member in members:
            label_path = args.raw/member["label"]
            if sha256(label_path) != file_hashes[member["label"]]:
                raise ValueError(f"SegRWMA annotation bytes changed: {member['id']}")
            labels = np.asarray(nib.load(label_path).dataobj)
            for info in member["mask_frames"]:
                frame = info["frame"]
                if info["pixels"] < 50:
                    rejected.append(dict(source_id=member["id"], frame=frame, reason="marker_only_area_lt_50"))
                    continue
                if frame in candidates:
                    continue
                candidates[frame] = labels[..., frame].T[::-1, ::-1] > 0
                origins[frame] = member["id"]
        if len(candidates) < 2:
            return None, dict(id=first["id"], duplicate_members=[m["id"] for m in members],
                excluded_reason="fewer_than_two_usable_contours", rejected_annotations=rejected)
        initial, _ = annotated_selection(sorted(candidates))
        sector = image_sector(square_stack(images[initial])[:, None])
        usable = {}
        for frame, mask in sorted(candidates.items()):
            resized = square_stack(mask, nearest=True)
            coverage = float((resized & sector).sum()/resized.sum())
            if coverage < .95:
                rejected.append(dict(source_id=origins[frame], frame=frame, reason="insufficient_image_support", coverage=coverage))
                continue
            try:
                open_contour_path(resized)
            except ValueError as error:
                rejected.append(dict(source_id=origins[frame], frame=frame, reason="invalid_open_contour", detail=str(error)))
                continue
            usable[frame] = resized
        base = dict(id=first["id"], exam_id=first["id"], sampling_group=first["id"], dataset_id="segrwma",
            split="train", original_split="not_released", source_patient=first["subject"],
            mask_semantics="lv_endocardial_contour", decoded_sha256=first["decoded_sha256"],
            raw_file=first["image"], raw_sha256=file_hashes[first["image"]],
            raw_mask_files={m["label"]: file_hashes[m["label"]] for m in members},
            duplicate_members=[m["id"] for m in members], duplicate_annotation_rule="first_source_id_for_shared_frame; keep_other_unique_frame_annotations",
            available_annotation_frames=sorted(usable), annotation_sources={str(f): origins[f] for f in usable},
            rejected_annotations=rejected, display_transform=first["display_transform"],
            time_basis="native_frame_index_unknown_fps")
        if len(usable) < 2:
            return None, dict(base, excluded_reason="fewer_than_two_usable_contours")
        indices, positions = annotated_selection(sorted(usable))
        masks = np.stack([usable[int(frame)] for frame in indices[positions]])
        result = write_sample(args.output, base, square_stack(images[indices]), masks, indices, 1.,
            masks, sector=sector, mask_frame_indices=positions)
        return result, dict(id=first["id"], duplicate_members=base["duplicate_members"],
            rejected_annotations=rejected, available_annotation_count=len(usable), excluded_reason=None)

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (record, row) in enumerate(pool.map(process, grouped.values())):
            audit.append(row)
            if record is not None:
                records.append(record)
            if (i+1) % 30 == 0:
                print(f"SegRWMA {i+1}/{len(grouped)}", flush=True)
    return records, dict(raw_manifest_sha256=sha256(args.raw/"manifest.json"), raw_pairs=187,
        nonbinary_records=183, independent_videos=len(grouped), duplicate_decoded_videos=raw_manifest["validation"]["duplicate_decoded_videos"],
        annotation_semantics="open_lv_endocardial_contour", marker_only_frames=17, audit=audit,
        source_metadata_sha256=sha256(args.raw/"source_metadata.json"),
        license=json.loads((args.raw/"source_metadata.json").read_text())["licenseName"])


def hmcqu_metadata(payload):
    """读取发布物 A4C.xlsx 的病例、六段 MI 标签和标注周期。"""
    namespace = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(payload)) as book:
        shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(node.itertext()) for node in shared.findall("s:si", namespace)]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for row in sheet.findall("s:sheetData/s:row", namespace):
        values = {}
        for cell in row.findall("s:c", namespace):
            value = cell.find("s:v", namespace)
            if value is not None and value.text is not None:
                text = strings[int(value.text)] if cell.get("t") == "s" else value.text
                values["".join(c for c in cell.get("r") if c.isalpha())] = text
        cells[int(row.get("r"))] = values
    segments = [cells[2][column] for column in "BCDEFG"]
    if segments != ["SEG3", "SEG9", "SEG14", "SEG16", "SEG12", "SEG6"]:
        raise ValueError("HMC-QU A4C segment columns differ from the verified release")
    records = {}
    for row_number, row in cells.items():
        if row_number < 3 or not row.get("A"):
            continue
        name = row["A"]
        if name in records or not name.startswith("ES") or row.get("J") not in ("ü", "û"):
            raise ValueError(f"Invalid or duplicate HMC-QU A4C metadata row: {row_number}")
        labels = {segment: row[column] for segment, column in zip(segments, "BCDEFG")}
        if not set(labels.values()) <= {"MI", "non-MI"}:
            raise ValueError(f"Unknown HMC-QU MI segment label: {name}")
        reference, end = (int(row[key]) if row.get(key) else None for key in ("H", "I"))
        available = row["J"] == "ü"
        if available and (reference is None or end is None or not 1 <= reference < end):
            raise ValueError(f"Invalid HMC-QU annotated cardiac-cycle interval: {name}")
        records[name] = dict(source_spreadsheet_row=row_number, mi_segment_labels=labels,
            reference_frame_1based=reference, end_of_cycle_1based=end, mask_available=available)
    return records


def prepare_hmcqu(args, previous):
    archive = args.raw/"HMC-QU Dataset-Kaggle v1.0.zip"
    with zipfile.ZipFile(archive) as source:
        names = [name for name in source.namelist() if "__MACOSX" not in Path(name).parts]
        videos = [name for name in names if Path(name).suffix.lower() == ".avi"]
        a4c = [name for name in videos if Path(name).parent.name == "A4C"]
        video_names = {Path(name).stem: name for name in a4c}
        mask_files = [name for name in names if Path(name).parent.name == "LV Ground-truth Segmentation Masks"
                      and Path(name).suffix.lower() == ".mat"]
        mask_names = {Path(name).stem.removeprefix("Mask_"): name for name in mask_files}
        tables = [name for name in names if Path(name).name == "A4C.xlsx"]
        if len(tables) != 1:
            raise ValueError("HMC-QU archive must contain exactly one A4C.xlsx")
        table_payload = source.read(tables[0])
    table = hmcqu_metadata(table_payload)
    available = {name for name, row in table.items() if row["mask_available"]}
    if (len(videos) != 322 or len(a4c) != 162 or len(video_names) != 162 or set(table) != set(video_names)
            or len(mask_files) != len(mask_names) or len(mask_names) != 109 or set(mask_names) != available):
        raise ValueError("HMC-QU archive video/mask names or availability differ from the verified 162/109 A4C release")

    def process(name):
        metadata = table[name]
        rid = f"hmcqu_{name}"
        base = dict(id=rid, exam_id=rid, sampling_group=rid, dataset_id="hmcqu", split="train",
            original_split="not_released", mask_semantics="myocardium", raw_file=video_names[name],
            raw_mask_file=mask_names[name], annotation_origin="expert_verified_model_assisted_myocardium_segmentation",
            mask_mat_key="predicted", time_basis="native_frame_index_divided_by_video_fps",
            display_transform="resize_224x224_mask_nearest_to_native_video_then_shared_square_padding_and_resize_448",
            **metadata)
        with zipfile.ZipFile(archive) as source:
            video_payload = source.read(video_names[name])
            mask_payload = source.read(mask_names[name])
        masks = loadmat(io.BytesIO(mask_payload))["predicted"]
        first, last = metadata["reference_frame_1based"]-1, metadata["end_of_cycle_1based"]-1
        if (masks.shape != (last-first+1, 224, 224) or masks.dtype != np.float32
                or not np.isfinite(masks).all() or not np.isin(masks, (0, 1)).all()):
            raise ValueError(f"HMC-QU mask shape, range or type differs from the annotated interval: {name}")
        content, selected, count, shape = hashlib.sha256(), {}, 0, None
        with av.open(io.BytesIO(video_payload)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate is not None else float("nan")
            declared_frames = stream.frames
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"HMC-QU video has no valid frame rate: {name}")
            for index, frame in enumerate(container.decode(video=0)):
                gray = frame.to_ndarray(format="gray")
                if shape is not None and gray.shape != shape:
                    raise ValueError(f"HMC-QU video frame dimensions change: {name}")
                shape = gray.shape
                content.update(np.asarray(shape, np.int64).tobytes()+gray.tobytes())
                if first <= index <= last:
                    selected[index] = gray
                count += 1
        if count == 0 or (declared_frames and declared_frames != count) or len(selected) != len(masks):
            raise ValueError(f"HMC-QU decoded frame count or annotated interval mismatch: {name}")
        height, width = shape
        native_masks = np.stack([np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST), dtype=bool) for mask in masks])
        square_masks = square_stack(native_masks, nearest=True)
        initial, _ = annotated_selection(sorted(selected))
        sector = image_sector(square_stack(np.stack([selected[int(frame)] for frame in initial]))[:, None])
        usable, rejected = [], []
        for frame, mask in zip(range(first, last+1), square_masks):
            pixels = int(mask.sum())
            coverage = float((mask & sector).sum()/pixels) if pixels else 0.
            if pixels and coverage >= POLICY["minimum_mask_sector_coverage"]:
                usable.append(frame)
            else:
                rejected.append(dict(frame=frame, reason="insufficient_image_support" if pixels else "empty_myocardium_mask",
                                     coverage=coverage, pixels=pixels))
        base.update(raw_sha256=hashlib.sha256(video_payload).hexdigest(),
            raw_mask_sha256=hashlib.sha256(mask_payload).hexdigest(), decoded_sha256=content.hexdigest(),
            raw_frames=count, video_declared_frames=declared_frames, fps=fps, raw_shape=[count, height, width],
            available_annotation_frames=usable, original_annotation_count=len(masks), rejected_annotations=rejected)
        if len(usable) < 2:
            return None, dict(base, excluded_reason="fewer_than_two_supported_myocardium_masks")
        indices, positions = annotated_selection(usable)
        chosen_masks = square_masks[indices[positions]-first]
        record = write_sample(args.output, base, square_stack(np.stack([selected[int(frame)] for frame in indices])),
            chosen_masks, indices, fps, np.zeros_like(chosen_masks), sector=sector, mask_frame_indices=positions)
        return record, dict(base, excluded_reason=None)

    records, audit = [], [dict(id=f"hmcqu_{name}", raw_file=video_names[name], **row,
        excluded_reason="no_released_segmentation_mask") for name, row in sorted(table.items()) if name not in available]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (record, row) in enumerate(pool.map(process, sorted(available))):
            audit.append(row)
            if record is not None:
                records.append(record)
            if (index+1) % 10 == 0 or index+1 == len(available):
                print(f"HMC-QU {index+1}/{len(available)}, supported caches {len(records)}", flush=True)
    by_content = {}
    for row in audit:
        if "decoded_sha256" in row:
            by_content.setdefault(row["decoded_sha256"], []).append(row)
    duplicates = set()
    for group in by_content.values():
        canonical = min(group, key=lambda row: (row["excluded_reason"] is not None, row["id"]))
        for row in group:
            if row is canonical:
                continue
            duplicates.add(row["id"])
            row.update(excluded_reason="duplicate_decoded_video", duplicate_of=canonical["id"])
    for record in records:
        if record["id"] in duplicates:
            (args.output/record["training_file"]).unlink()
    records = [record for record in records if record["id"] not in duplicates]
    provenance = dict(raw_archive=str(archive.resolve()), sha256=sha256(archive), raw_videos=len(videos),
        a4c_videos=len(video_names), available_mask_videos=len(available), raw_annotations=sum(
            row["end_of_cycle_1based"]-row["reference_frame_1based"]+1 for name, row in table.items() if name in available),
        spreadsheet_file=tables[0], spreadsheet_sha256=hashlib.sha256(table_payload).hexdigest(),
        annotation_origin="expert_verified_model_assisted_myocardium_segmentation",
        annotation_frame_mapping="MAT predicted[t] maps to Reference Frame - 1 + t; spreadsheet is 1-based inclusive",
        mi_segment_labels_usage="metadata_only; no_classification_supervision",
        split_rule="all released A4C videos with usable myocardium masks; no official patient split released",
        label_budget="all selected supported real myocardium masks; maximum 16 frames",
        audit=sorted(audit, key=lambda row: row["id"]))
    metadata_file = args.raw/"source_metadata.json"
    if metadata_file.exists():
        provenance.update(source_metadata_file=str(metadata_file.resolve()), source_metadata_sha256=sha256(metadata_file))
    return records, provenance


def reuse_v2_manifest(args, previous):
    """新数据根引用旧五来源缓存，保留病例分组、变体、原划分和来源元数据。"""
    if (args.output.resolve() == args.reuse_root.resolve() or previous["schema"] != "multisource_sparse_masks_v2"
            or previous["policy"] != V2_POLICY or set(previous["sources"]) != BASE_SOURCES):
        raise ValueError("HMC-QU requires a separate output and the complete original v2 five-source reuse root")
    manifest = deepcopy(previous)
    manifest.pop("image_audit", None)
    for record in manifest["records"]:
        for key in ("training_file", "cache_reused_from"):
            if key in record:
                record[key] = os.path.relpath(args.reuse_root/record[key], args.output)
    for source in manifest["sources"].values():
        if "source_mapping_file" in source:
            source["source_mapping_file"] = os.path.relpath(args.reuse_root/source["source_mapping_file"], args.output)
    manifest["reused_manifest"] = dict(path=os.path.relpath(args.reuse_root/"manifest.json", args.output),
        sha256=sha256(args.reuse_root/"manifest.json"), fingerprint=previous["fingerprint"])
    return manifest


def save_manifest(output, manifest):
    manifest.pop("fingerprint", None)
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    path = output/"manifest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    temporary.replace(path)


def prepare_source(args):
    if args.source == "audit":
        audit_images(args)
        return
    previous = json.loads((args.reuse_root/"manifest.json").read_text())
    path = args.output/"manifest.json"
    if args.source == "hmcqu" and args.output.resolve() == args.reuse_root.resolve():
        raise ValueError("HMC-QU requires a separate output; the reused manifest must remain unchanged")
    if path.exists():
        manifest = json.loads(path.read_text())
    elif args.source == "hmcqu":
        manifest = reuse_v2_manifest(args, previous)
    else:
        manifest = dict(schema="multisource_sparse_masks_v2", policy=V2_POLICY, records=[], sources={})
    if manifest["policy"] != V2_POLICY or args.source in manifest["sources"]:
        raise ValueError("v2 source already prepared or preparation policy differs")
    prepare = dict(echonet_dynamic=prepare_echonet, camus=prepare_camus, cardiacudc=prepare_cardiac,
                   synthetic_camus=prepare_synthetic, segrwma=prepare_segrwma, hmcqu=prepare_hmcqu)[args.source]
    records, provenance = prepare(args, previous)
    accepted, rejected = [], []
    for record in records:
        if min(record["mask_sector_coverage"]) < .95:
            rejected.append(dict(id=record["id"], coverage=record["mask_sector_coverage"], reason="insufficient_image_support"))
            if "cache_reused_from" not in record:
                (args.output/record["training_file"]).unlink()
        else:
            accepted.append(record)
    reject_ids = {r["id"] for r in rejected}
    for row in provenance.get("audit", []):
        if row["id"] in reject_ids:
            row["excluded_reason"] = "insufficient_image_support"
    provenance["insufficient_image_support"] = rejected
    provenance["accepted_records"] = len(accepted)
    provenance["accepted_sampling_groups"] = len({r["sampling_group"] for r in accepted})
    provenance["accepted_annotations"] = sum(r["masks"] for r in accepted)
    manifest.pop("image_audit", None)
    manifest["records"].extend(accepted)
    manifest["records"].sort(key=lambda r: r["id"])
    manifest["sources"][args.source] = provenance
    save_manifest(args.output, manifest)
    print(f"{args.source}: records={len(accepted)}, groups={provenance['accepted_sampling_groups']}, annotations={provenance['accepted_annotations']}, fingerprint={manifest['fingerprint']}", flush=True)


def audit_images(args):
    """核查所有缓存字段和已选真实帧的跨来源/目标保留集影像重复。"""
    from collections import Counter
    from scipy.fft import dctn
    from .pretraining_data import FIELDS
    manifest = json.loads((args.output/"manifest.json").read_text())
    required = set(manifest["sources"])
    if required not in (BASE_SOURCES, BASE_SOURCES | {"hmcqu"}):
        raise ValueError("Image audit requires the original five prepared sources, optionally with HMC-QU")
    target = json.loads((args.echoxflow_root/"manifest.json").read_text())
    heldout = [r for r in target["records"] if r["split"] in ("validation", "test")]
    jobs = [(r, args.output, r["dataset_id"]) for r in manifest["records"]]
    jobs += [(r, args.echoxflow_root, "echoxflow_"+r["split"]) for r in heldout]
    # 分来源建索引，避免同一cine内部相邻真实帧成为重复候选。
    jobs.sort(key=lambda item: (item[2], item[0]["id"]))

    def inspect(job):
        record, root, source = job
        file = root/record["training_file"]
        if source in required and sha256(file) != record["sha256"]:
            raise ValueError(f"Training cache checksum changed: {record['id']}")
        with np.load(file, allow_pickle=False) as cache:
            images = cache["images"]
            if source in required:
                if set(cache.files) != FIELDS:
                    raise ValueError(f"Forbidden or missing cache fields: {record['id']}")
                masks, positions, sector = cache["masks"], cache["mask_frame_indices"], cache["sector_mask"]
                if (not 2 <= len(masks) <= len(images) <= 16 or len(positions) != len(masks)
                        or positions[0] != 0 or positions[-1] != len(images)-1 or not (np.diff(positions) > 0).all()
                        or images.dtype != np.uint8 or masks.dtype != bool
                        or not (np.diff(cache["raw_frame_indices"]) > 0).all()
                        or not (np.diff(cache["timestamps"]) > 0).all()
                        or cache["boundary_valid_masks"].shape != (len(masks), *sector.shape)
                        or any(not m.any() or (m[0] & sector).sum()/m.sum() < .95 for m in masks)):
                    raise ValueError(f"Invalid v2 sparse annotation contract: {record['id']}")
            raw_indices = cache["raw_frame_indices"].copy()
        small = resize_planes(images[:, 0], 64)
        coarse = resize_planes(images[:, 0], 32).astype(np.float32)
        coefficients = dctn(coarse, axes=(-2, -1), norm="ortho")[:, :8, :8].reshape(len(coarse), -1)
        signs = coefficients[:, 1:] > np.median(coefficients[:, 1:], axis=1)[:, None]
        hashes = [int.from_bytes(np.packbits(row).tobytes(), "big") for row in signs]
        return record, source, raw_indices, small, hashes

    indices = {}
    signatures, thumbnails, metadata = [], [], []
    exact_index, matches = {}, {}
    counts = Counter()
    shifts = (0, 13, 26, 39, 52)
    seen_records, current_source, pending = 0, None, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record, source, raw_indices, small, hashes in pool.map(inspect, jobs):
            if source != current_source:
                for item, signature, digest in pending:
                    exact_index.setdefault(digest, []).append(item)
                    for shift in shifts:
                        indices.setdefault((shift, (signature >> shift) & 8191), []).append(item)
                pending = []
                current_source = source
            seen_records += 1
            counts[source] += len(small)
            if source in required:
                record["selected_image_sha256_64px"] = hashlib.sha256(small.tobytes()).hexdigest()
            for frame, thumbnail, signature in zip(raw_indices, small, hashes):
                digest = hashlib.sha256(thumbnail.tobytes()).hexdigest()
                candidates = set(exact_index.get(digest, []))
                for shift in shifts:
                    candidates.update(indices.get((shift, (signature >> shift) & 8191), []))
                for other in candidates:
                    other_source, other_id, other_frame = metadata[other]
                    if other_source == source or (other_source.startswith("echoxflow_") and source.startswith("echoxflow_")):
                        continue
                    if (signature ^ signatures[other]).bit_count() > 4:
                        continue
                    a, b = thumbnail.astype(np.float32).ravel(), thumbnails[other].astype(np.float32).ravel()
                    ac, bc = a-a.mean(), b-b.mean()
                    denominator = float(np.linalg.norm(ac)*np.linalg.norm(bc))
                    correlation = float(ac@bc/denominator) if denominator else 0.
                    mae = float(np.abs(a-b).mean())
                    if correlation >= .995 and mae <= 2.:
                        key = (other_id, record["id"])
                        result = matches.setdefault(key, dict(left_source=other_source, left_id=other_id,
                            right_source=source, right_id=record["id"], frame_matches=[]))
                        result["frame_matches"].append(dict(left_frame=int(other_frame), right_frame=int(frame),
                            correlation=correlation, mean_absolute_8bit_difference=mae,
                            exact_64px_pixels=digest in exact_index and other in exact_index[digest]))
                item = len(signatures)
                signatures.append(signature)
                thumbnails.append(thumbnail)
                metadata.append((source, record["id"], int(frame)))
                pending.append((item, signature, digest))
            if seen_records % 500 == 0:
                print(f"Image/cache audit {seen_records}/{len(jobs)}, frame candidates confirmed={sum(len(v['frame_matches']) for v in matches.values())}", flush=True)
    confirmed = list(matches.values())
    manifest["image_audit"] = dict(passed=not confirmed, cache_records_checked=len(manifest["records"]),
        echoxflow_manifest_fingerprint=target["fingerprint"], echoxflow_heldout_records=len(heldout),
        inspected_real_frames=dict(counts), matches=confirmed,
        method="All selected real frames; square grayscale64 exact pixel check and DCT63 pHash Hamming<=4 shortlist; confirm correlation>=0.995 and 8bit MAE<=2; no target labels read",
        cross_source_identity_mapping="98 CAMUS/Synthetic source relationships recorded separately; not treated as identical image acquisitions")
    save_manifest(args.output, manifest)
    print(f"Image/cache audit: {len(manifest['records'])} pretraining caches, {len(heldout)} EchoXFlow heldout videos, {len(confirmed)} matching video pairs; fingerprint={manifest['fingerprint']}", flush=True)
    if confirmed:
        raise ValueError("Potential cross-source or EchoXFlow heldout image duplicates require review before training")
