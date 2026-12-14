"""CardiacUDC 病例、切面与心肌标注帧的纳入规则。"""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
)

from maskecho.data.multisource.cache import (
    annotated_selection,
    choose_frames,
    image_sector,
    square_stack,
    write_sample,
)
from maskecho.utils.experiment import sha256


def cardiac_patient(path):
    match = re.fullmatch(r"(patient|normal)-?(\d+)-4_image.nii.gz", path.name)
    if match is None:
        raise ValueError(f"Unrecognized CardiacUDA A4C patient ID: {path}")
    site = path.parent.name.split("_")[1] if path.parent.name.startswith("Site_") else "heldout"
    # 不同批次目录中重复的站点/病例编号保守地归于同组。
    return f"cardiacudc_{site}_{match[1]}{int(match[2])}"


def cardiac_endpoints(raw, output, workers=4):
    folder = raw / "cardiacUDC_dataset"
    paths = sorted(folder.rglob("*_image.nii.gz"))
    if not paths:
        raise ValueError("No released CardiacUDA A4C NIfTI videos")

    def inspect(path):
        record = dict(
            id="cardiacudc_" + path.parent.name + "_" + path.name.removesuffix("_image.nii.gz"),
            exam_id=cardiac_patient(path),
            dataset_id="cardiacudc",
            mask_semantics="lv_cavity",
            raw_file=str(path.relative_to(raw)),
            raw_sha256=sha256(path),
            folder=path.parent.name,
            raw_mask_file=str(path.with_name(path.name.replace("_image", "_label")).relative_to(raw)),
        )
        image_object = nib.load(path)
        images = np.asarray(image_object.dataobj)
        if images.ndim != 3 or images.dtype != np.uint8:
            raise ValueError(f"Unexpected CardiacUDA image layout: {path}")
        height, width = images.shape[:2]
        central = images[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4, [0, -1]].astype(np.int16)
        record.update(
            decoded_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
            raw_shape=list(images.shape),
            time_basis="native_frame_index_unknown_fps",
            display_transform="transpose x/y and rotate 180 degrees for upright acquisition",
        )
        label_path = raw / record["raw_mask_file"]
        if not label_path.exists():
            return record, central, "missing_mask_file"
        record["raw_mask_sha256"] = sha256(label_path)
        try:
            mask_object = nib.load(label_path)
            labels = np.asarray(mask_object.dataobj)
        except (OSError, ValueError, EOFError) as error:
            record["read_error"] = str(error)
            return record, central, "unreadable_mask_file"
        if images.shape != labels.shape or not np.allclose(image_object.affine, mask_object.affine):
            return record, central, "mask_image_geometry_mismatch"
        label_values = np.unique(labels).tolist()
        record["label_values"] = label_values
        if not set(label_values) <= {0, 1, 2, 3, 4}:
            return record, central, "unexpected_label_values"
        candidates = []
        for frame in np.flatnonzero(np.any(labels == 1, axis=(0, 1))):
            mask = binary_fill_holes(labels[..., frame] == 1)
            if mask.sum() >= 400 and distance_transform_edt(mask).max() >= 3:
                candidates.append(int(frame))
        record["available_lv_mask_frames"] = candidates
        if len(candidates) < 2:
            return record, central, "fewer_than_two_usable_lv_masks"
        if path.parent.name == "label_all_frame":
            return record, central, "dense_evaluation_video"
        indices = choose_frames(candidates[0], candidates[-1])
        # LV=1 由作者公开读取器定义；不使用 LA/RV/RA，也不合成心肌标签。
        masks = np.stack(
            [binary_fill_holes(labels[..., frame] == 1).T[::-1, ::-1] for frame in indices[[0, -1]]]
        )
        frames = images[..., indices].transpose(2, 1, 0)[:, ::-1, ::-1]
        record = write_sample(
            output,
            record,
            square_stack(frames),
            square_stack(masks, nearest=True),
            indices,
            1.0,
            np.zeros((2, 448, 448), bool),
        )
        return record, central, None

    entries = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, entry in enumerate(pool.map(inspect, paths)):
            entries.append(entry)
            if (index + 1) % 30 == 0:
                print(f"CardiacUDA {index + 1}/{len(paths)}", flush=True)
    heldout = [e for e in entries if e[0]["folder"] == "label_all_frame"]
    heldout_groups, dense_duplicates = set(), []
    for record, pixels, _ in entries:
        if record["folder"] == "label_all_frame":
            continue
        for dense, target, _ in heldout:
            if pixels.shape != target.shape or record["raw_shape"] != dense["raw_shape"]:
                continue
            common = (pixels > 5) & (target > 5)
            if common.sum() > 10000 and np.abs(pixels[common] - target[common]).mean() < 0.01:
                heldout_groups.add(record["exam_id"])
                dense_duplicates.append(
                    dict(
                        heldout=dense["id"],
                        duplicate=record["id"],
                        evidence="matching first/last central tissue pixels",
                    )
                )
    # 官方发布物未附固定患者 split 列表；全帧标注材料及其同病例先保留在外侧。
    # 其余病例按站点、seed0 随机分成 80/10/10，任何批次同号病例不跨集合。
    groups = sorted(
        {r["exam_id"] for r, _, reason in entries if reason is None and r["exam_id"] not in heldout_groups}
    )
    rng = np.random.default_rng(0)
    splits = {}
    for site in ("G", "R"):
        order = sorted(g for g in groups if g.startswith(f"cardiacudc_{site}_"))
        order = [order[i] for i in rng.permutation(len(order))]
        train_end, validation_end = int(0.8 * len(order)), int(0.9 * len(order))
        for index, group in enumerate(order):
            splits[group] = (
                "train" if index < train_end else "validation" if index < validation_end else "test"
            )
    seen, records, audit = {}, [], []
    for record, _, reason in entries:
        split = splits.get(record["exam_id"], "heldout")
        if record["exam_id"] in heldout_groups:
            reason = "same_patient_as_dense_evaluation_video"
        if reason is None and split != "train":
            reason = "patient_group_heldout_split"
        if reason is None:
            digest = record["decoded_sha256"]
            if digest in seen:
                reason = "duplicate_decoded_training_video"
                record["duplicate_of"] = seen[digest]
            else:
                seen[digest] = record["id"]
        if reason is None:
            records.append(dict(record, split="train"))
        elif "training_file" in record:
            (output / record["training_file"]).unlink()
        audit.append(dict(record, split=split, excluded_reason=reason))
    # 相同视频哈希如果出现在随机保留集合，训练副本也必须排除。
    heldout_content = {r["decoded_sha256"] for r in audit if r["split"] != "train"}
    accepted = []
    for record in records:
        if record["decoded_sha256"] in heldout_content:
            (output / record["training_file"]).unlink()
            next(r for r in audit if r["id"] == record["id"])["excluded_reason"] = (
                "duplicate_video_across_split"
            )
        else:
            accepted.append(record)
    for row in audit:
        if row["excluded_reason"] is not None:
            for key in ("training_file", "sha256"):
                row.pop(key, None)
    return accepted, dict(
        raw_metadata_sha256=sha256(raw / "source_metadata.json"),
        archive_sha256={p.name: sha256(p) for p in sorted(raw.glob("cardiacUDC_dataset.z*"))},
        label_definition="A4C LV=1 from xmed-lab/GraphEcho datasets/cardiac_uda.py",
        label_budget="First/last usable real LV mask; exactly two per training video",
        split_rule="Exclude dense evaluation groups; conservative site/patient grouping; seed0 80/10/10",
        dense_duplicates=dense_duplicates,
        patient_splits=splits,
        audit=audit,
    )


def cardiac_annotated(args, previous):
    raw, output = args.raw, args.output
    paths = sorted((raw / "cardiacUDC_dataset").rglob("*_image.nii.gz"))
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
        record = {
            k: v
            for k, v in previous_record.items()
            if k
            not in (
                "split",
                "excluded_reason",
                "training_file",
                "sha256",
                "frames",
                "annotated_frames",
                "masks",
                "mask_sector_coverage",
                "native_cache_shape",
                "duplicate_of",
            )
        }
        record.update(split="train", original_split="not_released", sampling_group=rid)
        if rid in aliases:
            return None, dict(record, excluded_reason="duplicate_video", duplicate_of=aliases[rid])
        if sha256(path) != record["raw_sha256"]:
            raise ValueError(f"CardiacUDC original video changed: {rid}")
        label_path = raw / record["raw_mask_file"]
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
            return None, dict(
                record, excluded_reason="fewer_than_two_usable_lv_masks", rejected_annotations=rejected
            )
        # 覆盖规则在与训练相同的方形448网格上，检查全部可用标注再选帧。
        all_indices = sorted(candidate_masks)
        initial, _ = annotated_selection(all_indices)
        sector = image_sector(square_stack(frames[initial])[:, None])
        for frame, mask in candidate_masks.items():
            m = square_stack(mask, nearest=True)
            coverage = float((m & sector).sum() / m.sum())
            if coverage >= 0.95:
                candidates.append(frame)
            else:
                rejected.append(dict(frame=frame, reason="insufficient_image_support", coverage=coverage))
        if len(candidates) < 2:
            return None, dict(
                record, excluded_reason="fewer_than_two_supported_lv_masks", rejected_annotations=rejected
            )
        indices, positions = annotated_selection(candidates)
        chosen = indices[positions]
        masks = square_stack(np.stack([candidate_masks[int(f)] for f in chosen]), nearest=True)
        record.update(
            raw_mask_sha256=sha256(label_path),
            available_lv_mask_frames=candidates,
            rejected_annotations=rejected,
        )
        result = write_sample(
            output,
            record,
            square_stack(frames[indices]),
            masks,
            indices,
            1.0,
            np.zeros((len(masks), 448, 448), bool),
            sector=sector,
            mask_frame_indices=positions,
        )
        return result, dict(
            id=rid,
            original_split="not_released",
            excluded_reason=None,
            rejected_annotations=rejected,
            available_annotation_count=len(candidates),
        )

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, entry in enumerate(pool.map(process, paths)):
            results.append(entry)
            if (i + 1) % 30 == 0:
                print(f"CardiacUDC {i + 1}/{len(paths)}", flush=True)
    return [r for r, _ in results if r is not None], dict(
        raw_metadata_sha256=sha256(raw / "source_metadata.json"),
        raw_records=len(paths),
        audit=[a for _, a in results],
        dense_duplicates=old["dense_duplicates"],
        label_definition=old["label_definition"],
        label_budget="all selected usable real LV masks; maximum 16 frames",
        split_rule="all released records; no custom patient holdout",
        license="CC BY-NC 4.0",
        archive_sha256=old["archive_sha256"],
    )
