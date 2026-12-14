"""SegRWMA 开放轮廓和有效区域准备。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np

from maskecho.data.multisource.cache import (
    annotated_selection,
    image_sector,
    square_stack,
    write_sample,
)
from maskecho.geometry.observations import open_contour_path
from maskecho.utils.experiment import sha256


def prepare_segrwma(args, previous):

    raw_manifest = json.loads((args.raw / "manifest.json").read_text())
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
        image_path = args.raw / first["image"]
        if sha256(image_path) != file_hashes[first["image"]]:
            raise ValueError(f"SegRWMA image bytes changed: {first['id']}")
        volume = np.asarray(nib.load(image_path).dataobj)
        images = volume.transpose(2, 1, 0)[:, ::-1, ::-1]
        candidates, origins, rejected = {}, {}, []
        for member in members:
            label_path = args.raw / member["label"]
            if sha256(label_path) != file_hashes[member["label"]]:
                raise ValueError(f"SegRWMA annotation bytes changed: {member['id']}")
            labels = np.asarray(nib.load(label_path).dataobj)
            for info in member["mask_frames"]:
                frame = info["frame"]
                if info["pixels"] < 50:
                    rejected.append(
                        dict(source_id=member["id"], frame=frame, reason="marker_only_area_lt_50")
                    )
                    continue
                if frame in candidates:
                    continue
                candidates[frame] = labels[..., frame].T[::-1, ::-1] > 0
                origins[frame] = member["id"]
        if len(candidates) < 2:
            return None, dict(
                id=first["id"],
                duplicate_members=[m["id"] for m in members],
                excluded_reason="fewer_than_two_usable_contours",
                rejected_annotations=rejected,
            )
        initial, _ = annotated_selection(sorted(candidates))
        sector = image_sector(square_stack(images[initial])[:, None])
        usable = {}
        for frame, mask in sorted(candidates.items()):
            resized = square_stack(mask, nearest=True)
            coverage = float((resized & sector).sum() / resized.sum())
            if coverage < 0.95:
                rejected.append(
                    dict(
                        source_id=origins[frame],
                        frame=frame,
                        reason="insufficient_image_support",
                        coverage=coverage,
                    )
                )
                continue
            try:
                open_contour_path(resized)
            except ValueError as error:
                rejected.append(
                    dict(
                        source_id=origins[frame],
                        frame=frame,
                        reason="invalid_open_contour",
                        detail=str(error),
                    )
                )
                continue
            usable[frame] = resized
        base = dict(
            id=first["id"],
            exam_id=first["id"],
            sampling_group=first["id"],
            dataset_id="segrwma",
            split="train",
            original_split="not_released",
            source_patient=first["subject"],
            mask_semantics="lv_endocardial_contour",
            decoded_sha256=first["decoded_sha256"],
            raw_file=first["image"],
            raw_sha256=file_hashes[first["image"]],
            raw_mask_files={m["label"]: file_hashes[m["label"]] for m in members},
            duplicate_members=[m["id"] for m in members],
            duplicate_annotation_rule="first_source_id_for_shared_frame; keep_other_unique_frame_annotations",
            available_annotation_frames=sorted(usable),
            annotation_sources={str(f): origins[f] for f in usable},
            rejected_annotations=rejected,
            display_transform=first["display_transform"],
            time_basis="native_frame_index_unknown_fps",
        )
        if len(usable) < 2:
            return None, dict(base, excluded_reason="fewer_than_two_usable_contours")
        indices, positions = annotated_selection(sorted(usable))
        masks = np.stack([usable[int(frame)] for frame in indices[positions]])
        result = write_sample(
            args.output,
            base,
            square_stack(images[indices]),
            masks,
            indices,
            1.0,
            masks,
            sector=sector,
            mask_frame_indices=positions,
        )
        return result, dict(
            id=first["id"],
            duplicate_members=base["duplicate_members"],
            rejected_annotations=rejected,
            available_annotation_count=len(usable),
            excluded_reason=None,
        )

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (record, row) in enumerate(pool.map(process, grouped.values())):
            audit.append(row)
            if record is not None:
                records.append(record)
            if (i + 1) % 30 == 0:
                print(f"SegRWMA {i + 1}/{len(grouped)}", flush=True)
    return records, dict(
        raw_manifest_sha256=sha256(args.raw / "manifest.json"),
        raw_pairs=187,
        nonbinary_records=183,
        independent_videos=len(grouped),
        duplicate_decoded_videos=raw_manifest["validation"]["duplicate_decoded_videos"],
        annotation_semantics="open_lv_endocardial_contour",
        marker_only_frames=17,
        audit=audit,
        source_metadata_sha256=sha256(args.raw / "source_metadata.json"),
        license=json.loads((args.raw / "source_metadata.json").read_text())["licenseName"],
    )
