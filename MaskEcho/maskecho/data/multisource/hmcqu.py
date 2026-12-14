"""读取 HMC-QU 心肌标注并按真实时刻配准视频。"""

from __future__ import annotations

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import av
import numpy as np
from PIL import Image
from scipy.io import loadmat

from maskecho.data.multisource.cache import (
    ANNOTATED_POLICY,
    annotated_selection,
    image_sector,
    square_stack,
    write_sample,
)
from maskecho.utils.experiment import sha256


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
        records[name] = dict(
            source_spreadsheet_row=row_number,
            mi_segment_labels=labels,
            reference_frame_1based=reference,
            end_of_cycle_1based=end,
            mask_available=available,
        )
    return records


def prepare_hmcqu(args, previous):
    archive = args.raw / "HMC-QU Dataset-Kaggle v1.0.zip"
    with zipfile.ZipFile(archive) as source:
        names = [name for name in source.namelist() if "__MACOSX" not in Path(name).parts]
        videos = [name for name in names if Path(name).suffix.lower() == ".avi"]
        a4c = [name for name in videos if Path(name).parent.name == "A4C"]
        video_names = {Path(name).stem: name for name in a4c}
        mask_files = [
            name
            for name in names
            if Path(name).parent.name == "LV Ground-truth Segmentation Masks"
            and Path(name).suffix.lower() == ".mat"
        ]
        mask_names = {Path(name).stem.removeprefix("Mask_"): name for name in mask_files}
        tables = [name for name in names if Path(name).name == "A4C.xlsx"]
        if len(tables) != 1:
            raise ValueError("HMC-QU archive must contain exactly one A4C.xlsx")
        table_payload = source.read(tables[0])
    table = hmcqu_metadata(table_payload)
    available = {name for name, row in table.items() if row["mask_available"]}
    if (
        len(videos) != 322
        or len(a4c) != 162
        or len(video_names) != 162
        or set(table) != set(video_names)
        or len(mask_files) != len(mask_names)
        or len(mask_names) != 109
        or set(mask_names) != available
    ):
        raise ValueError(
            "HMC-QU archive video/mask names or availability differ from the verified 162/109 A4C release"
        )

    def process(name):
        metadata = table[name]
        rid = f"hmcqu_{name}"
        base = dict(
            id=rid,
            exam_id=rid,
            sampling_group=rid,
            dataset_id="hmcqu",
            split="train",
            original_split="not_released",
            mask_semantics="myocardium",
            raw_file=video_names[name],
            raw_mask_file=mask_names[name],
            annotation_origin="expert_verified_model_assisted_myocardium_segmentation",
            mask_mat_key="predicted",
            time_basis="native_frame_index_divided_by_video_fps",
            display_transform="resize_224x224_mask_nearest_to_native_video_then_shared_square_padding_and_resize_448",
            **metadata,
        )
        with zipfile.ZipFile(archive) as source:
            video_payload = source.read(video_names[name])
            mask_payload = source.read(mask_names[name])
        masks = loadmat(io.BytesIO(mask_payload))["predicted"]
        first, last = metadata["reference_frame_1based"] - 1, metadata["end_of_cycle_1based"] - 1
        if (
            masks.shape != (last - first + 1, 224, 224)
            or masks.dtype != np.float32
            or not np.isfinite(masks).all()
            or not np.isin(masks, (0, 1)).all()
        ):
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
                content.update(np.asarray(shape, np.int64).tobytes() + gray.tobytes())
                if first <= index <= last:
                    selected[index] = gray
                count += 1
        if count == 0 or (declared_frames and declared_frames != count) or len(selected) != len(masks):
            raise ValueError(f"HMC-QU decoded frame count or annotated interval mismatch: {name}")
        height, width = shape
        native_masks = np.stack(
            [
                np.asarray(
                    Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST),
                    dtype=bool,
                )
                for mask in masks
            ]
        )
        square_masks = square_stack(native_masks, nearest=True)
        initial, _ = annotated_selection(sorted(selected))
        sector = image_sector(square_stack(np.stack([selected[int(frame)] for frame in initial]))[:, None])
        usable, rejected = [], []
        for frame, mask in zip(range(first, last + 1), square_masks):
            pixels = int(mask.sum())
            coverage = float((mask & sector).sum() / pixels) if pixels else 0.0
            if pixels and coverage >= ANNOTATED_POLICY["minimum_mask_sector_coverage"]:
                usable.append(frame)
            else:
                rejected.append(
                    dict(
                        frame=frame,
                        reason="insufficient_image_support" if pixels else "empty_myocardium_mask",
                        coverage=coverage,
                        pixels=pixels,
                    )
                )
        base.update(
            raw_sha256=hashlib.sha256(video_payload).hexdigest(),
            raw_mask_sha256=hashlib.sha256(mask_payload).hexdigest(),
            decoded_sha256=content.hexdigest(),
            raw_frames=count,
            video_declared_frames=declared_frames,
            fps=fps,
            raw_shape=[count, height, width],
            available_annotation_frames=usable,
            original_annotation_count=len(masks),
            rejected_annotations=rejected,
        )
        if len(usable) < 2:
            return None, dict(base, excluded_reason="fewer_than_two_supported_myocardium_masks")
        indices, positions = annotated_selection(usable)
        chosen_masks = square_masks[indices[positions] - first]
        record = write_sample(
            args.output,
            base,
            square_stack(np.stack([selected[int(frame)] for frame in indices])),
            chosen_masks,
            indices,
            fps,
            np.zeros_like(chosen_masks),
            sector=sector,
            mask_frame_indices=positions,
        )
        return record, dict(base, excluded_reason=None)

    records, audit = (
        [],
        [
            dict(
                id=f"hmcqu_{name}",
                raw_file=video_names[name],
                **row,
                excluded_reason="no_released_segmentation_mask",
            )
            for name, row in sorted(table.items())
            if name not in available
        ],
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (record, row) in enumerate(pool.map(process, sorted(available))):
            audit.append(row)
            if record is not None:
                records.append(record)
            if (index + 1) % 10 == 0 or index + 1 == len(available):
                print(f"HMC-QU {index + 1}/{len(available)}, supported caches {len(records)}", flush=True)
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
            (args.output / record["training_file"]).unlink()
    records = [record for record in records if record["id"] not in duplicates]
    provenance = dict(
        raw_archive=str(archive.resolve()),
        sha256=sha256(archive),
        raw_videos=len(videos),
        a4c_videos=len(video_names),
        available_mask_videos=len(available),
        raw_annotations=sum(
            row["end_of_cycle_1based"] - row["reference_frame_1based"] + 1
            for name, row in table.items()
            if name in available
        ),
        spreadsheet_file=tables[0],
        spreadsheet_sha256=hashlib.sha256(table_payload).hexdigest(),
        annotation_origin="expert_verified_model_assisted_myocardium_segmentation",
        annotation_frame_mapping="MAT predicted[t] maps to Reference Frame - 1 + t; spreadsheet is 1-based inclusive",
        mi_segment_labels_usage="metadata_only; no_classification_supervision",
        split_rule="all released A4C videos with usable myocardium masks; no official patient split released",
        label_budget="all selected supported real myocardium masks; maximum 16 frames",
        audit=sorted(audit, key=lambda row: row["id"]),
    )
    metadata_file = args.raw / "source_metadata.json"
    if metadata_file.exists():
        provenance.update(
            source_metadata_file=str(metadata_file.resolve()), source_metadata_sha256=sha256(metadata_file)
        )
    return records, provenance
