"""HMC-QU 外部区域验证。保留连续时间窗，影像与参考心肌区域分开读取。"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import av
import numpy as np
from scipy.io import loadmat

from maskecho.utils.experiment import ROOT, sha256

ARCHIVE_SHA256 = "b6fd7a512ba2579dc8274eb7d5f17d780db6dddd5e82b31d248e8346b9365fec"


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


def _read_masks(source, record):
    masks = loadmat(io.BytesIO(source.read(record["mask_file"])))["predicted"]
    if (
        masks.shape != (record["stop"] - record["first"], 224, 224)
        or not np.isin(masks, (0, 1)).all()
        or not masks.any(axis=(1, 2)).all()
    ):
        raise ValueError(f"HMC-QU mask values or annotated interval invalid: {record['id']}")
    return masks.astype(bool)


def _deduplicate(source, records):
    """相同视频只计一次。仅当短区间是长区间的同标注子集时取长区间。"""
    grouped = defaultdict(list)
    for record in records:
        info = source.getinfo(record["video_file"])
        grouped[info.file_size, info.CRC].append(record)
    unique = []
    for candidates in grouped.values():
        if len(candidates) == 1:
            unique.extend(candidates)
            continue
        by_video = defaultdict(list)
        for row in candidates:
            digest = hashlib.sha256(source.read(row["video_file"])).hexdigest()
            by_video[digest].append(row)
        for group in by_video.values():
            first, *rest = sorted(group, key=lambda r: (r["first"], -r["stop"], r["id"]))
            original = _read_masks(source, first)
            for row in rest:
                start = row["first"] - first["first"]
                end = row["stop"] - first["first"]
                if row["stop"] > first["stop"] or not np.array_equal(
                    original[start:end], _read_masks(source, row)
                ):
                    raise ValueError(f"HMC-QU duplicate videos have conflicting references: {row['id']}")
            unique.append(dict(first, duplicate_ids=[r["id"] for r in rest]))
    return sorted(unique, key=lambda row: row["id"])


def region_videos(source):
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

    # 原始表的起止帧均从 1 开始且包含两个端点。
    records = [
        dict(
            id=name,
            video_file=video_names[name],
            mask_file=mask_names[name],
            first=table[name]["reference_frame_1based"] - 1,
            stop=table[name]["end_of_cycle_1based"],
        )
        for name in sorted(available)
    ]
    return _deduplicate(source, records)


class HMCQURegionDataset:
    """视频按原生分辨率解码，参考区域保留发布的 224×224 网格。"""

    def __init__(self, raw=ROOT.parent / "data/hmcqu"):
        self.archive = Path(raw) / "HMC-QU Dataset-Kaggle v1.0.zip"
        if sha256(self.archive) != ARCHIVE_SHA256:
            raise ValueError("Unexpected HMC-QU release")
        with zipfile.ZipFile(self.archive) as source:
            self.records = region_videos(source)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with zipfile.ZipFile(self.archive) as source:
            payload = source.read(row["video_file"])
        with av.open(io.BytesIO(payload)) as video:
            rate = video.streams.video[0].average_rate
            if rate is None or rate <= 0:
                raise ValueError(f"HMC-QU video frame rate missing: {row['id']}")
            frames = [
                frame.to_ndarray(format="gray")
                for native, frame in enumerate(video.decode(video=0))
                if row["first"] <= native < row["stop"]
            ]
        indices = np.arange(row["first"], row["stop"])
        if len(frames) != len(indices):
            raise ValueError(f"HMC-QU video does not cover annotated interval: {row['id']}")
        return dict(
            id=row["id"],
            images=np.stack(frames)[:, None],
            raw_frame_indices=indices,
            timestamps=(indices - indices[0]) / float(rate),
        )

    def reference_masks(self, index):
        with zipfile.ZipFile(self.archive) as source:
            return _read_masks(source, self.records[index])
