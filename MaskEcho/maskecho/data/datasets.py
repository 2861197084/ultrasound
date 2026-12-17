"""只读稀疏 mask 训练集与独立的点参考评测集。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from maskecho.utils.experiment import ROOT, sha256

PROTOCOL = ROOT / "configs/data/echoxflow_cycle_protocol.json"

TRAINING_FIELDS = frozenset(
    (
        "images",
        "timestamps",
        "masks",
        "mask_frame_indices",
        "raw_frame_indices",
        "sector_mask",
        "pixel_to_mm",
        "mm_to_pixel",
        "raw_shape",
        "sector_depth_m",
        "sector_angles_rad",
    )
)


def load_echo_manifest(root):
    """直接使用缓存时也检查正式版名单，无需在训练接口打开点参考文件。"""
    manifest = json.loads((Path(root) / "manifest.json").read_bytes())
    source = manifest.get("provenance", {})
    if "data_revision" in source.get("config", {}) or "protocol_sha256" in source or "source_files" in source:
        if source.get("protocol_sha256") != sha256(PROTOCOL):
            raise ValueError("Prepared EchoXFlow data uses a different comparison protocol")
        fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        if not source.get("config", {}).get("data_revision") or manifest.get("fingerprint") != fingerprint:
            raise ValueError("EchoXFlow cache provenance changed")
        splits = {split: [] for split in source["split_ids_sha256"]}
        for record in manifest["records"]:
            if record["split"] not in splits:
                raise ValueError(f"Unknown EchoXFlow split: {record['split']}")
            splits[record["split"]].append(record["id"])
        for split, ids in splits.items():
            expected = source["split_ids_sha256"][split]
            if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
                raise ValueError(f"EchoXFlow split differs from the frozen video list: {split}")
    return manifest


class SparseMaskDataset:
    """返回 NumPy 数组；B 方案可截取训练图像前缀，不改 mask 或访问评估参考。"""

    def __init__(self, root, split="train", image_range="full_cycle", include_phase_indices=False):
        self.root = Path(root)
        manifest = load_echo_manifest(self.root)
        if manifest["schema"] not in (1, 2) or split not in ("train", "validation", "test"):
            raise ValueError("Unsupported data schema or split")
        self.mask_count = manifest.get("provenance", {}).get("config", {}).get("mask_count", 3)
        if self.mask_count not in (3, 5) or (manifest["schema"] == 1 and self.mask_count != 3):
            raise ValueError("Expected a three-mask cache or a full-cycle five-mask cache")
        if image_range not in ("full_cycle", "ed_es"):
            raise ValueError("Unsupported training image range")
        if image_range == "ed_es" and (
            manifest["schema"] != 2
            or split != "train"
            or manifest["provenance"]["config"]["mask_selection"] != "ED_systolemid_ES"
        ):
            raise ValueError("ED-to-ES image access requires the training split with ED_systolemid_ES masks")
        self.schema = manifest["schema"]
        self.image_range = image_range
        self.records = [r for r in manifest["records"] if r["split"] == split]
        self.phase_indices = None
        if include_phase_indices:
            if self.schema != 2 or image_range != "full_cycle":
                raise ValueError("Phase calibration requires full-cycle images")
            metadata = json.loads((self.root / "phase_indices.json").read_text())
            if (
                metadata["schema"] != 1
                or metadata["manifest_sha256"]
                != hashlib.sha256((self.root / "manifest.json").read_bytes()).hexdigest()
            ):
                raise ValueError("Phase metadata does not match the frozen manifest")
            self.phase_indices = {
                r["id"]: np.asarray(r["phase_frame_indices"], dtype=np.int64) for r in metadata["records"]
            }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root / record["training_file"], allow_pickle=False) as data:
            if set(data.files) != TRAINING_FIELDS:
                raise ValueError("Training file has missing or forbidden fields")
            sample = {key: data[key] for key in TRAINING_FIELDS}
        indices = sample["mask_frame_indices"]
        length = len(sample["images"])
        if (
            indices.shape != (self.mask_count,)
            or indices.dtype.kind not in "iu"
            or sample["masks"].shape != (self.mask_count, 1, 448, 448)
            or indices[0] != 0
            or indices[-1] >= length
            or not (np.diff(indices) > 0).all()
            or (self.schema == 1 and indices[-1] != length - 1)
        ):
            raise ValueError(
                f"A sample must have exactly {self.mask_count} fixed distinct masks beginning at ED"
            )
        if self.image_range == "ed_es":
            stop = int(indices[-1]) + 1
            for key in ("images", "timestamps", "raw_frame_indices"):
                sample[key] = sample[key][:stop]
        if self.phase_indices is not None:
            phases = self.phase_indices[record["id"]]
            if phases.shape != (3,) or phases[0] != 0 or not 0 < phases[1] < phases[2] == length - 1:
                raise ValueError("Phase indices must cover the full video independently of mask indices")
            sample["phase_frame_indices"] = phases.copy()
        return dict(id=record["id"], exam_id=record["exam_id"], query_frame_index=0, **sample)


class ThreeMaskDataset(SparseMaskDataset):
    """保留早期帧对入口的三张标注协议。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mask_count != 3:
            raise ValueError("This legacy entry requires exactly three masks")


class ReferenceDataset:
    """独立评估接口：所有五层软件参考点；in_sector 不是遮挡可见性标签。"""

    def __init__(self, root, split="validation"):
        self.root = Path(root)
        manifest = load_echo_manifest(self.root)
        if manifest["schema"] not in (1, 2) or split not in ("train", "validation", "test"):
            raise ValueError("Unsupported data schema or split")
        self.records = [r for r in manifest["records"] if r["split"] == split]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root / "evaluation" / f"{record['id']}.npz", allow_pickle=False) as data:
            return dict(id=record["id"], **{key: data[key] for key in data.files})
