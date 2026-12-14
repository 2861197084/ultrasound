"""训练时只读取稀疏区域与预先冻结的真实帧。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from maskecho.geometry.observations import contour_matching_roi

# 磁盘清单的格式标识保持不变，避免旧缓存与采样策略错配。
ENDPOINT_SCHEMA = "multisource_sparse_masks_v1"
ANNOTATED_SCHEMA = "multisource_sparse_masks_v2"


FIELDS = frozenset(
    (
        "images",
        "masks",
        "timestamps",
        "raw_frame_indices",
        "mask_frame_indices",
        "sector_mask",
        "boundary_valid_masks",
    )
)


def resize_planes(array, size, nearest=False):
    """保留任意前导维度；图像和标注共享像素中心缩放。"""
    array = np.asarray(array)
    if array.shape[-2:] == (size, size):
        return array.copy()
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    planes = [
        np.asarray(Image.fromarray(plane.astype(np.uint8)).resize((size, size), mode))
        for plane in array.reshape(-1, *array.shape[-2:])
    ]
    return np.stack(planes).reshape(*array.shape[:-2], size, size).astype(array.dtype)


class MultisourceMaskDataset:
    """读取冻结真实帧与稀疏标注；区域、腔体与开放轮廓保持各自语义。"""

    def __init__(self, root, split="train", sources=None):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["schema"] not in (ENDPOINT_SCHEMA, ANNOTATED_SCHEMA) or split != "train":
            raise ValueError("Multisource pretraining only reads the frozen training split")
        self.records = [r for r in self.manifest["records"] if r["split"] == split]
        if sources is not None:
            sources = list(sources)
            if not sources:
                raise ValueError("Pretraining sources must be nonempty")
            if len(set(sources)) != len(sources):
                raise ValueError("Pretraining sources must not contain duplicates")
            unknown = set(sources) - {r["dataset_id"] for r in self.records}
            if unknown:
                raise ValueError(f"Unknown pretraining sources: {sorted(unknown)}")
            self.records = [r for r in self.records if r["dataset_id"] in sources]
        if not self.records or len({r["id"] for r in self.records}) != len(self.records):
            raise ValueError("Pretraining records must be nonempty with unique sample IDs")
        if any(
            r["mask_semantics"] not in ("lv_cavity", "myocardium", "lv_endocardial_contour")
            for r in self.records
        ):
            raise ValueError("Unsupported mask semantics")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root / record["training_file"], allow_pickle=False) as data:
            if set(data.files) != FIELDS:
                raise ValueError("Pretraining cache has missing or forbidden fields")
            sample = {key: data[key] for key in FIELDS}
        images, masks = sample["images"], sample["masks"]
        length, _, height, width = images.shape
        indices = sample["mask_frame_indices"]
        count = len(indices)
        if (
            images.dtype != np.uint8
            or images.shape[1] != 1
            or height != width
            or not 2 <= count <= length <= 16
            or indices[0] != 0
            or indices[-1] != length - 1
            or not np.issubdtype(indices.dtype, np.integer)
            or not (np.diff(indices) > 0).all()
            or masks.shape != (count, 1, height, width)
            or masks.dtype != bool
            or sample["sector_mask"].shape != (height, width)
            or sample["boundary_valid_masks"].shape != (count, height, width)
            or sample["timestamps"].shape != (length,)
            or not np.isfinite(sample["timestamps"]).all()
            or not (np.diff(sample["timestamps"]) > 0).all()
            or sample["raw_frame_indices"].shape != (length,)
            or not (np.diff(sample["raw_frame_indices"]) > 0).all()
        ):
            raise ValueError(f"Invalid sparse-mask cache: {record['id']}")
        sample["images"] = resize_planes(images, 448)
        for key in ("masks", "sector_mask", "boundary_valid_masks"):
            sample[key] = resize_planes(sample[key], 448, nearest=True)
        masks = sample["masks"][:, 0]
        sector = sample["sector_mask"]
        if not all(m.any() and (m & sector).sum() / m.sum() >= 0.95 for m in masks):
            raise ValueError(f"Mask has insufficient ultrasound image support: {record['id']}")
        if record["mask_semantics"] == "lv_endocardial_contour":
            rois = np.stack([contour_matching_roi(m, sector) for m in masks])
        else:
            rois = np.stack([distance_transform_edt(~m) <= 16 for m in masks])
            if record["mask_semantics"] == "lv_cavity":
                rois &= ~masks
        rois &= sector
        if not all(r.any() for r in rois):
            raise ValueError(f"Empty texture support: {record['id']}")
        return dict(
            id=record["id"],
            exam_id=record["exam_id"],
            dataset_id=record["dataset_id"],
            mask_semantics=record["mask_semantics"],
            query_frame_index=0,
            matching_rois=rois[:, None],
            **sample,
        )
