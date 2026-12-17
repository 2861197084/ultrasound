"""只读取通过病例隔离和图像覆盖检查的 CAMUS 训练样本。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from maskecho.data.multisource.cache import ENDPOINT_POLICY
from maskecho.data.multisource.manifest import load_manifest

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


class CamusMaskDataset:
    """每个训练病例只使用 ED 和 ES 的人工心肌标注。"""

    def __init__(self, root, split="train", sources=None):
        if split != "train" or sources not in (None, ["camus"]):
            raise ValueError("Mask pretraining accepts CAMUS training patients only")
        self.root = Path(root)
        self.manifest = load_manifest(self.root)
        self.records = self.manifest["records"]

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
            or height != ENDPOINT_POLICY["output_size"]
            or height != width
            or count != 2
            or not 2 <= length <= 16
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
        masks = sample["masks"][:, 0]
        sector = sample["sector_mask"]
        if not all(
            m.any() and (m & sector).sum() / m.sum() >= ENDPOINT_POLICY["minimum_mask_sector_coverage"]
            for m in masks
        ):
            raise ValueError(f"Mask has insufficient ultrasound image support: {record['id']}")
        rois = np.stack([distance_transform_edt(~m) <= 16 for m in masks])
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
