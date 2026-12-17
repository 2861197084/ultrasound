"""预训练的选帧策略、统一影像网格与样本写入。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    label,
)
from skimage.morphology import convex_hull_image

from maskecho.utils.experiment import sha256

ENDPOINT_POLICY = dict(
    max_frames=16,
    masks_per_video=2,
    output_size=448,
    mask_semantics="myocardium",
    source_split="train",
    image_sector="convex_hull_of_largest_opened_image_component",
    minimum_mask_sector_coverage=0.95,
    point_trajectory_supervision=False,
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


def choose_frames(first, last):
    if first >= last:
        raise ValueError("Two distinct annotated frames are required")
    return np.rint(np.linspace(first, last, min(16, last - first + 1))).astype(np.int64)


def image_sector(images):
    support = np.max(images, axis=(0, 1)) > 5
    support = binary_opening(binary_closing(support, iterations=2))
    components, _ = label(support)
    areas = np.bincount(components.ravel())
    areas[0] = 0
    if not areas.any():
        raise ValueError("Image contains no ultrasound foreground")
    # 凸包保留与扇区外黑区相连的暗心腔；开运算移除文字和细 ECG 线。
    return convex_hull_image(components == areas.argmax())


def square_stack(array, size=448, nearest=False):
    """等距原始网格居中补方形；图像、标注与有效域共用几何。"""
    height, width = array.shape[-2:]
    side = max(height, width)
    padded = np.zeros((*array.shape[:-2], side, side), dtype=array.dtype)
    top, left = (side - height) // 2, (side - width) // 2
    padded[..., top : top + height, left : left + width] = array
    return resize_planes(padded, size, nearest=nearest)


def write_sample(output, record, images, masks, indices, fps, boundary_valid):
    if images.ndim == 3:
        images = images[:, None]
    if masks.ndim == 3:
        masks = masks[:, None]
    sector = image_sector(images)
    positions = np.array([0, len(indices) - 1], dtype=np.int64)
    if (
        images.dtype != np.uint8
        or masks.shape[0] != 2
        or not 2 <= len(indices) == len(images) <= 16
        or not (np.diff(indices) > 0).all()
        or images.shape[-2:] != masks.shape[-2:]
        or not all((m[0] & sector).any() for m in masks)
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"Invalid image/mask alignment or frame rate: {record['id']}")
    file = Path("training") / record["dataset_id"] / f"{record['id']}.npz"
    target = output / file
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        images=images,
        masks=masks.astype(bool),
        raw_frame_indices=indices,
        timestamps=indices.astype(np.float64) / fps,
        mask_frame_indices=positions,
        sector_mask=sector.astype(bool),
        boundary_valid_masks=boundary_valid.astype(bool),
    )
    return dict(
        record,
        training_file=str(file),
        sha256=sha256(target),
        frames=len(images),
        annotated_frames=indices[positions].tolist(),
        masks=len(positions),
        mask_sector_coverage=[float((m[0] & sector).sum() / m.sum()) for m in masks],
        native_cache_shape=list(images.shape[-2:]),
    )
