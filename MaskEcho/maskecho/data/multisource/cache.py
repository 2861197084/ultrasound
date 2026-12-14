"""预训练的选帧策略、统一影像网格与样本写入。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    label,
)
from skimage.morphology import convex_hull_image

from maskecho.data.multisource.dataset import resize_planes
from maskecho.utils.experiment import sha256

ENDPOINT_POLICY = dict(
    max_frames=16,
    masks_per_video=2,
    output_size=448,
    cavity_matching_band_px=16,
    seed=0,
    echonet_boundary="lateral_and_apical_contour_before_85_percent_long_axis",
    image_sector="convex_hull_of_largest_opened_image_component",
    minimum_mask_sector_coverage=0.95,
    point_trajectory_supervision=False,
)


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


def write_sample(
    output, record, images, masks, indices, fps, boundary_valid, sector=None, mask_frame_indices=None
):
    if images.ndim == 3:
        images = images[:, None]
    if masks.ndim == 3:
        masks = masks[:, None]
    sector = image_sector(images) if sector is None else sector
    positions = (
        np.array([0, len(indices) - 1], dtype=np.int64)
        if mask_frame_indices is None
        else np.asarray(mask_frame_indices, np.int64)
    )
    if (
        images.dtype != np.uint8
        or not 2 <= masks.shape[0] == len(positions) <= len(images) <= 16
        or positions[0] != 0
        or positions[-1] != len(images) - 1
        or not (np.diff(positions) > 0).all()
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


ANNOTATED_POLICY = dict(
    ENDPOINT_POLICY,
    masks_per_video="all_usable_selected_frames_2_to_16",
    frame_selection="annotated_frames_first_then_uniform_real_frames; endpoints_annotated",
    source_splits="all_original_splits_used_for_pretraining; original_split_preserved",
    fixed_two_endpoint_sources=["echonet_dynamic", "camus", "synthetic_camus"],
    contour_semantics="open_endocardial_path; no_region_truth; exterior_16px_texture_band_no_base_cap",
)


BASE_SOURCES = frozenset(("echonet_dynamic", "camus", "cardiacudc", "synthetic_camus", "segrwma"))


def annotated_selection(available, max_frames=16):
    """优先标注真实帧，超预算均匀选标注；余量在两端之间补真实帧。"""
    available = np.unique(np.asarray(available, np.int64))
    if len(available) < 2:
        raise ValueError("At least two distinct usable annotations are required")
    if len(available) > max_frames:
        available = available[np.rint(np.linspace(0, len(available) - 1, max_frames)).astype(int)]
    capacity = min(max_frames, int(available[-1] - available[0] + 1))
    selected = set(available.tolist())
    for frame in np.rint(np.linspace(available[0], available[-1], capacity)).astype(int):
        if len(selected) < capacity:
            selected.add(int(frame))
    for frame in range(int(available[0]), int(available[-1]) + 1):
        if len(selected) == capacity:
            break
        selected.add(frame)
    indices = np.array(sorted(selected), np.int64)
    return indices, np.searchsorted(indices, available)


def reused_record(record, reuse_root, output, original_split):
    result = dict(
        record,
        split="train",
        original_split=record.get("original_split", original_split),
        sampling_group=record.get("sampling_group", record["id"]),
    )
    result["training_file"] = os.path.relpath(reuse_root / record["training_file"], output)
    result["cache_reused_from"] = os.path.relpath(reuse_root / "manifest.json", output)
    if sha256(output / result["training_file"]) != result["sha256"]:
        raise ValueError(f"Reused cache checksum mismatch: {record['id']}")
    return result
