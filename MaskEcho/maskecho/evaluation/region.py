"""用起始轮廓检查心肌区域传播。真实区域只参与起点提取和独立计分。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
from skimage.draw import polygon
from skimage.measure import find_contours

from maskecho.utils.progress import Progress


def contour_queries(mask):
    """保留所有闭环，返回标注网格内的 xy 坐标和各环长度。"""
    rings = find_contours(np.pad(mask, 1), 0.5, fully_connected="high")
    queries = []
    for index, ring in enumerate(sorted(rings, key=len, reverse=True)):
        xy = ring[:, ::-1] - 1
        distances = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        if not np.array_equal(xy[0], xy[-1]) or not (np.diff(distances) > 0).all():
            raise ValueError("Expected a nondegenerate closed HMC-QU contour")
        samples = np.linspace(0, distances[-1], 16 if index else 128, endpoint=False)
        queries.append(np.stack([np.interp(samples, distances, axis) for axis in xy.T], axis=1))
    if not queries:
        raise ValueError("Empty HMC-QU initial region")
    return np.concatenate(queries), np.array([len(q) for q in queries])


def rasterize(points, lengths, shape):
    if points.shape != (sum(lengths), 2) or not np.isfinite(points).all():
        raise ValueError("Invalid contour prediction")
    mask = np.zeros(shape, dtype=bool)
    for xy in np.split(points, np.cumsum(lengths)[:-1]):
        rows, cols = polygon(xy[:, 1], xy[:, 0], shape=shape)
        mask[rows, cols] ^= True
    return mask


def region_metrics(predicted, reference):
    """返回 Dice 和等权双向边界距离。空预测计满对角线距离，不删帧。"""
    if predicted.shape != reference.shape or not reference.any():
        raise ValueError("Expected a nonempty reference on the same grid")
    if not predicted.any():
        return 0.0, float(np.linalg.norm(np.asarray(reference.shape) - 1))
    dice = 2 * (predicted & reference).sum() / (predicted.sum() + reference.sum())
    p, r = (mask & ~binary_erosion(mask) for mask in (predicted, reference))
    assd = (distance_transform_edt(~p)[r].mean() + distance_transform_edt(~r)[p].mean()) / 2
    return float(dice), float(assd)


def _resize_video(images, size):
    height, width = images.shape[-2:]
    coordinates = np.meshgrid(
        np.linspace(0, height - 1, size), np.linspace(0, width - 1, size), indexing="ij"
    )
    resized = [
        map_coordinates(frame[0].astype(np.float64), coordinates, order=1, mode="nearest") for frame in images
    ]
    return np.rint(resized).astype(np.uint8)[:, None]


@torch.inference_mode()
def evaluate_regions(tracker, dataset, device, output_dir, *, progress="auto", progress_interval=30.0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    modes = {"identity": [], "proposal": []}
    dice_total = assd_total = 0.0
    size = tracker.motion.cfg["image_size"]
    scale = (size - 1) / 223
    with Progress(
        len(dataset), "HMC-QU", mode=progress, interval=progress_interval, multiline=True
    ) as display:
        for index, sample in enumerate(dataset):
            masks = dataset.reference_masks(index)
            points, lengths = contour_queries(masks[0])
            video = _resize_video(sample["images"], size)
            result = tracker(
                torch.as_tensor(video, device=device),
                torch.as_tensor(points * scale, dtype=torch.float32, device=device),
                torch.ones((size, size), dtype=torch.bool, device=device),
                timestamps=torch.as_tensor(sample["timestamps"], device=device),
            )
            tracks = result["points"].cpu().numpy().astype(np.float64) / scale
            if tracks.shape != (len(masks), len(points), 2) or not np.allclose(
                tracks[0], points, atol=1e-4, rtol=0
            ):
                raise ValueError(f"Invalid HMC-QU trajectory shape or first frame: {sample['id']}")
            values = {}
            for mode, trajectory in (
                ("identity", np.broadcast_to(points, tracks.shape)),
                ("proposal", tracks),
            ):
                scores, empty = [], 0
                for t in range(1, len(masks)):
                    region = rasterize(trajectory[t], lengths, masks[t].shape)
                    scores.append(region_metrics(region, masks[t]))
                    empty += int(not region.any())
                values[mode] = np.array(scores)
                modes[mode].append(
                    dict(
                        id=sample["id"],
                        frames=len(scores),
                        empty_predictions=empty,
                        dice=float(values[mode][:, 0].mean()),
                        assd_px=float(values[mode][:, 1].mean()),
                    )
                )
            np.savez_compressed(
                output_dir / f"{sample['id']}.npz",
                points_224=tracks,
                query_224=points,
                ring_lengths=lengths,
                raw_frame_indices=sample["raw_frame_indices"],
                proposal_dice_assd_px=values["proposal"],
                identity_dice_assd_px=values["identity"],
            )
            dice_total += modes["proposal"][-1]["dice"]
            assd_total += modes["proposal"][-1]["assd_px"]
            display.update(Dice=f"{dice_total / (index + 1):.2%}", ASSD=f"{assd_total / (index + 1):.3f}px")
    result = dict(dataset="HMC-QU", external_test=True, query_frame_excluded=True, grid_size=224)
    for mode, rows in modes.items():
        count = sum(r["frames"] for r in rows)
        if (len({r["id"] for r in rows}), len(rows), count) != (107, 107, 2201):
            raise ValueError("HMC-QU coverage differs from the verified release")
        result[mode] = dict(
            summary={key: float(np.mean([r[key] for r in rows])) for key in ("dice", "assd_px")},
            video_count=len(rows),
            frames=count,
            empty_predictions=sum(r["empty_predictions"] for r in rows),
            videos=rows,
        )
    return result
