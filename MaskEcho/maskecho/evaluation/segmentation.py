"""分割器验证及边界距离的毫米指标，按视频再按检查聚合。"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.spatial import cKDTree

from maskecho.geometry.boundaries import sample_boundary, signed_distance
from maskecho.utils.progress import Progress


def boundary_metrics_mm(prediction, target, pixel_to_mm):
    """对称平均表面距离与 HD95；空预测显式返回 null 并计数。"""
    if not prediction.any():
        return dict(assd_mm=None, hd95_mm=None, empty_prediction=True)
    if not target.any():
        raise ValueError("Validation target is empty")
    transform = np.asarray(pixel_to_mm)
    curves = []
    for mask in (prediction, target):
        xy = sample_boundary(signed_distance(mask), 1024)
        curves.append(xy @ transform[:2, :2].T + transform[:2, 2])
    distances = [cKDTree(curves[1]).query(curves[0])[0], cKDTree(curves[0]).query(curves[1])[0]]
    return dict(
        assd_mm=float((distances[0].mean() + distances[1].mean()) / 2),
        hd95_mm=float(np.percentile(np.concatenate(distances), 95)),
        empty_prediction=False,
    )


def aggregate(records, key):
    """先三个帧 → 视频，再同检查的视频 → 检查，最后检查等权。"""
    videos = defaultdict(list)
    for row in records:
        if row[key] is not None:
            videos[(row["exam_id"], row["id"])].append(row[key])
    exams = defaultdict(list)
    for (exam, _), values in videos.items():
        exams[exam].append(float(np.mean(values)))
    return float(np.mean([np.mean(v) for v in exams.values()])) if exams else None


@torch.inference_mode()
def validate(model, loader, device, detailed=False, *, progress="off", progress_interval=30.0):
    model.eval()
    rows = []
    desc = "Export segmentation" if detailed else "Validate segmentation"
    with Progress(
        len(loader.dataset), desc, unit="frame", mode=progress, interval=progress_interval, multiline=True
    ) as display:
        for batch in loader:
            images = batch["image"].to(device).float() / 255
            masks = batch["mask"].to(device)
            sector = batch["sector"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                prediction = model.predict(images, sector)["mask"]
            axes = (1, 2, 3)
            intersection = (prediction & masks).sum(axes)
            dice = (2 * intersection / (prediction.sum(axes) + masks.sum(axes)).clamp_min(1)).cpu().numpy()
            for j, index in enumerate(batch["index"].tolist()):
                meta = loader.dataset.metadata[index]
                row = dict(
                    id=meta["id"],
                    exam_id=meta["exam_id"],
                    frame_index=meta["frame_index"],
                    dice=float(dice[j]),
                    empty_prediction=not bool(prediction[j].any()),
                )
                if detailed:
                    row.update(
                        boundary_metrics_mm(
                            prediction[j, 0].cpu().numpy(), masks[j, 0].cpu().numpy(), meta["pixel_to_mm"]
                        )
                    )
                rows.append(row)
            display.update(len(images), Dice=f"{aggregate(rows, 'dice'):.2%}")
    result = dict(
        dice_exam=aggregate(rows, "dice"),
        frames=len(rows),
        videos=len({r["id"] for r in rows}),
        exams=len({r["exam_id"] for r in rows}),
        empty_predictions=sum(r["empty_prediction"] for r in rows),
    )
    if detailed:
        result.update(
            assd_mm_exam_nonempty=aggregate(rows, "assd_mm"),
            hd95_mm_exam_nonempty=aggregate(rows, "hd95_mm"),
            boundary_distance_frames=sum(r["assd_mm"] is not None for r in rows),
        )
    return result, rows
