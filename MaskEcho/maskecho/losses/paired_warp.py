"""约束同一查询点在两次相反扰动下的预测差值。"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from maskecho.augmentation.paired_warp import paired_example
from maskecho.geometry.grid import displacement


def paired_objective(grids, points, delta, image_size):
    """同一 ED 点的两次预测相减，起始坐标抵消。只对学生分支反传。"""
    shift = displacement(grids[0].float() - grids[1].float(), points, image_size)
    loss = F.smooth_l1_loss(shift, delta, beta=1.0)
    return loss, dict(
        difference_error_px=float((shift - delta).detach().norm(dim=1).mean()),
        predicted_difference_px=float(shift.detach().norm(dim=1).mean()),
    )


def paired_warp_loss(
    model, teacher, images, sector, sample, observations, settings, seed, update_index, mode
):
    targets, points, delta, stats = paired_example(
        teacher, images, sector, sample, observations, settings, seed, update_index, mode
    )
    video = torch.cat((images[:1], targets))
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        grids = model.forward_sequence(video, sector, encode_chunk_size=1)["grids"][1:]
    loss, response = paired_objective(grids, points, delta, images.shape[-2:])
    return loss, dict(**stats, **response, unweighted_loss=float(loss.detach()))
