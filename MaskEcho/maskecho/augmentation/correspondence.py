"""以独立随机流生成有已知对应的合成帧对。"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from maskecho.models.refinement import sample_batched_features

SYNTHETIC_CORRESPONDENCE = dict(
    queries=256,
    temperature=0.07,
    neighborhood_px=16.0,
    translation_px=24.0,
    rotation_degrees=10.0,
    log_scale=0.12,
    shear=0.1,
    elastic_px=6.0,
    center_error_px=12.0,
    gamma_range=[0.8, 1.2],
    gain_range=[0.85, 1.15],
    noise_std=0.015,
)


def backward_coordinates(size, affine, translation, amplitude, phase):
    """目标像素 q 对应的源位置 g(q)；方向固定为 target → source。"""
    yy, xx = torch.meshgrid(
        torch.arange(size, device=affine.device, dtype=torch.float32),
        torch.arange(size, device=affine.device, dtype=torch.float32),
        indexing="ij",
    )
    points = torch.stack((xx, yy), dim=-1)
    centered = points - (size - 1) / 2
    wave = torch.sin(2 * math.pi * points[..., 0] / (size - 1) + phase[0]) * torch.sin(
        2 * math.pi * points[..., 1] / (size - 1) + phase[1]
    )
    return centered @ affine.T + (size - 1) / 2 + translation + wave[..., None] * amplitude


def synthetic_pair(image, sector, roi, rng, settings):
    """生成一对图像和精确对应；查询只从有效的心肌邻域选择。"""
    device, size = image.device, image.shape[-1]
    theta = math.radians(rng.uniform(-settings["rotation_degrees"], settings["rotation_degrees"]))
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    scales = np.exp(rng.uniform(-settings["log_scale"], settings["log_scale"], 2))
    affine = rotation @ np.array(
        [[scales[0], rng.uniform(-settings["shear"], settings["shear"])], [0.0, scales[1]]]
    )

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    field = backward_coordinates(
        size,
        tensor(affine),
        tensor(rng.uniform(-settings["translation_px"], settings["translation_px"], 2)),
        tensor(rng.uniform(-settings["elastic_px"], settings["elastic_px"], 2)),
        tensor(rng.uniform(-math.pi, math.pi, 2)),
    )
    grid = (2 * (field + 0.5) / size - 1)[None]
    warped = F.grid_sample(image, grid, align_corners=False, padding_mode="zeros")
    warped_sector = F.grid_sample(sector.float(), grid, align_corners=False, padding_mode="zeros") > 0.999
    valid = sector.bool() & warped_sector & ((field >= 0) & (field <= size - 1)).all(-1)[None, None]
    target = warped.clamp(0, 1).pow(float(rng.uniform(*settings["gamma_range"]))) * float(
        rng.uniform(*settings["gain_range"])
    )
    target = (target + tensor(rng.normal(0.0, settings["noise_std"], tuple(target.shape)))).clamp(
        0, 1
    ) * valid
    warped_roi = F.grid_sample(roi.float(), grid, align_corners=False, padding_mode="zeros") > 0.999
    # 四个双线性软标签候选均在真实位置周围4px内；预留完整有效邻域。
    eligible = warped_roi & (F.avg_pool2d(valid.float(), 9, 1, 4) > 0.999)
    locations = eligible[0, 0].nonzero().cpu().numpy()
    if not len(locations):
        raise ValueError("Synthetic correspondence has no valid myocardial queries")
    selected = locations[rng.choice(len(locations), min(settings["queries"], len(locations)), replace=False)]
    target_points = tensor(selected[:, ::-1].copy()).reshape(1, -1, 1, 2)
    source_points = field[selected[:, 0], selected[:, 1]].reshape(1, -1, 1, 2)
    yy, xx = torch.meshgrid(
        torch.arange(-16, 17, 4, device=device), torch.arange(-16, 17, 4, device=device), indexing="ij"
    )
    offsets = torch.stack((xx, yy), dim=-1).reshape(1, 1, 81, 2)
    errors = tensor(
        rng.uniform(-settings["center_error_px"], settings["center_error_px"], target_points.shape)
    )
    candidates = target_points + errors + offsets
    candidate_valid = ((candidates >= 0) & (candidates <= size - 1)).all(-1)
    candidate_valid &= sample_batched_features(valid.float(), candidates, 1)[:, 0] > 0.999
    return torch.cat((image, target)), source_points, target_points, candidates, candidate_valid


def augmentation_rng(seed, update_index, video_id):
    """按累计更新号复现增强，不消耗样本顺序或网络的随机流。"""
    digest = hashlib.sha256(f"{seed}:{update_index}:{video_id}".encode()).digest()
    augmentation_seed = int.from_bytes(digest[:8], "little")
    return augmentation_seed, np.random.default_rng(augmentation_seed)
