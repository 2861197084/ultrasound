"""以独立随机流生成有已知对应的合成帧对或短序列。"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from maskecho.geometry.grid import control_coordinates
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
IMAGE_MOTION = {
    k: v
    for k, v in SYNTHETIC_CORRESPONDENCE.items()
    if k not in ("temperature", "neighborhood_px", "center_error_px")
}
IMAGE_MOTION.update(frames=5, max_roundtrip_px=0.01)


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


def _random_field(image, rng, settings):
    device, size = image.device, image.shape[-1]
    theta = math.radians(rng.uniform(-settings["rotation_degrees"], settings["rotation_degrees"]))
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    scales = np.exp(rng.uniform(-settings["log_scale"], settings["log_scale"], 2))
    affine = rotation @ np.array(
        [[scales[0], rng.uniform(-settings["shear"], settings["shear"])], [0.0, scales[1]]]
    )

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    return backward_coordinates(
        size,
        tensor(affine),
        tensor(rng.uniform(-settings["translation_px"], settings["translation_px"], 2)),
        tensor(rng.uniform(-settings["elastic_px"], settings["elastic_px"], 2)),
        tensor(rng.uniform(-math.pi, math.pi, 2)),
    )


def _render(image, sector, field, rng, settings):
    size = image.shape[-1]
    grid = (2 * (field + 0.5) / size - 1)[None]
    warped = F.grid_sample(image, grid, align_corners=False, padding_mode="zeros")
    warped_sector = F.grid_sample(sector.float(), grid, align_corners=False, padding_mode="zeros") > 0.999
    valid = sector.bool() & warped_sector & ((field >= 0) & (field <= size - 1)).all(-1)[None, None]
    target = warped.clamp(0, 1).pow(float(rng.uniform(*settings["gamma_range"]))) * float(
        rng.uniform(*settings["gain_range"])
    )
    noise = torch.as_tensor(
        rng.normal(0.0, settings["noise_std"], tuple(target.shape)), device=image.device, dtype=torch.float32
    )
    return (target + noise).clamp(0, 1) * valid, valid, grid


def synthetic_pair(image, sector, roi, rng, settings):
    """生成一对图像和精确对应；查询只从有效的心肌邻域选择。"""
    device, size = image.device, image.shape[-1]
    field = _random_field(image, rng, settings)
    target, valid, grid = _render(image, sector, field, rng, settings)

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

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


def synthetic_clip(image, sector, rng, settings):
    """以一张灰度图渲染平滑形变，对整段中同一批可见起点求解逐帧真值。"""
    size = image.shape[-1]
    identity = control_coordinates(image, size)
    displacement = _random_field(image, rng, settings) - identity
    # 随机峰值时刻，末帧不强制回到首帧。这是已知二维变换，不赋予生理时相含义。
    peak = rng.uniform(0.5, 1.0)
    phase = torch.linspace(0, math.pi / (2 * peak), settings["frames"], device=image.device)
    offsets = phase[1:, None, None, None].sin() * displacement
    frames, common = [image], sector.bool().clone()
    for field in identity + offsets:
        frame, valid, _ = _render(image, sector, field, rng, settings)
        frames.append(frame)
        common &= valid
    # 所有帧使用同一视野，避免通过移动的黑边推断形变。检查点的整个纹理块。
    interior = F.avg_pool2d(common.float(), 13, 1, 6) > 0.999
    pixels = interior[0, 0].nonzero()
    count = settings["queries"]
    indices = rng.choice(len(pixels), min(8 * count, len(pixels)), replace=False)
    source = pixels[indices].flip(-1).float()
    if len(source) < count:
        raise ValueError("Insufficient source support for synthetic trajectories")

    # 对每个固定起点 p 解 q + u_t(q) = p。只反解稀疏查询，校验回代误差。
    offsets = offsets.permute(0, 3, 1, 2)
    targets = source[None, :, None].expand(len(offsets), -1, -1, -1)
    for _ in range(16):
        shift = sample_batched_features(offsets, targets, 1).permute(0, 2, 3, 1)
        targets = source[None, :, None] - shift
    visible = sample_batched_features(interior.float().expand(len(offsets), -1, -1, -1), targets, 1)
    keep = (visible[:, 0, :, 0] > 0.999).all(0).nonzero().flatten()[:count]
    if len(keep) != count:
        raise ValueError("Insufficient full-clip support for synthetic trajectories")
    targets = targets[:, keep]
    back = targets[:, :, 0] + sample_batched_features(offsets, targets, 1)[:, :, :, 0].transpose(1, 2)
    error = (back - source[keep]).norm(dim=-1).max()
    if not torch.isfinite(error) or error > settings["max_roundtrip_px"]:
        raise ValueError(f"Inconsistent synthetic trajectory, round-trip error {float(error)} px")
    tracks = torch.cat((source[None, keep], targets[:, :, 0]))
    return torch.cat(frames) * common, common, tracks, float(error)


def augmentation_rng(seed, update_index, video_id):
    """按累计更新号复现增强，不消耗样本顺序或网络的随机流。"""
    digest = hashlib.sha256(f"{seed}:{update_index}:{video_id}".encode()).digest()
    augmentation_seed = int.from_bytes(digest[:8], "little")
    return augmentation_seed, np.random.default_rng(augmentation_seed)
