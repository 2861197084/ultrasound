"""用训练帧的已知形变监督局部对应特征或实际位移；不读取真实点轨迹。"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from .motion import sample_batched_features
from .correction import displacement
from .observations import matching_roi


SYNTHETIC_CORRESPONDENCE = dict(
    queries=256, temperature=.07, neighborhood_px=16., translation_px=24.,
    rotation_degrees=10., log_scale=.12, shear=.1, elastic_px=6.,
    center_error_px=12., gamma_range=[.8, 1.2], gain_range=[.85, 1.15], noise_std=.015)


def backward_coordinates(size, affine, translation, amplitude, phase):
    """目标像素 q 对应的源位置 g(q)；方向固定为 target → source。"""
    yy, xx = torch.meshgrid(torch.arange(size, device=affine.device, dtype=torch.float32),
                            torch.arange(size, device=affine.device, dtype=torch.float32), indexing="ij")
    points = torch.stack((xx, yy), dim=-1)
    centered = points-(size-1)/2
    wave = torch.sin(2*math.pi*points[..., 0]/(size-1)+phase[0])*torch.sin(
        2*math.pi*points[..., 1]/(size-1)+phase[1])
    return centered @ affine.T+(size-1)/2+translation+wave[..., None]*amplitude


def synthetic_pair(image, sector, roi, rng, settings):
    """生成一对图像和精确对应；查询只从有效的心肌邻域选择。"""
    device, size = image.device, image.shape[-1]
    theta = math.radians(rng.uniform(-settings["rotation_degrees"], settings["rotation_degrees"]))
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    scales = np.exp(rng.uniform(-settings["log_scale"], settings["log_scale"], 2))
    affine = rotation @ np.array([[scales[0], rng.uniform(-settings["shear"], settings["shear"])], [0., scales[1]]])
    tensor = lambda value: torch.as_tensor(value, device=device, dtype=torch.float32)
    field = backward_coordinates(size, tensor(affine),
        tensor(rng.uniform(-settings["translation_px"], settings["translation_px"], 2)),
        tensor(rng.uniform(-settings["elastic_px"], settings["elastic_px"], 2)),
        tensor(rng.uniform(-math.pi, math.pi, 2)))
    grid = (2*(field+.5)/size-1)[None]
    warped = F.grid_sample(image, grid, align_corners=False, padding_mode="zeros")
    warped_sector = F.grid_sample(sector.float(), grid, align_corners=False, padding_mode="zeros") > .999
    valid = sector.bool() & warped_sector & ((field >= 0) & (field <= size-1)).all(-1)[None, None]
    target = (warped.clamp(0, 1).pow(float(rng.uniform(*settings["gamma_range"])))
              *float(rng.uniform(*settings["gain_range"])))
    target = (target+tensor(rng.normal(0., settings["noise_std"], tuple(target.shape)))).clamp(0, 1)*valid
    warped_roi = F.grid_sample(roi.float(), grid, align_corners=False, padding_mode="zeros") > .999
    # 四个双线性软标签候选均在真实位置周围4px内；预留完整有效邻域。
    eligible = warped_roi & (F.avg_pool2d(valid.float(), 9, 1, 4) > .999)
    locations = eligible[0, 0].nonzero().cpu().numpy()
    if not len(locations):
        raise ValueError("Synthetic correspondence has no valid myocardial queries")
    selected = locations[rng.choice(len(locations), min(settings["queries"], len(locations)), replace=False)]
    target_points = tensor(selected[:, ::-1].copy()).reshape(1, -1, 1, 2)
    source_points = field[selected[:, 0], selected[:, 1]].reshape(1, -1, 1, 2)
    yy, xx = torch.meshgrid(torch.arange(-16, 17, 4, device=device),
                            torch.arange(-16, 17, 4, device=device), indexing="ij")
    offsets = torch.stack((xx, yy), dim=-1).reshape(1, 1, 81, 2)
    errors = tensor(rng.uniform(-settings["center_error_px"], settings["center_error_px"], target_points.shape))
    candidates = target_points+errors+offsets
    candidate_valid = ((candidates >= 0) & (candidates <= size-1)).all(-1)
    candidate_valid &= sample_batched_features(valid.float(), candidates, 1)[:, 0] > .999
    return torch.cat((image, target)), source_points, target_points, candidates, candidate_valid


def correspondence_objective(source, target, source_points, target_points, candidates, valid, temperature):
    """81候选上的软标签交叉熵，除以log(81)，均匀预测的标度为1。"""
    source_feature = F.normalize(sample_batched_features(source.float(), source_points, 8), dim=1, eps=1e-6)
    target_feature = F.normalize(sample_batched_features(target.float(), candidates, 8), dim=1, eps=1e-6)
    logits = (source_feature*target_feature).sum(1)/temperature
    weights = (1-(candidates-target_points).abs()/4).clamp_min(0).prod(-1)
    if ((weights > 1e-6) & ~valid).any() or (weights.sum(-1) < .999).any():
        raise ValueError("Synthetic correspondence positive support is outside valid candidates")
    weights = weights/weights.sum(-1, keepdim=True)
    logits = logits.masked_fill(~valid, -1e4)
    cross_entropy = -(weights*logits.log_softmax(-1)).sum(-1).mean()
    nearest = (candidates-target_points).square().sum(-1).masked_fill(~valid, torch.inf).argmin(-1)
    rank = (logits > logits.gather(-1, nearest[..., None])).sum(-1)+1
    return cross_entropy/math.log(81), dict(cross_entropy=float(cross_entropy.detach()),
        nearest_top5=float((rank <= 5).float().mean()), queries=int(source_points.shape[1]))


def prediction_objective(stages, source_points, target_points, image_size, *, supervise_stages=False):
    """精确对应g(q)→q上的位移监督；1像素Huber损失除以视野边长。"""
    source = source_points.reshape(-1, 2)
    target = target_points.reshape(-1, 2)
    errors = [source+displacement(grid[0].float(), source, image_size)-target for grid in stages]
    losses = [F.smooth_l1_loss(error, torch.zeros_like(error), beta=1.)/(image_size-1) for error in errors]
    loss = torch.stack(losses).mean() if supervise_stages else losses[-1]
    return loss, dict(queries=len(source), stage_epe_px=[float(error.detach().norm(dim=-1).mean()) for error in errors],
                     stage_loss=[float(value.detach()) for value in losses])


def augmentation_rng(seed, update_index, video_id):
    """按累计更新号复现增强，不消耗样本顺序或网络的随机流。"""
    digest = hashlib.sha256(f"{seed}:{update_index}:{video_id}".encode()).digest()
    augmentation_seed = int.from_bytes(digest[:8], "little")
    return augmentation_seed, np.random.default_rng(augmentation_seed)


def synthetic_correspondence_loss(model, images, sector, sample, settings, seed, update_index, *, mode="features"):
    """每次更新取一张已有mask的训练帧；独立随机流可由累计更新编号重建。"""
    augmentation_seed, rng = augmentation_rng(seed, update_index, sample["id"])
    mask_index = int(rng.integers(len(sample["mask_frame_indices"])))
    frame = int(sample["mask_frame_indices"][mask_index])
    roi = matching_roi(sample, mask_index, settings["neighborhood_px"])
    roi = torch.as_tensor(roi, device=images.device)[None, None]
    pair, source_points, target_points, candidates, valid = synthetic_pair(
        images[frame:frame+1], sector, roi, rng, settings)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        if mode == "features":
            features = model.local(pair)
        elif mode in ("final", "stages"):
            encoded = model.encode(pair)
            stages = model.decode(tuple(value[:1] for value in encoded), tuple(value[1:] for value in encoded),
                                  sector, return_stages=True)
        else:
            raise ValueError("Synthetic correspondence mode must be features, final or stages")
    if mode == "features":
        loss, statistics = correspondence_objective(features[:1], features[1:], source_points,
            target_points, candidates, valid, settings["temperature"])
    else:
        loss, statistics = prediction_objective(stages, source_points, target_points, images.shape[-1],
                                                supervise_stages=mode == "stages")
    statistics.update(mode=mode, frame=frame, augmentation_seed=augmentation_seed, encoded_frames=2,
                      backbone_encoded_frames=0 if mode == "features" else 2)
    return loss, statistics
