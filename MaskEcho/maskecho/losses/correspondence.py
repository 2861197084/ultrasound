"""合成样本的特征、位移或多阶段对应监督。"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from maskecho.augmentation.correspondence import augmentation_rng, synthetic_pair
from maskecho.geometry.grid import displacement
from maskecho.geometry.observations import matching_roi
from maskecho.models.refinement import sample_batched_features


def correspondence_objective(source, target, source_points, target_points, candidates, valid, temperature):
    """81候选上的软标签交叉熵，除以log(81)，均匀预测的标度为1。"""
    source_feature = F.normalize(sample_batched_features(source.float(), source_points, 8), dim=1, eps=1e-6)
    target_feature = F.normalize(sample_batched_features(target.float(), candidates, 8), dim=1, eps=1e-6)
    logits = (source_feature * target_feature).sum(1) / temperature
    weights = (1 - (candidates - target_points).abs() / 4).clamp_min(0).prod(-1)
    if ((weights > 1e-6) & ~valid).any() or (weights.sum(-1) < 0.999).any():
        raise ValueError("Synthetic correspondence positive support is outside valid candidates")
    weights = weights / weights.sum(-1, keepdim=True)
    logits = logits.masked_fill(~valid, -1e4)
    cross_entropy = -(weights * logits.log_softmax(-1)).sum(-1).mean()
    nearest = (candidates - target_points).square().sum(-1).masked_fill(~valid, torch.inf).argmin(-1)
    rank = (logits > logits.gather(-1, nearest[..., None])).sum(-1) + 1
    return cross_entropy / math.log(81), dict(
        cross_entropy=float(cross_entropy.detach()),
        nearest_top5=float((rank <= 5).float().mean()),
        queries=int(source_points.shape[1]),
    )


def prediction_objective(stages, source_points, target_points, image_size, *, supervise_stages=False):
    """精确对应g(q)→q上的位移监督；1像素Huber损失除以视野边长。"""
    source = source_points.reshape(-1, 2)
    target = target_points.reshape(-1, 2)
    errors = [source + displacement(grid[0].float(), source, image_size) - target for grid in stages]
    losses = [
        F.smooth_l1_loss(error, torch.zeros_like(error), beta=1.0) / (image_size - 1) for error in errors
    ]
    loss = torch.stack(losses).mean() if supervise_stages else losses[-1]
    return loss, dict(
        queries=len(source),
        stage_epe_px=[float(error.detach().norm(dim=-1).mean()) for error in errors],
        stage_loss=[float(value.detach()) for value in losses],
    )


def synthetic_correspondence_loss(
    model, images, sector, sample, settings, seed, update_index, *, mode="features"
):
    """每次更新取一张已有mask的训练帧；独立随机流可由累计更新编号重建。"""
    augmentation_seed, rng = augmentation_rng(seed, update_index, sample["id"])
    mask_index = int(rng.integers(len(sample["mask_frame_indices"])))
    frame = int(sample["mask_frame_indices"][mask_index])
    roi = matching_roi(sample, mask_index, settings["neighborhood_px"])
    roi = torch.as_tensor(roi, device=images.device)[None, None]
    pair, source_points, target_points, candidates, valid = synthetic_pair(
        images[frame : frame + 1], sector, roi, rng, settings
    )
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        if mode == "features":
            features = model.local(pair)
        elif mode in ("final", "stages"):
            encoded = model.encode(pair)
            stages = model.decode(
                tuple(value[:1] for value in encoded),
                tuple(value[1:] for value in encoded),
                sector,
                return_stages=True,
            )
        else:
            raise ValueError("Synthetic correspondence mode must be features, final or stages")
    if mode == "features":
        loss, statistics = correspondence_objective(
            features[:1],
            features[1:],
            source_points,
            target_points,
            candidates,
            valid,
            settings["temperature"],
        )
    else:
        loss, statistics = prediction_objective(
            stages, source_points, target_points, images.shape[-1], supervise_stages=mode == "stages"
        )
    statistics.update(
        mode=mode,
        frame=frame,
        augmentation_seed=augmentation_seed,
        encoded_frames=2,
        backbone_encoded_frames=0 if mode == "features" else 2,
    )
    return loss, statistics
