"""采样局部特征，计算相关性与可靠性，再更新位移估计。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from maskecho.geometry.grid import displacement


def sample_features(features, points, stride, offset=0.0):
    """使用真实感受野中心读特征：DINO 中心 6.5+14k；CNN 中心 8k。"""
    coordinates = (points - offset) / stride
    height, width = features.shape[-2:]
    normalized = 2 * (coordinates + 0.5) / coordinates.new_tensor([width, height]) - 1
    grid = normalized[None].expand(len(features), -1, -1, -1)
    return F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)


def sample_batched_features(features, points, stride):
    """批内各自的物理坐标 [B,Hq,Wq,2]；CNN 特征中心为 stride*k。"""
    height, width = features.shape[-2:]
    normalized = 2 * (points / stride + 0.5) / points.new_tensor([width, height]) - 1
    return F.grid_sample(features, normalized, mode="bilinear", padding_mode="border", align_corners=False)


class ReliabilityAggregation(nn.Module):
    """用参考图像相似性和匹配集中度聚合运动特征；不直接平均位移。"""

    def __init__(self, dim=32, sigma_px=64.0, eps=1e-3):
        super().__init__()
        if (
            not isinstance(dim, int)
            or dim < 1
            or not math.isfinite(sigma_px)
            or sigma_px <= 0
            or not math.isfinite(eps)
            or not 0 < eps < 1
        ):
            raise ValueError("Invalid reliability aggregation dimensions or spatial/reliability scale")
        self.dim, self.sigma_px, self.eps = dim, sigma_px, eps
        self.enabled = True
        self.query = nn.Linear(128, dim, bias=False)
        self.key = nn.Linear(128, dim, bias=False)
        self.value = nn.Linear(128, dim, bias=False)
        self.output = nn.Linear(dim, 128, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, source, hidden, statistics, valid, nodes):
        if not self.enabled:
            return torch.zeros_like(hidden)
        batch, channels, height, width = hidden.shape
        appearance = F.layer_norm(source.flatten(2).transpose(1, 2), (channels,))
        query, key = self.query(appearance), self.key(appearance)
        value = self.value(hidden.flatten(2).transpose(1, 2))
        available = valid.any(1).flatten(1)
        reliability = ((1 - statistics[:, 5]) * statistics[:, 6]).clamp(0, 1).detach().flatten(1)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            points = nodes.reshape(-1, 2).float()
            distance_squared = (points[:, None] - points[None]).square().sum(-1)
            logits = query.float() @ key.float().transpose(1, 2) / math.sqrt(self.dim)
            logits = logits - distance_squared / (2 * self.sigma_px**2)
            logits = logits + reliability.clamp_min(self.eps).log()[:, None]
            logits = logits.masked_fill(~available[:, None], -torch.inf)
            # 空样本不对全 -inf 做 softmax；有效性随后再次施加，结果为精确零。
            logits = torch.where(available.any(1)[:, None, None], logits, torch.zeros_like(logits))
            attention = logits.softmax(-1) * available[:, None]
            aggregated = attention @ value.float()
        residual = self.output(aggregated.to(hidden.dtype))
        residual = residual * ((1 - reliability) * available).to(residual.dtype)[..., None]
        return residual.transpose(1, 2).reshape(batch, channels, height, width)


class LocalRefinement(nn.Module):
    """粗位移附近的单次局部相关性细化；只使用图像特征与成像扇区。"""

    def __init__(
        self,
        statistics="none",
        aggregation="none",
        aggregation_dim=32,
        aggregation_sigma_px=64.0,
        aggregation_eps=1e-3,
    ):
        super().__init__()
        if statistics not in ("none", "moments"):
            raise ValueError("Refinement statistics must be none or moments")
        yy, xx = torch.meshgrid(torch.arange(-16, 17, 4), torch.arange(-16, 17, 4), indexing="ij")
        self.register_buffer("offsets", torch.stack((xx, yy), dim=-1).reshape(81, 2).float())
        layers, before = [], 81 * 2 + 128 * 2 + 4
        for channels in (128, 128, 64):
            layers.extend(
                [nn.Conv2d(before, channels, 3, padding=1, bias=False), nn.GroupNorm(8, channels), nn.GELU()]
            )
            before = channels
        layers.append(nn.Conv2d(64, 2, 1))
        self.decoder = nn.Sequential(*layers)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.statistics_projection = nn.Conv2d(7, 128, 1, bias=False) if statistics == "moments" else None
        if self.statistics_projection is not None:
            nn.init.zeros_(self.statistics_projection.weight)
        if aggregation not in ("none", "reliability_attention"):
            raise ValueError("Unknown refinement aggregation")
        if aggregation != "none" and statistics != "moments":
            raise ValueError("Reliability aggregation requires matching moments")
        # 原有参数初始化完成后再创建分支，保持相同 seed 的公共参数一致。
        self.aggregation = (
            ReliabilityAggregation(aggregation_dim, aggregation_sigma_px, aggregation_eps)
            if aggregation == "reliability_attention"
            else None
        )

    def matching_statistics(self, correlation, valid):
        """有效候选的归一化均值、协方差、熵和比例；空候选返回零。"""
        count = valid.sum(1, keepdim=True)
        logits = (correlation.float() / 0.07).masked_fill(~valid, -torch.inf)
        logits = torch.where(count > 0, logits, torch.zeros_like(logits))
        probability = logits.softmax(1) * valid
        offsets = self.offsets.float().T[None, :, :, None, None] / 16
        mean = (probability[:, None] * offsets).sum(2)
        centered = offsets - mean[:, :, None]
        covariance = torch.stack(
            (
                (probability * centered[:, 0].square()).sum(1),
                (probability * centered[:, 0] * centered[:, 1]).sum(1),
                (probability * centered[:, 1].square()).sum(1),
            ),
            dim=1,
        )
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(1, keepdim=True)
        entropy = entropy / count.clamp_min(2).float().log()
        return torch.cat((mean, covariance, entropy, count.float() / len(self.offsets)), dim=1)

    def matching_volume(
        self,
        source,
        target,
        nodes,
        coarse,
        sector,
        source_fine=None,
        target_fine=None,
        *,
        source_points=None,
        target_points=None,
    ):
        batch, _, gh, gw = coarse.shape
        if source_points is None:
            source_points = nodes[None].expand(batch, -1, -1, -1)
        center = source_points + coarse.permute(0, 2, 3, 1) if target_points is None else target_points
        candidates = center[..., None, :] + self.offsets
        flat_candidates = candidates.reshape(batch, gh, gw * 81, 2)
        source_feature = sample_batched_features(source, source_points, 8)
        target_feature = sample_batched_features(target, flat_candidates, 8)
        target_center = sample_batched_features(target, center, 8)
        if source_fine is not None:
            # 两种 CNN 特征的中心分别为 8k、4k；直接在同一物理位置取样，避免先插值改变粗特征。
            source_feature = source_feature + sample_batched_features(source_fine, source_points, 4)
            target_feature = target_feature + sample_batched_features(target_fine, flat_candidates, 4)
            target_center = target_center + sample_batched_features(target_fine, center, 4)
        target_feature = target_feature.reshape(batch, 128, gh, gw, 81)
        source_valid = ((source_points >= 0) & (source_points <= 447)).all(-1)
        valid = ((candidates >= 0) & (candidates <= 447)).all(-1)
        center_valid = ((center >= 0) & (center <= 447)).all(-1)
        if sector is not None:
            source_valid = source_valid & (
                sample_batched_features(sector.float(), source_points, 1)[:, 0] > 0.999
            )
            valid = valid & (
                sample_batched_features(sector.float(), flat_candidates, 1)[:, 0].reshape(batch, gh, gw, 81)
                > 0.999
            )
            center_valid = center_valid & (sample_batched_features(sector.float(), center, 1)[:, 0] > 0.999)
        valid = valid & source_valid[..., None]
        correlation = (
            F.normalize(source_feature.float(), dim=1, eps=1e-6)[..., None]
            * F.normalize(target_feature.float(), dim=1, eps=1e-6)
        ).sum(1)
        correlation = correlation.masked_fill(~valid, 0).permute(0, 3, 1, 2)
        target_center = target_center * center_valid[:, None]
        return correlation, valid.permute(0, 3, 1, 2), source_feature, target_center, source_valid

    def deformed_patch_context(self, source, target, nodes, coarse, sector=None):
        """九点组织邻域沿当前位移场取样；坐标停止梯度，匹配特征保留梯度。"""
        batch, _, gh, gw = coarse.shape
        supports = ((0, 0), (-8, -8), (0, -8), (8, -8), (-8, 0), (8, 0), (-8, 8), (0, 8), (8, 8))
        # 逐邻域点计算，不同时展开 [B,128,H,W,81,9] 的特征体。
        for index, offset in enumerate(supports):
            points = nodes + nodes.new_tensor(offset)
            shifted = torch.stack(
                [displacement(grid, points.reshape(-1, 2)).reshape(gh, gw, 2) for grid in coarse.detach()]
            )
            source_points = points[None].expand(batch, -1, -1, -1)
            correlation, valid, *_ = self.matching_volume(
                source,
                target,
                nodes,
                coarse.detach(),
                sector,
                source_points=source_points,
                target_points=source_points + shifted,
            )
            if index == 0:
                center_valid = valid
                total, count = correlation, valid.float()
            else:
                total, count = total + correlation, count + valid
        mean = (total / count.clamp_min(1)).masked_fill(~center_valid, 0)
        fraction = (count / len(supports)).masked_fill(~center_valid, 0)
        return torch.cat((mean, fraction), dim=1)

    def forward(
        self,
        source,
        target,
        nodes,
        coarse,
        sector=None,
        source_fine=None,
        target_fine=None,
        *,
        context_residual=None,
        matching=None,
    ):
        correlation, valid, source_feature, target_center, source_valid = (
            self.matching_volume(source, target, nodes, coarse, sector, source_fine, target_fine)
            if matching is None
            else matching
        )
        coordinates = (nodes / 447 * 2 - 1).permute(2, 0, 1)[None].expand(len(coarse), -1, -1, -1)
        inputs = torch.cat(
            (correlation, valid.float(), source_feature, target_center, coarse / 447, coordinates), dim=1
        )
        if self.statistics_projection is not None:
            moments = self.matching_statistics(correlation, valid)
            statistics = self.statistics_projection(moments)
            context_residual = statistics if context_residual is None else context_residual + statistics
        if self.aggregation is None:
            decoded = (
                self.decoder(inputs)
                if context_residual is None
                else self.decoder[1:](self.decoder[0](inputs) + context_residual)
            )
        else:
            hidden = self.decoder[0](inputs) + context_residual
            hidden = self.decoder[2](self.decoder[1](hidden))
            hidden = hidden + self.aggregation(source_feature, hidden, moments, valid, nodes)
            decoded = self.decoder[3:](hidden)
        delta = 16 * torch.tanh(decoded.float() / 16)
        available = valid.any(1)
        delta = delta * available[:, None]
        status = dict(
            local_source_nodes=int(source_valid.detach().sum()),
            local_unavailable_nodes=int((source_valid & ~available).detach().sum()),
        )
        return coarse + delta, status
