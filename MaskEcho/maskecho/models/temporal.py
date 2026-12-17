"""整周期时序残差。可聚合图像特征，或直接比较预测轨迹周围的局部纹理。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from maskecho.models.refinement import sample_batched_features


class PatchCorrelationHead(nn.Module):
    """在同一初步轨迹上比较首帧和相邻帧。所有目标帧同步修正，不递推坐标。"""

    # 7×7 纹理块和 7×7 搜索窗共用间距 2 px 的 13×13 采样格。
    size = 7
    spacing = 2

    def __init__(self, hidden_channels=64, *, pyramid=False, smoothing=False):
        super().__init__()
        self.pyramid = pyramid
        self.smoothing = smoothing
        offsets = torch.arange(1 - self.size, self.size).float() * self.spacing
        yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
        self.register_buffer("offsets", torch.stack((xx, yy), -1).flatten(0, 1), persistent=False)
        self.volume_size = 3 * self.size**2
        # 三个相关体及各自的有效位置，另有 2 个位移、2 个帧间增量和 2 个时间通道。
        self.projection = nn.Conv3d(2 * self.volume_size + 6, hidden_channels, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(
                    hidden_channels,
                    hidden_channels,
                    (3, 1, 1),
                    padding=(lag, 0, 0),
                    dilation=(lag, 1, 1),
                    bias=False,
                ),
                nn.GroupNorm(8, hidden_channels),
                nn.GELU(),
                nn.Conv3d(hidden_channels, hidden_channels, (1, 3, 3), padding=(0, 1, 1), bias=False),
                nn.GroupNorm(8, hidden_channels),
                nn.GELU(),
            )
            for lag in (1, 2, 4)
        )
        self.output = nn.Conv3d(hidden_channels, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _patches(self, pixels, inside):
        """去均值并归一化。扇区不完整或灰度标准差不足一级的窗口不参与匹配。"""
        size = self.size
        centered = pixels - pixels.mean(-1, keepdim=True)
        norm = torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
        valid = inside.all(-1) & (norm[..., 0] >= size / 255)
        return centered / norm.clamp_min(1e-6), valid

    @torch.no_grad()
    def correlations(self, video, nodes, grids, sector, *, scale=1):
        """只将灰度匹配作为观测量，位置不经取样反传。输出顺序为首帧、上一帧、下一帧。"""
        length, _, height, width = grids.shape
        size, radius = self.size, self.size // 2
        centers = nodes[None] + grids.permute(0, 2, 3, 1)
        points = centers.reshape(length, -1, 1, 2) + self.offsets * scale
        with torch.autocast(device_type=video.device.type, enabled=False):
            support = torch.ones_like(video[:1]) if sector is None else sector.float().reshape_as(video[:1])
            if scale == 2:
                # 粗层在原像素坐标上低通后加倍采样间距。滤波窗口也须完全落在扇区内。
                video = F.avg_pool2d(video.float(), 3, 1, 1)
                support = (F.avg_pool2d(support.float(), 3, 1, 1) > 0.999).float()
            elif scale != 1:
                raise ValueError("Patch correlation supports scales 1 and 2")
            area = 2 * size - 1
            shape = (length, height * width, area, area)
            pixels = sample_batched_features(video.float(), points, 1).reshape(shape)
            sampled = sample_batched_features(support.expand_as(video), points, 1).reshape(shape)
            in_frame = ((points >= 0) & (points <= video.shape[-1] - 1)).all(-1)
            inside = (sampled > 0.999) & in_frame.reshape(shape)
            center = slice(radius, radius + size)
            template, usable = self._patches(
                pixels[:, :, center, center].flatten(2), inside[:, :, center, center].flatten(2)
            )
            times = torch.arange(length, device=video.device)
            refs = torch.stack((times * 0, times - 1, times + 1), dim=1)
            present = (refs >= 0) & (refs < length)
            refs = refs.clamp(0, length - 1)
            # 分块展开候选窗口，显存不随 T×节点数×候选数×纹理面积同时增长。
            parts = []
            for start in range(0, length, 4):
                batch = slice(start, start + 4)
                windows = [
                    value[batch]
                    .unfold(2, size, 1)
                    .unfold(3, size, 1)
                    .reshape(-1, height * width, size**2, size**2)
                    for value in (pixels, inside)
                ]
                candidates, valid = self._patches(*windows)
                anchors = template[refs[batch]].transpose(1, 2)
                allowed = usable[refs[batch]].transpose(1, 2) & present[batch, None, :]
                allowed &= inside[:1, :, size - 1, size - 1, None]
                mask = valid[:, :, None] & allowed[..., None]
                scores = anchors @ candidates.transpose(-1, -2)
                parts.append(torch.cat((scores.masked_fill(~mask, 0), mask.float()), 2).flatten(2))
            return torch.cat(parts).transpose(1, 2).reshape(length, -1, height, width)

    def inputs(self, video, nodes, grids, sector, times, *, scale=1):
        evidence = self.correlations(video, nodes, grids, sector, scale=scale)
        flow = grids.detach() / scale
        increment = torch.diff(flow, dim=0, prepend=flow[:1])
        return torch.cat((evidence, flow / 32, increment / 6, times), dim=1)

    def refine(self, video, nodes, grids, sector, times):
        """两个尺度共享同一预测头。粗修正直接回传梯度，再取样的坐标不回传梯度。"""
        if not self.pyramid:
            inputs = self.inputs(video, nodes, grids, sector, times)
            return self(inputs), inputs, None
        coarse = 2 * self(self.inputs(video, nodes, grids, sector, times, scale=2))
        coarse = torch.cat((torch.zeros_like(coarse[:1]), coarse[1:]))
        centers = grids + coarse
        inputs = self.inputs(video, nodes, centers, sector, times)
        return coarse + self(inputs), inputs, centers

    @staticmethod
    def smooth_residual(delta, available):
        """只在同帧有匹配证据的相邻控制点之间平均修正量，不向无证据位置填值。"""
        weights = available.float()
        # 两次 2×2 求和等价于 [1,2,1] 的二维可分离核，中心点权重大于邻居。
        values = torch.cat((delta * weights, weights), 1)
        pooled = F.avg_pool2d(values, 2, 1, 1, divisor_override=1)
        pooled = F.avg_pool2d(pooled, 2, 1, divisor_override=1)
        return weights * pooled[:, :2] / pooled[:, 2:].clamp_min(1)

    def forward(self, values):
        available = values[:, self.volume_size : 2 * self.volume_size].any(1, keepdim=True)
        hidden = self.projection(values.transpose(0, 1)[None])
        for block in self.blocks:
            hidden = hidden + block(hidden)
        delta = self.output(hidden)[0].transpose(0, 1).float()
        limit = self.spacing * (self.size // 2)
        delta = limit * torch.tanh(delta / limit)
        return self.smooth_residual(delta, available) if self.smoothing else delta * available


class ConvGRUCell(nn.Module):
    """控制网格上的 GRU；不按时间截断隐状态。"""

    def __init__(self, input_channels, hidden_channels=64):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, value, hidden):
        reset, update = self.gates(torch.cat((value, hidden), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((value, reset * hidden), dim=1)).tanh()
        return (1 - update) * hidden + update * candidate


class BidirectionalTemporalHead(nn.Module):
    """全序列双向状态，零初始化残差使公共帧对网络的初始输出保持一致。"""

    def __init__(self, input_channels=132, hidden_channels=64):
        super().__init__()
        self.forward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.backward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.output = nn.Conv2d(2 * hidden_channels, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        states = []
        for cell, indices in (
            (self.forward_cell, range(len(values))),
            (self.backward_cell, range(len(values) - 1, -1, -1)),
        ):
            hidden = values.new_zeros(1, cell.hidden_channels, *values.shape[-2:])
            result = []
            for t in indices:
                hidden = cell(values[t : t + 1], hidden)
                result.append(hidden)
            states.append(torch.cat(result if cell is self.forward_cell else result[::-1]))
        return self.output(torch.cat(states, dim=1)).float()
