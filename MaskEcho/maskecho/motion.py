"""DINOv2 + Q/V LoRA、局部纹理与 ED 直接位移网格；不使用点轨迹监督。"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .correction import GeometryCorrector, control_coordinates, displacement, track_points
from .experiment import ROOT, sha256
from .observations import wall_observation
from .segmentation import GeometryPredictor


class LoRAQKV(nn.Module):
    """冻结原始 QKV，仅在 Q 和 V 添加低秩更新；K 保持不变。"""
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        dim = base.in_features
        self.q_a, self.q_b = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        self.v_a, self.v_b = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.q_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)
        self.scale = alpha/rank

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat((q+self.scale*self.q_b(self.q_a(x)), k,
                          v+self.scale*self.v_b(self.v_a(x))), dim=-1)


def sample_features(features, points, stride, offset=0.):
    """使用真实感受野中心读特征：DINO 中心 6.5+14k；CNN 中心 8k。"""
    coordinates = (points-offset)/stride
    height, width = features.shape[-2:]
    normalized = 2*(coordinates+.5)/coordinates.new_tensor([width, height])-1
    grid = normalized[None].expand(len(features), -1, -1, -1)
    return F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)


def sample_batched_features(features, points, stride):
    """批内各自的物理坐标 [B,Hq,Wq,2]；CNN 特征中心为 stride*k。"""
    height, width = features.shape[-2:]
    normalized = 2*(points/stride+.5)/points.new_tensor([width, height])-1
    return F.grid_sample(features, normalized, mode="bilinear", padding_mode="border", align_corners=False)


class ReliabilityAggregation(nn.Module):
    """用参考图像相似性和匹配集中度聚合运动特征；不直接平均位移。"""
    def __init__(self, dim=32, sigma_px=64., eps=1e-3):
        super().__init__()
        if (not isinstance(dim, int) or dim < 1 or not math.isfinite(sigma_px) or sigma_px <= 0
                or not math.isfinite(eps) or not 0 < eps < 1):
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
        reliability = ((1-statistics[:, 5])*statistics[:, 6]).clamp(0, 1).detach().flatten(1)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            points = nodes.reshape(-1, 2).float()
            distance_squared = (points[:, None]-points[None]).square().sum(-1)
            logits = query.float()@key.float().transpose(1, 2)/math.sqrt(self.dim)
            logits = logits-distance_squared/(2*self.sigma_px**2)
            logits = logits+reliability.clamp_min(self.eps).log()[:, None]
            logits = logits.masked_fill(~available[:, None], -torch.inf)
            # 空样本不对全 -inf 做 softmax；有效性随后再次施加，结果为精确零。
            logits = torch.where(available.any(1)[:, None, None], logits, torch.zeros_like(logits))
            attention = logits.softmax(-1)*available[:, None]
            aggregated = attention@value.float()
        residual = self.output(aggregated.to(hidden.dtype))
        residual = residual*((1-reliability)*available).to(residual.dtype)[..., None]
        return residual.transpose(1, 2).reshape(batch, channels, height, width)


class LocalRefinement(nn.Module):
    """粗位移附近的单次局部相关性细化；只使用图像特征与成像扇区。"""
    def __init__(self, statistics="none", aggregation="none", aggregation_dim=32,
                 aggregation_sigma_px=64., aggregation_eps=1e-3):
        super().__init__()
        if statistics not in ("none", "moments"):
            raise ValueError("Refinement statistics must be none or moments")
        yy, xx = torch.meshgrid(torch.arange(-16, 17, 4), torch.arange(-16, 17, 4), indexing="ij")
        self.register_buffer("offsets", torch.stack((xx, yy), dim=-1).reshape(81, 2).float())
        layers, before = [], 81*2+128*2+4
        for channels in (128, 128, 64):
            layers.extend([nn.Conv2d(before, channels, 3, padding=1, bias=False),
                           nn.GroupNorm(8, channels), nn.GELU()])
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
        self.aggregation = (ReliabilityAggregation(aggregation_dim, aggregation_sigma_px, aggregation_eps)
                            if aggregation == "reliability_attention" else None)

    def matching_statistics(self, correlation, valid):
        """有效候选的归一化均值、协方差、熵和比例；空候选返回零。"""
        count = valid.sum(1, keepdim=True)
        logits = (correlation.float()/.07).masked_fill(~valid, -torch.inf)
        logits = torch.where(count > 0, logits, torch.zeros_like(logits))
        probability = logits.softmax(1)*valid
        offsets = self.offsets.float().T[None, :, :, None, None]/16
        mean = (probability[:, None]*offsets).sum(2)
        centered = offsets-mean[:, :, None]
        covariance = torch.stack(((probability*centered[:, 0].square()).sum(1),
                                  (probability*centered[:, 0]*centered[:, 1]).sum(1),
                                  (probability*centered[:, 1].square()).sum(1)), dim=1)
        entropy = -(probability*probability.clamp_min(1e-12).log()).sum(1, keepdim=True)
        entropy = entropy/count.clamp_min(2).float().log()
        return torch.cat((mean, covariance, entropy, count.float()/len(self.offsets)), dim=1)

    def matching_volume(self, source, target, nodes, coarse, sector, source_fine=None, target_fine=None,
                        *, source_points=None, target_points=None):
        batch, _, gh, gw = coarse.shape
        if source_points is None:
            source_points = nodes[None].expand(batch, -1, -1, -1)
        center = source_points+coarse.permute(0, 2, 3, 1) if target_points is None else target_points
        candidates = center[..., None, :]+self.offsets
        flat_candidates = candidates.reshape(batch, gh, gw*81, 2)
        source_feature = sample_batched_features(source, source_points, 8)
        target_feature = sample_batched_features(target, flat_candidates, 8)
        target_center = sample_batched_features(target, center, 8)
        if source_fine is not None:
            # 两种 CNN 特征的中心分别为 8k、4k；直接在同一物理位置取样，避免先插值改变粗特征。
            source_feature = source_feature+sample_batched_features(source_fine, source_points, 4)
            target_feature = target_feature+sample_batched_features(target_fine, flat_candidates, 4)
            target_center = target_center+sample_batched_features(target_fine, center, 4)
        target_feature = target_feature.reshape(batch, 128, gh, gw, 81)
        source_valid = ((source_points >= 0) & (source_points <= 447)).all(-1)
        valid = ((candidates >= 0) & (candidates <= 447)).all(-1)
        center_valid = ((center >= 0) & (center <= 447)).all(-1)
        if sector is not None:
            source_valid = source_valid & (sample_batched_features(sector.float(), source_points, 1)[:, 0] > .999)
            valid = valid & (sample_batched_features(sector.float(), flat_candidates, 1)[:, 0]
                             .reshape(batch, gh, gw, 81) > .999)
            center_valid = center_valid & (sample_batched_features(sector.float(), center, 1)[:, 0] > .999)
        valid = valid & source_valid[..., None]
        correlation = (F.normalize(source_feature.float(), dim=1, eps=1e-6)[..., None]
                       * F.normalize(target_feature.float(), dim=1, eps=1e-6)).sum(1)
        correlation = correlation.masked_fill(~valid, 0).permute(0, 3, 1, 2)
        target_center = target_center*center_valid[:, None]
        return correlation, valid.permute(0, 3, 1, 2), source_feature, target_center, source_valid

    def deformed_patch_context(self, source, target, nodes, coarse, sector=None):
        """九点组织邻域沿当前位移场取样；坐标停止梯度，匹配特征保留梯度。"""
        batch, _, gh, gw = coarse.shape
        supports = ((0, 0), (-8, -8), (0, -8), (8, -8), (-8, 0), (8, 0), (-8, 8), (0, 8), (8, 8))
        # 逐邻域点计算，不同时展开 [B,128,H,W,81,9] 的特征体。
        for index, offset in enumerate(supports):
            points = nodes+nodes.new_tensor(offset)
            shifted = torch.stack([displacement(grid, points.reshape(-1, 2)).reshape(gh, gw, 2)
                                   for grid in coarse.detach()])
            source_points = points[None].expand(batch, -1, -1, -1)
            correlation, valid, *_ = self.matching_volume(
                source, target, nodes, coarse.detach(), sector,
                source_points=source_points, target_points=source_points+shifted)
            if index == 0:
                center_valid = valid
                total, count = correlation, valid.float()
            else:
                total, count = total+correlation, count+valid
        mean = (total/count.clamp_min(1)).masked_fill(~center_valid, 0)
        fraction = (count/len(supports)).masked_fill(~center_valid, 0)
        return torch.cat((mean, fraction), dim=1)

    def forward(self, source, target, nodes, coarse, sector=None, source_fine=None, target_fine=None,
                *, context_residual=None, matching=None):
        correlation, valid, source_feature, target_center, source_valid = (
            self.matching_volume(source, target, nodes, coarse, sector, source_fine, target_fine)
            if matching is None else matching)
        coordinates = (nodes/447*2-1).permute(2, 0, 1)[None].expand(len(coarse), -1, -1, -1)
        inputs = torch.cat((correlation, valid.float(), source_feature, target_center, coarse/447, coordinates), dim=1)
        if self.statistics_projection is not None:
            moments = self.matching_statistics(correlation, valid)
            statistics = self.statistics_projection(moments)
            context_residual = statistics if context_residual is None else context_residual+statistics
        if self.aggregation is None:
            decoded = (self.decoder(inputs) if context_residual is None else
                       self.decoder[1:](self.decoder[0](inputs)+context_residual))
        else:
            hidden = self.decoder[0](inputs)+context_residual
            hidden = self.decoder[2](self.decoder[1](hidden))
            hidden = hidden+self.aggregation(source_feature, hidden, moments, valid, nodes)
            decoded = self.decoder[3:](hidden)
        delta = 16*torch.tanh(decoded.float()/16)
        available = valid.any(1)
        delta = delta*available[:, None]
        status = dict(local_source_nodes=int(source_valid.detach().sum()),
                      local_unavailable_nodes=int((source_valid & ~available).detach().sum()))
        return coarse+delta, status


class ConvGRUCell(nn.Module):
    """控制网格上的 GRU；不按时间截断隐状态。"""
    def __init__(self, input_channels, hidden_channels=64):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels+hidden_channels, 2*hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels+hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, value, hidden):
        reset, update = self.gates(torch.cat((value, hidden), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((value, reset*hidden), dim=1)).tanh()
        return (1-update)*hidden+update*candidate


class BidirectionalTemporalHead(nn.Module):
    """全序列双向状态，零初始化残差使公共帧对网络的初始输出保持一致。"""
    def __init__(self, input_channels=132, hidden_channels=64):
        super().__init__()
        self.forward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.backward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.output = nn.Conv2d(2*hidden_channels, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        states = []
        for cell, indices in ((self.forward_cell, range(len(values))),
                              (self.backward_cell, range(len(values)-1, -1, -1))):
            hidden = values.new_zeros(1, cell.hidden_channels, *values.shape[-2:])
            result = []
            for t in indices:
                hidden = cell(values[t:t+1], hidden)
                result.append(hidden)
            states.append(torch.cat(result if cell is self.forward_cell else result[::-1]))
        return self.output(torch.cat(states, dim=1)).float()


class MotionProposal(nn.Module):
    """灰度 [B,1,448,448] → 像素位移 [B,2,29,29]。"""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.refinement_steps = cfg.get("refinement_steps", 1)
        if self.refinement_steps not in (1, 2, 3):
            raise ValueError("Local refinement steps must be 1, 2 or 3")
        if self.refinement_steps != 1 and cfg.get("motion_head", "direct") != "local_refine":
            raise ValueError("Repeated refinement requires the local_refine motion head")
        refinement_features = cfg.get("refinement_features", "stride8")
        if refinement_features not in ("stride8", "stride4_residual"):
            raise ValueError("Refinement features must be stride8 or stride4_residual")
        if refinement_features == "stride4_residual" and self.refinement_steps != 2:
            raise ValueError("Fine feature residual requires two local refinement steps")
        refinement_context = cfg.get("refinement_context", "ed")
        if refinement_context not in ("ed", "ed_adjacent"):
            raise ValueError("Refinement context must be ed or ed_adjacent")
        if refinement_context == "ed_adjacent" and (self.refinement_steps != 2 or not cfg.get("sequence_mode", False)):
            raise ValueError("Adjacent matching requires a full sequence and two local refinement steps")
        refinement_matching = cfg.get("refinement_matching", "point")
        if refinement_matching not in ("point", "deformed_patch"):
            raise ValueError("Refinement matching must be point or deformed_patch")
        if refinement_matching == "deformed_patch" and (
                self.refinement_steps != 2 or refinement_features != "stride8" or refinement_context != "ed"):
            raise ValueError("Deformed patch matching requires two stride8 ED refinement steps")
        refinement_resampling = cfg.get("refinement_resampling", "updated")
        refinement_statistics = cfg.get("refinement_statistics", "none")
        if refinement_statistics not in ("none", "moments"):
            raise ValueError("Refinement statistics must be none or moments")
        if refinement_statistics != "none" and cfg.get("motion_head", "direct") != "local_refine":
            raise ValueError("Matching statistics require the local refinement head")
        refinement_aggregation = cfg.get("refinement_aggregation", "none")
        if refinement_aggregation not in ("none", "reliability_attention"):
            raise ValueError("Unknown refinement aggregation")
        if refinement_aggregation != "none" and refinement_statistics != "moments":
            raise ValueError("Reliability aggregation requires matching moments")
        if refinement_resampling not in ("updated", "initial"):
            raise ValueError("Refinement resampling must be updated or initial")
        if refinement_resampling == "initial" and (
                self.refinement_steps != 2 or refinement_features != "stride8"
                or refinement_context != "ed" or refinement_matching != "point"):
            raise ValueError("Fixed initial matching requires two stride8 ED point-refinement steps")
        self.backbone = torch.hub.load(str(ROOT/cfg["backbone_repo"]), "dinov2_vitb14",
                                      source="local", pretrained=False, verbose=False)
        self.backbone.load_state_dict(torch.load(ROOT/cfg["backbone_weights"], map_location="cpu", weights_only=True))
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks:
            block.attn.qkv = LoRAQKV(block.attn.qkv, cfg["lora_rank"], cfg["lora_alpha"])
        layers, before = [], 1
        for channels in (32, 64, 128):
            layers.extend([nn.Conv2d(before, channels, 3, stride=2, padding=1, bias=False),
                           nn.GroupNorm(8, channels), nn.GELU(),
                           nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                           nn.GroupNorm(8, channels), nn.GELU()])
            before = channels
        self.local = nn.Sequential(*layers)
        self.correlation_projection = nn.Conv2d(32*32, 128, 1)
        decoder, before = [], 128*3+2
        for channels in (128, 128, 64):
            decoder.extend([nn.Conv2d(before, channels, 3, padding=1, bias=False),
                            nn.GroupNorm(8, channels), nn.GELU()])
            before = channels
        decoder.append(nn.Conv2d(64, 2, 1))
        self.decoder = nn.Sequential(*decoder)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
        self.head_type = cfg.get("motion_head", "direct")
        if self.head_type not in ("direct", "local_refine"):
            raise ValueError(f"Unknown motion head: {self.head_type}")
        # 在原有参数全部初始化之后创建新分支，保持公共参数的随机初始化一致。
        self.refinement = (LocalRefinement(refinement_statistics, refinement_aggregation,
            cfg.get("aggregation_dim", 32), cfg.get("aggregation_sigma_px", 64.), cfg.get("aggregation_eps", 1e-3))
            if self.head_type == "local_refine" else None)
        temporal_head = cfg.get("temporal_head", "none")
        if temporal_head not in ("none", "bidirectional_gru"):
            raise ValueError(f"Unknown temporal head: {temporal_head}")
        self.temporal = (BidirectionalTemporalHead(hidden_channels=cfg.get("temporal_hidden", 64))
                         if temporal_head == "bidirectional_gru" else None)
        # 新参数最后创建；零初始化使候选与两次粗尺度细化的起始预测完全一致。
        self.fine_projection = (nn.Conv2d(64, 128, 1, bias=False)
                                if refinement_features == "stride4_residual" else None)
        if self.fine_projection is not None:
            nn.init.zeros_(self.fine_projection.weight)
        self.adjacent_projection = (nn.Conv2d(324, 128, 1, bias=False)
                                    if refinement_context == "ed_adjacent" else None)
        if self.adjacent_projection is not None:
            nn.init.zeros_(self.adjacent_projection.weight)
        self.patch_projection = (nn.Conv2d(162, 128, 1, bias=False)
                                 if refinement_matching == "deformed_patch" else None)
        if self.patch_projection is not None:
            nn.init.zeros_(self.patch_projection.weight)
        self.last_matching_status = {}

    def encode(self, images):
        value = (images.expand(-1, 3, -1, -1)-self.mean)/self.std
        tokens = self.backbone.prepare_tokens_with_masks(value)
        for block in self.backbone.blocks:
            if self.training and self.cfg["activation_checkpointing"]:
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        descriptors = self.backbone.norm(tokens)[:, 1:]
        if self.fine_projection is None:
            return F.normalize(descriptors, dim=-1), self.local(images)
        stride4 = self.local[:12](images)
        return F.normalize(descriptors, dim=-1), self.local[12:](stride4), self.fine_projection(stride4)

    def decode(self, source, target, sector=None, refinement_steps=None, *, return_stages=False):
        source_dino, source_local = source[:2]
        target_dino, target_local = target[:2]
        correlation = (source_dino @ target_dino.transpose(1, 2)).float()/self.cfg["correlation_temperature"]
        if sector is not None:
            # patch 中心位于半像素，双线性读取要求中心完整落在成像扇区。
            centers = torch.arange(32, device=correlation.device, dtype=torch.float32)*14+6.5
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates = torch.stack((xx, yy), dim=-1)
            inside = sample_features(sector.float(), coordinates, 1)[:, 0].flatten(1) > .999
            if not inside.any(1).all():
                raise ValueError("No DINO patch centers inside sector")
            correlation = correlation.masked_fill(~inside[:, None, :], -torch.inf)
        correlation = correlation.softmax(-1).transpose(1, 2).reshape(-1, 1024, 32, 32)
        projected = self.correlation_projection(correlation)
        features = [sample_features(projected, self.nodes, 14, 6.5),
                    sample_features(source_local, self.nodes, 8),
                    sample_features(target_local, self.nodes, 8)]
        coordinates = (self.nodes/447*2-1).permute(2, 0, 1)[None].expand(len(correlation), -1, -1, -1)
        # 输出单位直接为像素，不将网格索引误当成位移尺度。
        coarse = self.decoder(torch.cat((*features, coordinates), dim=1)).float()
        stages = [coarse] if return_stages else None
        if self.refinement is None:
            return tuple(stages) if return_stages else coarse
        # 机制消融：保留两次残差更新，但图像证据固定在初始粗位移处；不停止其梯度。
        matching = (self.refinement.matching_volume(source_local, target_local, self.nodes, coarse, sector)
                    if self.cfg.get("refinement_resampling", "updated") == "initial" else None)
        for step in range(self.refinement_steps if refinement_steps is None else refinement_steps):
            fine = (source[2], target[2]) if step == 1 and len(source) == 3 else ()
            context = None
            if self.cfg.get("refinement_matching", "point") == "deformed_patch":
                context = self.patch_projection(self.refinement.deformed_patch_context(
                    source_local, target_local, self.nodes, coarse, sector))
            coarse, self.last_matching_status = self.refinement(
                source_local, target_local, self.nodes, coarse, sector, *fine,
                context_residual=context, matching=matching)
            if return_stages:
                stages.append(coarse)
        return tuple(stages) if return_stages else coarse

    def forward(self, ed, target, sector=None):
        if self.cfg.get("refinement_context", "ed") == "ed_adjacent":
            raise ValueError("Adjacent matching requires forward_sequence")
        encoded = self.encode(torch.cat((ed, target), dim=0))
        batch = len(ed)
        source = tuple(x[:batch] for x in encoded)
        destination = tuple(x[batch:] for x in encoded)
        return self.decode(source, destination, sector)

    def adjacent_matching_context(self, local_features, first_grids, frame, sector=None):
        """邻帧作为纹理参照，在当前帧搜索；全部中心来自同一轮停止梯度的初步轨迹。"""
        positions = self.nodes[None]+first_grids.detach().permute(0, 2, 3, 1)
        directions = []
        for neighbor in (frame-1, frame+1):
            if not 0 <= neighbor < len(first_grids):
                directions.append(first_grids.new_zeros(1, 162, *self.nodes.shape[:2]))
                continue
            correlation, valid, *_ = self.refinement.matching_volume(
                local_features[neighbor:neighbor+1], local_features[frame:frame+1], self.nodes,
                first_grids[frame:frame+1], sector, source_points=positions[neighbor:neighbor+1],
                target_points=positions[frame:frame+1])
            directions.append(torch.cat((correlation, valid.float()), dim=1))
        return torch.cat(directions, dim=1)

    def refine_with_adjacent(self, features, first_grids, frame, sector):
        context = self.adjacent_projection(self.adjacent_matching_context(features[1], first_grids, frame, sector))
        fine = (features[2][:1], features[2][frame:frame+1]) if len(features) == 3 else ()
        refined, self.last_matching_status = self.refinement(
            features[1][:1], features[1][frame:frame+1], self.nodes, first_grids[frame:frame+1],
            sector, *fine, context_residual=context)
        return refined

    def forward_sequence(self, video, sector=None, timestamps=None, encode_chunk_size=1,
                         return_features=False, return_components=False):
        """全部图像 → 全部时刻的 ED 位移；分块仅用于图像编码。

        输入为归一化 float [T,1,448,448]；时间戳单位为秒。返回 grids，
        return_features=True 时另返回用于训练校准的 local_features。
        """
        if video.ndim != 4 or video.shape[1:] != (1, 448, 448) or not len(video):
            raise ValueError("Expected nonempty video [T,1,448,448]")
        if encode_chunk_size < 1:
            raise ValueError("encode_chunk_size must be positive")
        temporal_sampling = self.cfg.get("temporal_sampling", "fixed")
        if temporal_sampling not in ("fixed", "trajectory"):
            raise ValueError("Temporal sampling must be fixed or trajectory")
        if sector is not None:
            sector = sector.reshape(1, 1, *video.shape[-2:])
        if timestamps is None:
            timestamps = torch.arange(len(video), dtype=torch.float32, device=video.device)
        timestamps = torch.as_tensor(timestamps, dtype=torch.float32, device=video.device)
        if timestamps.shape != (len(video),) or not torch.isfinite(timestamps).all():
            raise ValueError("Expected one finite timestamp per video frame")
        differences = timestamps[1:]-timestamps[:-1]
        if (differences <= 0).any():
            raise ValueError("Timestamps must strictly increase")
        rematerialize = self.training and self.cfg.get("activation_checkpointing", False)
        parts = [(checkpoint(self.encode, video[start:start+encode_chunk_size], use_reentrant=False)
                  if rematerialize else self.encode(video[start:start+encode_chunk_size]))
                 for start in range(0, len(video), encode_chunk_size)]
        features = tuple(torch.cat([part[i] for part in parts]) for i in range(len(parts[0])))
        source = tuple(value[:1] for value in features)
        adjacent = self.cfg.get("refinement_context", "ed") == "ed_adjacent"
        grids = [video.new_zeros(1, 2, *self.nodes.shape[:2], dtype=torch.float32)]
        for t in range(1, len(video)):
            target = tuple(value[t:t+1] for value in features)
            arguments = (source, target, sector, 1) if adjacent else (source, target, sector)
            grids.append(checkpoint(self.decode, *arguments, use_reentrant=False)
                         if rematerialize else self.decode(*arguments))
        grids = torch.cat(grids)
        if adjacent:
            # 完成全部帧的第一次细化后再同时修正；邻帧不会读取已更新的第二次结果。
            first_grids = grids
            grids = torch.cat([first_grids[:1]]+[
                checkpoint(self.refine_with_adjacent, features, first_grids, t, sector, use_reentrant=False)
                if rematerialize else self.refine_with_adjacent(features, first_grids, t, sector)
                for t in range(1, len(video))])
        pairwise_grids = grids
        temporal_inputs = None
        residual = torch.zeros_like(grids)
        if self.temporal is not None:
            if temporal_sampling == "trajectory":
                # 隐状态仍索引 ED 节点；只沿帧对提议读取特征，不经采样坐标回传。
                positions = self.nodes[None]+pairwise_grids.detach().permute(0, 2, 3, 1)
                local = sample_batched_features(features[1], positions, 8)
            else:
                local = sample_features(features[1], self.nodes, 8)
            duration = (timestamps[-1]-timestamps[0]).clamp_min(1e-6)
            phase = (timestamps-timestamps[0])/duration
            intervals = torch.cat((timestamps.new_zeros(1), differences))/duration
            times = torch.stack((phase, intervals), dim=1)[..., None, None].expand(-1, -1, *grids.shape[-2:])
            temporal_inputs = torch.cat((local, grids/447, times), dim=1)
            residual = self.temporal(temporal_inputs)
            grids = torch.cat((grids[:1]*0, grids[1:]+residual[1:]))
        result = dict(grids=grids)
        if return_features:
            result["local_features"] = features[1]
        if return_components:
            result.update(pairwise_grids=pairwise_grids, temporal_inputs=temporal_inputs,
                          temporal_residual=torch.cat((residual[:1]*0, residual[1:])))
        return result

    def trainable_state(self):
        return {name: value.detach().cpu() for name, value in self.named_parameters() if value.requires_grad}

    def load_trainable_state(self, state):
        names = {name for name, value in self.named_parameters() if value.requires_grad}
        if set(state) != names:
            raise ValueError("Trainable checkpoint parameter set mismatch")
        self.load_state_dict(state, strict=False)


def observation_tensors(observation, device):
    result = {key: torch.as_tensor(observation[key], device=device) for key in
              ("distance", "boundary", "valid", "target_valid")}
    result["status"] = str(observation["status"])
    return result


def apply_geometry(grid, source, target, corrector, sector=None, device=None):
    if source["status"] != "ok" or target["status"] != "ok":
        return grid, dict(status="geometry_unavailable", source=source["status"], target=target["status"], steps=[])
    device = grid.device if device is None else torch.device(device)
    # 设备转换保留计算图；小型稀疏求解可在 CPU 执行，避免忙碌 GPU 的逐迭代同步开销。
    result = corrector(grid.float().to(device), source["boundary"].float().to(device),
                       target["distance"].float().to(device), source["valid"].to(device),
                       target["target_valid"].to(device), sector=None if sector is None else sector.to(device))
    active = result.valid_after
    return result.corrected.to(grid.device), dict(status="ok" if active.any() else "no_valid_boundary", steps=result.steps,
        active_before=int(result.valid_before.sum()), active_after=int(active.sum()),
        residual_before_px=float(result.residual_before[result.valid_before].detach().square().mean().sqrt())
            if result.valid_before.any() else None,
        residual_after_px=float(result.residual_after[active].detach().square().mean().sqrt()) if active.any() else None)


class MaskEchoTracker(nn.Module):
    """视频与 ED 查询点推理；真实 mask 不属于输入。"""
    def __init__(self, motion, geometry=None, corrector=None):
        super().__init__()
        self.motion, self.geometry, self.corrector = motion, geometry, corrector
        if self.geometry is not None:
            self.geometry.eval().requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", step_safeguard=None):
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = state["config"]
        if sha256(ROOT/cfg["backbone_weights"]) != state["backbone_sha256"]:
            raise ValueError("Backbone checkpoint hash mismatch")
        motion = MotionProposal(cfg)
        motion.load_trainable_state(state["model"])
        if cfg.get("sequence_mode", False):
            return cls(motion).to(device).eval()
        if sha256(ROOT/cfg["geometry_checkpoint"]) != state["geometry_sha256"]:
            raise ValueError("Geometry checkpoint hash mismatch")
        geometry = GeometryPredictor.from_checkpoint(ROOT/cfg["geometry_checkpoint"])
        correction_cfg = dict(cfg["correction"])
        if step_safeguard is not None:
            correction_cfg["step_safeguard"] = step_safeguard
        corrector = GeometryCorrector(**correction_cfg)
        return cls(motion, geometry, corrector).to(device).eval()

    @torch.inference_mode()
    def forward(self, video, queries_ed, sector, correction=False, timestamps=None):
        """video: uint8 [T,1,448,448]；query: float [N,2]；sector: bool [448,448]。"""
        if video.dtype != torch.uint8 or video.shape[1:] != (1, 448, 448):
            raise ValueError("Expected uint8 video [T,1,448,448]")
        device = next(self.motion.parameters()).device
        video = video.to(device).float()/255
        sector = sector.to(device)[None, None]
        queries_ed = queries_ed.to(device).float()
        self.eval()
        if self.motion.cfg.get("sequence_mode", False):
            if correction:
                raise ValueError("Sequence inference uses the image network; mask calibration is training-only")
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                grids = self.motion.forward_sequence(video, sector, timestamps,
                    encode_chunk_size=self.motion.cfg.get("encode_chunk_size", 1))["grids"]
            points = torch.stack([track_points(grid, queries_ed) for grid in grids])
            return dict(points=points, initial_grids=grids, corrected_grids=grids,
                        status=[dict(status="identity" if t == 0 else "image_sequence") for t in range(len(video))])
        if correction and (self.geometry is None or self.corrector is None):
            raise ValueError("Legacy correction requires a geometry predictor and corrector")
        grids, corrected, trajectories, statuses = [], [], [], []
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            source_features = self.motion.encode(video[:1])
        source_observation = None
        if correction:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                source_mask = self.geometry.predict(video[:1], sector)["mask"][0, 0].cpu().numpy()
            source_observation = observation_tensors(wall_observation(source_mask, sector[0, 0].cpu().numpy()), device)
        for t in range(len(video)):
            grid = torch.zeros(2, 29, 29, device=device)
            status = dict(status="identity" if t == 0 else "disabled", steps=[])
            if t:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    grid = self.motion.decode(source_features, self.motion.encode(video[t:t+1]), sector)[0]
            output = grid
            if correction and t:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    mask = self.geometry.predict(video[t:t+1], sector)["mask"][0, 0].cpu().numpy()
                target = observation_tensors(wall_observation(mask, sector[0, 0].cpu().numpy()), device)
                output, status = apply_geometry(grid, source_observation, target, self.corrector, sector[0, 0],
                                                device=self.motion.cfg.get("correction_device"))
            if t and self.motion.last_matching_status:
                status["matching"] = self.motion.last_matching_status.copy()
            grids.append(grid)
            corrected.append(output)
            trajectories.append(track_points(output, queries_ed))
            statuses.append(status)
        return dict(points=torch.stack(trajectories), initial_grids=torch.stack(grids),
                    corrected_grids=torch.stack(corrected), status=statuses)
