"""由起始帧直接匹配各目标帧，结合局部细化与可选的时序头生成运动网格。"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from maskecho.geometry.grid import combine_directions, control_coordinates
from maskecho.geometry.speckle import fit_motion
from maskecho.models.backbone import (
    build_backbone,
    build_local_encoder,
    encode_descriptors,
)
from maskecho.models.fusion import fuse_motion
from maskecho.models.refinement import (
    LocalRefinement,
    sample_batched_features,
    sample_features,
)
from maskecho.models.temporal import BidirectionalTemporalHead, PatchCorrelationHead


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
        if refinement_context == "ed_adjacent" and (
            self.refinement_steps != 2 or not cfg.get("sequence_mode", False)
        ):
            raise ValueError("Adjacent matching requires a full sequence and two local refinement steps")
        refinement_matching = cfg.get("refinement_matching", "point")
        if refinement_matching not in ("point", "deformed_patch"):
            raise ValueError("Refinement matching must be point or deformed_patch")
        if refinement_matching == "deformed_patch" and (
            self.refinement_steps != 2 or refinement_features != "stride8" or refinement_context != "ed"
        ):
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
            self.refinement_steps != 2
            or refinement_features != "stride8"
            or refinement_context != "ed"
            or refinement_matching != "point"
        ):
            raise ValueError("Fixed initial matching requires two stride8 ED point-refinement steps")
        self.backbone = build_backbone(cfg)
        self.local = build_local_encoder()
        self.correlation_projection = nn.Conv2d(32 * 32, 128, 1)
        decoder, before = [], 128 * 3 + 2
        for channels in (128, 128, 64):
            decoder.extend(
                [nn.Conv2d(before, channels, 3, padding=1, bias=False), nn.GroupNorm(8, channels), nn.GELU()]
            )
            before = channels
        decoder.append(nn.Conv2d(64, 2, 1))
        self.decoder = nn.Sequential(*decoder)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
        self.head_type = cfg.get("motion_head", "direct")
        if self.head_type not in ("direct", "local_refine"):
            raise ValueError(f"Unknown motion head: {self.head_type}")
        # 在原有参数全部初始化之后创建新分支，保持公共参数的随机初始化一致。
        self.refinement = (
            LocalRefinement(
                refinement_statistics,
                refinement_aggregation,
                cfg.get("aggregation_dim", 32),
                cfg.get("aggregation_sigma_px", 64.0),
                cfg.get("aggregation_eps", 1e-3),
            )
            if self.head_type == "local_refine"
            else None
        )
        temporal_head = cfg.get("temporal_head", "none")
        if temporal_head == "patch_correlation":
            if not cfg.get("sequence_mode") or cfg.get("temporal_sampling") != "trajectory":
                raise ValueError("Patch correlation requires full sequences and trajectory sampling")
            self.temporal = PatchCorrelationHead(
                hidden_channels=cfg.get("temporal_hidden", 64),
                pyramid=cfg.get("patch_pyramid", False),
                smoothing=cfg.get("patch_smoothing", False),
            )
        elif temporal_head == "bidirectional_gru":
            self.temporal = BidirectionalTemporalHead(hidden_channels=cfg.get("temporal_hidden", 64))
        elif temporal_head == "none":
            self.temporal = None
        else:
            raise ValueError(f"Unknown temporal head: {temporal_head}")
        # 新参数最后创建；零初始化使候选与两次粗尺度细化的起始预测完全一致。
        self.fine_projection = (
            nn.Conv2d(64, 128, 1, bias=False) if refinement_features == "stride4_residual" else None
        )
        if self.fine_projection is not None:
            nn.init.zeros_(self.fine_projection.weight)
        self.adjacent_projection = (
            nn.Conv2d(324, 128, 1, bias=False) if refinement_context == "ed_adjacent" else None
        )
        if self.adjacent_projection is not None:
            nn.init.zeros_(self.adjacent_projection.weight)
        self.patch_projection = (
            nn.Conv2d(162, 128, 1, bias=False) if refinement_matching == "deformed_patch" else None
        )
        if self.patch_projection is not None:
            nn.init.zeros_(self.patch_projection.weight)
        self.last_matching_status = {}

    def encode(self, images):
        value = (images.expand(-1, 3, -1, -1) - self.mean) / self.std
        descriptors = encode_descriptors(
            self.backbone, value, checkpoint_blocks=self.training and self.cfg["activation_checkpointing"]
        )
        if self.fine_projection is None:
            return descriptors, self.local(images)
        stride4 = self.local[:12](images)
        return descriptors, self.local[12:](stride4), self.fine_projection(stride4)

    def decode(self, source, target, sector=None, refinement_steps=None, *, return_stages=False):
        source_dino, source_local = source[:2]
        target_dino, target_local = target[:2]
        correlation = (source_dino @ target_dino.transpose(1, 2)).float() / self.cfg[
            "correlation_temperature"
        ]
        if sector is not None:
            # patch 中心位于半像素，双线性读取要求中心完整落在成像扇区。
            centers = torch.arange(32, device=correlation.device, dtype=torch.float32) * 14 + 6.5
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates = torch.stack((xx, yy), dim=-1)
            inside = sample_features(sector.float(), coordinates, 1)[:, 0].flatten(1) > 0.999
            if not inside.any(1).all():
                raise ValueError("No DINO patch centers inside sector")
            correlation = correlation.masked_fill(~inside[:, None, :], -torch.inf)
        correlation = correlation.softmax(-1).transpose(1, 2).reshape(-1, 1024, 32, 32)
        projected = self.correlation_projection(correlation)
        features = [
            sample_features(projected, self.nodes, 14, 6.5),
            sample_features(source_local, self.nodes, 8),
            sample_features(target_local, self.nodes, 8),
        ]
        coordinates = (self.nodes / 447 * 2 - 1).permute(2, 0, 1)[None].expand(len(correlation), -1, -1, -1)
        # 输出单位直接为像素，不将网格索引误当成位移尺度。
        coarse = self.decoder(torch.cat((*features, coordinates), dim=1)).float()
        stages = [coarse] if return_stages else None
        if self.refinement is None:
            return tuple(stages) if return_stages else coarse
        # 机制消融：保留两次残差更新，但图像证据固定在初始粗位移处；不停止其梯度。
        matching = (
            self.refinement.matching_volume(source_local, target_local, self.nodes, coarse, sector)
            if self.cfg.get("refinement_resampling", "updated") == "initial"
            else None
        )
        for step in range(self.refinement_steps if refinement_steps is None else refinement_steps):
            fine = (source[2], target[2]) if step == 1 and len(source) == 3 else ()
            context = None
            if self.cfg.get("refinement_matching", "point") == "deformed_patch":
                context = self.patch_projection(
                    self.refinement.deformed_patch_context(
                        source_local, target_local, self.nodes, coarse, sector
                    )
                )
            coarse, self.last_matching_status = self.refinement(
                source_local,
                target_local,
                self.nodes,
                coarse,
                sector,
                *fine,
                context_residual=context,
                matching=matching,
            )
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
        positions = self.nodes[None] + first_grids.detach().permute(0, 2, 3, 1)
        directions = []
        for neighbor in (frame - 1, frame + 1):
            if not 0 <= neighbor < len(first_grids):
                directions.append(first_grids.new_zeros(1, 162, *self.nodes.shape[:2]))
                continue
            correlation, valid, *_ = self.refinement.matching_volume(
                local_features[neighbor : neighbor + 1],
                local_features[frame : frame + 1],
                self.nodes,
                first_grids[frame : frame + 1],
                sector,
                source_points=positions[neighbor : neighbor + 1],
                target_points=positions[frame : frame + 1],
            )
            directions.append(torch.cat((correlation, valid.float()), dim=1))
        return torch.cat(directions, dim=1)

    def refine_with_adjacent(self, features, first_grids, frame, sector):
        context = self.adjacent_projection(
            self.adjacent_matching_context(features[1], first_grids, frame, sector)
        )
        fine = (features[2][:1], features[2][frame : frame + 1]) if len(features) == 3 else ()
        refined, self.last_matching_status = self.refinement(
            features[1][:1],
            features[1][frame : frame + 1],
            self.nodes,
            first_grids[frame : frame + 1],
            sector,
            *fine,
            context_residual=context,
        )
        return refined

    def forward_sequence(
        self,
        video,
        sector=None,
        timestamps=None,
        encode_chunk_size=1,
        return_features=False,
        return_components=False,
    ):
        """全部图像 → 全部时刻的 ED 位移。训练可分批处理同一视频的独立帧对。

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
        differences = timestamps[1:] - timestamps[:-1]
        if (differences <= 0).any():
            raise ValueError("Timestamps must strictly increase")
        rematerialize = self.training and self.cfg.get("activation_checkpointing", False)
        frame_batch = self.cfg.get("train_frame_batch", 1) if self.training else 1
        if frame_batch > 1:
            encode_chunk_size = frame_batch
        parts = [
            (
                checkpoint(self.encode, video[start : start + encode_chunk_size], use_reentrant=False)
                if rematerialize
                else self.encode(video[start : start + encode_chunk_size])
            )
            for start in range(0, len(video), encode_chunk_size)
        ]
        features = tuple(torch.cat([part[i] for part in parts]) for i in range(len(parts[0])))
        result = self._from_reference(
            video, sector, timestamps, features, frame_batch, rematerialize, return_components
        )
        if return_features:
            result["local_features"] = features[1]
        if self.cfg.get("motion_bidirectional"):
            if self.training or not self.cfg.get("motion_fit"):
                raise ValueError("Bidirectional registration requires inference with motion fitting")
            # 整段只编码一次，逆序时更换匹配参考帧，保留真实帧间隔。
            reverse = self._from_reference(
                video.flip(0),
                sector,
                timestamps[-1] - timestamps.flip(0),
                tuple(x.flip(0) for x in features),
                1,
                False,
                False,
            )
            if return_components:
                result["forward_grids"] = result["grids"]
            with torch.autocast(device_type=video.device.type, enabled=False):
                result["grids"] = combine_directions(
                    result["grids"].float(), reverse["grids"].float(), video.shape[-1], sector
                )
        return result

    def _from_reference(
        self, video, sector, timestamps, features, frame_batch, rematerialize, return_components
    ):
        """已编码的一段序列按给定顺序匹配，始终以序列的第一帧为参考。"""
        source = tuple(value[:1] for value in features)
        adjacent = self.cfg.get("refinement_context", "ed") == "ed_adjacent"
        grids = [video.new_zeros(1, 2, *self.nodes.shape[:2], dtype=torch.float32)]
        for t in range(1, len(video), frame_batch):
            target = tuple(value[t : t + frame_batch] for value in features)
            count = len(target[0])
            reference, support = source, sector
            if count > 1:
                reference = tuple(value.expand(count, *value.shape[1:]) for value in source)
                if sector is not None:
                    support = sector.expand(count, -1, -1, -1)
            arguments = (reference, target, support, 1) if adjacent else (reference, target, support)
            grids.append(
                checkpoint(self.decode, *arguments, use_reentrant=False)
                if rematerialize
                else self.decode(*arguments)
            )
        grids = torch.cat(grids)
        if adjacent:
            # 完成全部帧的第一次细化后再同时修正；邻帧不会读取已更新的第二次结果。
            first_grids = grids
            grids = torch.cat(
                [first_grids[:1]]
                + [
                    checkpoint(
                        self.refine_with_adjacent, features, first_grids, t, sector, use_reentrant=False
                    )
                    if rematerialize
                    else self.refine_with_adjacent(features, first_grids, t, sector)
                    for t in range(1, len(video))
                ]
            )
        pairwise_grids = grids
        temporal_inputs = None
        coarse_grids = None
        residual = torch.zeros_like(grids)
        if self.temporal is not None:
            duration = (timestamps[-1] - timestamps[0]).clamp_min(1e-6)
            phase = (timestamps - timestamps[0]) / duration
            intervals = torch.cat((timestamps.new_zeros(1), timestamps.diff())) / duration
            times = torch.stack((phase, intervals), dim=1)[..., None, None].expand(-1, -1, *grids.shape[-2:])
            if isinstance(self.temporal, PatchCorrelationHead):
                residual, temporal_inputs, coarse_grids = self.temporal.refine(
                    video, self.nodes, pairwise_grids, sector, times
                )
            else:
                if self.cfg.get("temporal_sampling", "fixed") == "trajectory":
                    # 隐状态仍索引 ED 节点；只沿帧对提议读取特征，不经采样坐标回传。
                    positions = self.nodes[None] + pairwise_grids.detach().permute(0, 2, 3, 1)
                    local = sample_batched_features(features[1], positions, 8)
                else:
                    local = sample_features(features[1], self.nodes, 8)
                temporal_inputs = torch.cat((local, grids / 447, times), dim=1)
                residual = self.temporal(temporal_inputs)
            grids = torch.cat((grids[:1] * 0, grids[1:] + residual[1:]))
        network_grids = grids
        texture_grids = None
        if self.cfg.get("motion_fit"):
            if self.training:
                raise ValueError("Motion fitting is inference-only")
            probability = None
            if self.cfg.get("motion_wall_checkpoint"):
                support = torch.ones_like(video[:1], dtype=torch.bool) if sector is None else sector
                probability = self.wall_model.predict(video[:1], support)["probability"]
            with torch.autocast(device_type=video.device.type, enabled=False):
                grids = fit_motion(
                    video,
                    sector,
                    timestamps,
                    grids,
                    wall_probability=probability,
                    wall_normal=self.cfg.get("motion_wall_normal", False),
                    wall_stage=self.cfg.get("motion_wall_stage"),
                    **self.cfg["motion_fit"],
                )
                if "fusion_coefficients" in self.cfg:
                    texture_grids = grids
                    grids = fuse_motion(grids, network_grids, self.cfg["fusion_coefficients"])
        result = dict(grids=grids)
        if return_components:
            if self.cfg.get("motion_fit"):
                result["network_grids"] = network_grids
            if texture_grids is not None:
                result["texture_grids"] = texture_grids
            if coarse_grids is not None:
                result["patch_coarse_grids"] = coarse_grids
            result.update(
                pairwise_grids=pairwise_grids,
                temporal_inputs=temporal_inputs,
                temporal_residual=torch.cat((residual[:1] * 0, residual[1:])),
            )
        return result

    def trainable_state(self):
        return {name: value.detach().cpu() for name, value in self.named_parameters() if value.requires_grad}

    def load_trainable_state(self, state):
        names = {name for name, value in self.named_parameters() if value.requires_grad}
        if set(state) != names:
            raise ValueError("Trainable checkpoint parameter set mismatch")
        self.load_state_dict(state, strict=False)
