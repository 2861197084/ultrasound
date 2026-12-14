"""加载检查点，将视频运动网格转换为给定起点的逐帧轨迹。"""

from __future__ import annotations

import torch
from torch import nn

from maskecho.geometry.calibration import apply_geometry, observation_tensors
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import track_points
from maskecho.geometry.observations import wall_observation
from maskecho.models.matching import MotionProposal
from maskecho.models.segmentation import GeometryPredictor
from maskecho.utils.experiment import ROOT, sha256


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
        if sha256(ROOT / cfg["backbone_weights"]) != state["backbone_sha256"]:
            raise ValueError("Backbone checkpoint hash mismatch")
        motion = MotionProposal(cfg)
        motion.load_trainable_state(state["model"])
        if cfg.get("sequence_mode", False):
            return cls(motion).to(device).eval()
        if sha256(ROOT / cfg["geometry_checkpoint"]) != state["geometry_sha256"]:
            raise ValueError("Geometry checkpoint hash mismatch")
        geometry = GeometryPredictor.from_checkpoint(ROOT / cfg["geometry_checkpoint"])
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
        video = video.to(device).float() / 255
        sector = sector.to(device)[None, None]
        queries_ed = queries_ed.to(device).float()
        self.eval()
        if self.motion.cfg.get("sequence_mode", False):
            if correction:
                raise ValueError(
                    "Sequence inference uses the image network; mask calibration is training-only"
                )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                grids = self.motion.forward_sequence(
                    video, sector, timestamps, encode_chunk_size=self.motion.cfg.get("encode_chunk_size", 1)
                )["grids"]
            points = torch.stack([track_points(grid, queries_ed) for grid in grids])
            return dict(
                points=points,
                initial_grids=grids,
                corrected_grids=grids,
                status=[dict(status="identity" if t == 0 else "image_sequence") for t in range(len(video))],
            )
        if correction and (self.geometry is None or self.corrector is None):
            raise ValueError("Legacy correction requires a geometry predictor and corrector")
        grids, corrected, trajectories, statuses = [], [], [], []
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            source_features = self.motion.encode(video[:1])
        source_observation = None
        if correction:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                source_mask = self.geometry.predict(video[:1], sector)["mask"][0, 0].cpu().numpy()
            source_observation = observation_tensors(
                wall_observation(source_mask, sector[0, 0].cpu().numpy()), device
            )
        for t in range(len(video)):
            grid = torch.zeros(2, 29, 29, device=device)
            status = dict(status="identity" if t == 0 else "disabled", steps=[])
            if t:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    grid = self.motion.decode(source_features, self.motion.encode(video[t : t + 1]), sector)[
                        0
                    ]
            output = grid
            if correction and t:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    mask = self.geometry.predict(video[t : t + 1], sector)["mask"][0, 0].cpu().numpy()
                target = observation_tensors(wall_observation(mask, sector[0, 0].cpu().numpy()), device)
                output, status = apply_geometry(
                    grid,
                    source_observation,
                    target,
                    self.corrector,
                    sector[0, 0],
                    device=self.motion.cfg.get("correction_device"),
                )
            if t and self.motion.last_matching_status:
                status["matching"] = self.motion.last_matching_status.copy()
            grids.append(grid)
            corrected.append(output)
            trajectories.append(track_points(output, queries_ed))
            statuses.append(status)
        return dict(
            points=torch.stack(trajectories),
            initial_grids=torch.stack(grids),
            corrected_grids=torch.stack(corrected),
            status=statuses,
        )
