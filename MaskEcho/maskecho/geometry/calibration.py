"""模型输入与几何约束之间的张量转换和单帧校正。"""

from __future__ import annotations

import torch

from maskecho.geometry.constraints import TrajectoryConstraints


def observation_tensors(observation, device):
    result = {
        key: torch.as_tensor(observation[key], device=device)
        for key in ("distance", "boundary", "valid", "target_valid")
    }
    result["status"] = str(observation["status"])
    return result


def apply_geometry(grid, source, target, corrector, sector=None, device=None):
    if source["status"] != "ok" or target["status"] != "ok":
        return grid, dict(
            status="geometry_unavailable", source=source["status"], target=target["status"], steps=[]
        )
    device = grid.device if device is None else torch.device(device)
    # 设备转换保留计算图；小型稀疏求解可在 CPU 执行，避免忙碌 GPU 的逐迭代同步开销。
    result = corrector(
        grid.float().to(device),
        source["boundary"].float().to(device),
        target["distance"].float().to(device),
        source["valid"].to(device),
        target["target_valid"].to(device),
        sector=None if sector is None else sector.to(device),
    )
    active = result.valid_after
    return result.corrected.to(grid.device), dict(
        status="ok" if active.any() else "no_valid_boundary",
        steps=result.steps,
        active_before=int(result.valid_before.sum()),
        active_after=int(active.sum()),
        residual_before_px=float(result.residual_before[result.valid_before].detach().square().mean().sqrt())
        if result.valid_before.any()
        else None,
        residual_after_px=float(result.residual_after[active].detach().square().mean().sqrt())
        if active.any()
        else None,
    )


def constraint_inputs(sample, features, cfg, observations=None):
    return TrajectoryConstraints.from_masks(
        sample["masks"],
        sample["mask_frame_indices"],
        torch.as_tensor(sample["sector_mask"], device=features.device),
        features,
        observations=observations,
        **cfg["trajectory_constraints"],
    )
