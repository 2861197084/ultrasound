"""一次整周期梯度更新，按帧数和标注帧数分别归一化各损失。"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from maskecho.geometry.calibration import constraint_inputs, observation_tensors
from maskecho.geometry.grid import bilinear_sample, control_coordinates
from maskecho.geometry.observations import matching_roi, sample_observations
from maskecho.geometry.trajectory import TrajectoryCorrector
from maskecho.losses.correspondence import synthetic_correspondence_loss
from maskecho.losses.motion import (
    dense_mapping,
    local_ncc_loss,
    sample_image,
    temporal_deformation_loss,
    wall_arc_loss,
)
from maskecho.losses.paired_warp import paired_warp_loss


def sequence_update(
    model,
    sample,
    cfg,
    optimizer,
    loss_fn,
    device,
    observations=None,
    *,
    update_index=0,
    teacher=None,
    backward_only=False,
):
    """逐帧累积网格梯度，最后一次反传网络，避免保留T份高分辨率LNCC图。"""
    model.train()
    if backward_only:
        model.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    images = torch.as_tensor(sample["images"], device=device).float() / 255
    sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
    times = torch.as_tensor(sample["timestamps"], device=device)
    indices = [int(t) for t in sample["mask_frame_indices"]]
    endpoint_weight = cfg.get("endpoint_geometry_weight")
    if endpoint_weight is not None and (
        len(indices) != 5 or not math.isfinite(endpoint_weight) or not 0 <= endpoint_weight <= 1
    ):
        raise ValueError("Endpoint geometry weight requires five masks and a finite value in [0, 1]")
    masks = {
        t: torch.as_tensor(mask, device=device).float()[None] for t, mask in zip(indices, sample["masks"])
    }
    arc_weight = cfg.get("wall_arc_weight", 0.0)
    if observations is None:
        observations = sample_observations(sample, include_arc=arc_weight > 0)
    geometry = {t: observation_tensors(obs, device) for t, obs in zip(indices, observations)}
    roi = torch.as_tensor(matching_roi(sample, 0), device=device)[None, None].float()
    sector_distance = torch.as_tensor(
        distance_transform_edt(~sample["sector_mask"]).astype(np.float32), device=device
    )[None, None]
    auxiliary_weight = cfg.get("pairwise_auxiliary_weight", 0.0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model.forward_sequence(
            images,
            sector,
            times,
            encode_chunk_size=cfg["encode_chunk_size"],
            return_features=cfg["variant"] in ("P2", "P3", "P4"),
            return_components=auxiliary_weight > 0,
        )
    grids = output["grids"].float()
    if grids.shape[0] != len(images) or not torch.isfinite(grids).all() or grids[0].count_nonzero():
        raise ValueError("Sequence output must be finite, complete and identity at query time")
    proxy = grids.detach().requires_grad_(True)
    branches = [(grids, proxy, 1 / (1 + auxiliary_weight))]
    if auxiliary_weight:
        pairwise = output["pairwise_grids"].float()
        branches.append(
            (pairwise, pairwise.detach().requires_grad_(True), auxiliary_weight / (1 + auxiliary_weight))
        )
    values = dict(
        image=0.0, mask=0.0, boundary=0.0, bending=0.0, outside=0.0, constraint=0.0, distillation=0.0
    )
    adjacent_weight = cfg.get("image_adjacent_weight", 0.0)
    if adjacent_weight:
        values.update(image_ed=0.0, image_adjacent=0.0)
    branch_losses = []
    for _, branch, branch_weight in branches:
        branch_loss = 0.0
        for t in range(1, len(images)):
            _, components = loss_fn(
                branch[t],
                images[:1],
                images[t : t + 1],
                masks[0],
                masks.get(t),
                sector,
                roi,
                sector_distance,
                geometry[0],
                geometry.get(t, {"status": "unlabeled"}),
                return_components=True,
                mask_semantics=sample.get("mask_semantics", "myocardium"),
            )
            if adjacent_weight:
                # 两帧均按各自提议变换到ED坐标；梯度同时连接相邻时刻，查询帧仍固定为恒等映射。
                previous = sample_image(images[t - 1 : t], dense_mapping(branch[t - 1], loss_fn.coordinates))
                current = sample_image(images[t : t + 1], dense_mapping(branch[t], loss_fn.coordinates))
                adjacent = local_ncc_loss(previous, current, roi)
                values["image_ed"] += float(components["image"].detach()) * branch_weight / (len(images) - 1)
                values["image_adjacent"] += float(adjacent.detach()) * branch_weight / (len(images) - 1)
                components["image"] = (1 - adjacent_weight) * components["image"] + adjacent_weight * adjacent
            # 旧MotionLoss中的mask系数2是四帧采样补偿；整周期按实际标注目标数归一化。
            geometry_weight = 1 / (len(indices) - 1)
            if endpoint_weight is not None and t in masks:
                geometry_weight = (
                    endpoint_weight / 2 if t in (indices[2], indices[4]) else (1 - endpoint_weight) / 2
                )
            weights = dict(
                image=1 / (len(images) - 1),
                mask=geometry_weight / 2,
                boundary=geometry_weight,
                bending=1 / (len(images) - 1),
                outside=1 / (len(images) - 1),
            )
            loss = sum(components[key] * weight for key, weight in weights.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite sequence loss: {sample['id']}, frame {t}")
            (branch_weight * loss).backward()
            branch_loss += float(loss.detach())
            for key, weight in weights.items():
                values[key] += float(components[key].detach()) * weight * branch_weight
        branch_losses.append(branch_loss)
    if auxiliary_weight:
        values.update(proposal_objective=branch_losses[0], pairwise_objective=branch_losses[1])
    solver = None
    if cfg["variant"] in ("P2", "P3", "P4"):
        correction_device = torch.device(cfg.get("correction_device", str(device)))
        constraints = constraint_inputs(
            sample, output["local_features"].to(correction_device), cfg, observations
        )
        if cfg["variant"] == "P2":
            # 与校准对照在同一设备选择几何观测；跨设备拷贝保留回到图像网格的梯度。
            constrained, components = constraints.loss(proxy.to(correction_device))
            constrained = cfg["constraint_weight"] * constrained
            constrained.backward()
            values["constraint"] = float(constrained.detach())
            values.update({f"constraint_{key}": float(value.detach()) for key, value in components.items()})
        else:
            corrector = TrajectoryCorrector(**cfg["trajectory_correction"])
            corrected = corrector(
                proxy.detach().to(correction_device),
                constraints,
                mode=cfg.get("calibration_mode", "independent" if cfg["variant"] == "P3" else "joint"),
                timestamps=sample["timestamps"],
                phase_frame_indices=sample.get("phase_frame_indices"),
            )
            nodes = control_coordinates(proxy[0], images.shape[-2:]).reshape(-1, 2)
            active = (bilinear_sample(sector[0].float(), nodes)[:, 0] > 0.999).reshape(*proxy.shape[-2:])
            target = corrected.corrected.detach().to(device)
            squared_difference = (proxy[1:] - target[1:]).square()
            if cfg.get("distillation_scope", "sector") == "myocardial_neighborhood":
                support = (bilinear_sample(roi[0], nodes)[:, 0] > 0.999).reshape(*proxy.shape[-2:])
                # 只移除邻域外监督，保留原扇区节点分母，避免同时放大邻域内梯度。
                squared_difference = squared_difference * support
            distillation = cfg["distillation_weight"] * squared_difference[..., active].mean()
            distillation.backward()
            values["distillation"] = float(distillation.detach())
            solver = dict(
                steps=len(corrected.steps),
                mode=cfg.get("calibration_mode", "independent" if cfg["variant"] == "P3" else "joint"),
                normalization=cfg["trajectory_correction"].get("normalization", "legacy"),
                accepted_steps=sum(s["accepted"] for s in corrected.steps),
                cg_iterations=sum(s["iterations"] for s in corrected.steps),
                iteration_limits=sum(s["status"] == "iteration_limit" for s in corrected.steps),
                constraints_before=corrected.before,
                constraints_after=corrected.after,
                correction_rms_px=float((target - grids.detach()).square().mean().sqrt()),
                correction_max_px=float((target - grids.detach()).norm(dim=1).max()),
            )
    if arc_weight:
        if any("wall_arc" not in obs for obs in observations):
            raise ValueError(f"Missing myocardial arc: {sample['id']}")
        arcs = torch.as_tensor(np.stack([obs["wall_arc"] for obs in observations]), device=device)
        auxiliary = arc_weight * wall_arc_loss(proxy[indices], arcs, images.shape[-1])
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f"Nonfinite wall arc loss: {sample['id']}")
        auxiliary.backward()
        values["wall_arc"] = float(auxiliary.detach())
    deformation = None
    if cfg.get("temporal_deformation_weight", 0.0) > 0:
        auxiliary, deformation = temporal_deformation_loss(
            proxy,
            times,
            masks[0][0, 0].bool() & sector[0, 0],
            mode=cfg.get("temporal_deformation_mode", "strain"),
        )
        auxiliary = cfg["temporal_deformation_weight"] * auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f"Nonfinite temporal deformation loss: {sample['id']}")
        auxiliary.backward()
        values["temporal_deformation"] = float(auxiliary.detach())
    if any(branch.grad is None or not torch.isfinite(branch.grad).all() for _, branch, _ in branches):
        raise FloatingPointError("Nonfinite/missing grid gradient")
    torch.autograd.backward([grid for grid, _, _ in branches], [branch.grad for _, branch, _ in branches])
    correspondence = None
    if cfg.get("synthetic_correspondence_weight", 0.0) > 0:
        auxiliary, correspondence = synthetic_correspondence_loss(
            model,
            images,
            sector,
            sample,
            cfg["synthetic_correspondence"],
            cfg["seed"],
            update_index,
            mode=cfg.get("synthetic_correspondence_mode", "features"),
        )
        auxiliary = cfg["synthetic_correspondence_weight"] * auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f"Nonfinite synthetic correspondence loss: {sample['id']}")
        auxiliary.backward()
        values["synthetic_correspondence"] = float(auxiliary.detach())
    paired = None
    if cfg.get("paired_warp", "none") != "none":
        if teacher is None or teacher is model:
            raise ValueError("Paired warp requires the frozen common starting model")
        auxiliary, paired = paired_warp_loss(
            model,
            teacher,
            images,
            sector,
            sample,
            observations,
            cfg["paired_warp_settings"],
            cfg["seed"],
            update_index,
            cfg["paired_warp"],
        )
        auxiliary = cfg["paired_warp_weight"] * auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f"Nonfinite paired loss: {sample['id']}")
        auxiliary.backward()
        values["paired_warp"] = float(auxiliary.detach())
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        parameters, float("inf") if backward_only else cfg["gradient_clip"], error_if_nonfinite=True
    )
    if not backward_only:
        optimizer.step()
    values["total"] = sum(
        values[key]
        for key in ("image", "mask", "boundary", "bending", "outside", "constraint", "distillation")
    )
    values["total"] += values.get("synthetic_correspondence", 0.0)
    values["total"] += values.get("temporal_deformation", 0.0)
    values["total"] += values.get("wall_arc", 0.0)
    if paired is not None:
        values["total"] += values["paired_warp"]
    result = dict(loss=values, gradient_norm=float(gradient_norm), frames=len(images), solver=solver)
    if correspondence is not None:
        result["synthetic_correspondence"] = correspondence
    if paired is not None:
        result["paired_warp"] = paired
    if deformation is not None:
        result["temporal_deformation"] = deformation
    return result
