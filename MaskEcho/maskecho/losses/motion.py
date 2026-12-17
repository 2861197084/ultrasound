"""图像相似度、区域边界、空间正则和时间形变损失。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from maskecho.geometry.grid import (
    bilinear_sample,
    control_coordinates,
    jacobian_determinant,
    observe_boundary,
    track_sequence,
)


def wall_arc_loss(grids, arcs, image_size):
    """相对弧长只提供沿壁方向的软约束，不把等弧长点当作组织真值。"""
    if len(grids) < 2 or len(arcs) != len(grids) or arcs.ndim != 3 or arcs.shape[-1] != 2:
        raise ValueError("Expected one myocardial arc per annotated frame")
    delta = torch.gradient(arcs[1:], dim=1)[0]
    if (delta.norm(dim=-1) < 1e-5).any():
        raise ValueError("Degenerate myocardial arc tangent")
    predicted = track_sequence(grids[1:], arcs[0], image_size)
    error = ((predicted - arcs[1:]) * F.normalize(delta, dim=-1)).sum(-1)
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=3.0)


def image_coordinates(size, device, dtype=torch.float32):
    y, x = torch.meshgrid(
        torch.arange(size, device=device, dtype=dtype),
        torch.arange(size, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((x, y), dim=-1)


def sample_image(image, coordinates, padding="zeros"):
    height, width = image.shape[-2:]
    normalized = 2 * (coordinates + 0.5) / coordinates.new_tensor([width, height]) - 1
    return F.grid_sample(image, normalized[None], mode="bilinear", padding_mode=padding, align_corners=False)


def dense_mapping(grid, coordinates):
    dense = F.interpolate(grid[None], size=coordinates.shape[:2], mode="bilinear", align_corners=True)[0]
    return coordinates + dense.permute(1, 2, 0)


def local_ncc_loss(source, warped, roi):
    """在同一参考坐标系中比较9×9局部纹理，保留相关性的符号。"""

    def pool(value):
        return F.avg_pool2d(value, 9, stride=1, padding=4)

    mean_a, mean_b = pool(source), pool(warped)
    variance_a = (pool(source.square()) - mean_a.square()).clamp_min(0)
    variance_b = (pool(warped.square()) - mean_b.square()).clamp_min(0)
    covariance = pool(source * warped) - mean_a * mean_b
    # 给平方根内部加下限，避免零方差区的sqrt(0)梯度产生NaN。
    correlation = covariance / (variance_a.mul(variance_b).clamp_min(1e-12).sqrt() + 1e-5)
    return ((1 - correlation.clamp(-1, 1)) * roi).sum() / roi.sum()


def bending_energy(grid):
    xx = grid[:, :, 2:] - 2 * grid[:, :, 1:-1] + grid[:, :, :-2]
    yy = grid[:, 2:, :] - 2 * grid[:, 1:-1, :] + grid[:, :-2, :]
    xy = grid[:, 1:, 1:] - grid[:, 1:, :-1] - grid[:, :-1, 1:] + grid[:, :-1, :-1]
    return (xx.square().mean() + yy.square().mean() + 2 * xy.square().mean()) / 4


def folding_fraction(grid, source_mask):
    determinant = jacobian_determinant(grid.float(), source_mask.shape[-2:])
    return float((determinant[source_mask.squeeze().bool()] <= 0).float().mean())


def temporal_deformation_loss(grids, timestamps, source_support, mode="strain"):
    """ED心肌内材料边的相对长度加速度；coordinates为同一节点上的坐标平滑对照。"""
    if grids.ndim != 4 or grids.shape[1] != 2 or len(grids) < 3 or min(grids.shape[-2:]) < 2:
        raise ValueError("Temporal deformation requires at least three [2,H,W] displacement grids")
    if source_support.ndim != 2 or mode not in ("strain", "coordinates"):
        raise ValueError("Temporal deformation requires a 2D support and strain/coordinates mode")
    times = torch.as_tensor(timestamps, device=grids.device, dtype=torch.float64)
    if times.shape != (len(grids),) or not torch.isfinite(times).all() or not (times.diff() > 0).all():
        raise ValueError("Temporal deformation requires finite, strictly increasing timestamps")
    # 先在float64中移除绝对时间原点，再转为网格精度；每个完整周期统一为[0,1]。
    times = ((times - times[0]) / (times[-1] - times[0])).to(grids.dtype)
    height, width = source_support.shape
    grid_height, grid_width = grids.shape[-2:]
    nodes = control_coordinates(grids[0], (height, width)).reshape(-1, 2)
    ids = torch.arange(len(nodes), device=grids.device).reshape(grid_height, grid_width)
    starts = torch.cat([part.flatten() for part in (ids[:, :-1], ids[:-1], ids[:-1, :-1], ids[:-1, 1:])])
    ends = torch.cat([part.flatten() for part in (ids[:, 1:], ids[1:], ids[1:, 1:], ids[1:, :-1])])
    # 水平、垂直及两条对角方向均纳入；整条ED边位于心肌内，避免跨越心腔的连接。
    samples = math.ceil(math.hypot((width - 1) / (grid_width - 1), (height - 1) / (grid_height - 1))) + 1
    fractions = torch.linspace(0, 1, samples, device=grids.device, dtype=grids.dtype)
    segments = (
        nodes[starts, None] * (1 - fractions[None, :, None]) + nodes[ends, None] * fractions[None, :, None]
    )
    inside = bilinear_sample(source_support.detach().to(grids)[None], segments.reshape(-1, 2))[:, 0]
    active = (inside.reshape(-1, samples) > 0.999).all(dim=1)
    starts, ends = starts[active], ends[active]
    if not len(starts):
        raise ValueError("No complete material edge lies inside the ED myocardial support")
    active_nodes = torch.cat((starts, ends)).unique()
    displacement = grids.permute(0, 2, 3, 1).reshape(len(grids), -1, 2)
    if mode == "strain":
        mapped = nodes[None] + displacement
        initial_length = torch.linalg.vector_norm(nodes[ends] - nodes[starts], dim=-1)
        features = torch.linalg.vector_norm(mapped[:, ends] - mapped[:, starts], dim=-1) / initial_length - 1
    else:
        features = (displacement[:, active_nodes] / grids.new_tensor([width - 1, height - 1])).flatten(1)
    intervals = times.diff()
    velocity = features.diff(dim=0) / intervals[:, None]
    acceleration = 2 * velocity.diff(dim=0) / (intervals[1:] + intervals[:-1])[:, None]
    weights = (intervals[1:] + intervals[:-1]) / 2
    loss = (acceleration.square().mean(dim=1) * weights).sum() / weights.sum()
    return loss, dict(
        mode=mode, edges=len(starts), nodes=len(active_nodes), acceleration_rms=float(loss.detach().sqrt())
    )


class MotionLoss(nn.Module):
    def __init__(self, cfg, size=448):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("coordinates", image_coordinates(size, "cpu"))

    def forward(
        self,
        grid,
        ed,
        target,
        ed_mask,
        target_mask,
        sector,
        roi,
        sector_distance,
        source_geometry,
        target_geometry,
        return_components=False,
        *,
        mask_semantics="myocardium",
    ):
        # 调用者在 autocast 外执行；所有距离与位移均为 float32 像素单位。
        grid = grid.float()
        mapped = dense_mapping(grid, self.coordinates)
        warped = sample_image(target.float(), mapped)
        source = ed.float()
        image_loss = local_ncc_loss(source, warped, roi)
        zero = grid.sum() * 0
        mask_loss = zero
        if mask_semantics not in ("myocardium", "lv_cavity", "lv_endocardial_contour"):
            raise ValueError(f"Unsupported mask semantics: {mask_semantics}")
        if target_mask is not None and mask_semantics != "lv_endocardial_contour":
            sampled = sample_image(target_mask.float(), mapped) * sector
            truth = ed_mask * sector
            bce = (
                F.binary_cross_entropy(sampled.clamp(1e-5, 1 - 1e-5), truth, reduction="none") * sector
            ).sum() / sector.sum()
            dice = 1 - (2 * (sampled * truth).sum() + 1e-6) / (sampled.sum() + truth.sum() + 1e-6)
            mask_loss = bce + dice
        boundary_loss, active_points = zero, 0
        if source_geometry["status"] == "ok" and target_geometry["status"] == "ok":
            residual, _, valid = observe_boundary(
                grid,
                source_geometry["boundary"].float(),
                target_geometry["distance"].float(),
                source_geometry["valid"],
                target_geometry["target_valid"],
            )
            active_points = int(valid.sum())
            if active_points:
                boundary_loss = residual[valid].square().mean()
        outside = sample_image(sector_distance, mapped, padding="border").square()
        bound = mapped.new_tensor([sector.shape[-1] - 1, sector.shape[-2] - 1])
        overflow = F.relu(-mapped) + F.relu(mapped - bound)
        outside = outside + overflow.square().sum(-1)[None, None]
        outside_loss = (outside * ed_mask).sum() / ed_mask.sum()
        bend = bending_energy(grid)
        # 四个目标中两个有标注；/4 累积后 mask 项仍是两个锚点的均值。
        total = (
            image_loss
            + 2 * mask_loss
            + self.cfg["boundary"] * boundary_loss
            + self.cfg["bending"] * bend
            + self.cfg["outside"] * outside_loss
        )
        if return_components:
            return total, dict(
                image=image_loss,
                mask=2 * mask_loss,
                boundary=self.cfg["boundary"] * boundary_loss,
                bending=self.cfg["bending"] * bend,
                outside=self.cfg["outside"] * outside_loss,
            )
        return total, dict(
            total=float(total.detach()),
            image=float(image_loss.detach()),
            mask=float(mask_loss.detach()),
            boundary=float(boundary_loss.detach()),
            bending=float(bend.detach()),
            outside=float(outside_loss.detach()),
            active_boundary_points=active_points,
        )
