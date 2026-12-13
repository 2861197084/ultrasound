"""共享控制网格的可微边界法向校正；坐标和位移均为原图像素单位。"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


def stencil(points, height, width):
    """返回双线性四邻点索引、权重及权重坐标导数；外部坐标须由调用者筛除。"""
    x, y = points[:, 0].clamp(0, width-1), points[:, 1].clamp(0, height-1)
    x0 = x.floor().long().clamp(max=width-2)
    y0 = y.floor().long().clamp(max=height-2)
    fx, fy = x-x0, y-y0
    indices = torch.stack((y0*width+x0, y0*width+x0+1, (y0+1)*width+x0, (y0+1)*width+x0+1), dim=1)
    weights = torch.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy), dim=1)
    dx = torch.stack((fy-1, 1-fy, -fy, fy), dim=1)
    dy = torch.stack((fx-1, -fx, 1-fx, fx), dim=1)
    return indices, weights, dx, dy


def bilinear_sample(field, points, with_gradient=False):
    """field [C,H,W] → [N,C]；显式导数避免 grid_sample 二阶反传缺失。"""
    indices, weights, dx, dy = stencil(points, *field.shape[-2:])
    neighbors = field.flatten(1)[:, indices].permute(1, 0, 2)
    values = (neighbors * weights[:, None]).sum(-1)
    if with_gradient:
        gradient = torch.stack(((neighbors*dx[:, None]).sum(-1),
                                (neighbors*dy[:, None]).sum(-1)), dim=-1)
        return values, gradient
    return values


def control_coordinates(grid, image_size):
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    ys = torch.linspace(0, height-1, grid.shape[-2], device=grid.device, dtype=grid.dtype)
    xs = torch.linspace(0, width-1, grid.shape[-1], device=grid.device, dtype=grid.dtype)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((x, y), dim=-1)


def displacement(grid, points, image_size=448):
    """任意 ED 查询点处的位移；控制网格包含完整图像的两端像素中心。"""
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    scale = points.new_tensor([(grid.shape[-1]-1)/(width-1), (grid.shape[-2]-1)/(height-1)])
    return bilinear_sample(grid, points * scale)


def track_points(grid, points, image_size=448):
    return points + displacement(grid, points, image_size)


def observe_boundary(grid, boundary, distance, valid=None, target_valid=None):
    """普通损失和显式校正共用同一残差、导数与有效性判据。"""
    height, width = distance.shape
    source_valid = torch.ones(len(boundary), device=boundary.device, dtype=torch.bool) if valid is None else valid.bool()
    bound = boundary.new_tensor([width-1, height-1])
    source_valid = source_valid & ((boundary >= 0) & (boundary <= bound)).all(-1)
    warped = track_points(grid, boundary, (height, width))
    active = source_valid & ((warped >= 0) & (warped <= bound)).all(-1)
    if target_valid is not None:
        active = active & (bilinear_sample(target_valid[None].to(grid.dtype), warped)[:, 0] > .999)
    residual, gradient = bilinear_sample(distance[None], warped, with_gradient=True)
    return residual[:, 0], gradient[:, 0], active


def difference_laplacian(value):
    horizontal = value[:, :, 1:] - value[:, :, :-1]
    vertical = value[:, 1:, :] - value[:, :-1, :]
    return (F.pad(horizontal, (1, 0, 0, 0)) - F.pad(horizontal, (0, 1, 0, 0))
            + F.pad(vertical, (0, 0, 1, 0)) - F.pad(vertical, (0, 0, 0, 1)))


def jacobian_determinant(grid, image_size):
    """与评估一致的像素有限差分判据，不宣称连续场的严格可逆性。"""
    size = (image_size, image_size) if isinstance(image_size, int) else image_size
    dense = F.interpolate(grid[None], size=size, mode="bilinear", align_corners=True)[0]
    dy, dx = torch.gradient(dense, dim=(1, 2))
    return (1+dx[0])*(1+dy[1])-dy[0]*dx[1]


def conjugate_gradient(operator, rhs, diagonal, steps, rtol):
    value = torch.zeros_like(rhs)
    residual = rhs
    initial = residual.square().sum().sqrt()
    if initial.detach().item() <= torch.finfo(rhs.dtype).eps:
        return value, dict(iterations=0, relative_residual=0., converged=True, status="zero_rhs")
    preconditioned = residual / diagonal
    direction = preconditioned
    rz = (residual * preconditioned).sum()
    relative = 1.
    for iteration in range(1, steps+1):
        product = operator(direction)
        denominator = (direction*product).sum()
        if denominator.detach().item() <= 0 or not torch.isfinite(denominator):
            raise FloatingPointError("CG operator is not finite positive definite")
        alpha = rz / denominator
        value = value + alpha*direction
        residual = residual - alpha*product
        relative = (residual.square().sum().sqrt() / initial).detach().item()
        if relative <= rtol:
            break
        preconditioned = residual / diagonal
        next_rz = (residual*preconditioned).sum()
        direction = preconditioned + (next_rz/rz)*direction
        rz = next_rz
    return value, dict(iterations=iteration, relative_residual=relative,
                       converged=relative <= rtol, status="converged" if relative <= rtol else "iteration_limit")


@dataclass
class CorrectionResult:
    initial: torch.Tensor
    corrected: torch.Tensor
    residual_before: torch.Tensor
    residual_after: torch.Tensor
    valid_before: torch.Tensor
    valid_after: torch.Tensor
    steps: list


class GeometryCorrector(nn.Module):
    """单个 ED→目标时刻的 GN/CG 推理；正则化只作用于本次增量。"""
    def __init__(self, gn_steps=3, cg_steps=32, lambda_s=.1, lambda_d=.01,
                 max_update_px=2., cg_rtol=1e-5, step_safeguard=False):
        super().__init__()
        self.gn_steps, self.cg_steps = gn_steps, cg_steps
        self.lambda_s, self.lambda_d = lambda_s, lambda_d
        self.max_update_px, self.cg_rtol = max_update_px, cg_rtol
        self.step_safeguard = step_safeguard

    def forward(self, initial, boundary, target_distance, valid=None, target_valid=None, sector=None):
        if initial.ndim != 3 or initial.shape[0] != 2 or target_distance.ndim != 2:
            raise ValueError("Expected grid [2,Gh,Gw] and distance [H,W]")
        if self.lambda_d <= 0:
            raise ValueError("Positive damping is required")
        height, width = target_distance.shape
        if self.step_safeguard:
            if sector is None or sector.shape != target_distance.shape or not sector.any():
                raise ValueError("Step safeguard requires a nonempty source sector [H,W]")
            sector = sector.bool()
        source_valid = torch.ones(len(boundary), device=boundary.device, dtype=torch.bool) if valid is None else valid.bool()
        source_valid = source_valid & ((boundary >= 0) & (boundary <= boundary.new_tensor([width-1, height-1]))).all(-1)
        scale = boundary.new_tensor([(initial.shape[-1]-1)/(width-1), (initial.shape[-2]-1)/(height-1)])
        indices, weights, _, _ = stencil(boundary*scale, *initial.shape[-2:])

        def observe(grid):
            return observe_boundary(grid, boundary, target_distance, source_valid, target_valid)

        residual_before, _, valid_before = observe(initial)
        grid, statuses = initial, []
        channels, gh, gw = initial.shape
        edge_elements = channels*(gh*(gw-1)+(gh-1)*gw)
        control_elements = initial.numel()
        degree = initial.new_zeros(initial.shape)
        degree[:, :, :-1] += 1
        degree[:, :, 1:] += 1
        degree[:, :-1, :] += 1
        degree[:, 1:, :] += 1
        for step in range(self.gn_steps):
            residual, gradient, active = observe(grid)
            count = int(active.sum())
            if not count:
                statuses.append(dict(step=step, status="no_valid_boundary", active_points=0))
                break
            idx, weight, grad, r = indices[active], weights[active], gradient[active], residual[active]

            def jt(values):
                contributions = (values[:, None, None]*grad[:, :, None]*weight[:, None, :]).permute(1, 0, 2)
                return torch.zeros_like(grid).flatten(1).scatter_add(1, idx.flatten()[None].expand(2, -1),
                    contributions.reshape(2, -1)).reshape_as(grid)

            def operator(delta):
                interpolated = (delta.flatten(1)[:, idx].permute(1, 0, 2)*weight[:, None]).sum(-1)
                j_delta = (interpolated*grad).sum(-1)
                return (jt(j_delta)/count + self.lambda_s*difference_laplacian(delta)/edge_elements
                        + self.lambda_d*delta/control_elements)

            contributions = (grad[:, :, None].square()*weight[:, None, :].square()).permute(1, 0, 2)
            diagonal = torch.zeros_like(grid).flatten(1).scatter_add(1, idx.flatten()[None].expand(2, -1),
                contributions.reshape(2, -1)).reshape_as(grid)/count
            diagonal = diagonal + self.lambda_s*degree/edge_elements + self.lambda_d/control_elements
            delta, status = conjugate_gradient(operator, -jt(r)/count, diagonal, self.cg_steps, self.cg_rtol)
            largest = torch.linalg.vector_norm(delta, dim=0).max()
            # 统一缩放保持求解方向，确保每个控制点的本次更新均不超过上限。
            factor = (self.max_update_px / largest.clamp_min(torch.finfo(delta.dtype).eps)).clamp(max=1)
            delta = delta*factor
            step_scale, accepted = 1., True
            if self.step_safeguard:
                accepted = False
                trials = []
                with torch.no_grad():
                    before_objective = float(r.square().mean())
                    folded_before = (jacobian_determinant(grid, (height, width)) <= 0) & sector
                for step_scale in (1., .5, .25, .125, .0625):
                    candidate = grid+step_scale*delta
                    # 判定不参与求导；被接受的 candidate 保留对 initial 的计算图。
                    with torch.no_grad():
                        next_residual, _, next_active = observe(candidate)
                        lost = int((active & ~next_active).sum())
                        increment = step_scale*delta
                        differences = ((increment[:, :, 1:]-increment[:, :, :-1]).square().sum()
                                       +(increment[:, 1:, :]-increment[:, :-1, :]).square().sum())/edge_elements
                        objective = (next_residual[active].square().mean()+self.lambda_s*differences
                                     +self.lambda_d*increment.square().mean())
                        folded_after = (jacobian_determinant(candidate, (height, width)) <= 0) & sector
                        new_folds = int((folded_after & ~folded_before).sum())
                        acceptable = not lost and not new_folds and float(objective) <= before_objective
                        trials.append(dict(scale=step_scale, objective=float(objective),
                                           lost_boundary_points=lost, new_fold_pixels=new_folds))
                    if acceptable:
                        accepted = True
                        break
                status.update(update_status="accepted" if accepted else "rejected", trials=trials,
                              initial_sector_fold_pixels=int(folded_before.sum()),
                              objective_before=before_objective, step_scale=step_scale if accepted else 0.)
            if accepted:
                grid = grid + step_scale*delta
            status.update(step=step, active_points=count, residual_rms_px=float(r.detach().square().mean().sqrt()),
                          update_max_px=float(torch.linalg.vector_norm(delta.detach(), dim=0).max())*step_scale if accepted else 0.,
                          cap_factor=float(factor.detach()))
            statuses.append(status)
            if not accepted:
                break
        residual_after, _, valid_after = observe(grid)
        return CorrectionResult(initial, grid, residual_before, residual_after, valid_before, valid_after, statuses)
