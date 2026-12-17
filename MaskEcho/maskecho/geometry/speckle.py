"""推理时用相邻帧的局部灰度变化联合校正整段轨迹。输入不含起点或标注。"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from maskecho.geometry.correction import conjugate_gradient
from maskecho.geometry.grid import control_coordinates, difference_laplacian


def motion_fit_config(
    mode,
    anchor=None,
    temporal=None,
    spatial=None,
    *,
    zero_start=False,
    grid_scale=1,
    bending=None,
    velocity_curvature=None,
    refit_scale=False,
    local_fit=None,
    static_fraction=None,
    static_compensated=False,
    passes=1,
    lags=None,
):
    if static_fraction is not None and (mode != "texture" or not 0 <= static_fraction <= 1):
        raise ValueError("Stationary texture suppression requires a fraction in [0, 1] and texture fitting")
    if static_compensated and not static_fraction:
        raise ValueError("Stationary residual fitting requires a positive stationary fraction")
    if local_fit is not None and (local_fit not in ("mean", "affine") or mode != "texture"):
        raise ValueError("A local motion fit requires texture and either mean or affine regression")
    if not isinstance(refit_scale, bool) and (refit_scale not in ("after", "regional") or not local_fit):
        raise ValueError("Post-fit scaling requires a local motion fit and a valid scope")
    if refit_scale and mode != "texture":
        raise ValueError("Motion scale fitting requires texture observations")
    if lags is not None and (
        mode != "texture"
        or not lags
        or any(type(k) is not int or k < 1 for k in lags)
        or list(lags) != sorted(set(lags))
    ):
        raise ValueError("Texture lags must be distinct increasing positive integers")
    if type(passes) is not int or passes < 1 or (passes != 1 and mode != "texture"):
        raise ValueError("Repeated motion passes require texture fitting and a positive integer")
    if mode is None:
        if (
            any(v is not None for v in (anchor, temporal, spatial, bending, velocity_curvature))
            or zero_start
            or grid_scale != 1
        ):
            raise ValueError("Regularization overrides require --motion-fit")
        return None
    if mode not in ("smooth", "texture"):
        raise ValueError("Unknown motion fit mode")
    weights = dict(
        anchor=0.012 if anchor is None else anchor,
        temporal=0.25 if temporal is None else temporal,
        spatial=0.08 if spatial is None else spatial,
    )
    if bending is not None:
        weights["bending"] = bending
    if velocity_curvature is not None:
        weights["velocity_curvature"] = velocity_curvature
    if static_fraction is not None:
        weights["static_fraction"] = static_fraction
    if not all(math.isfinite(v) and v >= 0 for v in weights.values()):
        raise ValueError("Expected finite nonnegative regularization")
    if refit_scale:
        weights["refit_scale"] = refit_scale
    if static_compensated:
        weights["static_compensated"] = True
    if local_fit is not None:
        weights["local_fit"] = local_fit
    if mode == "smooth" and (weights["anchor"] == 0 or zero_start):
        raise ValueError("Smoothing requires a positive network anchor and network initialization")
    if zero_start:
        weights["zero_start"] = True
    if grid_scale not in (1, 2) or (mode == "smooth" and grid_scale != 1):
        raise ValueError("Only texture fitting supports doubling the grid resolution")
    if grid_scale != 1:
        weights["grid_scale"] = grid_scale
    if passes != 1:
        weights["passes"] = passes
    if lags is not None:
        weights["lags"] = list(lags)
    return dict(mode=mode, **weights)


def _curvature_operator(field):
    """空间 Hessian 的正规算子。仅在差分存在处计能量，边缘的仿射运动也不受罚。"""
    xx = field.diff(n=2, dim=-1)
    yy = field.diff(n=2, dim=-2)
    xy = field.diff(dim=-1).diff(dim=-2)
    return (
        F.pad(xx, (2, 2)).diff(n=2, dim=-1)
        + F.pad(yy, (0, 0, 2, 2)).diff(n=2, dim=-2)
        + 2 * F.pad(xy, (1, 1, 1, 1)).diff(dim=-1).diff(dim=-2)
    )


def _preconditioner(time_matrix, bending, h, w):
    """时间矩阵与位移双拉普拉斯之和的逆。离散余弦基对应网格的零法向差分边界。"""
    if not bending:
        return torch.linalg.inv(time_matrix).matmul

    def cosine_basis(n):
        indices = torch.arange(n, device=time_matrix.device, dtype=time_matrix.dtype)
        angles = indices * (math.pi / n)
        basis = torch.cos(angles[:, None] * (indices + 0.5)) * math.sqrt(2.0 / n)
        basis[0] /= math.sqrt(2)
        return basis, 2 - 2 * torch.cos(angles)

    left, rows = cosine_basis(h)
    right, columns = cosine_basis(w)
    eigenvalues, vectors = torch.linalg.eigh(time_matrix)
    spectrum = eigenvalues[:, None, None, None] + bending * (rows[:, None] + columns).square()
    if (spectrum <= 0).any():
        raise FloatingPointError("Motion preconditioner is not positive definite")

    def solve(residual):
        projected = (vectors.T @ residual).reshape(len(residual), 2, h, w)
        coefficients = (left @ projected @ right.T) / spectrum
        return vectors @ (left.T @ coefficients @ right).flatten(1)

    return solve


def _box(x, width):
    for kernel, padding in (((width, 1), (width // 2, 0)), ((1, width), (0, width // 2))):
        x = F.avg_pool2d(x, kernel, stride=1, padding=padding, count_include_pad=False)
    return x


def _wall_normal_metric(probability, shape):
    """以首帧预测区域的结构张量估计法向。没有明确朝向时保留原来的等向约束。"""
    gy, gx = torch.gradient(_box(probability.float(), 15), dim=(-2, -1))
    moments = _box(torch.cat((gx.square(), gx * gy, gy.square()), dim=1), 39)
    xx, xy, yy = F.interpolate(moments, size=shape, mode="bilinear", align_corners=True)[0]
    major = 0.5 * (xx + yy + ((xx - yy).square() + 4 * xy.square()).sqrt())
    # 加入弱的各向同性先验。最大特征值为 1，次特征值随朝向置信度增加而下降。
    prior = 1e-5
    scale = major + prior
    return (xx + prior) / scale, xy / scale, (yy + prior) / scale


def _apply_metric(value, metric):
    xx, xy, yy = metric
    x, y = value.reshape(len(value), 2, *xx.shape).unbind(1)
    return torch.stack((xx * x + xy * y, xy * x + yy * y), dim=1).flatten(1)


def _patch_system(warped, links, factor, normalization, support=None):
    """将局部亮度恒常方程投影到每个控制点的邻域，使用稳健权重抑制散斑失配。"""
    equations = []
    for lag in links:
        left, right = warped[:-lag], warped[lag:]
        valid = (left[:, 3] > 0.99) & (right[:, 3] > 0.99)
        residual = right[:, 0] - left[:, 0]
        gx, gy = (0.5 * (right[:, 1:3] + left[:, 1:3])).unbind(1)
        weight = valid * torch.rsqrt(1 + (residual / 0.35).square()) / (lag**2 * normalization)
        if support is not None:
            weight = weight * support[:, 0]
        terms = torch.stack((gx.square(), gx * gy, gy.square(), gx * residual, gy * residual), dim=1)
        equations.append(F.avg_pool2d(terms * weight[:, None], 2 * factor + 1, factor, factor))
    system = torch.cat(equations)
    if support is not None:
        # 只改变一个邻域内部的相对权重，不改变纹理证据与正则项的整体尺度。
        system /= F.avg_pool2d(support, 2 * factor + 1, factor, factor, count_include_pad=False)
    return system.unbind(1)


def _texture_input(video):
    mean, square = _box(torch.cat((video, video.square()), dim=1), 21).chunk(2, dim=1)
    return (video - mean) * torch.rsqrt((square - mean.square()).clamp_min(0) + 0.04**2)


def _stationary_residual(texture, sector, shifts):
    """先随组织对齐估计共同纹理，再在固定坐标估计剩余的时间均值。"""
    size = texture.shape[-1]
    base = control_coordinates(shifts, size).unsqueeze(0) * (2 / (size - 1)) - 1
    flow = shifts * (2 / (size - 1))

    def dense(grid):
        return F.interpolate(grid, size=(size, size), mode="bilinear", align_corners=True).movedim(1, -1)

    def warp(value, grid):
        return F.grid_sample(value, grid, align_corners=True)

    # 对齐时同时采样可见范围，避免视野以外的补零污染模板。
    visible = sector.expand_as(texture)
    aligned = warp(torch.cat((texture * visible, visible), dim=1), dense(flow + base.movedim(-1, 1)))
    total, count = aligned.sum(0, keepdim=True).chunk(2, 1)
    template = total / count.clamp_min(1)

    # 在低分辨率运动网格上求逆，再还原各帧。对逆解不可靠处降低权重。
    def inverse_update(points):
        displacement = F.grid_sample(flow, points, align_corners=True, padding_mode="border")
        return base - displacement.movedim(1, -1)

    source = base - flow.movedim(1, -1)
    for _ in range(4):
        source = inverse_update(source)
    error = (inverse_update(source) - source) * ((size - 1) / 2)
    confidence = (1 + error.square().sum(dim=-1)).reciprocal()
    confidence = F.interpolate(confidence[:, None], size=(size, size), mode="bilinear", align_corners=True)
    inverse = dense(source.movedim(-1, 1))
    prediction = warp(template.expand_as(texture), inverse)
    overlap = warp((count / len(texture)).expand_as(texture), inverse)
    weights = visible * overlap * confidence
    return ((texture - prediction) * weights).sum(0, keepdim=True) / weights.sum(0, keepdim=True).clamp_min(1)


def _linearizations(
    standardized,
    sector,
    coordinates,
    links,
    factor,
    deformation,
    passes,
    support,
    static_fraction,
    compensated,
):
    # 每次迭代都在新的轨迹处重采样。低通层先处理较大的帧间位移。
    for width, repetitions in ((5, 2), (3, 2), (1, 1)):
        if width == 3 and static_fraction:
            # 粗层先跟踪原始纹理。只在细化阶段抑制相对探头静止的成分。
            static = (
                _stationary_residual(standardized, sector, deformation())
                if compensated
                else standardized.mean(dim=0, keepdim=True)
            )
            standardized = standardized - static_fraction * static
        texture = _box(standardized, width) if width > 1 else standardized
        gy, gx = torch.gradient(texture, dim=(-2, -1))
        magnitude = (gx.square() + gy.square()) * sector
        scale = (magnitude.sum() / (2 * len(texture) * sector.sum().clamp_min(1))).clamp_min(1e-5)
        inputs = torch.cat((texture, gx, gy, sector.expand_as(texture)), dim=1)
        for _ in range(repetitions * passes):
            points = coordinates + deformation().movedim(1, -1)
            warped = F.grid_sample(inputs, points * (2 / (texture.shape[-1] - 1)) - 1, align_corners=True)
            yield _patch_system(warped, links, factor, scale, support)


def _refit_scale(current, increment, difference, system, *, regional=False, wall=None, grid_scale=1):
    """按整段视频或各控制点邻域重估幅度。每个倍率在所有时间间隔内共享。"""
    xx, xy, yy, bx, by = system
    h, w = xx.shape[-2:]

    # 最后一次纹理残差定义在更新前，先把它推进至当前解。
    def relative(value):
        return (difference @ value).view(-1, 2, h, w).unbind(1)

    dx, dy = relative(increment)
    vx, vy = relative(current)
    hx, hy = xx * vx + xy * vy, xy * vx + yy * vy
    numerator = bx * vx + by * vy + hx * dx + hy * dy
    denominator = hx * vx + hy * vy
    if regional:
        # 分别汇聚正规方程的两项，有效纹理弱的点对倍率影响更小。
        terms = torch.stack((numerator.sum(0), denominator.sum(0)))[None]
        numerator, denominator = _local_motion(terms, wall, grid_scale, "mean")[0]
    else:
        numerator, denominator = numerator.sum(), denominator.sum()
    # 保持在一个校正步的可信范围内，无图像证据时保持当前解。
    span = current.view(-1, 2, h, w).norm(dim=1).amax()
    radius = 6 / span.clamp_min(24)
    change = (-numerator / denominator.clamp_min(1e-6)).clamp(-radius, radius)
    if regional:
        return (current.view(-1, 2, h, w) * (1 + change)).flatten(1)
    return current * (1 + change)


def _local_motion(grids, wall_probability, grid_scale, method):
    """用首帧邻域的加权最小二乘估计中心运动。局部仿射拟合能保留匀速伸缩和剪切。"""
    h, w = grids.shape[-2:]
    support = grids.new_ones(1, 1, h, w)
    if wall_probability is not None:
        support = 0.1 + 0.9 * F.interpolate(
            wall_probability.float(), size=(h, w), mode="bilinear", align_corners=True
        )
    # 核标准差固定在原 29×29 网格的一格，避免加密时缩小物理邻域。
    radius = 3 * grid_scale
    offset = grids.new_tensor(range(-radius, radius + 1)) / grid_scale
    y, x = torch.meshgrid(offset, offset, indexing="ij")
    kernel = torch.exp(-0.5 * (x.square() + y.square()))
    field = (grids * support).reshape(-1, 1, h, w)
    if method == "mean":
        total = F.conv2d(support, kernel[None, None], padding=radius)
        return (F.conv2d(field, kernel[None, None], padding=radius) / total).reshape_as(grids)
    if method != "affine":
        raise ValueError("Expected mean or affine local motion")
    # 一次计算所有窗口的三阶正规矩阵，沿用同一组权重处理各帧的两个分量。
    basis = torch.stack((torch.ones_like(x), x, y))
    gram = (basis[:, None] * basis[None] * kernel).reshape(9, 1, *kernel.shape)
    matrix = F.conv2d(support, gram, padding=radius).view(3, 3, h, w).permute(2, 3, 0, 1)
    row = torch.linalg.solve(matrix, grids.new_tensor([1, 0, 0])).movedim(-1, 0)
    moments = F.conv2d(field, (basis * kernel)[:, None], padding=radius)
    return (moments * row).sum(1).reshape_as(grids)


@torch.no_grad()
def fit_motion(
    video,
    sector,
    timestamps,
    grids,
    *,
    mode,
    anchor,
    temporal,
    spatial,
    zero_start=False,
    grid_scale=1,
    bending=0.0,
    velocity_curvature=0.0,
    refit_scale=False,
    local_fit=None,
    static_fraction=0.0,
    static_compensated=False,
    passes=1,
    lags=(1, 2, 4),
    wall_probability=None,
    wall_normal=False,
    wall_stage=None,
):
    """求整周期位移，固定首帧为零。仅平滑模式与纹理模式共用同一个时空先验。

    网络提供绝对位移锚点，时间二阶差分约束加速度，速度的空间差分约束邻点。
    纹理模式再用短跨帧的图像梯度约束相对位移，不强制末帧回到起点。
    """
    if grid_scale > 1:
        size = tuple((d - 1) * grid_scale + 1 for d in grids.shape[-2:])
        grids = F.interpolate(grids.float(), size=size, mode="bilinear", align_corners=True)
        # 网格步长减半时，空间一阶差分也减半，保持物理单位下的正则强度。
        spatial *= grid_scale**2
        bending *= grid_scale**4
        velocity_curvature *= grid_scale**4
    frames, _, h, w = grids.shape
    if wall_probability is not None and (
        wall_probability.shape != video[:1].shape
        or not ((wall_probability >= 0) & (wall_probability <= 1)).all()
    ):
        raise ValueError("Invalid first-frame wall probability")
    if wall_normal and (wall_probability is None or mode != "texture" or anchor <= 0):
        raise ValueError("Directional anchoring requires a positive texture anchor and a wall estimate")
    if wall_stage is not None and (
        wall_stage not in ("texture", "local") or wall_probability is None or not local_fit or wall_normal
    ):
        raise ValueError("Wall-stage ablation requires texture and local fitting with predicted support")
    if frames == 1:
        return grids
    base = grids[1:].float().flatten(1)
    x = torch.zeros_like(base) if zero_start else base
    # 单位为本视频平均帧间隔，非等间隔采样仍按真实时间求导。
    dt = timestamps.diff()
    dt = dt / dt.mean()
    identity = torch.eye(frames, device=x.device)[:, 1:]
    velocity = identity.diff(dim=0) / dt[:, None]
    acceleration = 2 * velocity.diff(dim=0) / (dt[1:] + dt[:-1])[:, None]
    absolute = anchor * (identity.T @ identity) + temporal * (acceleration.T @ acceleration)
    relative = velocity.T @ velocity
    metric = _wall_normal_metric(wall_probability, (h, w)) if wall_normal else None
    prior_target = anchor * (_apply_metric(base, metric) if wall_normal else base)

    def regularize(value):
        laplace = difference_laplacian(value.reshape(-1, h, w)).reshape_as(value)
        if velocity_curvature:
            curvature = _curvature_operator(value.reshape(-1, h, w)).reshape_as(value)
            result = absolute @ value + relative @ (spatial * laplace + velocity_curvature * curvature)
        else:
            result = absolute @ value + spatial * (relative @ laplace)
        if wall_normal:
            result += anchor * (_apply_metric(value, metric) - value)
        if bending:
            result += bending * difference_laplacian(laplace.reshape(-1, h, w)).reshape_as(value)
        return result

    # 内部节点的空间一阶和二阶差分正规矩阵对角元分别是 4 和 20。
    precondition = absolute + (4 * spatial + 20 * velocity_curvature) * relative
    if mode == "smooth":
        inverse = _preconditioner(precondition, bending, h, w)
        delta, _ = conjugate_gradient(regularize, prior_target - regularize(base), inverse, 32, 1e-4)
        x = base + delta
    else:
        links = [lag for lag in lags if lag < frames]
        if not links:
            raise ValueError("No valid texture links for the supplied frame count")
        edges = [identity[lag:] - identity[:-lag] for lag in links]
        difference = torch.cat(edges)
        damping = 0.15 * relative
        mean_hessian = sum(edge.T @ edge / lag**2 for lag, edge in zip(links, edges))
        inverse = _preconditioner(precondition + damping + mean_hessian, bending, h, w)
        # 固定图像采样密度；加密位移网格时，每个节点只汇聚更小邻域的图像证据。
        factor = 6 // grid_scale
        size = ((h - 1) * factor + 1, (w - 1) * factor + 1)
        coordinates = control_coordinates(x.new_empty(size), video.shape[-1])
        support = None
        if wall_probability is not None and wall_stage != "local":
            # 仅使用首帧概率，保留最低权重以容忍分割误差。
            support = 0.1 + 0.9 * F.interpolate(
                wall_probability, size=size, mode="bilinear", align_corners=True
            )
        visible = torch.ones_like(video[:1]) if sector is None else sector.float()
        standardized = _texture_input(video.float() * visible)

        def deformation():
            current = torch.cat((grids[:1], x.view(-1, 2, h, w)))
            return F.interpolate(current, size=size, mode="bilinear", align_corners=True)

        for xx, xy, yy, bx, by in _linearizations(
            standardized,
            visible,
            coordinates,
            links,
            factor,
            deformation,
            passes,
            support,
            static_fraction,
            static_compensated,
        ):

            def operator(value):
                dx, dy = (difference @ value).view(-1, 2, h, w).unbind(1)
                product = torch.stack((xx * dx + xy * dy, xy * dx + yy * dy), dim=1)
                return difference.T @ product.flatten(1) + regularize(value) + damping @ value

            data_gradient = difference.T @ torch.stack((bx, by), dim=1).flatten(1)
            rhs = prior_target - regularize(x) - data_gradient
            delta, _ = conjugate_gradient(operator, rhs, inverse, 16, 0.003)
            step = delta.view(-1, 2, h, w)
            increment = (step / (step.norm(dim=1, keepdim=True) / 6).clamp_min(1)).flatten(1)
            x = x + increment
        system = xx, xy, yy, bx, by
        if refit_scale is True:
            x = _refit_scale(x, increment, difference, system)
        if local_fit:
            tissue = None if wall_stage == "texture" else wall_probability
            before = x
            x = _local_motion(x.view(-1, 2, h, w), tissue, grid_scale, local_fit).flatten(1)
            if refit_scale in ("after", "regional"):
                # 残差定义在最后一次迭代之前，必须计入局部拟合新增的位移。
                x = _refit_scale(
                    x,
                    increment + (x - before),
                    difference,
                    system,
                    regional=refit_scale == "regional",
                    wall=tissue,
                    grid_scale=grid_scale,
                )
    if not torch.isfinite(x).all():
        raise FloatingPointError("Non-finite fitted motion")
    return torch.cat((grids[:1], x.view(-1, 2, h, w)))
