"""稀疏形状观测与相邻图像对应的整序列约束、训练用 GN/CG 校准。

普通损失和求解器复用同一残差。求解器使用稀疏解析 J/JT，不构造稠密
时空 Hessian，也不通过求解过程反传。独立模式固定原始邻帧提议。
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math

from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F

from .correction import bilinear_sample, conjugate_gradient, displacement, stencil
from .observations import wall_observation


def _select_even(points, maximum):
    if len(points) <= maximum:
        return points
    indices = torch.linspace(0, len(points)-1, maximum, device=points.device).round().long()
    return points[indices]


class _PointBlock:
    def __init__(self, residual, frames, gradients, points, shape, image_shape):
        self.residual = residual
        self.frames, self.gradients, self.shape = frames, gradients, shape
        scale = points.new_tensor([(shape[-1]-1)/(image_shape[1]-1),
                                  (shape[-2]-1)/(image_shape[0]-1)])
        self.indices, self.weights, _, _ = stencil(points*scale, *shape[-2:])
        self.scale = 1.
        self.active_frame = None

    @property
    def count(self):
        return self.residual.numel()

    def _raw_j(self, value):
        result = torch.zeros_like(self.residual)
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            sampled = (value[t].flatten(1)[:, self.indices].permute(1, 0, 2)*self.weights[:, None]).sum(-1)
            result = result+(gradient*sampled[:, None]).sum(-1)
        return result

    def _add_raw_jt(self, result, value):
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            xy = (value[..., None]*gradient).sum(1)
            contributions = (xy[:, :, None]*self.weights[:, None]).permute(1, 0, 2).reshape(2, -1)
            result[t].flatten(1).scatter_add_(1, self.indices.flatten()[None].expand(2, -1), contributions)
        return result

    def j(self, value):
        return self.scale*self._raw_j(value)

    def jt(self, value):
        return self.add_jt_(value.new_zeros(self.shape), value)

    def add_jt_(self, result, value):
        return self._add_raw_jt(result, self.scale*value)

    def diagonal(self):
        return self.add_diagonal_(self.residual.new_zeros(self.shape))

    def add_diagonal_(self, result):
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            squared = gradient.square().sum(1)
            contributions = (squared[:, :, None]*self.weights[:, None].square()*self.scale**2).permute(1, 0, 2).reshape(2, -1)
            result[t].flatten(1).scatter_add_(1, self.indices.flatten()[None].expand(2, -1), contributions)
        return result


class _RelativeBlock(_PointBlock):
    """组内距离归一化的解析导数，保留分母对全部组内点的依赖。"""
    def __init__(self, distances, reference, group_size, source_weights, *args):
        self.group_size = group_size
        self.distances = distances.reshape(-1, group_size)
        self.denominator = self.distances.sum(1, keepdim=True).clamp_min(1e-6)
        self.source_weights = source_weights.reshape(-1, group_size)
        residual = (self.source_weights*(self.distances/self.denominator-reference)).reshape(-1, 1)
        super().__init__(residual, *args)

    def j(self, value):
        direction = self._raw_j(value).reshape(-1, self.group_size)
        normalized = direction/self.denominator-self.distances*direction.sum(1, keepdim=True)/self.denominator.square()
        return (self.scale*self.source_weights*normalized).reshape(-1, 1)

    def add_jt_(self, result, value):
        weighted = self.scale*self.source_weights*value.reshape(-1, self.group_size)
        raw = weighted/self.denominator-(weighted*self.distances).sum(1, keepdim=True)/self.denominator.square()
        return self._add_raw_jt(result, raw.reshape(-1, 1))

    def add_diagonal_(self, result):
        # Jacobi 预条件的正近似；交叉归一化项仍完整保留在 J/JT 算子中。
        original = self.gradients
        factors = (self.source_weights/self.denominator).reshape(-1, 1, 1)
        self.gradients = tuple(g*factors for g in original)
        result = super().add_diagonal_(result)
        self.gradients = original
        return result


class _AffineBlock:
    def __init__(self, grids, valid, active_frame=None):
        self.shape = grids.shape
        self.frames = list(range(1, len(grids))) if active_frame is None else [active_frame]
        coordinates = grids.new_tensor([[1, x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)])
        self.projection = torch.eye(9, device=grids.device, dtype=grids.dtype)-coordinates@torch.linalg.pinv(coordinates)
        self.valid = valid
        self.scale = 1.
        self.residual = self._project(grids)

    @property
    def count(self):
        return self.residual.numel()

    def _project(self, grids):
        patches = F.unfold(grids[self.frames], 3).reshape(len(self.frames), 2, 9, -1)
        return torch.einsum('ij,tcjl->tcil', self.projection, patches)[..., self.valid]

    def j(self, value):
        return self.scale*self._project(value)

    def jt(self, value):
        return self.add_jt_(value.new_zeros(self.shape), value)

    def add_jt_(self, output, value):
        patches = value.new_zeros(len(self.frames), 2, 9, (self.shape[-2]-2)*(self.shape[-1]-2))
        patches[..., self.valid] = self.scale*torch.einsum('ij,tcjl->tcil', self.projection, value)
        folded = F.fold(patches.reshape(len(self.frames), 18, -1), self.shape[-2:], 3)
        output[self.frames] += folded
        return output

    def diagonal(self):
        return self.add_diagonal_(self.residual.new_zeros(self.shape))

    def add_diagonal_(self, output):
        patches = self.residual.new_zeros(len(self.frames), 2, 9, len(self.valid))
        patches[..., self.valid] = self.projection.diagonal()[None, None, :, None]
        output[self.frames] += F.fold(patches.reshape(len(self.frames), 18, -1), self.shape[-2:], 3)*self.scale**2
        return output


class TrajectoryConstraints:
    """一个视频的固定稀疏 mask 和全部图像特征；不接收点轨迹参考。

    features 先停止梯度，再确定性分组压缩至最多 feature_channels 维。
    三种训练方式复用特征、点集合和残差；校准可固定初始有效观测数分母。
    """
    DEFAULT_WEIGHTS = dict(structure=.1, region=1., boundary=1., relative=1., temporal=1.)

    @classmethod
    def from_masks(cls, masks, mask_frame_indices, sector, features, feature_stride=8.,
                   feature_offset=0., observations=None, weights=None, region_points=512,
                   temporal_points=256, near_groups=24, near_group_size=12, near_band_px=8.,
                   feature_channels=16):
        device = features.device
        frame_indices = torch.as_tensor(mask_frame_indices).long().tolist()
        if (len(frame_indices) < 2 or frame_indices[0] != 0 or frame_indices[-1] >= len(features)
                or any(left >= right for left, right in zip(frame_indices, frame_indices[1:]))):
            raise ValueError("Expected distinct increasing mask frames starting at ED index zero")
        masks = torch.as_tensor(masks, device=device).bool().reshape(len(frame_indices), *sector.shape[-2:])
        obj = cls()
        obj.frames = frame_indices
        obj.image_shape = tuple(masks.shape[-2:])
        obj.sector = torch.as_tensor(sector, device=device).bool().reshape(obj.image_shape)
        obj.features = features.detach().float()
        if obj.features.ndim != 4 or not torch.isfinite(obj.features).all():
            raise ValueError("Expected finite features [T,C,Hf,Wf]")
        channels = min(feature_channels, obj.features.shape[1])
        if channels < 1:
            raise ValueError("feature_channels must be positive")
        obj.features = torch.stack([part.mean(1) for part in obj.features.tensor_split(channels, dim=1)], dim=1)
        obj.features = F.normalize(obj.features, dim=1, eps=1e-6)
        obj.feature_stride, obj.feature_offset = feature_stride, feature_offset
        obj.weights = {**cls.DEFAULT_WEIGHTS, **(weights or {})}
        if set(obj.weights) != set(cls.DEFAULT_WEIGHTS) or any(v < 0 for v in obj.weights.values()):
            raise ValueError("Unknown or negative trajectory constraint weight")
        obj.masks = masks
        obj.distances, obj.observations = [], []
        for index, mask in enumerate(masks):
            array = mask.cpu().numpy()
            signed = distance_transform_edt(~array)-distance_transform_edt(array)
            obj.distances.append(torch.as_tensor(signed, dtype=torch.float32, device=device))
            observation = (wall_observation(array, obj.sector.cpu().numpy()) if observations is None else observations[index])
            obj.observations.append({key: torch.as_tensor(observation[key], device=device) for key in
                                     ("distance", "boundary", "valid", "target_valid")})
        source = masks[0]
        # 不在裁切边缘采样分类/特征观测，背景点集中在心肌邻域。
        margin = distance_transform_edt(F.pad(obj.sector[None, None].float(), (1, 1, 1, 1))[0, 0].cpu().numpy())
        source_allowed = obj.sector & torch.as_tensor(margin[1:-1, 1:-1] > 2, device=device)
        foreground = torch.nonzero(source & source_allowed).flip(1).float()
        background = torch.nonzero(~source & source_allowed & (obj.distances[0] <= 32)).flip(1).float()
        if not len(foreground) or not len(background):
            raise ValueError("Region constraints require foreground and background in the ED mask")
        obj.region_points = torch.cat((_select_even(foreground, region_points//2),
                                       _select_even(background, region_points-region_points//2)))
        obj.region_signs = bilinear_sample(source[None].float(), obj.region_points)*2-1
        obj.temporal_points = _select_even(torch.nonzero((obj.distances[0] <= 16) & source_allowed).flip(1).float(), temporal_points)
        observation = obj.observations[0]
        boundary = observation["boundary"].float()
        obj.boundary_points = boundary[observation["valid"].bool()]
        near_valid = (source & obj.sector & observation["target_valid"].bool()
                      & (obj.distances[0].abs() <= near_band_px))
        pool = torch.nonzero(near_valid).flip(1).float()
        obj.near_group_size = near_group_size
        obj.near_points = foreground.new_empty((0, 2))
        if len(pool) >= near_group_size and len(obj.boundary_points):
            centers = _select_even(obj.boundary_points, near_groups)
            neighbors = torch.cdist(centers, pool).topk(near_group_size, largest=False).indices
            obj.near_points = pool[neighbors].reshape(-1, 2)
        source_distance = bilinear_sample(obj.distances[0][None], obj.near_points).abs().reshape(-1, near_group_size)
        obj.near_reference = source_distance/source_distance.sum(1, keepdim=True).clamp_min(1e-6)
        obj.near_weights = torch.exp(-source_distance/near_band_px).sqrt()
        return obj

    def _inside(self, points, target_valid=None):
        bound = points.new_tensor([self.image_shape[1]-1, self.image_shape[0]-1])
        valid = ((points >= 0) & (points <= bound)).all(-1)
        field = self.sector if target_valid is None else self.sector & target_valid.bool()
        return valid & (bilinear_sample(field[None].float(), points)[:, 0] > .999)

    def _warped(self, grid, points):
        return points+displacement(grid, points, self.image_shape)

    def _linearize(self, grids, temporal_links=True, active_frame=None, normalizers=None):
        if grids.ndim != 4 or grids.shape[0] != len(self.features) or grids.shape[1] != 2 or min(grids.shape[-2:]) < 3:
            raise ValueError("Expected grids [T,2,Gh,Gw] matching feature times")
        blocks = {name: [] for name in self.weights}
        shape = grids.shape
        if self.weights["structure"]:
            nodes_y = torch.linspace(0, self.image_shape[0]-1, shape[-2], device=grids.device)
            nodes_x = torch.linspace(0, self.image_shape[1]-1, shape[-1], device=grids.device)
            yy, xx = torch.meshgrid(nodes_y, nodes_x, indexing="ij")
            node_valid = bilinear_sample(self.sector[None].float(), torch.stack((xx, yy), -1).reshape(-1, 2))
            valid = F.unfold(node_valid.T.reshape(1, 1, *shape[-2:]), 3)[0].min(0).values > .999
            if valid.any():
                blocks["structure"].append(_AffineBlock(grids, valid, active_frame))
        for index, t in enumerate(self.frames[1:], 1):
            if active_frame is not None and t != active_frame:
                continue
            if self.weights["region"]:
                points = self.region_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = self._inside(mapped)
                value, gradient = bilinear_sample(self.distances[index][None].to(grids.dtype), mapped, with_gradient=True)
                signed = value*self.region_signs
                residual = signed.relu()
                derivative = gradient*self.region_signs[..., None]*(signed > 0)[..., None]
                if valid.any():
                    blocks["region"].append(_PointBlock(residual[valid], (t,), (derivative[valid],), points[valid], shape, self.image_shape))
            observation = self.observations[index]
            if self.weights["boundary"] and len(self.boundary_points):
                points = self.boundary_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = self._inside(mapped, observation["target_valid"])
                value, gradient = bilinear_sample(observation["distance"][None].to(grids.dtype), mapped, with_gradient=True)
                if valid.any():
                    blocks["boundary"].append(_PointBlock(value[valid], (t,), (gradient[valid],), points[valid], shape, self.image_shape))
            if self.weights["relative"] and len(self.near_points):
                points = self.near_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = self._inside(mapped, observation["target_valid"]).reshape(-1, self.near_group_size).all(1)
                value, gradient = bilinear_sample(self.distances[index][None].to(grids.dtype), mapped, with_gradient=True)
                selected = valid[:, None].expand(-1, self.near_group_size).flatten()
                if selected.any():
                    blocks["relative"].append(_RelativeBlock(value[selected].abs(), self.near_reference[valid],
                        self.near_group_size, self.near_weights[valid], (t,),
                        ((gradient*value.sign()[..., None])[selected],), points[selected], shape, self.image_shape))
        if temporal_links and self.weights["temporal"]:
            points = self.temporal_points.to(grids.dtype)
            for t in range(1, len(grids)):
                if active_frame is not None and active_frame not in (t-1, t):
                    continue
                left, right = self._warped(grids[t-1], points), self._warped(grids[t], points)
                valid = self._inside(left) & self._inside(right)
                feature_bound = points.new_tensor([self.features.shape[-1]-1, self.features.shape[-2]-1])
                left_feature = (left-self.feature_offset)/self.feature_stride
                right_feature = (right-self.feature_offset)/self.feature_stride
                valid &= ((left_feature >= 0) & (left_feature <= feature_bound)).all(-1)
                valid &= ((right_feature >= 0) & (right_feature <= feature_bound)).all(-1)
                if not valid.any():
                    continue
                a, ga = bilinear_sample(self.features[t-1].to(grids.dtype), left_feature, True)
                b, gb = bilinear_sample(self.features[t].to(grids.dtype), right_feature, True)
                blocks["temporal"].append(_PointBlock((b-a)[valid], (t-1, t),
                    (-ga[valid]/self.feature_stride, gb[valid]/self.feature_stride), points[valid], shape, self.image_shape))
        counts = {name: sum(block.count for block in values) for name, values in blocks.items()}
        for name, values in blocks.items():
            count = counts[name] if normalizers is None else normalizers[name]
            for block in values:
                block.scale = math.sqrt(self.weights[name]/max(count, 1))
                if isinstance(block, _PointBlock):
                    block.active_frame = active_frame
        return blocks, counts

    def loss(self, grids, temporal_links=True, normalizers=None):
        blocks, _ = self._linearize(grids, temporal_links, normalizers=normalizers)
        components = {name: sum((block.residual.square().sum()*block.scale**2 for block in values), grids.sum()*0)
                      for name, values in blocks.items()}
        return sum(components.values()), components


@dataclass
class TrajectoryCorrectionResult:
    initial: torch.Tensor
    corrected: torch.Tensor
    before: dict
    after: dict
    steps: list


def cardiac_phase_basis(timestamps, phase_frame_indices, *, device=None, dtype=torch.float32):
    """校正量的两段线性时间基；ED₁ 固定为零，ES₁／ED₂ 各保留一个自由场。"""
    times = torch.as_tensor(timestamps, device=device, dtype=dtype)
    indices = torch.as_tensor(phase_frame_indices, device=device)
    if (times.ndim != 1 or indices.shape != (3,) or indices.dtype.is_floating_point
            or not torch.isfinite(times).all() or not torch.all(times[1:] > times[:-1])):
        raise ValueError("Cardiac basis requires increasing timestamps and three integer phase indices")
    first, es, last = map(int, indices)
    if first != 0 or not 0 < es < last or last != len(times)-1:
        raise ValueError("Cardiac basis requires full-cycle ED1/ES1/ED2 indices")
    systole = (times-times[first])/(times[es]-times[first])
    diastole = (times-times[es])/(times[last]-times[es])
    return torch.stack((torch.where(times <= times[es], systole, 1-diastole),
                        torch.where(times <= times[es], torch.zeros_like(diastole), diastole)), 1)


def mask_anchor_basis(timestamps, mask_frame_indices, *, device=None, dtype=torch.float32):
    """实际标注的分段线性校正基；末锚点后常值延拓，查询帧校正恒为零。"""
    times = torch.as_tensor(timestamps, device=device, dtype=dtype)
    indices = torch.as_tensor(mask_frame_indices, device=device)
    if (times.ndim != 1 or indices.ndim != 1 or len(indices) < 2 or indices.dtype.is_floating_point
            or not torch.isfinite(times).all() or not torch.all(times[1:] > times[:-1])):
        raise ValueError("Mask interpolation requires increasing timestamps and integer mask indices")
    if indices[0] != 0 or indices[-1] >= len(times) or not torch.all(indices[1:] > indices[:-1]):
        raise ValueError("Mask interpolation requires distinct masks beginning at the query frame")
    columns = []
    for k in range(1, len(indices)):
        left, current = int(indices[k-1]), int(indices[k])
        rising = ((times-times[left])/(times[current]-times[left])).clamp_min(0)
        if k+1 < len(indices):
            right = int(indices[k+1])
            falling = (1-(times-times[current])/(times[right]-times[current])).clamp_min(0)
            columns.append(torch.where(times <= times[current], rising, falling))
        else:
            columns.append(rising.clamp(max=1))
    return torch.stack(columns, 1)


def _expand_time_basis(basis, coefficients):
    return torch.einsum("tk,kchw->tchw", basis, coefficients)


def _reduce_time_basis(basis, fields):
    return torch.einsum("tk,tchw->kchw", basis, fields)


class TrajectoryCorrector:
    """legacy 保留联合动态、独立固定分母；initial 统一固定初始全序列分母。

    block_diagonal 每次 GN 仅删除跨帧 Hessian 块，复用 joint 的全局接受规则。
    其 steps.iterations 为各帧 CG 次数之和，block_cg 保留逐帧收敛信息。
    cardiac_basis 在共享时相系数上求解；anchor_interpolation 将实际标注锚点的
    校正作线性插值，末个标注后保持校正量不变。后者的 steps 记录插值前的求解，
    after 评价插值后的实际目标；图像提议在各时刻仍独立保留。
    """
    def __init__(self, gn_steps=3, cg_steps=128, lambda_d=.01, max_update_px=2., cg_rtol=1e-5,
                 normalization="legacy"):
        if gn_steps < 1 or cg_steps < 1 or lambda_d <= 0 or max_update_px <= 0:
            raise ValueError("Positive GN/CG limits, damping and update cap are required")
        if normalization not in ("legacy", "initial"):
            raise ValueError("Normalization must be legacy or initial")
        self.gn_steps, self.cg_steps = gn_steps, cg_steps
        self.lambda_d, self.max_update_px, self.cg_rtol = lambda_d, max_update_px, cg_rtol
        self.normalization = normalization

    def _block_direction(self, blocks, rhs, diagonal, damping):
        # 每个视图只保留一帧的 Jacobian。占位 ED 帧沿用 J/JT 的查询恒等规则，
        # 使每次 CG 仅分配两个网格；原始整段残差和线性化状态不被修改。
        frame_blocks = [[] for _ in rhs]
        for block in blocks:
            for index, frame in enumerate(block.frames):
                if frame == 0:
                    continue
                view = copy(block)
                view.shape = (2, *rhs.shape[1:])
                view.frames = (1,)
                if isinstance(block, _AffineBlock):
                    view.frames = [1]
                    view.residual = block.residual[index:index+1]
                else:
                    view.gradients = (block.gradients[index],)
                    view.active_frame = None
                frame_blocks[frame].append(view)
        delta, statuses = torch.zeros_like(rhs), []
        for frame in range(1, len(rhs)):
            frame_rhs = torch.stack((torch.zeros_like(rhs[frame]), rhs[frame]))
            frame_diagonal = torch.stack((torch.full_like(diagonal[frame], damping), diagonal[frame]))
            def operator(direction):
                result = damping*direction
                for block in frame_blocks[frame]:
                    block.add_jt_(result, block.j(direction))
                return result
            one, status = conjugate_gradient(operator, frame_rhs, frame_diagonal, self.cg_steps, self.cg_rtol)
            delta[frame] = one[1]
            statuses.append(dict(frame=frame, **status))
        squared_rhs = rhs[1:].square().flatten(1).sum(1)
        residuals = rhs.new_tensor([s["relative_residual"] for s in statuses])
        relative = float((squared_rhs*residuals.square()).sum().sqrt()
                         /squared_rhs.sum().sqrt().clamp_min(torch.finfo(rhs.dtype).tiny))
        converged = all(s["converged"] for s in statuses)
        status = dict(iterations=sum(s["iterations"] for s in statuses), relative_residual=relative,
            converged=converged, status=("zero_rhs" if all(s["status"] == "zero_rhs" for s in statuses)
                else "converged" if converged else "iteration_limit"), block_cg=statuses)
        return delta, status

    def _basis_direction(self, blocks, rhs, diagonal, damping, basis):
        reduced_rhs = _reduce_time_basis(basis, rhs)
        # 正预条件近似；跨帧项完整保留在精确 BᵀHB 算子中。
        reduced_diagonal = _reduce_time_basis(basis.square(), diagonal)
        def operator(direction):
            lifted = _expand_time_basis(basis, direction)
            result = damping*lifted
            for block in blocks:
                block.add_jt_(result, block.j(lifted))
            return _reduce_time_basis(basis, result)
        return conjugate_gradient(operator, reduced_rhs, reduced_diagonal, self.cg_steps, self.cg_rtol)

    def _solve(self, initial, constraints, temporal_links, active_frame=None, normalizers=None,
               block_diagonal=False, time_basis=None):
        current, statuses = initial.clone(), []
        coefficients = (None if time_basis is None
                        else initial.new_zeros(time_basis.shape[1], *initial.shape[1:]))
        free = torch.ones_like(initial)
        free[0] = 0
        if active_frame is not None:
            free.zero_()
            free[active_frame] = 1
        damping = self.lambda_d/max(initial[1:].numel(), 1)
        for step in range(self.gn_steps):
            grouped, counts = constraints._linearize(current, temporal_links, active_frame, normalizers)
            blocks = [block for values in grouped.values() for block in values]
            rhs = -damping*(current-initial)
            diagonal = torch.full_like(current, damping)
            for block in blocks:
                block.add_jt_(rhs, -block.scale*block.residual)
                block.add_diagonal_(diagonal)
            rhs *= free
            if time_basis is not None:
                coefficient_delta, status = self._basis_direction(blocks, rhs, diagonal, damping, time_basis)
                delta = _expand_time_basis(time_basis, coefficient_delta)
            elif block_diagonal:
                delta, status = self._block_direction(blocks, rhs, diagonal, damping)
            else:
                def operator(direction):
                    result = damping*direction
                    masked = direction*free
                    for block in blocks:
                        block.add_jt_(result, block.j(masked))
                    return result
                delta, status = conjugate_gradient(operator, rhs, diagonal, self.cg_steps, self.cg_rtol)
            delta *= free
            if (temporal_links and active_frame is None) or time_basis is not None:
                largest = torch.linalg.vector_norm(delta, dim=1).max()
                scale = (self.max_update_px/largest.clamp_min(1e-12)).clamp(max=1)
                if time_basis is not None:
                    coefficient_delta *= scale
                    delta = _expand_time_basis(time_basis, coefficient_delta)
                else:
                    delta *= scale
            else:
                largest = torch.linalg.vector_norm(delta, dim=1).amax(dim=(1, 2))
                delta *= (self.max_update_px/largest.clamp_min(1e-12)).clamp(max=1)[:, None, None, None]
            objective = sum(float((block.scale*block.residual).square().sum()) for block in blocks)
            objective += float(damping*(current-initial).square().sum())
            accepted, chosen = False, 0.
            for fraction in (1., .5, .25, .125, .0625):
                if time_basis is None:
                    candidate = current+fraction*delta
                else:
                    candidate_coefficients = coefficients+fraction*coefficient_delta
                    candidate = initial+_expand_time_basis(time_basis, candidate_coefficients)
                next_grouped, next_counts = constraints._linearize(candidate, temporal_links, active_frame, normalizers)
                candidate_objective = sum(float((block.scale*block.residual).square().sum())
                                          for values in next_grouped.values() for block in values)
                candidate_objective += float(damping*(candidate-initial).square().sum())
                lost_observations = {key: counts[key]-next_counts[key] for key in counts if next_counts[key] < counts[key]}
                objective_acceptable = candidate_objective <= objective+1e-10
                if not lost_observations and objective_acceptable:
                    current, accepted, chosen = candidate, True, fraction
                    if time_basis is not None:
                        coefficients = candidate_coefficients
                    break
            status.update(step=step, frame=active_frame, active_observations=counts,
                          normalization_counts=counts if normalizers is None else normalizers,
                          objective_before=objective,
                          objective_after=candidate_objective if accepted else objective,
                          accepted=accepted, step_scale=chosen,
                          update_max_px=float(torch.linalg.vector_norm(delta, dim=1).max())*chosen)
            if not accepted:
                status.update(rejection_reasons=(["observation_loss"] if lost_observations else [])
                              + ([] if objective_acceptable else ["objective_increase"]),
                    last_trial=dict(step_scale=fraction, objective=candidate_objective,
                                    active_observations=next_counts, lost_observations=lost_observations))
            statuses.append(status)
            if not accepted or status["status"] == "zero_rhs":
                break
        return current, statuses

    @torch.no_grad()
    def __call__(self, initial, constraints, temporal_links=True, mode="joint", *,
                 timestamps=None, phase_frame_indices=None):
        if mode not in ("joint", "independent", "block_diagonal", "cardiac_basis", "anchor_interpolation", "anchor_only"):
            raise ValueError("Unknown trajectory calibration mode")
        if mode == "anchor_only" and (self.normalization != "initial" or constraints.weights["temporal"] != 0):
            raise ValueError("Anchor-only calibration requires initial normalization and zero temporal weight")
        initial = initial.detach().clone()
        if not torch.isfinite(initial).all() or initial[0].count_nonzero():
            raise ValueError("Finite proposals with exactly zero ED displacement are required")
        basis = None
        if mode in ("cardiac_basis", "anchor_interpolation"):
            if self.normalization != "initial" or timestamps is None or phase_frame_indices is None:
                raise ValueError("Phase calibration requires initial normalization, timestamps and phase indices")
            basis = cardiac_phase_basis(timestamps, phase_frame_indices, device=initial.device, dtype=initial.dtype)
            if len(basis) != len(initial):
                raise ValueError("Phase timestamps must cover all proposal frames")
            if mode == "anchor_interpolation" and tuple(constraints.frames) != tuple(map(int, phase_frame_indices)):
                basis = mask_anchor_basis(timestamps, constraints.frames, device=initial.device, dtype=initial.dtype)
        # 原逐帧变量无时间边时可分解；共享时间基自身仍连接各时刻。
        temporal_links = bool(temporal_links and constraints.weights["temporal"] > 0)
        normalizers = None
        if self.normalization == "initial":
            _, normalizers = constraints._linearize(initial, temporal_links)
        _, before = constraints.loss(initial, temporal_links, normalizers)
        if mode == "cardiac_basis":
            corrected, steps = self._solve(initial, constraints, temporal_links,
                                           normalizers=normalizers, time_basis=basis)
        elif mode in ("joint", "block_diagonal", "anchor_interpolation") and temporal_links:
            corrected, steps = self._solve(initial, constraints, temporal_links, normalizers=normalizers,
                                           block_diagonal=mode == "block_diagonal")
        else:
            corrected, steps = initial.clone(), []
            if normalizers is None:
                _, normalizers = constraints._linearize(initial, temporal_links)
            # 锚点对照共享同一求解与全序列分母，只改变校正是否传播至未标注帧。
            frames = constraints.frames[1:] if mode in ("anchor_interpolation", "anchor_only") else range(1, len(initial))
            for frame in frames:
                one, status = self._solve(initial, constraints, temporal_links, frame, normalizers)
                corrected[frame] = one[frame]
                steps.extend(status)
        if mode == "anchor_interpolation":
            indices = torch.as_tensor(constraints.frames, device=initial.device, dtype=torch.long)
            corrected = initial+_expand_time_basis(basis, (corrected-initial)[indices[1:]])
        _, after = constraints.loss(corrected, temporal_links,
                                    normalizers if self.normalization == "initial" else None)
        return TrajectoryCorrectionResult(initial, corrected.detach(), {k: float(v) for k, v in before.items()},
                                          {k: float(v) for k, v in after.items()}, steps)
