"""整周期运动的几何与时序约束及其线性化。"""

from __future__ import annotations

import math

import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from maskecho.geometry.grid import bilinear_sample, displacement, stencil
from maskecho.geometry.observations import wall_observation


def _select_even(points, maximum):
    if len(points) <= maximum:
        return points
    indices = torch.linspace(0, len(points) - 1, maximum, device=points.device).round().long()
    return points[indices]


class _PointBlock:
    def __init__(self, residual, frames, gradients, points, shape, image_shape):
        self.residual = residual
        self.frames, self.gradients, self.shape = frames, gradients, shape
        scale = points.new_tensor(
            [(shape[-1] - 1) / (image_shape[1] - 1), (shape[-2] - 1) / (image_shape[0] - 1)]
        )
        self.indices, self.weights, _, _ = stencil(points * scale, *shape[-2:])
        self.scale = 1.0
        self.active_frame = None

    @property
    def count(self):
        return self.residual.numel()

    def _raw_j(self, value):
        result = torch.zeros_like(self.residual)
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            sampled = (value[t].flatten(1)[:, self.indices].permute(1, 0, 2) * self.weights[:, None]).sum(-1)
            result = result + (gradient * sampled[:, None]).sum(-1)
        return result

    def _add_raw_jt(self, result, value):
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            xy = (value[..., None] * gradient).sum(1)
            contributions = (xy[:, :, None] * self.weights[:, None]).permute(1, 0, 2).reshape(2, -1)
            result[t].flatten(1).scatter_add_(1, self.indices.flatten()[None].expand(2, -1), contributions)
        return result

    def j(self, value):
        return self.scale * self._raw_j(value)

    def jt(self, value):
        return self.add_jt_(value.new_zeros(self.shape), value)

    def add_jt_(self, result, value):
        return self._add_raw_jt(result, self.scale * value)

    def diagonal(self):
        return self.add_diagonal_(self.residual.new_zeros(self.shape))

    def add_diagonal_(self, result):
        for t, gradient in zip(self.frames, self.gradients):
            if t == 0 or (self.active_frame is not None and t != self.active_frame):
                continue
            squared = gradient.square().sum(1)
            contributions = (
                (squared[:, :, None] * self.weights[:, None].square() * self.scale**2)
                .permute(1, 0, 2)
                .reshape(2, -1)
            )
            result[t].flatten(1).scatter_add_(1, self.indices.flatten()[None].expand(2, -1), contributions)
        return result


class _RelativeBlock(_PointBlock):
    """组内距离归一化的解析导数，保留分母对全部组内点的依赖。"""

    def __init__(self, distances, reference, group_size, source_weights, *args):
        self.group_size = group_size
        self.distances = distances.reshape(-1, group_size)
        self.denominator = self.distances.sum(1, keepdim=True).clamp_min(1e-6)
        self.source_weights = source_weights.reshape(-1, group_size)
        residual = (self.source_weights * (self.distances / self.denominator - reference)).reshape(-1, 1)
        super().__init__(residual, *args)

    def j(self, value):
        direction = self._raw_j(value).reshape(-1, self.group_size)
        normalized = (
            direction / self.denominator
            - self.distances * direction.sum(1, keepdim=True) / self.denominator.square()
        )
        return (self.scale * self.source_weights * normalized).reshape(-1, 1)

    def add_jt_(self, result, value):
        weighted = self.scale * self.source_weights * value.reshape(-1, self.group_size)
        raw = (
            weighted / self.denominator
            - (weighted * self.distances).sum(1, keepdim=True) / self.denominator.square()
        )
        return self._add_raw_jt(result, raw.reshape(-1, 1))

    def add_diagonal_(self, result):
        # Jacobi 预条件的正近似；交叉归一化项仍完整保留在 J/JT 算子中。
        original = self.gradients
        factors = (self.source_weights / self.denominator).reshape(-1, 1, 1)
        self.gradients = tuple(g * factors for g in original)
        result = super().add_diagonal_(result)
        self.gradients = original
        return result


class _AffineBlock:
    def __init__(self, grids, valid, active_frame=None):
        self.shape = grids.shape
        self.frames = list(range(1, len(grids))) if active_frame is None else [active_frame]
        coordinates = grids.new_tensor([[1, x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)])
        self.projection = torch.eye(
            9, device=grids.device, dtype=grids.dtype
        ) - coordinates @ torch.linalg.pinv(coordinates)
        self.valid = valid
        self.scale = 1.0
        self.residual = self._project(grids)

    @property
    def count(self):
        return self.residual.numel()

    def _project(self, grids):
        patches = F.unfold(grids[self.frames], 3).reshape(len(self.frames), 2, 9, -1)
        return torch.einsum("ij,tcjl->tcil", self.projection, patches)[..., self.valid]

    def j(self, value):
        return self.scale * self._project(value)

    def jt(self, value):
        return self.add_jt_(value.new_zeros(self.shape), value)

    def add_jt_(self, output, value):
        patches = value.new_zeros(len(self.frames), 2, 9, (self.shape[-2] - 2) * (self.shape[-1] - 2))
        patches[..., self.valid] = self.scale * torch.einsum("ij,tcjl->tcil", self.projection, value)
        folded = F.fold(patches.reshape(len(self.frames), 18, -1), self.shape[-2:], 3)
        output[self.frames] += folded
        return output

    def diagonal(self):
        return self.add_diagonal_(self.residual.new_zeros(self.shape))

    def add_diagonal_(self, output):
        patches = self.residual.new_zeros(len(self.frames), 2, 9, len(self.valid))
        patches[..., self.valid] = self.projection.diagonal()[None, None, :, None]
        output[self.frames] += (
            F.fold(patches.reshape(len(self.frames), 18, -1), self.shape[-2:], 3) * self.scale**2
        )
        return output


class TrajectoryConstraints:
    """一个视频的固定稀疏 mask 和全部图像特征；不接收点轨迹参考。

    features 先停止梯度，再确定性分组压缩至最多 feature_channels 维。
    三种训练方式复用特征、点集合和残差；校准可固定初始有效观测数分母。
    """

    DEFAULT_WEIGHTS = dict(structure=0.1, region=1.0, boundary=1.0, relative=1.0, temporal=1.0)

    @classmethod
    def from_masks(
        cls,
        masks,
        mask_frame_indices,
        sector,
        features,
        feature_stride=8.0,
        feature_offset=0.0,
        observations=None,
        weights=None,
        region_points=512,
        temporal_points=256,
        near_groups=24,
        near_group_size=12,
        near_band_px=8.0,
        feature_channels=16,
    ):
        device = features.device
        frame_indices = torch.as_tensor(mask_frame_indices).long().tolist()
        if (
            len(frame_indices) < 2
            or frame_indices[0] != 0
            or frame_indices[-1] >= len(features)
            or any(left >= right for left, right in zip(frame_indices, frame_indices[1:]))
        ):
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
        obj.features = torch.stack(
            [part.mean(1) for part in obj.features.tensor_split(channels, dim=1)], dim=1
        )
        obj.features = F.normalize(obj.features, dim=1, eps=1e-6)
        obj.feature_stride, obj.feature_offset = feature_stride, feature_offset
        obj.weights = {**cls.DEFAULT_WEIGHTS, **(weights or {})}
        if set(obj.weights) != set(cls.DEFAULT_WEIGHTS) or any(v < 0 for v in obj.weights.values()):
            raise ValueError("Unknown or negative trajectory constraint weight")
        obj.masks = masks
        obj.distances, obj.observations = [], []
        for index, mask in enumerate(masks):
            array = mask.cpu().numpy()
            signed = distance_transform_edt(~array) - distance_transform_edt(array)
            obj.distances.append(torch.as_tensor(signed, dtype=torch.float32, device=device))
            observation = (
                wall_observation(array, obj.sector.cpu().numpy())
                if observations is None
                else observations[index]
            )
            obj.observations.append(
                {
                    key: torch.as_tensor(observation[key], device=device)
                    for key in ("distance", "boundary", "valid", "target_valid")
                }
            )
        source = masks[0]
        # 不在裁切边缘采样分类/特征观测，背景点集中在心肌邻域。
        margin = distance_transform_edt(
            F.pad(obj.sector[None, None].float(), (1, 1, 1, 1))[0, 0].cpu().numpy()
        )
        source_allowed = obj.sector & torch.as_tensor(margin[1:-1, 1:-1] > 2, device=device)
        foreground = torch.nonzero(source & source_allowed).flip(1).float()
        background = torch.nonzero(~source & source_allowed & (obj.distances[0] <= 32)).flip(1).float()
        if not len(foreground) or not len(background):
            raise ValueError("Region constraints require foreground and background in the ED mask")
        obj.region_points = torch.cat(
            (
                _select_even(foreground, region_points // 2),
                _select_even(background, region_points - region_points // 2),
            )
        )
        obj.region_signs = bilinear_sample(source[None].float(), obj.region_points) * 2 - 1
        obj.temporal_points = _select_even(
            torch.nonzero((obj.distances[0] <= 16) & source_allowed).flip(1).float(), temporal_points
        )
        observation = obj.observations[0]
        boundary = observation["boundary"].float()
        obj.boundary_points = boundary[observation["valid"].bool()]
        near_valid = (
            source
            & obj.sector
            & observation["target_valid"].bool()
            & (obj.distances[0].abs() <= near_band_px)
        )
        pool = torch.nonzero(near_valid).flip(1).float()
        obj.near_group_size = near_group_size
        obj.near_points = foreground.new_empty((0, 2))
        if len(pool) >= near_group_size and len(obj.boundary_points):
            centers = _select_even(obj.boundary_points, near_groups)
            neighbors = torch.cdist(centers, pool).topk(near_group_size, largest=False).indices
            obj.near_points = pool[neighbors].reshape(-1, 2)
        source_distance = (
            bilinear_sample(obj.distances[0][None], obj.near_points).abs().reshape(-1, near_group_size)
        )
        obj.near_reference = source_distance / source_distance.sum(1, keepdim=True).clamp_min(1e-6)
        obj.near_weights = torch.exp(-source_distance / near_band_px).sqrt()
        return obj

    def _inside(self, points, target_valid=None):
        bound = points.new_tensor([self.image_shape[1] - 1, self.image_shape[0] - 1])
        valid = ((points >= 0) & (points <= bound)).all(-1)
        field = self.sector if target_valid is None else self.sector & target_valid.bool()
        return valid & (bilinear_sample(field[None].float(), points)[:, 0] > 0.999)

    def _warped(self, grid, points):
        return points + displacement(grid, points, self.image_shape)

    def _linearize(self, grids, temporal_links=True, active_frame=None, normalizers=None):
        if (
            grids.ndim != 4
            or grids.shape[0] != len(self.features)
            or grids.shape[1] != 2
            or min(grids.shape[-2:]) < 3
        ):
            raise ValueError("Expected grids [T,2,Gh,Gw] matching feature times")
        blocks = {name: [] for name in self.weights}
        shape = grids.shape
        if self.weights["structure"]:
            nodes_y = torch.linspace(0, self.image_shape[0] - 1, shape[-2], device=grids.device)
            nodes_x = torch.linspace(0, self.image_shape[1] - 1, shape[-1], device=grids.device)
            yy, xx = torch.meshgrid(nodes_y, nodes_x, indexing="ij")
            node_valid = bilinear_sample(self.sector[None].float(), torch.stack((xx, yy), -1).reshape(-1, 2))
            valid = F.unfold(node_valid.T.reshape(1, 1, *shape[-2:]), 3)[0].min(0).values > 0.999
            if valid.any():
                blocks["structure"].append(_AffineBlock(grids, valid, active_frame))
        for index, t in enumerate(self.frames[1:], 1):
            if active_frame is not None and t != active_frame:
                continue
            if self.weights["region"]:
                points = self.region_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = self._inside(mapped)
                value, gradient = bilinear_sample(
                    self.distances[index][None].to(grids.dtype), mapped, with_gradient=True
                )
                signed = value * self.region_signs
                residual = signed.relu()
                derivative = gradient * self.region_signs[..., None] * (signed > 0)[..., None]
                if valid.any():
                    blocks["region"].append(
                        _PointBlock(
                            residual[valid],
                            (t,),
                            (derivative[valid],),
                            points[valid],
                            shape,
                            self.image_shape,
                        )
                    )
            observation = self.observations[index]
            if self.weights["boundary"] and len(self.boundary_points):
                points = self.boundary_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = self._inside(mapped, observation["target_valid"])
                value, gradient = bilinear_sample(
                    observation["distance"][None].to(grids.dtype), mapped, with_gradient=True
                )
                if valid.any():
                    blocks["boundary"].append(
                        _PointBlock(
                            value[valid], (t,), (gradient[valid],), points[valid], shape, self.image_shape
                        )
                    )
            if self.weights["relative"] and len(self.near_points):
                points = self.near_points.to(grids.dtype)
                mapped = self._warped(grids[t], points)
                valid = (
                    self._inside(mapped, observation["target_valid"]).reshape(-1, self.near_group_size).all(1)
                )
                value, gradient = bilinear_sample(
                    self.distances[index][None].to(grids.dtype), mapped, with_gradient=True
                )
                selected = valid[:, None].expand(-1, self.near_group_size).flatten()
                if selected.any():
                    blocks["relative"].append(
                        _RelativeBlock(
                            value[selected].abs(),
                            self.near_reference[valid],
                            self.near_group_size,
                            self.near_weights[valid],
                            (t,),
                            ((gradient * value.sign()[..., None])[selected],),
                            points[selected],
                            shape,
                            self.image_shape,
                        )
                    )
        if temporal_links and self.weights["temporal"]:
            points = self.temporal_points.to(grids.dtype)
            for t in range(1, len(grids)):
                if active_frame is not None and active_frame not in (t - 1, t):
                    continue
                left, right = self._warped(grids[t - 1], points), self._warped(grids[t], points)
                valid = self._inside(left) & self._inside(right)
                feature_bound = points.new_tensor([self.features.shape[-1] - 1, self.features.shape[-2] - 1])
                left_feature = (left - self.feature_offset) / self.feature_stride
                right_feature = (right - self.feature_offset) / self.feature_stride
                valid &= ((left_feature >= 0) & (left_feature <= feature_bound)).all(-1)
                valid &= ((right_feature >= 0) & (right_feature <= feature_bound)).all(-1)
                if not valid.any():
                    continue
                a, ga = bilinear_sample(self.features[t - 1].to(grids.dtype), left_feature, True)
                b, gb = bilinear_sample(self.features[t].to(grids.dtype), right_feature, True)
                blocks["temporal"].append(
                    _PointBlock(
                        (b - a)[valid],
                        (t - 1, t),
                        (-ga[valid] / self.feature_stride, gb[valid] / self.feature_stride),
                        points[valid],
                        shape,
                        self.image_shape,
                    )
                )
        counts = {name: sum(block.count for block in values) for name, values in blocks.items()}
        for name, values in blocks.items():
            count = counts[name] if normalizers is None else normalizers[name]
            for block in values:
                block.scale = math.sqrt(self.weights[name] / max(count, 1))
                if isinstance(block, _PointBlock):
                    block.active_frame = active_frame
        return blocks, counts

    def loss(self, grids, temporal_links=True, normalizers=None):
        blocks, _ = self._linearize(grids, temporal_links, normalizers=normalizers)
        components = {
            name: sum((block.residual.square().sum() * block.scale**2 for block in values), grids.sum() * 0)
            for name, values in blocks.items()
        }
        return sum(components.values()), components
