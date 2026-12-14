"""构造方向相反的成对形变，限制心肌内的扰动并检查形变可逆性。"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from torch.nn import functional as F

from maskecho.augmentation.correspondence import augmentation_rng
from maskecho.geometry.grid import bilinear_sample, track_points
from maskecho.losses.motion import image_coordinates

MODES = ("random", "interior_random", "tangent")


PAIRED_WARP = dict(
    amplitude_px=[1.0, 2.5],
    core_px=12.0,
    radius_px=32.0,
    queries=128,
    min_coherence=0.55,
    min_alignment=0.9,
    min_relative_shift=0.95,
    squarings=5,
    max_roundtrip_px=0.35,
)


def wall_axes(mask):
    """平滑二值边界梯度的外积。最小特征值方向为局部沿壁轴，两侧法线反向也能累加。"""
    dy, dx = np.gradient(gaussian_filter(np.asarray(mask, np.float32), 1.5))
    xx, yy, xy = (gaussian_filter(a, 8.0) for a in (dx * dx, dy * dy, dx * dy))
    angle = 0.5 * np.arctan2(-2 * xy, yy - xx)
    coherence = np.hypot(yy - xx, 2 * xy) / (xx + yy + 1e-8)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1), coherence


def _smoothstep(value):
    x = value.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _sample(images, xy):
    """每个样本一张以像素中心为单位的反向采样网格。"""
    h, w = images.shape[-2:]
    grid = 2 * (xy + 0.5) / xy.new_tensor((w, h)) - 1
    return F.grid_sample(images, grid, align_corners=False, padding_mode="border")


def integrate_pair(velocities, coordinates, squarings):
    """由静态速度场用缩放平方积分 exp(±v)，返回 [模式, 正负, 2, H, W] 的前向位移。"""
    signed = torch.stack((velocities, -velocities), dim=1)
    flow = signed.flatten(0, 1) / (2**squarings)
    fixed = (flow == 0).all(dim=1, keepdim=True)
    for _ in range(squarings):
        flow = flow + _sample(flow, coordinates + flow.movedim(1, -1))
        flow.masked_fill_(fixed, 0.0)
    return flow.reshape_as(signed)


def warp_targets(image, pair, coordinates):
    """图像正向移动 h+ 时，用 h- 采样原图。显式保留零速度区域的原始像素。"""
    inverse = pair.flip(0)
    warped = _sample(image.expand(2, -1, -1, -1), coordinates + inverse.movedim(1, -1))
    return torch.where(inverse.ne(0).any(dim=1, keepdim=True), warped, image)


def _check_maps(fields, coordinates, mask, sector):
    """同时验收三组正负形变，任一组不合格时共同拒绝该次尝试。"""
    forward = fields.flatten(0, 1)
    inverse = fields.flip(1).flatten(0, 1)
    xy = coordinates + forward.movedim(1, -1)
    dy, dx = torch.gradient(forward, dim=(2, 3))
    determinant = (1 + dx[:, 0]) * (1 + dy[:, 1]) - dy[:, 0] * dx[:, 1]
    residual = (forward + _sample(inverse, xy)).norm(dim=1)
    labels = torch.stack((mask, sector)).float()[None]
    change = (_sample(labels.expand(len(xy), -1, -1, -1), xy) - labels).abs()
    if not torch.isfinite(determinant).all() or not torch.isfinite(residual).all():
        raise FloatingPointError("Nonfinite paired warp")
    if (xy < 0).any() or (xy > xy.new_tensor([mask.shape[1] - 1, mask.shape[0] - 1])).any():
        raise ValueError("Paired warp leaves the image")
    if change[:, 1].amax() > 1e-4 or change[2:, 0].amax() > 1e-4:
        raise ValueError("Paired warp crossed a protected sector or myocardial boundary")
    return (
        determinant.reshape(len(fields), -1).amin(1),
        residual.reshape(len(fields), -1).amax(1),
        change[:, 0].reshape(len(fields), -1).amax(1),
    )


def _local_pair(source, predicted, target, sector, rng, settings, mode):
    """各组同时生成形变，取可用位置的交集。学生的输出不参与选点。"""
    device = source.device
    component = target["component"]
    support = component & target["target_valid"]
    axes, coherence = wall_axes(component)
    distance = distance_transform_edt(support)
    h, w = support.shape
    # 保留边缘缓冲带，排除封口与方向不可靠处。先检查范围再索引，禁止夹紧越界预测。
    idx = predicted.round().long()
    inside = ((predicted >= 0) & (predicted <= predicted.new_tensor([w - 1, h - 1]))).all(1)
    candidates = torch.where(inside)[0]
    x, y = idx[candidates].cpu().numpy().T
    good = (distance[y, x] >= 6.0) & (coherence[y, x] >= settings["min_coherence"])
    candidates = candidates[torch.as_tensor(good, device=device)]
    if not len(candidates):
        return None
    axis = torch.as_tensor(axes[y[good], x[good]], device=device)
    center_index = int(rng.integers(len(candidates)))
    center = predicted[candidates[center_index]]
    tangent = axis[center_index]
    angle = rng.uniform(-math.pi, math.pi)
    random_axis = source.new_tensor([math.cos(angle), math.sin(angle)])
    sign = int(rng.choice([-1, 1]))
    amplitude = float(rng.uniform(*settings["amplitude_px"]))
    coordinates = image_coordinates(h, device)
    radius = (coordinates - center).norm(dim=-1)
    patch = _smoothstep((settings["radius_px"] - radius) / (settings["radius_px"] - settings["core_px"]))
    margin = distance_transform_edt(np.pad(sector, 1))[1:-1, 1:-1]
    patch *= _smoothstep((source.new_tensor(margin) - 2.0) / 5.0)
    wall = patch * _smoothstep((source.new_tensor(distance) - 1.5) / 4.0)
    # 同一局部轴沿着纹理段平移，方向检验只保留与该轴一致的查询。
    velocities = torch.stack(
        (random_axis[:, None, None] * patch, random_axis[:, None, None] * wall, tangent[:, None, None] * wall)
    )
    aligned = (axis * tangent).sum(1).abs() >= settings["min_alignment"]
    nearby = (predicted[candidates] - center).norm(dim=-1) <= settings["core_px"]
    local = candidates[nearby & aligned]
    mask = torch.as_tensor(target["mask"], device=device)
    sector_tensor = torch.as_tensor(sector, device=device)
    # 陡峭的窄壁处逐次减小共同强度，记录实际取值；不允许三组分别换点或改变难度。
    for attempt in range(4):
        strength = amplitude * (0.75**attempt)
        fields = integrate_pair(velocities * (sign * strength), coordinates, settings["squarings"])
        det, inverse_error, mask_change = _check_maps(fields, coordinates, mask, sector_tensor)
        if det.min() <= 0 or inverse_error.max() > settings["max_roundtrip_px"]:
            continue
        deltas = torch.stack([bilinear_sample(plus - minus, predicted[local]) for plus, minus in fields])
        magnitude = deltas.norm(dim=-1)
        matched = magnitude.amin(0) >= 2 * strength * settings["min_relative_shift"]
        active = torch.where(matched)[0]
        if not len(active):
            continue
        if len(active) > settings["queries"]:
            active = active[
                torch.as_tensor(rng.choice(len(active), settings["queries"], replace=False), device=device)
            ]
        selected = local[active]
        k = MODES.index(mode)
        points, delta = source[selected], deltas[k, active]
        digest = hashlib.sha256(torch.cat((points, predicted[selected]), 1).cpu().numpy().tobytes())
        statistics = dict(
            mode=mode,
            queries=len(selected),
            source_pixels=len(source),
            eligible=len(candidates),
            local_candidates=len(local),
            matched=int(matched.sum()),
            query_sha256=digest.hexdigest(),
            center_xy=center.tolist(),
            direction_sign=sign,
            requested_px=amplitude,
            amplitude_px=strength,
            reductions=attempt,
            shift_px=float(magnitude[k, active].mean() / 2),
            along_fraction=float(((delta * tangent).sum(1).abs() / magnitude[k, active]).mean()),
            active_pixels=int((velocities[k].norm(dim=0) > 0).sum()),
            wall_pixels=int(mask.sum()),
            eligible_wall_pixels=int(((distance >= 6.0) & (coherence >= settings["min_coherence"])).sum()),
            min_jacobian=float(det[k]),
            max_roundtrip_px=float(inverse_error[k]),
            max_mask_change=float(mask_change[k]),
        )
        return fields[k], coordinates, points, delta, statistics
    return None


@torch.no_grad()
def paired_example(teacher, images, sector, sample, observations, settings, seed, update_index, mode):
    """冻结共同起点在原图上预测 q。每次选一张非查询标注帧，不访问软件参考。"""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Paired sampling requires an evaluation-only frozen teacher")
    if mode not in MODES or sample.get("mask_semantics", "myocardium") != "myocardium":
        raise ValueError("Unsupported paired warp mode or mask semantics")
    if observations[0]["status"] != "ok" or len(observations) != len(sample["mask_frame_indices"]):
        raise ValueError(f"Invalid ED wall or mask count: {sample['id']}")
    support = observations[0]["component"] & observations[0]["target_valid"]
    source = np.argwhere(binary_erosion(support, iterations=2))[:, ::-1].copy()
    source = torch.as_tensor(source, dtype=torch.float32, device=images.device)
    augmentation_seed, rng = augmentation_rng(seed, update_index, sample["id"])
    rejected = []
    for i in rng.permutation(np.arange(1, len(observations))):
        target = observations[i]
        t = int(sample["mask_frame_indices"][i])
        if target["status"] != "ok":
            rejected.append([t, target["status"]])
            continue
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            raw = teacher.decode(teacher.encode(images[:1]), teacher.encode(images[t : t + 1]), sector)
        predicted = track_points(raw[0].float(), source, images.shape[-2:])
        if not torch.isfinite(predicted).all():
            raise FloatingPointError(f"Nonfinite frozen prediction: {sample['id']}")
        pair = _local_pair(source, predicted, target, sample["sector_mask"], rng, settings, mode)
        if pair is None:
            rejected.append([t, "no_matched_valid_pair"])
            continue
        fields, coordinates, points, delta, stats = pair
        targets = warp_targets(images[t : t + 1], fields, coordinates)
        stats.update(
            frame=t,
            augmentation_seed=augmentation_seed,
            rejected_frames=rejected,
            teacher_encoded_frames=2 * (1 + sum(reason == "no_matched_valid_pair" for _, reason in rejected)),
            student_encoded_frames=3,
        )
        return targets, points, delta, stats
    raise ValueError(f"No usable paired warp for {sample['id']} at update {update_index}: {rejected}")
