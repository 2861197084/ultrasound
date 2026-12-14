"""毫米与标准像素尺度的点误差、形变和方向分解。"""

from __future__ import annotations

import hashlib

import numpy as np


def error_metrics(predicted_mm, reference_mm, valid, physical_side_mm):
    """同一物理视野边长映射为256；MTE先对每点取时间中位数。"""
    predicted_mm, reference_mm = np.asarray(predicted_mm), np.asarray(reference_mm)
    valid = np.asarray(valid, dtype=bool)
    if predicted_mm.shape != reference_mm.shape or predicted_mm.shape != (*valid.shape, 2):
        raise ValueError("Prediction/reference/valid shape mismatch")
    if physical_side_mm <= 0 or not np.isfinite(physical_side_mm):
        raise ValueError("Physical field of view must be finite and positive")
    if not np.isfinite(predicted_mm[valid]).all() or not np.isfinite(reference_mm[valid]).all():
        raise FloatingPointError("Nonfinite position at an evaluated reference")
    if not valid.any():
        return None
    error = predicted_mm - reference_mm
    l2_mm = np.linalg.norm(error, axis=-1)
    l1 = np.abs(error).sum(-1) * 256 / physical_side_mm
    l2 = l2_mm * 256 / physical_side_mm
    result = dict(epe_mm=float(l2_mm[valid].mean()), positions=int(valid.sum()))
    for threshold in (2, 3, 4):
        result[f"sdr_{threshold}_mm"] = float((l2_mm[valid] <= threshold).mean())
    for norm, distances, thresholds in (("l1", l1, (1, 2, 4)), ("l2", l2, (1, 2, 4, 8, 16))):
        values = []
        for threshold in thresholds:
            value = float((distances[valid] < threshold).mean())
            result[f"{norm}_delta_{threshold}"] = value
            values.append(value)
        result[f"{norm}_delta_avg"] = float(np.mean(values))
        result[f"{norm}_mean_error"] = float(distances[valid].mean())
        # References can be missing at different times for different points.
        medians = [np.median(distances[valid[:, n], n]) for n in range(valid.shape[1]) if valid[:, n].any()]
        result[f"{norm}_mte"] = float(np.mean(medians))
    return result


def displacement_quartile(reference_mm, valid, wall_layer, source_index=0):
    """每视频有效中层位置的参考位移Q4；阈值相等时归入最高组。"""
    displacement = np.linalg.norm(reference_mm - reference_mm[source_index], axis=-1)
    middle_valid = valid & (wall_layer == 2)[None]
    if not middle_valid.any():
        raise ValueError("Displacement quartile requires valid middle-wall references")
    threshold = float(np.quantile(displacement[middle_valid], 0.75))
    return middle_valid & (displacement >= threshold), threshold


def _array_identity(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def deformation_metrics(predicted_mm, reference_mm, valid, wall_layer, timestamps):
    """参考材料边的应变与运动幅度；所有边由参考有效性确定，时间归一化到[0,1]。"""
    prediction, reference = (np.asarray(value, dtype=np.float64) for value in (predicted_mm, reference_mm))
    valid, layers = np.asarray(valid, dtype=bool), np.asarray(wall_layer)
    times = np.asarray(timestamps, dtype=np.float64)
    if (
        prediction.shape != reference.shape
        or reference.shape != (*valid.shape, 2)
        or layers.shape != (valid.shape[1],)
        or times.shape != (len(reference),)
        or len(times) < 3
        or not np.isfinite(times).all()
        or not (np.diff(times) > 0).all()
    ):
        raise ValueError(
            "Deformation metrics require matching trajectories and strictly increasing timestamps"
        )
    if not np.isfinite(prediction[valid]).all() or not np.isfinite(reference[valid]).all():
        raise FloatingPointError("Nonfinite position at an evaluated reference")
    times = (times - times[0]) / (times[-1] - times[0])
    intervals = np.diff(times)
    weights = (intervals[1:] + intervals[:-1]) / 2
    indices = [np.flatnonzero(layers == layer) for layer in range(5)]
    if len({len(index) for index in indices}) != 1:
        raise ValueError("Radial material edges require equally sampled, ordered contours in all five layers")
    middle = indices[2]
    edges = {
        "longitudinal/midwall": np.stack((middle[:-1], middle[1:]), axis=-1),
        "radial/all": np.stack((np.concatenate(indices[:-1]), np.concatenate(indices[1:])), axis=-1),
    }
    strata, support = {}, {}

    def acceleration(strain):
        velocity = np.diff(strain, axis=0) / intervals[:, None]
        return 2 * np.diff(velocity, axis=0) / (intervals[1:] + intervals[:-1])[:, None]

    def rms(value):
        return float(np.sqrt(np.average(np.mean(value**2, axis=1), weights=weights)))

    for name, pairs in edges.items():
        # 先建立原轮廓邻接，再筛选两端全程有效的边，不能跨越无效节点重新连线。
        initial = np.linalg.norm(reference[0, pairs[:, 1]] - reference[0, pairs[:, 0]], axis=-1)
        active = valid[:, pairs].all(axis=(0, 2)) & (initial > 0)
        pairs, initial = pairs[active], initial[active]
        support[name] = dict(
            edges=len(pairs),
            reference_frames=len(times),
            identity=_array_identity(pairs, times, reference[:, pairs]),
        )
        if not len(pairs):
            strata[name] = None
            continue
        lengths = [
            np.linalg.norm(value[:, pairs[:, 1]] - value[:, pairs[:, 0]], axis=-1)
            for value in (prediction, reference)
        ]
        strains = [length / initial - 1 for length in lengths]
        accelerations = [acceleration(strain) for strain in strains]
        curves = [length.sum(axis=1) / initial.sum() - 1 for length in lengths]
        peak = np.min if name.startswith("longitudinal") else np.max
        peak_error = float(100 * (peak(curves[0]) - peak(curves[1])))
        strata[name] = dict(
            strain_mae_pp=float(100 * np.abs(strains[0][1:] - strains[1][1:]).mean()),
            predicted_acceleration_rms=rms(accelerations[0]),
            reference_acceleration_rms=rms(accelerations[1]),
            acceleration_error_rms=rms(accelerations[0] - accelerations[1]),
            peak_strain_error_pp=peak_error,
            peak_strain_absolute_error_pp=abs(peak_error),
        )

    evaluated = valid & valid[:1]
    evaluated[0] = False
    q4, _ = displacement_quartile(reference, evaluated, layers)
    predicted_displacement = prediction - prediction[:1]
    reference_displacement = reference - reference[:1]
    reference_norm = np.linalg.norm(reference_displacement, axis=-1)
    error = predicted_displacement - reference_displacement
    for name, positions in (("motion/midwall", evaluated & (layers == 2)[None]), ("motion_q4/midwall", q4)):
        moving = positions & (reference_norm > 0)
        support[name] = dict(
            positions=int(positions.sum()),
            moving_positions=int(moving.sum()),
            identity=_array_identity(moving, reference[moving], reference[0]),
        )
        if not moving.any():
            strata[name] = None
            continue
        target, estimated = reference_displacement[moving], predicted_displacement[moving]
        unit = target / reference_norm[moving, None]
        along = np.sum(error[moving] * unit, axis=-1)
        perpendicular = error[moving] - along[:, None] * unit
        strata[name] = dict(
            motion_gain=float(np.sum(estimated * target) / np.sum(target**2)),
            amplitude_ratio=float(np.linalg.norm(estimated, axis=-1).sum() / reference_norm[moving].sum()),
            along_motion_error_mm=float(along.mean()),
            transverse_error_mm=float(np.linalg.norm(perpendicular, axis=-1).mean()),
        )
    return strata, support


def directional_metrics(predicted_mm, reference_mm, valid, wall_layer, groups):
    """按各层开放轮廓的当前参考切线分解误差，不跨越无效邻点。"""
    prediction, reference = (np.asarray(value, np.float64) for value in (predicted_mm, reference_mm))
    valid, layer = np.asarray(valid, bool), np.asarray(wall_layer)
    if prediction.shape != reference.shape or reference.shape != (*valid.shape, 2):
        raise ValueError("Directional metrics require matching trajectory arrays")
    tangent = np.zeros_like(reference)
    available = np.zeros_like(valid)
    for value in np.unique(layer):
        ids = np.flatnonzero(layer == value)
        if len(ids) < 2:
            continue
        before, after = np.r_[ids[0], ids[:-1]], np.r_[ids[1:], ids[-1]]
        direction = reference[:, after] - reference[:, before]
        length = np.linalg.norm(direction, axis=-1)
        available[:, ids] = valid[:, ids] & valid[:, before] & valid[:, after] & (length > 1e-12)
        tangent[:, ids] = direction / np.maximum(length[..., None], 1e-12)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    error = prediction - reference
    along, across = np.sum(error * tangent, axis=-1), np.sum(error * normal, axis=-1)
    strata, support = {}, {}
    for name, selected in groups.items():
        active = np.asarray(selected, bool) & available
        support[name] = dict(
            positions=int(active.sum()), identity=_array_identity(active, reference[active], tangent[active])
        )
        if not active.any():
            strata[name] = None
            continue
        t, n = along[active], across[active]
        if not np.isfinite(t).all() or not np.isfinite(n).all():
            raise FloatingPointError("Nonfinite directional error at a valid contour position")
        energy = float(np.sum(t * t + n * n))
        strata[name] = dict(
            tangential_mae_mm=float(np.abs(t).mean()),
            normal_mae_mm=float(np.abs(n).mean()),
            tangential_rmse_mm=float(np.sqrt(np.mean(t * t))),
            normal_rmse_mm=float(np.sqrt(np.mean(n * n))),
            tangential_squared_fraction=float(np.sum(t * t) / energy) if energy else 0.0,
            positions=int(active.sum()),
        )
    return strata, support
