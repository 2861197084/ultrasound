"""从心肌、心腔和开放轮廓提取边界观测与有效匹配区域。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from maskecho.geometry.boundaries import mask_geometry


def _arc_positions(points, positions):
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    return arc, np.stack([np.interp(positions, arc, axis) for axis in points.T], axis=-1)


def wall_arc(component, path_xy, count=48):
    """从二值心肌区域的最长骨架路径估计相对弧长。左右只按图像横坐标排序。"""
    if path_xy[0, 0] > path_xy[-1, 0]:
        path_xy = path_xy[::-1]
    path = gaussian_filter1d(path_xy.astype(float), 4, axis=0, mode="nearest")
    # 骨架端部易随壁厚改变而缩短或拐向封口角。各自从内部沿局部切向延伸到边缘。
    mask = component.astype(np.float32)
    for _ in range(2):
        arc, (inner, deeper) = _arc_positions(path, [18.0, 36.0])
        extent = np.linalg.norm(inner - deeper)
        if arc[-1] < 72 or extent < 1:
            raise ValueError("Wall skeleton is too short or degenerate")
        ray = inner + np.arange(0.0, 70.0, 0.5)[:, None] * (inner - deeper) / extent
        outside = np.flatnonzero(map_coordinates(mask, ray.T[::-1], order=1) <= 0.5)
        if not len(outside) or outside[0] < 6:
            raise ValueError("Cannot identify the wall end from the skeleton")
        path = np.vstack((ray[outside[0] - 1], path[arc > 18]))[::-1]
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    _, samples = _arc_positions(path, (np.arange(count) + 0.5) * (length / count))
    return samples.astype(np.float32)


def wall_observation(mask, sector, max_points=512, *, include_arc=False):
    """最大连通域、最长骨架路径端部及最近目标边界有效性。

    两个骨架端部仅为基底封口候选，不是自动确认的解剖标志。
    原始 mask 独立保留；失败状态不能作为零残差几何使用。
    """
    mask, sector = np.asarray(mask, bool), np.asarray(sector, bool)
    h, w = mask.shape
    labels, count = label(mask & sector, structure=np.ones((3, 3)))
    observation = dict(
        mask=mask.copy(),
        component=np.zeros_like(mask),
        distance=np.zeros((h, w), np.float32),
        boundary=np.zeros((max_points, 2), np.float32),
        valid=np.zeros(max_points, bool),
        target_valid=np.zeros((h, w), bool),
        endpoints=np.zeros((2, 2), np.float32),
        cap_radii=np.zeros(2, np.float32),
        boundary_count=np.int64(0),
        valid_fraction=np.float32(0),
        status="empty",
    )
    if not count:
        return observation
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    component = labels == np.argmax(sizes)
    observation["component"] = component
    geo = mask_geometry(component, sector, max_points)
    if geo["status"] != "ok":
        observation["status"] = geo["status"]
        return observation
    n = len(geo["boundary"])
    observation["distance"] = geo["distance"]
    observation["boundary"][:n] = geo["boundary"]
    observation["boundary_count"] = np.int64(n)
    skeleton = skeletonize(component)
    yx = np.argwhere(skeleton)
    index = np.full((h, w), -1, np.int32)
    index[tuple(yx.T)] = np.arange(len(yx))
    rows, cols, weights = [], [], []
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        neighbors = yx + [dy, dx]
        inside = ((neighbors >= 0) & (neighbors < [h, w])).all(1)
        starts = np.flatnonzero(inside)
        targets = index[tuple(neighbors[inside].T)]
        keep = targets >= 0
        rows.extend(starts[keep].tolist())
        cols.extend(targets[keep].tolist())
        weights.extend([float(np.hypot(dy, dx))] * int(keep.sum()))
    graph = coo_matrix((weights, (rows, cols)), shape=(len(yx), len(yx))).tocsr()
    ends = np.flatnonzero(np.diff(graph.indptr) == 1)
    if len(ends) < 2:
        observation["status"] = "no_two_skeleton_endpoints"
        return observation
    distances, predecessors = dijkstra(graph, directed=False, indices=ends, return_predecessors=True)
    candidates = distances[:, ends]
    candidates = np.where(np.isfinite(candidates), candidates, -1)
    i, j = np.unravel_index(np.argmax(candidates), candidates.shape)
    if candidates[i, j] <= 0:
        observation["status"] = "no_connected_endpoint_pair"
        return observation
    start, end = int(ends[i]), int(ends[j])
    path = [end]
    while path[-1] != start:
        previous = int(predecessors[i, path[-1]])
        if previous < 0:
            raise ValueError("Finite skeleton geodesic has no predecessor")
        path.append(previous)
    path_yx = yx[path[::-1]]
    if include_arc:
        observation["wall_arc"] = wall_arc(component, path_yx[:, ::-1])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path_yx, axis=0), axis=1))]
    half_width = distance_transform_edt(component)[tuple(path_yx.T)]
    radii = np.array(
        [
            max(8.0, 2 * np.median(half_width[arc <= 16.0])),
            max(8.0, 2 * np.median(half_width[arc[-1] - arc <= 16.0])),
        ],
        np.float32,
    )
    endpoints = path_yx[[0, -1], ::-1].astype(np.float32)
    boundary = geo["boundary"]
    valid = geo["valid"].copy()
    valid &= (np.linalg.norm(boundary[:, None] - endpoints[None], axis=-1) > radii).all(1)
    observation["valid"][:n] = valid
    observation["endpoints"], observation["cap_radii"] = endpoints, radii
    observation["valid_fraction"] = np.float32(valid.mean())
    if not valid.any():
        observation["status"] = "no_valid_material_boundary"
        return observation
    yy, xx = np.mgrid[:h, :w]
    nearest = cKDTree(boundary).query(np.stack((xx.ravel(), yy.ravel()), axis=1))[1]
    margin = distance_transform_edt(np.pad(sector, 1))[1:-1, 1:-1]
    observation["target_valid"] = (
        valid[nearest].reshape(h, w) & (margin > 2) & (xx > 1) & (xx < w - 2) & (yy > 1) & (yy < h - 2)
    )
    observation["status"] = "ok"
    return observation


def cavity_observation(mask, sector, boundary_valid_mask, max_points=512):
    """腔体只使用明确标出的开放内膜边缘；不把腔体骨架当成心肌。"""
    mask, sector = np.asarray(mask, bool), np.asarray(sector, bool)
    boundary_valid_mask = np.asarray(boundary_valid_mask, bool)
    h, w = mask.shape
    if boundary_valid_mask.shape != mask.shape:
        raise ValueError("Cavity boundary validity must match its mask")
    observation = dict(
        mask=mask.copy(),
        component=mask & sector,
        distance=np.zeros((h, w), np.float32),
        boundary=np.zeros((max_points, 2), np.float32),
        valid=np.zeros(max_points, bool),
        target_valid=np.zeros((h, w), bool),
        endpoints=np.zeros((2, 2), np.float32),
        cap_radii=np.zeros(2, np.float32),
        boundary_count=np.int64(0),
        valid_fraction=np.float32(0),
        status="no_valid_material_boundary",
    )
    if not boundary_valid_mask.any():
        return observation
    geometry = mask_geometry(mask & sector, sector, max_points)
    if geometry["status"] != "ok":
        observation["status"] = geometry["status"]
        return observation
    boundary = geometry["boundary"]
    n = len(boundary)
    valid = geometry["valid"] & (
        map_coordinates(
            boundary_valid_mask.astype(np.float32), boundary.T[::-1], order=1, mode="constant", cval=0
        )
        > 0.999
    )
    observation["distance"] = geometry["distance"]
    observation["boundary"][:n] = boundary
    observation["valid"][:n] = valid
    observation["boundary_count"] = np.int64(n)
    observation["valid_fraction"] = np.float32(valid.mean())
    if not valid.any():
        return observation
    yy, xx = np.mgrid[:h, :w]
    nearest = cKDTree(boundary).query(np.stack((xx.ravel(), yy.ravel()), axis=1))[1]
    margin = distance_transform_edt(np.pad(sector, 1))[1:-1, 1:-1]
    observation["target_valid"] = (
        valid[nearest].reshape(h, w) & (margin > 2) & (xx > 1) & (xx < w - 2) & (yy > 1) & (yy < h - 2)
    )
    observation["status"] = "ok"
    return observation


def sample_observations(sample, *, include_arc=False):
    """旧心肌协议保持原路径；新腔体协议必须显式给出边缘有效区域。"""
    semantics = sample.get("mask_semantics", "myocardium")
    if include_arc and semantics != "myocardium":
        raise ValueError("Wall arc constraints require myocardial masks")
    if semantics == "myocardium":
        return [
            wall_observation(mask[0], sample["sector_mask"], include_arc=include_arc)
            for mask in sample["masks"]
        ]
    if semantics == "lv_cavity":
        validity = sample["boundary_valid_masks"]
        if len(validity) != len(sample["masks"]):
            raise ValueError("Cavity masks and boundary validity must have matching counts")
        return [
            cavity_observation(mask[0], sample["sector_mask"], valid)
            for mask, valid in zip(sample["masks"], validity)
        ]
    if semantics == "lv_endocardial_contour":
        return [contour_observation(mask[0], sample["sector_mask"]) for mask in sample["masks"]]
    raise ValueError(f"Unknown mask semantics: {semantics}")


def open_contour_path(mask):
    """笔迹最大连通域的最长端点路径，不把两端连接成监督边界。"""
    mask = np.asarray(mask, bool)
    components, count = label(mask, structure=np.ones((3, 3)))
    if not count:
        raise ValueError("Open contour is empty")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    yx = np.argwhere(skeletonize(components == sizes.argmax()))
    index = np.full(mask.shape, -1, np.int32)
    index[tuple(yx.T)] = np.arange(len(yx))
    rows, cols, weights = [], [], []
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        neighbors = yx + [dy, dx]
        inside = ((neighbors >= 0) & (neighbors < mask.shape)).all(1)
        starts = np.flatnonzero(inside)
        targets = index[tuple(neighbors[inside].T)]
        keep = targets >= 0
        rows.extend(starts[keep].tolist())
        cols.extend(targets[keep].tolist())
        weights.extend([float(np.hypot(dy, dx))] * int(keep.sum()))
    graph = coo_matrix((weights, (rows, cols)), shape=(len(yx), len(yx))).tocsr()
    ends = np.flatnonzero(np.diff(graph.indptr) == 1)
    if len(ends) < 2:
        raise ValueError("Open contour has fewer than two skeleton endpoints")
    distances, predecessors = dijkstra(graph, directed=False, indices=ends, return_predecessors=True)
    candidates = np.where(np.isfinite(distances[:, ends]), distances[:, ends], -1)
    i, j = np.unravel_index(np.argmax(candidates), candidates.shape)
    if candidates[i, j] < 20:
        raise ValueError("Open contour path is shorter than 20 pixels")
    start, end = int(ends[i]), int(ends[j])
    path = [end]
    while path[-1] != start:
        path.append(int(predecessors[i, path[-1]]))
    return yx[path[::-1], ::-1].astype(np.float32)


def contour_observation(mask, sector, max_points=512):
    """开放内膜路径的无符号距离与边界；封口永不进入几何目标。"""
    mask, sector = np.asarray(mask, bool), np.asarray(sector, bool)
    h, w = mask.shape
    path = open_contour_path(mask)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    sampled_arc = np.linspace(0.0, arc[-1], min(max_points, len(path)))
    boundary = np.stack([np.interp(sampled_arc, arc, path[:, axis]) for axis in (0, 1)], axis=1)
    margin = distance_transform_edt(np.pad(sector, 1))[1:-1, 1:-1]
    valid = (
        (sampled_arc > 8)
        & (sampled_arc < arc[-1] - 8)
        & (map_coordinates(margin, boundary.T[::-1], order=1, mode="constant", cval=0) > 2)
    )
    yy, xx = np.mgrid[:h, :w]
    distance, nearest = cKDTree(boundary).query(np.stack((xx.ravel(), yy.ravel()), axis=1))
    points = np.zeros((max_points, 2), np.float32)
    flags = np.zeros(max_points, bool)
    points[: len(boundary)], flags[: len(boundary)] = boundary, valid
    return dict(
        mask=mask.copy(),
        component=mask & sector,
        distance=distance.reshape(h, w).astype(np.float32),
        boundary=points,
        valid=flags,
        target_valid=(
            valid[nearest].reshape(h, w) & (margin > 2) & (xx > 1) & (xx < w - 2) & (yy > 1) & (yy < h - 2)
        ),
        endpoints=path[[0, -1]],
        cap_radii=np.full(2, 8.0, np.float32),
        boundary_count=np.int64(len(boundary)),
        valid_fraction=np.float32(valid.mean()),
        status="ok" if valid.any() else "no_valid_material_boundary",
    )


def contour_matching_roi(mask, sector, neighborhood_px=16.0):
    """临时闭合仅判定腔外侧；纹理带只沿真实开放曲线，剔除基底端点。"""
    observation = contour_observation(mask, sector)
    path = open_contour_path(mask)
    canvas = Image.new("1", (mask.shape[1], mask.shape[0]))
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in path], fill=1)
    cavity_side = np.asarray(canvas, bool)
    return (
        (observation["distance"] <= neighborhood_px)
        & ~cavity_side
        & ~np.asarray(mask, bool)
        & observation["target_valid"]
        & sector
    )


def matching_roi(sample, mask_index, neighborhood_px=16.0):
    """显式纹理区域优先；旧心肌样本仍使用原16px膨胀区域。"""
    if "matching_rois" in sample:
        roi = np.asarray(sample["matching_rois"][mask_index, 0], bool)
        if roi.shape != sample["sector_mask"].shape:
            raise ValueError("Matching ROI must match the image sector")
    else:
        if sample.get("mask_semantics", "myocardium") != "myocardium":
            raise ValueError("Cavity samples require an explicit exterior matching ROI")
        roi = distance_transform_edt(~sample["masks"][mask_index, 0]) <= neighborhood_px
    return roi & sample["sector_mask"]
