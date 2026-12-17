"""冻结 EchoTracker2 后，对 HMC-QU 区域传播和 Alessandrini 已知点运动做外部测试。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import shlex
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_erosion, map_coordinates
from scipy.spatial import cKDTree

from echoxflow import (ROOT, config_from_file, initialize_torch, json_hash,
                       make_model, save_json, save_npz, sha_file)


HMC_INDEX_SHA256 = "228d9ea5ad5f835225a5b920e0d29a419b5d1b8026e5778fe0afaa5ccb0dd9f5"
ALESSANDRINI_SHA256 = "5efe377bb11eb5b328b17ffe55821190bf23eec485dcec3653532c8c307df7e1"
MASK_SIDE = 224


def resample(frames, rows, columns, support=None):
    grid = np.stack(np.meshgrid(rows, columns, indexing="ij"))
    images = np.empty((len(frames), len(rows), len(columns)), dtype=np.uint8)
    for i, frame in enumerate(frames):
        values = map_coordinates(frame.astype(np.float64), grid, order=1, mode="nearest")
        if support is not None:
            values[~support] = 0
        images[i] = np.rint(values).astype(np.uint8)
    return images


def track(model, images, points, origin, side):
    """将物理或标注网格的坐标归一化到模型输入的闭区间，在同一坐标系返回轨迹。"""
    import torch
    query = torch.zeros((1, len(points), 3), device=model.device)
    query[0, :, 1:] = torch.as_tensor((points - origin) / side, device=model.device)
    video = torch.from_numpy(np.repeat(images[..., None], 3, axis=-1)).unsqueeze(0)
    with torch.inference_mode():
        predicted = model.infer(video, query)[0].transpose(0, 1).cpu().numpy()
    if predicted.shape != (len(images), len(points), 2) or not np.isfinite(predicted).all():
        raise ValueError("模型输出轨迹的维度或坐标无效")
    tracks = predicted.astype(np.float64) * side + origin
    tracks[0] = points
    return tracks


def hmc_groups(index):
    groups = defaultdict(list)
    for row in index["records"]:
        if row["mask_file"]:
            groups[row["video_sha256"]].append(row)
    result = [sorted(group, key=lambda r: (r["reference_frame_1based"] - r["end_of_cycle_1based"], r["id"]))
              for group in groups.values()]
    if (len(index["records"]) != 162 or sum(map(len, result)) != 109 or len(result) != 107
            or sum(g[0]["end_of_cycle_1based"] - g[0]["reference_frame_1based"] for g in result) != 2201):
        raise ValueError("HMC-QU 视频数量或计分帧数与协议不符")
    return sorted(result, key=lambda group: group[0]["id"])


def hmc_clip(archive, group, size):
    import av
    row = group[0]
    start, end = row["reference_frame_1based"], row["end_of_cycle_1based"]
    masks = None
    for item in group:
        a, b = item["reference_frame_1based"], item["end_of_cycle_1based"]
        ref = loadmat(BytesIO(archive.read(item["mask_file"])), variable_names=["predicted"])["predicted"]
        if (not 1 <= start <= a < b <= end or ref.shape != (b-a+1, MASK_SIDE, MASK_SIDE)
                or not np.isin(ref, [0, 1]).all() or not ref.any(axis=(1, 2)).all()):
            raise ValueError(f"HMC-QU 掩码或帧区间错误 {item['id']}")
        if masks is None:
            masks = ref.astype(bool)
        elif not np.array_equal(masks[a-start:b-start+1], ref):
            raise ValueError(f"重复视频的重叠标注不一致 {item['id']}")
    raw = archive.read(row["video_file"])
    if hashlib.sha256(raw).hexdigest() != row["video_sha256"]:
        raise ValueError(f"HMC-QU 视频摘要不符 {row['id']}")
    with av.open(BytesIO(raw)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate)
        frames = []
        for i, frame in enumerate(container.decode(stream), start=1):
            if i >= start:
                frames.append(frame.to_ndarray(format="gray"))
            if i == end:
                break
    if len(frames) != len(masks) or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"HMC-QU 解码不完整或帧率无效 {row['id']}")
    h, w = frames[0].shape
    images = resample(frames, np.linspace(0, h-1, size), np.linspace(0, w-1, size))
    return images, masks, fps, (h, w)


def contour_queries(first):
    from skimage.measure import find_contours
    contours = find_contours(np.pad(first, 1), 0.5, fully_connected="high")
    rings = []
    for i, contour in enumerate(sorted(contours, key=len, reverse=True)):
        xy = contour[:, ::-1] - 1
        arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if not np.array_equal(xy[0], xy[-1]) or arclength[-1] <= 0:
            raise ValueError("首帧掩码轮廓无法闭合")
        targets = np.linspace(0, arclength[-1], 128 if i == 0 else 16, endpoint=False)
        rings.append(np.column_stack([np.interp(targets, arclength, axis) for axis in xy.T]))
    if not rings:
        raise ValueError("首帧掩码为空")
    return np.concatenate(rings), np.array([len(ring) for ring in rings], dtype=np.int64)


def rasterize(xy, lengths):
    from skimage.draw import polygon
    mask = np.zeros((MASK_SIDE, MASK_SIDE), dtype=bool)
    for ring in np.split(xy, np.cumsum(lengths)[:-1]):
        rows, cols = polygon(ring[:, 1], ring[:, 0], shape=mask.shape)
        mask[rows, cols] ^= True
    return mask


def region_scores(mask, reference):
    if not mask.any():
        return 0., float((MASK_SIDE - 1) * np.sqrt(2)), 1
    dice = 2 * (mask & reference).sum() / (mask.sum() + reference.sum())
    # binary_erosion 默认使用二维十字结构元素，保留图像边界的前景表面。
    p, q = [np.argwhere(region & ~binary_erosion(region)) for region in (mask, reference)]
    assd = (cKDTree(p).query(q)[0].mean() + cKDTree(q).query(p)[0].mean()) / 2
    return dice, assd, 0


def evaluate_hmc(model, root, destination, size):
    path = root / "a4c_metadata.json"
    if sha_file(path) != HMC_INDEX_SHA256:
        raise ValueError("HMC-QU 公共索引摘要不符")
    index = json.loads(path.read_bytes())
    groups = hmc_groups(index)
    if (sha_file(root / index["archive"]) != index["sha256"]
            or sha_file(root / "A4C.xlsx") != index["table_sha256"]):
        raise ValueError("HMC-QU 发布包或 A4C.xlsx 摘要不符")
    rows = []
    with ZipFile(root / index["archive"]) as archive:
        for group in groups:
            item = group[0]
            images, masks, fps, native_shape = hmc_clip(archive, group, size)
            points, lengths = contour_queries(masks[0])
            tracks = track(model, images, points, 0., MASK_SIDE - 1)
            fixed = rasterize(points, lengths)
            row = dict(**item, fps=fps, native_shape=native_shape, evaluated_frames=len(masks)-1,
                       duplicates=[x["id"] for x in group[1:]], contour_lengths=lengths.tolist())
            frame_metrics = {}
            for name in ("model", "static"):
                scores = [region_scores(rasterize(tracks[t], lengths) if name == "model" else fixed, masks[t])
                          for t in range(1, len(masks))]
                dice, assd, empty = np.asarray(scores).T
                row[name] = dict(dice=float(dice.mean()), assd_px=float(assd.mean()), empty_frames=int(empty.sum()))
                frame_metrics[name + "_dice"] = dice
                frame_metrics[name + "_assd_px"] = assd
                frame_metrics[name + "_empty"] = empty.astype(bool)
            save_npz(destination / "predictions" / (item["id"] + ".npz"),
                     tracks_px=tracks, contour_lengths=lengths, static_query_px=points, fps=np.float64(fps),
                     frame_indices_1based=np.arange(item["reference_frame_1based"], item["end_of_cycle_1based"]+1),
                     query_frame=np.int64(0), **frame_metrics)
            rows.append(row)
            print(json.dumps(dict(completed=len(rows), id=item["id"], **row["model"])), flush=True)
    result = dict(dataset="HMC-QU", videos=len(rows), evaluated_frames=sum(r["evaluated_frames"] for r in rows),
                  archive_sha256=index["sha256"], index_sha256=HMC_INDEX_SHA256, table_sha256=index["table_sha256"],
                  mask_size=MASK_SIDE, query="first_frame_contours", aggregation="mean per video, then equal videos")
    for name in ("model", "static"):
        result[name] = {k: float(np.mean([row[name][k] for row in rows])) for k in ("dice", "assd_px")}
        result[name]["empty_frames"] = sum(row[name]["empty_frames"] for row in rows)
    save_json(destination / "per_video.json", rows)
    return result


def alessandrini_clip(archive, members, size):
    data = {}
    for member in members:
        part = loadmat(BytesIO(archive.read(member)), simplify_cells=True,
                       variable_names=["im_sim", "X_gt", "info"])
        for key in ("im_sim", "X_gt", "info"):
            if key in part:
                if key in data:
                    raise ValueError(f"仿真文件中变量重复 {member} {key}")
                data[key] = part[key]
    images, mesh, info = data["im_sim"], data["X_gt"], data["info"]
    x, y = (np.asarray(info[k], dtype=np.float64) for k in ("x", "y"))
    if (images.dtype != np.uint8 or images.ndim != 3 or images.shape[-1] < 2
            or images.shape[:2] != (len(y), len(x)) or mesh.shape != (180, 3, images.shape[-1])):
        raise ValueError(f"仿真图像或标注格式错误 {members}")
    for axis in (x, y):
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
                or not np.allclose(np.diff(axis), axis[1] - axis[0])):
            raise ValueError(f"仿真物理网格无效 {members}")
    lower, upper = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    side = float(np.max(upper - lower))
    origin = (lower + upper - side) / 2
    target = origin + np.arange(size)[:, None] * (side / (size - 1))
    inside = (target >= lower - 1e-12) & (target <= upper + 1e-12)
    frames = resample(images.transpose(2, 0, 1),
                      (target[:, 1] - y[0]) / (y[1] - y[0]), (target[:, 0] - x[0]) / (x[1] - x[0]),
                      inside[:, 1, None] & inside[None, :, 0])
    # 仅检查中层。原始 lcx 的部分非中层点缺失，不能据此排除整个视频。
    reference = mesh[72:108, [0, 2], :].transpose(2, 0, 1).astype(np.float64)
    valid = (np.isfinite(reference) & (reference >= lower) & (reference <= upper)).all(-1)
    keep = valid[0] & valid[1:].any(0)
    if not keep.any():
        raise ValueError(f"仿真序列无有效中层查询 {members}")
    return frames, reference[:, keep], valid[:, keep], np.arange(72, 108)[keep], origin, side


def point_scores(tracks, reference, valid):
    eligible = valid[1:] & valid[:1]
    errors = np.linalg.norm(tracks[1:] - reference[1:], axis=-1)[eligible]
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("仿真序列有效参考或预测错误")
    return dict(epe_mm=float(errors.mean()), **{f"sdr_{t}_mm": float((errors <= t).mean()) for t in (2, 3, 4)})


def evaluate_alessandrini(model, root, destination, size):
    path = root / "manifest.json"
    index = json.loads(path.read_bytes())
    archive_path = root / index["filename"]
    if (len(set(index["a4c"])) != 35 or len(index["a4c"]) != 35 or index["sha256"] != ALESSANDRINI_SHA256
            or sha_file(archive_path) != ALESSANDRINI_SHA256):
        raise ValueError("Alessandrini 发布包或 A4C 清单错误")
    rows = []
    with ZipFile(archive_path) as archive:
        groups = defaultdict(list)
        for member in archive.namelist():
            if "/A4C/" in member and member.endswith(".mat"):
                groups[member.rsplit("/", 1)[0]].append(member)
        if set(groups) != set(index["a4c"]) or any(len(v) != 3 for v in groups.values()):
            raise ValueError("Alessandrini A4C 目录或 MAT 文件不完整")
        for prefix in sorted(groups):
            device, view, motion = Path(prefix).parts[-3:]
            if view != "A4C":
                raise ValueError(f"仿真目录不属于 A4C {prefix}")
            frames, ref, valid, ids, origin, side = alessandrini_clip(archive, groups[prefix], size)
            tracks = track(model, frames, ref[0], origin, side)
            name = f"{device}__{motion}.npz"
            row = dict(id=f"{device}/{motion}", source=prefix, prediction=name, query_points=len(ids),
                       frames=len(frames), evaluated_positions=int(valid[1:].sum()),
                       model=point_scores(tracks, ref, valid),
                       static=point_scores(np.broadcast_to(ref[0], ref.shape), ref, valid))
            save_npz(destination / "predictions" / name, main_tracks_mm=tracks, main_point_indices=ids,
                     reference_mm=ref, reference_valid=valid, static_query_mm=ref[0], query_frame=np.int64(0),
                     origin_mm=origin, side_mm=np.float64(side))
            rows.append(row)
            print(json.dumps(dict(completed=len(rows), id=row["id"], **row["model"])), flush=True)
    result = dict(dataset="Alessandrini", videos=len(rows), archive_sha256=index["sha256"],
                  manifest_sha256=sha_file(path), query="first_frame_midwall_only",
                  evaluated_positions=sum(row["evaluated_positions"] for row in rows),
                  query_points=sum(row["query_points"] for row in rows),
                  aggregation="mean per video, then equal videos")
    for name in ("model", "static"):
        result[name] = {k: float(np.mean([row[name][k] for row in rows])) for k in rows[0][name]}
    save_json(destination / "per_video.json", rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("hmcqu", "alessandrini"))
    parser.add_argument("--config", type=Path, default=ROOT / "outputs/echoxflow_cycle3_seed0/config.json")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = config_from_file(args.config)
    run = Path(cfg["output"])
    checkpoint = run / "checkpoints/best.pth"
    root = (args.raw_root or ROOT.parents[1] / "data" / args.dataset).resolve()
    destination = (args.output or run / "evaluation" / args.dataset).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"评测目录非空 {destination}")
    history = [json.loads(line) for line in (run / "training/history.jsonl").read_text().splitlines()]
    if [r["epoch"] for r in history] != list(range(1, cfg["epochs"] + 1)):
        raise ValueError("完整训练后才能执行外部测试")
    best = min(history, key=lambda r: r["validation"]["epe_mm"])
    torch = initialize_torch(dict(cfg, gpu_uuid=args.gpu_uuid or cfg["gpu_uuid"]))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    training = saved["metadata"]
    if (training["config_sha256"] != json_hash(cfg) or saved["epoch"] != best["epoch"]
            or training["model_selection"] != "validation_middle_wall_epe_mm"
            or saved["best_score"][0] != -best["validation"]["epe_mm"]
            or any(sha_file(ROOT / name) != digest for name, digest in training["source_sha256"].items())):
        raise ValueError("模型源码、训练配置或最佳权重与运行记录不一致")
    del saved
    model = make_model(cfg, checkpoint)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, destination / Path(__file__).name)
    packages = ["torch", "numpy", "scipy"]
    if args.dataset == "hmcqu":
        packages.extend(["av", "scikit-image"])
    metadata = dict(status="started", command=shlex.join([sys.executable, "-B", "-u", *sys.argv]),
                    config=str(args.config.resolve()), checkpoint=str(checkpoint), checkpoint_sha256=sha_file(checkpoint),
                    epoch=best["epoch"], training=training, evaluator_sha256=sha_file(__file__),
                    dataset=args.dataset, raw_root=str(root), external_test=True, query_frame=0,
                    exclude_query_frame=True, external_data_used_for_model_selection=False,
                    python=sys.version, cuda=torch.version.cuda, gpu_uuid=args.gpu_uuid or cfg["gpu_uuid"],
                    gpu_name=torch.cuda.get_device_name(0),
                    packages={k: version(k) for k in packages})
    save_json(destination / "metadata.json", metadata)
    evaluate = evaluate_hmc if args.dataset == "hmcqu" else evaluate_alessandrini
    result = evaluate(model, root, destination, cfg["image_size"])
    save_json(destination / "metrics.json", result)
    save_json(destination / "metadata.json", dict(metadata, status="complete"))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
