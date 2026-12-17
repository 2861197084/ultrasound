"""固定 EchoXFlow 选模权重的外部评测。外部标注不进入训练或选模。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import shlex
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
import torch

from .evaluation import track_wall_layers
from .model import M2P
from .runtime import (ROOT, atomic_json, check_gpu, configure_run, file_sha, guard_disk,
                      load_config, scientific_config, seed_everything, snapshot_source)


HMC_INDEX_SHA256 = "228d9ea5ad5f835225a5b920e0d29a419b5d1b8026e5778fe0afaa5ccb0dd9f5"
ALESSANDRINI_SHA256 = "5efe377bb11eb5b328b17ffe55821190bf23eec485dcec3653532c8c307df7e1"


def hmc_masks(archive, row):
    array = loadmat(BytesIO(archive.read(row["mask_file"])), variable_names=["predicted"])["predicted"]
    length = row["end_of_cycle_1based"] - row["reference_frame_1based"] + 1
    if (length < 2 or row["reference_frame_1based"] < 1 or array.shape != (length, 224, 224)
            or not np.isin(array, (0, 1)).all() or not array.any(axis=(1, 2)).all()):
        raise ValueError(f"Invalid HMC-QU reference masks or frame range: {row['id']}")
    return array.astype(bool)


def hmc_records(archive, records):
    """相同视频取最长标注区间，等长时取 ID 字典序最小者。"""
    groups = defaultdict(list)
    for row in records:
        if row["mask_file"]:
            groups[row["video_sha256"]].append(row)
    selected = []
    for rows in groups.values():
        rows.sort(key=lambda r: (r["reference_frame_1based"] - r["end_of_cycle_1based"], r["id"]))
        kept = rows[0]
        if len(rows) > 1:
            masks = hmc_masks(archive, kept)
            for row in rows[1:]:
                other = hmc_masks(archive, row)
                offset = row["reference_frame_1based"] - kept["reference_frame_1based"]
                if offset < 0 or not np.array_equal(masks[offset:offset + len(other)], other):
                    raise ValueError(f"Duplicate HMC-QU masks disagree: {row['id']}")
        selected.append(dict(kept, duplicate_ids=[r["id"] for r in rows[1:]]))
    return sorted(selected, key=lambda r: r["id"])


def hmc_frames(archive, row, size):
    import av
    payload = archive.read(row["video_file"])
    if hashlib.sha256(payload).hexdigest() != row["video_sha256"]:
        raise ValueError(f"Video checksum mismatch: {row['id']}")
    first, stop = row["reference_frame_1based"] - 1, row["end_of_cycle_1based"]
    frames = np.empty((stop - first, size, size), dtype=np.uint8)
    with av.open(BytesIO(payload)) as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid HMC-QU frame rate: {row['id']}")
        height, width = stream.height, stream.width
        grid = np.meshgrid(np.linspace(0, height - 1, size),
                           np.linspace(0, width - 1, size), indexing="ij")
        count = 0
        for index, frame in enumerate(clip.decode(video=0)):
            if index < first:
                continue
            gray = frame.to_ndarray(format="gray")
            if gray.shape != (height, width):
                raise ValueError(f"Frame dimensions changed: {row['id']}")
            image = map_coordinates(gray, grid, output=np.float64, order=1, mode="nearest")
            frames[count] = np.rint(image).astype(np.uint8)
            count += 1
            if index + 1 == stop:
                break
    if count != len(frames):
        raise ValueError(f"Video ends before frame {stop}: {row['id']}")
    return frames, fps, (height, width)


def hmc_queries(mask):
    """仅首帧。0.5 等值线包含重复的闭合端点，弧长采样不重复端点。"""
    from skimage.measure import find_contours
    contours = find_contours(np.pad(mask, 1), .5, fully_connected="high")
    contours.sort(key=len, reverse=True)
    rings = []
    for contour in contours:
        xy = contour[:, ::-1] - 1
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if not np.array_equal(xy[0], xy[-1]) or not np.all(np.diff(arc) > 0):
            raise ValueError("Invalid closed HMC-QU contour")
        s = np.linspace(0, arc[-1], 16 if rings else 128, endpoint=False)
        rings.append(np.column_stack([np.interp(s, arc, coords) for coords in xy.T]))
    if not rings:
        raise ValueError("No HMC-QU query contour")
    return np.concatenate(rings), np.array([len(points) for points in rings])


def fill_rings(points, lengths):
    from skimage.draw import polygon
    if sum(lengths) != len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid HMC-QU polygon points")
    mask = np.zeros((224, 224), bool)
    offset = 0
    for length in lengths:
        x, y = points[offset:offset + length].T
        rr, cc = polygon(y, x, shape=mask.shape)
        mask[rr, cc] ^= True
        offset += length
    return mask


def region_scores(prediction, reference):
    """两方向边界最近距离各占一半，掩膜边界使用十字结构元素。"""
    if not reference.any():
        raise ValueError("Empty HMC-QU reference")
    if not prediction.any():
        return 0., float(223 * np.sqrt(2)), True
    a = prediction & ~binary_erosion(prediction)
    b = reference & ~binary_erosion(reference)
    dice = 2 * np.count_nonzero(prediction & reference) / (prediction.sum() + reference.sum())
    assd = (distance_transform_edt(~a)[b].mean() + distance_transform_edt(~b)[a].mean()) / 2
    return float(dice), float(assd), False


def score_regions(points, lengths, masks):
    if points.shape != (len(masks), sum(lengths), 2) or not np.isfinite(points).all():
        raise ValueError("Invalid HMC-QU track dimensions or nonfinite prediction")
    values = np.asarray([region_scores(fill_rings(points[t], lengths), masks[t]) for t in range(1, len(masks))])
    return dict(dice=float(values[:, 0].mean()), assd_px=float(values[:, 1].mean()),
                empty_frames=int(values[:, 2].sum())), values


def track_first(model, images, xy, layers=None):
    video = torch.from_numpy(images).unsqueeze(1).expand(-1, 3, -1, -1).float() / 255
    queries = torch.from_numpy(np.column_stack((np.zeros(len(xy)), xy)).astype(np.float32))
    if layers is None:
        tracks, confidence = model.track(video, queries, chunk_size=model.config["eval_chunk_size"])
    else:
        tracks, confidence = track_wall_layers(model, video, queries, layers)
    if tracks.shape != (len(images), len(xy), 2) or not torch.isfinite(tracks).all():
        raise ValueError("Missing or invalid point predictions")
    return tracks.numpy(), confidence.numpy()


def evaluate_hmcqu(model, root, destination):
    metadata = root / "a4c_metadata.json"
    if file_sha(metadata) != HMC_INDEX_SHA256:
        raise ValueError("HMC-QU metadata checksum mismatch")
    source = json.loads(metadata.read_text())
    path = root / source["archive"]
    if file_sha(path) != source["sha256"] or file_sha(root / "A4C.xlsx") != source["table_sha256"]:
        raise ValueError("HMC-QU archive or worksheet checksum mismatch")
    size = model.config["eval_size"]
    rows = []
    with ZipFile(path) as archive:
        selected = hmc_records(archive, source["records"])
        frames = sum(r["end_of_cycle_1based"] - r["reference_frame_1based"] for r in selected)
        if len(selected) != 107 or frames != 2201:
            raise ValueError("Unexpected HMC-QU cohort or number of scored frames")
        for row in selected:
            masks = hmc_masks(archive, row)
            images, fps, native_shape = hmc_frames(archive, row, size)
            xy, lengths = hmc_queries(masks[0])
            tracks, confidence = track_first(model, images, xy * ((size - 1) / 223))
            points = tracks.astype(np.float64) * (223 / (size - 1))
            measured, frame_scores = score_regions(points, lengths, masks)
            static, frame_static = score_regions(np.broadcast_to(xy, points.shape), lengths, masks)
            indices = np.arange(row["reference_frame_1based"] - 1, row["end_of_cycle_1based"])
            np.savez_compressed(destination / "predictions" / (row["id"] + ".npz"),
                tracks_224=points, queries_224=xy, contour_lengths=lengths, confidence=confidence,
                raw_frame_indices=indices, fps=fps, model_scores=frame_scores, static_scores=frame_static,
                score_columns=np.array(["dice", "assd_px", "empty"]))
            rows.append(dict(**row, fps=fps, native_shape=native_shape, scored_frames=len(masks) - 1,
                             contour_lengths=lengths.tolist(), model=measured, static=static))
            print(json.dumps(dict(id=row["id"], completed=len(rows), total=len(selected), **measured)), flush=True)
    atomic_json(destination / "per_video.json", rows)
    result = dict(dataset="HMC-QU", metadata_sha256=HMC_INDEX_SHA256, archive_sha256=source["sha256"],
                  videos=len(rows), scored_frames=frames, query_source="first frame mask contours only",
                  scoring="224 x 224 reference grid, excluding first frame; frame mean then video mean")
    for method in ("model", "static"):
        metrics = {key: float(np.mean([row[method][key] for row in rows])) for key in ("dice", "assd_px")}
        metrics["empty_frames"] = sum(row[method]["empty_frames"] for row in rows)
        result[method] = metrics
    return result


def physical_square(images, x, y, size):
    """在原始毫米网格上双线性采样。正方形中超出原矩形的区域填零。"""
    if (images.ndim != 3 or images.dtype != np.uint8 or images.shape[2] < 2
            or x.shape != (images.shape[1],) or y.shape != (images.shape[0],)):
        raise ValueError("Expected a uint8 H x W x T video and one coordinate for each column and row")
    for axis in (x, y):
        if (len(axis) < 2 or not np.isfinite(axis).all() or not (np.diff(axis) > 0).all()
                or not np.allclose(np.diff(axis), axis[1] - axis[0], rtol=1e-6, atol=1e-10)):
            raise ValueError("Expected uniformly increasing physical axes")
    lower, upper = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    side = float((upper - lower).max())
    origin, spacing = (lower + upper - side) / 2, side / (size - 1)
    xp, yp = np.meshgrid(*(origin[k] + np.arange(size) * spacing for k in range(2)))
    support = ((xp >= lower[0] - 1e-10) & (xp <= upper[0] + 1e-10)
               & (yp >= lower[1] - 1e-10) & (yp <= upper[1] + 1e-10))
    grid = np.stack(((yp - y[0]) / (y[1] - y[0]), (xp - x[0]) / (x[1] - x[0])))
    frames = np.empty((images.shape[2], size, size), np.uint8)
    for t in range(len(frames)):
        values = map_coordinates(images[..., t], grid, output=np.float64, order=1, mode="nearest")
        frames[t] = np.where(support, np.rint(values), 0).astype(np.uint8)
    return frames, origin, spacing, lower, upper


def alessandrini_reference(points, length, lower, upper):
    """原包部分非中层 xyz 三坐标同时缺失，保留 NaN 及原始索引，不插值。"""
    if points.shape != (180, 3, length) or np.isinf(points).any():
        raise ValueError("Unexpected Alessandrini point array")
    missing = np.isnan(points)
    if not np.array_equal(missing.any(axis=1), missing.all(axis=1)):
        raise ValueError("Partially missing xyz coordinates")
    reference = points[:, [0, 2], :].transpose(2, 0, 1).astype(np.float64)
    valid = (~missing.any(axis=1).T) & ((reference >= lower) & (reference <= upper)).all(-1)
    return reference, valid


def alessandrini_scores(prediction, reference, valid):
    if (prediction.shape != reference.shape or valid.shape != reference.shape[:2]
            or not np.isfinite(prediction).all() or not np.isfinite(reference[valid]).all()):
        raise ValueError("Invalid Alessandrini predictions or references")
    eligible = valid[1:] & valid[0]
    errors = np.linalg.norm(prediction[1:] - reference[1:], axis=-1)[eligible]
    if not len(errors):
        raise ValueError("No evaluable Alessandrini middle-wall positions after the first frame")
    return dict(epe_mm=float(errors.mean()), evaluated_positions=len(errors),
                **{f"sdr_{k}_mm": float((errors <= k).mean()) for k in (2, 3, 4)})


def evaluate_alessandrini(model, root, destination):
    manifest = root / "manifest.json"
    source = json.loads(manifest.read_text())
    path = root / source["filename"]
    if source["sha256"] != ALESSANDRINI_SHA256 or file_sha(path) != ALESSANDRINI_SHA256:
        raise ValueError("Alessandrini archive checksum mismatch")
    rows = []
    with ZipFile(path) as archive:
        prefixes = sorted({name.rsplit("/", 1)[0] for name in archive.namelist()
                           if "/A4C/" in name and name.endswith("/im_sim.mat")})
        if len(prefixes) != 35 or prefixes != sorted(source["a4c"]):
            raise ValueError("Expected the complete 35-video A4C cohort")
        for prefix in prefixes:
            device, _, motion = prefix.split("/")[-3:]
            video_id = f"{device}/{motion}"
            images = loadmat(BytesIO(archive.read(prefix + "/im_sim.mat")), simplify_cells=True)["im_sim"]
            info = loadmat(BytesIO(archive.read(prefix + "/info.mat")), simplify_cells=True)["info"]
            points = loadmat(BytesIO(archive.read(prefix + "/ground_truth.mat")), simplify_cells=True)["X_gt"]
            x, y = (np.asarray(info[k], np.float64) for k in ("x", "y"))
            frames, origin, spacing, lower, upper = physical_square(images, x, y, model.config["eval_size"])
            reference, valid = alessandrini_reference(points, len(frames), lower, upper)
            ids = np.flatnonzero(valid[0])
            layers = ids // 36
            middle = layers == 2
            tracks, confidence = track_first(model, frames, (reference[0, ids] - origin) / spacing, layers)
            prediction = tracks.astype(np.float64) * spacing + origin
            ref, ok = reference[:, ids[middle]], valid[:, ids[middle]]
            measured = alessandrini_scores(prediction[:, middle], ref, ok)
            static = alessandrini_scores(np.broadcast_to(ref[0], ref.shape), ref, ok)
            file = Path("predictions") / device / (motion + ".npz")
            (destination / file.parent).mkdir(exist_ok=True)
            np.savez_compressed(destination / file, tracks_mm=prediction, point_indices=ids,
                main_tracks_mm=prediction[:, middle], main_point_indices=ids[middle],
                reference_mm=reference[:, ids], reference_valid=valid[:, ids], wall_layer=layers,
                confidence=confidence, origin_mm=origin, spacing_mm=spacing)
            rows.append(dict(id=video_id, prefix=prefix, prediction_file=str(file), frames=len(frames),
                             query_points=int(middle.sum()), native_shape=list(images.shape),
                             missing_reference_positions=int(np.isnan(reference[..., 0]).sum()),
                             native_extent_mm=[lower.tolist(), upper.tolist()], origin_mm=origin.tolist(),
                             spacing_mm=spacing, model=measured, static=static))
            print(json.dumps(dict(id=video_id, completed=len(rows), total=len(prefixes), **measured)), flush=True)
    if sum(r["model"]["evaluated_positions"] for r in rows) != 72720:
        raise ValueError("Unexpected Alessandrini middle-wall reference coverage")
    atomic_json(destination / "per_video.json", rows)
    result = dict(dataset="Alessandrini A4C", manifest_sha256=file_sha(manifest),
                  archive_sha256=source["sha256"], videos=len(rows),
                  evaluated_positions=sum(r["model"]["evaluated_positions"] for r in rows),
                  scoring="independent middle-wall inference, frames after the first, video means")
    for method in ("model", "static"):
        result[method] = {key: float(np.mean([r[method][key] for r in rows]))
                          for key in ("epe_mm", "sdr_2_mm", "sdr_3_mm", "sdr_4_mm")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/m2p_echoxflow_cycle_all_masks.json")
    parser.add_argument("--dataset", choices=("hmcqu", "alessandrini"), required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.gpu is not None:
        cfg["gpu"] = args.gpu
    run = configure_run(cfg)
    root = (args.raw_root or ROOT.parents[1] / "data" / args.dataset).resolve()
    destination = (args.output or run / "evaluation" / args.dataset).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Use a new output directory: {destination}")
    checkpoint = run / "echoxflow/best.pt"
    summary = json.loads((run / "echoxflow/summary.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (scientific_config(saved["config"]) != scientific_config(cfg)
            or summary["selection_metric"] != "point_epe_mm" or saved["step"] != summary["best_step"]
            or saved["validation"]["point_epe_mm"] != summary["best_validation"]
            or file_sha(ROOT / "assets/dinov2_vitb14_pretrain.pth") != saved["provenance"]["base_weights_sha256"]):
        raise ValueError("External evaluation is inconsistent with the selected checkpoint")
    guard_disk(cfg)
    gpu = check_gpu(cfg)
    seed_everything(cfg["seed"])
    model = M2P(cfg).cuda()
    model.load_adapter(saved["adapter"])
    model.eval()
    dependencies = ["torch", "numpy", "scipy"]
    if args.dataset == "hmcqu":
        dependencies.extend(["av", "scikit-image"])
    sources = sorted((ROOT / "m2p_lab").glob("*.py"))
    metadata = dict(command=shlex.join([sys.executable, "-B", "-m", "m2p_lab.evaluate_external", *sys.argv[1:]]),
        dataset=args.dataset, raw_root=str(root), config=cfg, checkpoint=str(checkpoint),
        checkpoint_sha256=file_sha(checkpoint), checkpoint_step=saved["step"],
        checkpoint_validation=saved["validation"], training_provenance=saved["provenance"],
        source_sha256={p.name: file_sha(p) for p in sources}, gpu=gpu, python=platform.python_version(),
        versions={name: version(name) for name in dependencies}, external_data_used_for_model_selection=False)
    (destination / "predictions").mkdir(parents=True)
    atomic_json(destination / "metadata.json", dict(metadata, status="started"))
    snapshot_source(sources, destination / "source_code.tar.gz")
    evaluate = evaluate_hmcqu if args.dataset == "hmcqu" else evaluate_alessandrini
    result = evaluate(model, root, destination)
    guard_disk(cfg)
    atomic_json(destination / "metrics.json", result)
    atomic_json(destination / "metadata.json", dict(metadata, status="complete"))
    print(json.dumps(dict(output=str(destination), metrics=result)), flush=True)


if __name__ == "__main__":
    main()
