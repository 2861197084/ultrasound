"""PIPs++ 的独立外测入口。只使用 EchoXFlow 验证所选的冻结权重。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import shlex
import shutil
import sys
import time
from zipfile import ZipFile

import av
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
from skimage.draw import polygon
from skimage.measure import find_contours
import torch

from baseline import infer, initialize, make_model
from cycle_metrics import error_metrics
from echoxflow_data import ROOT, save_json, save_npz, sha_file


HMC_ROOT = ROOT.parents[1] / "data/hmcqu"
HMC_INDEX_SHA256 = "228d9ea5ad5f835225a5b920e0d29a419b5d1b8026e5778fe0afaa5ccb0dd9f5"
ALESSANDRINI_ROOT = ROOT.parents[1] / "data/alessandrini"
ALESSANDRINI_SHA256 = "5efe377bb11eb5b328b17ffe55821190bf23eec485dcec3653532c8c307df7e1"


def hmc_index():
    path = HMC_ROOT / "a4c_metadata.json"
    if sha_file(path) != HMC_INDEX_SHA256:
        raise ValueError("HMC-QU A4C index changed")
    meta = json.loads(path.read_text())
    if (sha_file(HMC_ROOT / meta["archive"]) != meta["sha256"]
            or sha_file(HMC_ROOT / "A4C.xlsx") != meta["table_sha256"]):
        raise ValueError("HMC-QU archive or annotation table checksum mismatch")
    groups = defaultdict(list)
    for row in meta["records"]:
        if row["mask_file"]:
            groups[row["video_sha256"]].append(row)

    def scored_frames(row):
        return row["end_of_cycle_1based"] - row["reference_frame_1based"]

    groups = [sorted(g, key=lambda r: (-scored_frames(r), r["id"])) for g in groups.values()]
    groups.sort(key=lambda g: g[0]["id"])
    frames = sum(scored_frames(g[0]) for g in groups)
    if (len(meta["records"]), sum(map(len, groups)), len(groups), frames) != (162, 109, 107, 2201):
        raise ValueError("Unexpected HMC-QU A4C cohort or scored frame count")
    return meta, groups


def hmc_masks(archive, group):
    """核对重复标注在保留区间中的每一帧。"""
    primary = group[0]
    for row in group:
        length = row["end_of_cycle_1based"] - row["reference_frame_1based"] + 1
        masks = loadmat(BytesIO(archive.read(row["mask_file"])))["predicted"]
        if (masks.shape != (length, 224, 224) or not np.isin(masks, (0, 1)).all()
                or not masks.any(axis=(1, 2)).all()):
            raise ValueError(f"Invalid masks for {row['id']}")
        if row is primary:
            reference = masks.astype(bool)
        else:
            offset = row["reference_frame_1based"] - primary["reference_frame_1based"]
            if offset < 0 or not np.array_equal(masks, reference[offset:offset + length]):
                raise ValueError(f"Conflicting duplicate annotations for {row['id']}")
    return reference


def hmc_frames(archive, row, size):
    raw = archive.read(row["video_file"])
    if hashlib.sha256(raw).hexdigest() != row["video_sha256"]:
        raise ValueError(f"Video checksum mismatch for {row['id']}")
    start, end = row["reference_frame_1based"], row["end_of_cycle_1based"]
    images = []
    with av.open(BytesIO(raw)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate)
        if not np.isfinite(fps) or fps <= 0 or not 1 <= start < end:
            raise ValueError(f"Invalid timing for {row['id']}")
        grid = np.meshgrid(np.linspace(0, stream.height - 1, size),
                           np.linspace(0, stream.width - 1, size), indexing="ij")
        for index, frame in enumerate(video.decode(stream), 1):
            if index < start:
                continue
            gray = frame.to_ndarray(format="gray")
            scaled = map_coordinates(gray, grid, order=1, mode="nearest", output=np.float64)
            images.append(np.rint(scaled).astype(np.uint8))
            if index == end:
                break
    if len(images) != end - start + 1:
        raise ValueError(f"Incomplete A4C interval for {row['id']}")
    return np.stack(images), fps


def contour_query(mask):
    contours = find_contours(np.pad(mask, 1), .5, fully_connected="high")
    points, lengths = [], []
    for idx, contour in enumerate(sorted(contours, key=len, reverse=True)):
        xy = contour[:, ::-1] - 1
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if not np.array_equal(xy[0], xy[-1]) or arc[-1] <= 0:
            raise ValueError("Expected non-degenerate closed contours")
        count = 128 if idx == 0 else 16
        positions = np.linspace(0, arc[-1], count, endpoint=False)
        points.append(np.stack([np.interp(positions, arc, axis) for axis in xy.T], axis=-1))
        lengths.append(count)
    return np.concatenate(points), np.array(lengths)


def rasterize(xy, lengths):
    mask = np.zeros((224, 224), dtype=bool)
    for contour in np.split(xy, np.cumsum(lengths)[:-1]):
        rr, cc = polygon(contour[:, 1], contour[:, 0], shape=mask.shape)
        mask[rr, cc] ^= True
    return mask


def region_scores(predicted, reference):
    if not predicted.any():
        return 0., 223 * np.sqrt(2), 1
    dice = 2 * (predicted & reference).sum() / (predicted.sum() + reference.sum())
    a, b = (m & ~binary_erosion(m) for m in (predicted, reference))
    assd = (distance_transform_edt(~a)[b].mean() + distance_transform_edt(~b)[a].mean()) / 2
    return dice, assd, 0


def region_summary(scores):
    dice, assd, empty = np.asarray(scores).T
    return dict(dice=float(dice.mean()), assd_px=float(assd.mean()), empty_predictions=int(empty.sum()))


def evaluate_hmc(model, config, destination):
    meta, groups = hmc_index()
    size = config["image_size"]
    rows = []
    with ZipFile(HMC_ROOT / meta["archive"]) as archive:
        for i, group in enumerate(groups, 1):
            row = group[0]
            masks = hmc_masks(archive, group)
            images, fps = hmc_frames(archive, row, size)
            query, lengths = contour_query(masks[0])
            scale = (size - 1) / 223
            # 每段一次联合提交所有闭环。投影回 224 网格后再按原始参考计分。
            tracks = infer(model, images, query * scale, dict(config, eval_point_chunk=len(query)))
            tracks = tracks.astype(np.float64) / scale
            initial = rasterize(query, lengths)
            scores = [region_scores(rasterize(xy, lengths), ref)
                      for xy, ref in zip(tracks[1:], masks[1:], strict=True)]
            stationary = [region_scores(initial, ref) for ref in masks[1:]]
            frames = np.arange(row["reference_frame_1based"] - 1, row["end_of_cycle_1based"])
            save_npz(destination / "predictions" / (row["id"] + ".npz"), tracks=tracks,
                     contour_lengths=lengths, query_xy=query, query_frame=0, fps=fps,
                     frame_indices=frames, timestamps=frames / fps,
                     frame_scores=scores, stationary_frame_scores=stationary)
            rows.append(dict(**row, duplicate_ids=[r["id"] for r in group[1:]], fps=fps,
                             contour_lengths=lengths.tolist(), scored_frames=len(scores),
                             summary=region_summary(scores), stationary=region_summary(stationary)))
            if i % 10 == 0 or i == len(groups):
                print(json.dumps(dict(external="hmcqu", videos=i, total=len(groups))), flush=True)

    def aggregate(key):
        return region_summary([(r[key]["dice"], r[key]["assd_px"], r[key]["empty_predictions"]) for r in rows])

    return dict(dataset="HMC-QU v1.0 A4C", archive_sha256=meta["sha256"],
                index_sha256=HMC_INDEX_SHA256, table_sha256=meta["table_sha256"],
                query="first annotated frame, closed contours sampled at 128/16 points in one forward",
                scoring="exclude query, XOR polygons in 224 grid, frame mean then equal video mean",
                frame_score_columns=["dice", "assd_px", "empty_prediction"],
                video_count=len(rows), scored_frames=sum(r["scored_frames"] for r in rows),
                summary=aggregate("summary"), stationary=aggregate("stationary"), per_video=rows)


def simulation_sequence(archive, prefix, size):
    def read(name, field):
        return loadmat(BytesIO(archive.read(f"{prefix}/{name}.mat")), simplify_cells=True)[field]

    frames = read("im_sim", "im_sim")
    info = read("info", "info")
    mesh = np.asarray(read("ground_truth", "X_gt"), dtype=np.float64)
    if (frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[-1] < 2
            or mesh.shape != (180, 3, frames.shape[-1])):
        raise ValueError(f"Unexpected A4C images or points in {prefix}")
    x, y = (np.asarray(info[k], dtype=np.float64) for k in ("x", "y"))
    for axis, length in ((x, frames.shape[1]), (y, frames.shape[0])):
        if (axis.shape != (length,) or length < 2 or not np.isfinite(axis).all()
                or not (np.diff(axis) > 0).all() or not np.allclose(np.diff(axis), axis[1] - axis[0])):
            raise ValueError(f"Invalid physical grid in {prefix}")
    lower, upper = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    side = float((upper - lower).max())
    origin = (lower + upper - side) / 2
    spacing = side / (size - 1)
    yy, xx = np.mgrid[:size, :size]
    physical = np.stack((xx, yy), axis=-1) * spacing + origin
    support = ((physical >= lower - 1e-12) & (physical <= upper + 1e-12)).all(-1)
    coords = np.stack(((physical[..., 1] - y[0]) / (y[1] - y[0]),
                       (physical[..., 0] - x[0]) / (x[1] - x[0])))
    images = np.empty((frames.shape[-1], size, size), dtype=np.uint8)
    for t, frame in enumerate(frames.transpose(2, 0, 1)):
        sampled = map_coordinates(frame, coords, order=1, mode="nearest", output=np.float64)
        images[t] = np.where(support, np.rint(sampled), 0).astype(np.uint8)
    points = mesh[72:108][:, [0, 2], :].transpose(2, 0, 1)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite midwall references in {prefix}")
    valid = ((points >= lower) & (points <= upper)).all(-1)
    selected = np.flatnonzero(valid[0] & valid[1:].any(axis=0))
    if not len(selected):
        raise ValueError(f"No valid midwall queries in {prefix}")
    valid[0] = False
    return images, points[:, selected], valid[:, selected], selected + 72, origin, spacing


def evaluate_alessandrini(model, config, destination):
    manifest_path = ALESSANDRINI_ROOT / "manifest.json"
    meta = json.loads(manifest_path.read_text())
    path = ALESSANDRINI_ROOT / meta["filename"]
    digest = sha_file(path)
    if digest != ALESSANDRINI_SHA256 or digest != meta["sha256"]:
        raise ValueError("Alessandrini archive checksum mismatch")
    rows = []
    keys = ["epe_mm", "sdr_2_mm", "sdr_3_mm", "sdr_4_mm"]
    size = config["image_size"]
    with ZipFile(path) as archive:
        prefixes = sorted(name.rsplit("/", 1)[0] for name in archive.namelist()
                          if "/A4C/" in name and name.endswith("/im_sim.mat"))
        if len(prefixes) != 35 or prefixes != sorted(meta["a4c"]):
            raise ValueError("Unexpected Alessandrini A4C cases")
        for i, prefix in enumerate(prefixes, 1):
            device, _, motion = prefix.split("/")[-3:]
            case_id = f"{device}/{motion}"
            prediction_path = f"predictions/{device}__{motion}.npz"
            images, truth, valid, indices, origin, spacing = simulation_sequence(archive, prefix, size)
            query = (truth[0] - origin) / spacing
            tracks = infer(model, images, query, config).astype(np.float64) * spacing + origin
            stationary = np.broadcast_to(truth[:1], truth.shape)

            def scores(prediction):
                metrics = error_metrics(prediction, truth, valid, spacing * (size - 1))
                return {k: metrics[k] for k in keys}

            save_npz(destination / prediction_path, tracks_mm=tracks,
                     query_mm=truth[0], point_indices=indices, valid=valid, query_frame=0,
                     frame_indices=np.arange(len(images)), origin_mm=origin, spacing_mm=spacing)
            rows.append(dict(id=case_id, source=prefix, prediction_path=prediction_path,
                             frames=len(images), positions=int(valid.sum()),
                             summary=scores(tracks), stationary=scores(stationary)))
            if i % 5 == 0:
                print(json.dumps(dict(external="alessandrini", videos=i, total=len(prefixes))), flush=True)

    def aggregate(kind):
        return {k: float(np.mean([row[kind][k] for row in rows])) for k in keys}

    return dict(dataset="Alessandrini v1.0 A4C", archive_sha256=digest,
                manifest_sha256=sha_file(manifest_path), video_count=len(rows),
                query="independent midwall points 72:108, first frame",
                scoring="valid non-query reference positions in original rectangle, mm, equal video mean",
                positions=sum(row["positions"] for row in rows),
                summary=aggregate("summary"), stationary=aggregate("stationary"), per_video=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    evaluations = dict(hmcqu=evaluate_hmc, alessandrini=evaluate_alessandrini)
    parser.add_argument("dataset", choices=evaluations)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/cycle_fullsup_seed0"))
    args = parser.parse_args()
    run = ROOT / args.run_dir
    config = json.loads((run / "config.json").read_text())
    runtime = json.loads((run / "runtime.json").read_text())
    test = json.loads((run / "test/metrics.json").read_text())
    if (config != runtime["config"] or test["status"] != "complete"
            or sha_file(run / "best.pt") != test["checkpoint"]["sha256"]
            or any(sha_file(ROOT / k) != v for k, v in runtime["source_sha256"].items())):
        raise ValueError("Run configuration, frozen checkpoint or training sources changed")
    initialize(config)
    model = make_model(run / "best.pt").eval()
    destination = run / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    snapshot = destination / "external.py"
    shutil.copyfile(__file__, snapshot)
    started = time.monotonic()
    result = evaluations[args.dataset](model, config, destination)
    result.update(status="complete", external_test=True, evaluation_seconds=time.monotonic() - started,
                  completed_utc=datetime.now(timezone.utc).isoformat(), checkpoint=model.checkpoint_info,
                  command=shlex.join([sys.executable, "-B", "-u", *sys.argv]), working_directory=str(ROOT),
                  external_sha256=sha_file(snapshot), runtime_sha256=sha_file(run / "runtime.json"),
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  packages={p: version(p) for p in ("torch", "numpy", "scipy", "av", "scikit-image")})
    save_json(destination / "metrics.json", result)
    print(json.dumps(dict(status="complete", external=args.dataset, summary=result["summary"])), flush=True)


if __name__ == "__main__":
    main()
