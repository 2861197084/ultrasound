"""EchoXFlow A4C 原始数据准备、后训练和软件参考轨迹评测。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PREPARATION_VERSION = 2
METRIC_KEYS = [
    "l1_delta_1", "l1_delta_2", "l1_delta_4", "l1_davg_1_2_4", "l1_mte", "l1_mean_error",
    "l2_delta_1", "l2_delta_2", "l2_delta_4", "l2_delta_8", "l2_delta_16",
    "l2_davg_1_2_4", "l2_davg_1_2_4_8_16", "l2_mte", "l2_mean_error",
]


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def config_from_file(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("raw_root", "scan_source", "output", "checkpoint"):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    cfg["cycle_protocol"] = str((ROOT / cfg["cycle_protocol"]).resolve())
    if cfg["image_size"] != 256:
        raise ValueError("This protocol requires a 256 x 256 image grid")
    folds = [set(cfg[k + "_folds"]) for k in ("train", "validation", "test")]
    if set.union(*folds) != set(range(5)) or any(folds[i] & folds[j] for i in range(3) for j in range(i)):
        raise ValueError("Official folds must form three disjoint partitions")
    return cfg


def preparation_identity(cfg):
    raw = Path(cfg["raw_root"])
    protocol = json.loads(Path(cfg["cycle_protocol"]).read_bytes())
    files = {name: sha_file(raw / name) for name in ("croissant.json", "splits.csv", "view_classifier_probabilities.csv")}
    folds = {k: cfg[k + "_folds"] for k in ("train", "validation", "test")}
    if (cfg["data_revision"] != protocol["data_revision"]
            or files != protocol["source_files_sha256"] or folds != protocol["folds"]):
        raise ValueError("Raw EchoXFlow release or folds differ from the fixed protocol")
    return dict(
        version=PREPARATION_VERSION, view="4ch", image_size=cfg["image_size"],
        data_revision=cfg["data_revision"], scan_revision=cfg["scan_revision"],
        source_files_sha256=files, folds=folds, cycle_protocol_sha256=sha_file(cfg["cycle_protocol"]),
        preparation_code_sha256=sha_file(__file__),
        coordinates="common physical square, native256, five-layer references, ED1 query",
    )


def align_timestamps(contour_times, video_times):
    """每条轮廓仅匹配一帧；冲突取时间误差最小者，平局取较早轮廓。"""
    ct, bt = np.asarray(contour_times), np.asarray(video_times)
    if min(len(ct), len(bt)) < 2 or not np.isfinite(ct).all() or not np.isfinite(bt).all():
        raise ValueError("Invalid or insufficient timestamps")
    if not (np.diff(ct) > 0).all() or not (np.diff(bt) > 0).all():
        raise ValueError("Timestamps must increase strictly")
    tolerance = float(np.median(np.diff(bt)) * .5 + 1e-6)
    distance = abs(ct[:, None] - bt[None, :])
    nearest = distance.argmin(axis=1)
    errors = distance[np.arange(len(ct)), nearest]
    if (errors > tolerance).any():
        raise ValueError("A contour timestamp has no video frame within tolerance")
    frame_indices = np.arange(nearest.min(), nearest.max() + 1, dtype=np.int64)
    contour_indices = np.full(len(frame_indices), -1, dtype=np.int64)
    for ci in np.argsort(errors, kind="stable"):
        dest = nearest[ci] - frame_indices[0]
        if contour_indices[dest] == -1:
            contour_indices[dest] = ci
    return frame_indices, contour_indices, tolerance, errors


def checked_array(group, spec):
    value = np.asarray(group[spec["arrays/array_path"]][:])
    declaration = next(a for a in group.attrs["arrays"] if a["name"] == spec["arrays/array_path"])
    digest = hashlib.sha256(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    actual = digest.hexdigest()
    if (list(value.shape) != spec["arrays/shape"] or str(value.dtype) != spec["arrays/dtype"]
            or actual != declaration["data_sha256"]
            or (spec["arrays/data_sha256"] and actual != spec["arrays/data_sha256"])):
        raise ValueError(f"Official array verification failed: {spec['arrays/array_id']}")
    return value, actual


def cycle_landmark_selection(points, contour_times, video_times, phase):
    """与三点原生协议相同：10 个真实 ED→ES 帧，固定 ED 解剖代理索引。"""
    ed, es = phase["video_indices"][:2]
    if es - ed + 1 < 10:
        return None
    frames = np.rint(np.linspace(ed, es, 10)).astype(np.int64)
    distances = np.abs(video_times[frames, None] - contour_times[None, :])
    refs = distances.argmin(1)
    refs[[0,-1]] = phase["contour_indices"][:2]
    tolerance = float(np.median(np.diff(contour_times)) * .5 + 1e-6)
    if np.any(np.abs(video_times[frames] - contour_times[refs]) > tolerance):
        raise ValueError("Three-landmark timestamp alignment failed")
    endo = points[phase["contour_indices"][0],::5]
    bases = [0,len(endo)-1]
    apex = int(np.argmax(np.linalg.norm(endo - endo[bases].mean(0), axis=-1)))
    bases.sort(key=lambda p: float(endo[p,0]))
    if apex in bases:
        raise ValueError("Apex proxy overlaps a basal endpoint")
    ids = np.asarray([apex,*bases],np.int64) * 5
    return frames, points[refs][:,ids], ids


def prepare(cfg):
    """依据本项目冻结的周期元数据读取原始视频；缓存保留五层参考。"""
    import zarr
    sys.path.insert(0, cfg["scan_source"])
    from echoxflow.scan.geometry import CartesianGrid, physical_points_to_pixels, sector_geometry_from_mapping
    from echoxflow.scan.conversion import sector_to_cartesian

    protocol_path = Path(cfg["cycle_protocol"])
    if not protocol_path.is_relative_to(ROOT):
        raise ValueError("Cycle protocol must be an EchoTracker2-owned metadata file")
    protocol = json.loads(protocol_path.read_text())
    destination = Path(cfg["output"]) / "prepared"
    identity = preparation_identity(cfg)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Cycle preparation identity changed; use a new output directory")
        for item in previous["records"]:
            if sha_file(destination / item["path"]) != item["sha256"]:
                raise ValueError(f"Changed cycle cache: {item['sample_id']}")
        return previous
    raw = Path(cfg["raw_root"])
    sets = {s["@id"]: s["data"] for s in json.loads((raw / "croissant.json").read_text())["recordSet"]}
    arrays = {(a["arrays/recording_zarr_path"], a["arrays/array_path"]): a for a in sets["arrays"]}
    with (raw / "splits.csv").open() as f:
        folds = {r["exam_id"]: int(r["five_fold_split"]) for r in csv.DictReader(f)}
    records = []
    for number, item in enumerate(protocol["records"], 1):
        if item["fold"] not in protocol["folds"][item["split"]]:
            raise ValueError(f"Split does not match official fold: {item['id']}")
        for key in ("source", "video"):
            if sha_file(raw / item[key] / ".zattrs") != item[key + "_attrs_sha256"]:
                raise ValueError(f"EchoXFlow {key} metadata differs: {item['id']}")
        ag, vg = (zarr.open_group(str(raw / item[k]), mode="r") for k in ("source", "video"))
        source_arrays = {}
        def read(group, path, name):
            result, digest = checked_array(group, arrays[(path, name)])
            source_arrays[path + "/" + name] = digest
            return result
        contours = read(ag, item["source"], item["contour_path"])
        ct = read(ag, item["source"], item["contour_timestamps_path"])
        beamspace = read(vg, item["video"], item["frame_path"])
        bt = read(vg, item["video"], item["video_timestamps_path"])
        if arrays[(item["video"], item["frame_path"])]["arrays/data_sha256"] != item["video_sha256"]:
            raise ValueError("Cycle protocol video content differs from raw source")
        if folds[item["exam_id"]] != item["fold"]:
            raise ValueError("Cycle protocol differs from official fold")
        phase = item["phase"]["video_indices"]
        frame_indices = np.arange(phase[0], phase[2] + 1, dtype=np.int64)
        contour_indices = np.full(len(frame_indices), -1, dtype=np.int64)
        ref_c = np.asarray(item["reference_contour_indices"], dtype=np.int64)
        ref_v = np.asarray(item["reference_video_indices"], dtype=np.int64)
        if (ref_c.shape != ref_v.shape or ref_c.ndim != 1 or not len(ref_c)
                or ref_v[0] != phase[0] or ref_v[-1] != phase[-1] or ref_c[0] < 0
                or (np.diff(ref_c) <= 0).any() or (np.diff(ref_v) <= 0).any()):
            raise ValueError(f"Invalid reference frame mapping: {item['id']}")
        contour_indices[ref_v - phase[0]] = ref_c
        tolerance = np.median(np.diff(bt)) * 0.5 + 1e-6
        if (not (np.abs(ct[ref_c] - bt[ref_v]) <= tolerance).all()
                or not np.array_equal(contour_indices[np.asarray(phase) - phase[0]], item["phase"]["contour_indices"])):
            raise ValueError(f"Reference times or cycle anchors disagree: {item['id']}")
        geometry = sector_geometry_from_mapping(vg.attrs["recording_manifest"]["metadata"]["bmode_geometry"], grid_shape=beamspace.shape[1:])
        meta = item["grid"]
        x, y = meta["origin_m"]
        side = meta["side_m"]
        grid = CartesianGrid(shape=(256,256), x_range_m=(x,x+side), y_range_m=(y,y+side))
        images = np.stack([sector_to_cartesian(beamspace[i], geometry, grid=grid).data for i in frame_indices])
        point_indices = np.arange(contours.shape[1], dtype=np.int64)
        xy = np.zeros((len(images), len(point_indices), 2), np.float32)
        valid = np.zeros(xy.shape[:-1], bool)
        for local, ci in enumerate(contour_indices):
            if ci < 0:
                continue
            physical = contours[ci]
            xy[local] = physical_points_to_pixels(physical, grid)
            radius, angle = np.linalg.norm(physical, axis=-1), np.arctan2(physical[:,0],physical[:,1])
            valid[local] = (np.isfinite(physical).all(-1) & (radius>=meta["depth_start_m"])
                & (radius<=meta["depth_end_m"]) & (angle>=meta["angle_start_rad"]) & (angle<=meta["angle_end_rad"]))
        if not valid[0,2::5].any() or not valid[1:,2::5].any():
            raise ValueError(f"No middle-wall cycle queries: {item['id']}")
        path = destination / "sequences" / (item["id"] + ".npz")
        landmark_arrays = {}
        landmark = cycle_landmark_selection(contours,ct,bt,item["phase"])
        if landmark is not None:
            landmark_frames, landmark_reference, landmark_ids = landmark
            landmark_arrays = dict(landmark_frames=landmark_frames-phase[0],
                landmark_reference_m=landmark_reference, landmark_point_indices=landmark_ids)
        save_npz(path, frames=images, trajs=xy, valid=valid, point_indices=point_indices,
                 frame_indices=frame_indices, contour_indices=contour_indices, timestamps=bt[frame_indices], **landmark_arrays)
        record = dict(sample_id=item["id"], exam_id=item["exam_id"], fold=item["fold"], split=item["split"],
            video_sha256=item["video_sha256"], source_arrays=source_arrays, source_links=[item["link_id"]],
            path=str(path.relative_to(destination)), sha256=sha_file(path), frames=len(images),
            points=len(point_indices), query_points=int(valid[0].sum()), valid_positions=int(valid.sum()),
            unmatched_frames=int((contour_indices<0).sum()), grid=meta,
            es_index=phase[1]-phase[0], mask_frame_indices=[v-phase[0] for v in phase])
        records.append(record)
        if number % 10 == 0 or number == len(protocol["records"]):
            print(json.dumps(dict(prepared=number,total=len(protocol["records"])),ensure_ascii=False), flush=True)
    for split, expected in protocol["split_ids_sha256"].items():
        ids = [r["sample_id"] for r in records if r["split"] == split]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f"Frozen EchoXFlow video list changed: {split}")
    for key in ("exam_id", "video_sha256"):
        seen = {}
        for item in records:
            if item[key] in seen and seen[item[key]] != item["split"]:
                raise ValueError(f"Cycle cohort leaks {key} across splits")
            seen[item[key]] = item["split"]
    manifest = dict(complete=True, identity=identity, records=records,
        counts=dict(Counter(r["split"] for r in records)),
        reference_kind="Software five-layer contours; train and primary evaluation use middle-wall points",
        cycle_protocol_sha256=sha_file(protocol_path))
    save_json(manifest_path,manifest)
    return manifest


def load_manifest(cfg):
    prepared = Path(cfg["output"]) / "prepared"
    manifest = json.loads((prepared / "manifest.json").read_text())
    if not manifest["complete"] or manifest["identity"] != preparation_identity(cfg):
        raise ValueError("Prepared data do not match this configuration; run prepare")
    for item in manifest["records"]:
        if sha_file(prepared / item["path"]) != item["sha256"]:
            raise ValueError(f"Prepared sample hash mismatch: {item['sample_id']}")
    return manifest


class EchoXFlowDataset:
    """返回 uint8 RGB 帧、归一化 xy 参考点和有效掩码；无 Torch 依赖。"""
    def __init__(self, records, cfg, training=False):
        self.records, self.cfg, self.training = records, cfg, training
        self.prepared = Path(cfg["output"]) / "prepared"
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        with np.load(self.prepared / self.records[index]["path"], allow_pickle=False) as a:
            frames, xy, valid = a["frames"], a["trajs"], a["valid"]
            if self.training and self.cfg.get("cycle_protocol"):
                midwall = a["point_indices"] % 5 == 2
                xy, valid = xy[:,midwall], valid[:,midwall]
        if self.training:
            rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], self.epoch, index]))
            length = min(self.cfg["clip_frames"], len(frames))
            start = int(rng.integers(0, len(frames) - length + 1))
            frames, xy, valid = (a[start:start + length].copy() for a in (frames, xy, valid))
            if rng.random() < self.cfg["time_reverse_probability"]:
                frames, xy, valid = (a[::-1].copy() for a in (frames, xy, valid))
            if rng.random() < self.cfg["horizontal_flip_probability"]:
                frames = frames[:, :, ::-1].copy()
                xy[..., 0] = 255 - xy[..., 0]
        return np.repeat(frames[..., None], 3, axis=-1), xy / 255.0, valid


def initialize_torch(cfg):
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg["gpu_uuid"]
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The configured physical GPU must be the only visible CUDA device")
    torch.set_num_threads(cfg["torch_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    return torch


def make_model(cfg, checkpoint, training=False):
    from models.net import ECHOTRACKER2
    model = ECHOTRACKER2(device_ids=[0], ft_model=True, sp_attn=True,
                        resnet_temp_module=True, patch_size=9)
    model.load(path=checkpoint, eval=not training)
    return model


def evaluate_model(model, records, cfg, destination=None, warmup=True):
    import torch
    from utils.evaluate import compute_reference_metrics, cycle_point_metrics, aggregate_cycle_records
    prepared = Path(cfg["output"]) / "prepared"
    rows = []
    if model is not None:
        model.model.eval()
    for index, item in enumerate(records):
        with np.load(prepared / item["path"], allow_pickle=False) as a:
            frames, reference, valid = a["frames"], a["trajs"], a["valid"]
            point_indices, frame_indices = a["point_indices"], a["frame_indices"]
        keep = valid[0] & valid[1:].any(axis=0)
        reference, valid, point_indices = reference[:, keep], valid[:, keep], point_indices[keep]
        if model is None:
            start = time.perf_counter()
            prediction = np.broadcast_to(reference[0], reference.shape).copy()
            elapsed, peak = time.perf_counter() - start, 0.0
        else:
            video = torch.from_numpy(np.repeat(frames[..., None], 3, axis=-1)).unsqueeze(0).to(model.device)
            query = torch.zeros((1, len(point_indices), 3), device=model.device)
            query[0, :, 1:] = torch.from_numpy(reference[0] / 255.0).to(model.device)
            with torch.inference_mode():
                if warmup and index == 0:
                    model.infer(video, query)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                prediction = model.infer(video, query)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated() / 2**30
                prediction = prediction[0].permute(1, 0, 2).cpu().numpy() * 255.0
            del video, query
        if cfg.get("cycle_protocol"):
            prediction[0] = reference[0]
        row = {k: item[k] for k in ("sample_id", "exam_id", "fold")}
        if cfg.get("cycle_protocol"):
            row["id"] = item["sample_id"]
            grid = item["grid"]
            scale = grid["side_m"] / 255
            origin = np.asarray(grid["origin_m"])
            row.update(cycle_point_metrics(prediction*scale+origin, reference*scale+origin, valid,
                point_indices%5, item["es_index"], item["mask_frame_indices"], grid["side_m"]))
            middle = point_indices%5 == 2
            main_prediction = prediction[:,middle].copy()
            if model is not None:
                # Spatial attention depends on the supplied query set. The primary table
                # therefore gets a separate middle-wall-only forward pass.
                diagnostic_seconds = elapsed
                video = torch.from_numpy(np.repeat(frames[...,None],3,axis=-1)).unsqueeze(0).to(model.device)
                query = torch.zeros((1,int(middle.sum()),3),device=model.device)
                query[0,:,1:] = torch.from_numpy(reference[0,middle]/255).to(model.device)
                with torch.inference_mode():
                    if warmup and index == 0:
                        model.infer(video,query)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    main_prediction = model.infer(video,query)[0].permute(1,0,2).cpu().numpy()*255
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-started
                    peak = torch.cuda.max_memory_allocated()/2**30
                main_prediction[0] = reference[0,middle]
                main = cycle_point_metrics(main_prediction*scale+origin,reference[:,middle]*scale+origin,valid[:,middle],
                    np.full(int(middle.sum()),2),item["es_index"],item["mask_frame_indices"],grid["side_m"])
                row.update({k:v for k,v in main.items() if k != "strata"})
                row["strata"].update({k:v for k,v in main["strata"].items() if k.endswith("/midwall")})
                row["diagnostic_all_layers_seconds"] = diagnostic_seconds
                del video,query
            row["primary_query_context"] = "middle-wall-only"
            row["diagnostic_query_context"] = "all-five-layers"
        else:
            row.update(compute_reference_metrics(reference, prediction, valid))
        row.update(inference_seconds=elapsed, peak_allocated_gib=peak)
        rows.append(row)
        if destination is not None:
            extra = dict(main_tracks=main_prediction,main_point_indices=point_indices[middle]) if cfg.get("cycle_protocol") else {}
            save_npz(Path(destination) / "predictions" / (item["sample_id"] + ".npz"),
                     tracks=prediction, point_indices=point_indices,
                     frame_indices=frame_indices, query_frame=np.int64(0), **extra)
        if (index + 1) % 16 == 0:
            print(f"Evaluated {index + 1}/{len(records)} videos", flush=True)
    if cfg.get("cycle_protocol"):
        aggregate = aggregate_cycle_records(rows)
        metrics = dict(aggregate["metrics"], strata=aggregate["strata"], examinations=aggregate["examinations"])
        # Native trainer selects the same L1 threshold average, with MTE as its tie-breaker.
        metrics["l1_davg_1_2_4"] = metrics["l1_delta_avg"]
    else:
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
    metrics.update(videos=len(rows), examinations=len({r["exam_id"] for r in rows}),
                   mean_inference_seconds=float(np.mean([r["inference_seconds"] for r in rows])),
                   max_allocated_gib=float(max(r["peak_allocated_gib"] for r in rows)))
    if destination is not None:
        destination = Path(destination)
        save_json(destination / "metrics.json", metrics)
        if cfg.get("cycle_protocol"):
            save_json(destination / "per_video.json", rows)
            save_json(destination / "per_exam.json", aggregate["exams"])
        else:
            with (destination / "per_video.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return metrics


def record_runtime(cfg, manifest, stage, destination=None):
    import torch
    output = Path(destination or cfg["output"])
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError("Run configuration changed; use a separate output directory")
    save_json(config_path, cfg)
    files = [Path(__file__), ROOT / "configs.py", *sorted((ROOT / "models").rglob("*.py")),
             *sorted((ROOT / "utils").rglob("*.py"))]
    sources = {str(p.relative_to(ROOT)): sha_file(p) for p in files}
    metadata = {
        "config_sha256": json_hash(cfg),
        "prepared_manifest_sha256": sha_file(Path(cfg["output"]) / "prepared/manifest.json"),
        "initial_checkpoint_sha256": sha_file(cfg["checkpoint"]),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": sources,
        "environment": {"python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "numpy": np.__version__, "gpu_uuid": cfg["gpu_uuid"],
                        "gpu_name": torch.cuda.get_device_name(0)},
        "split_counts": manifest["counts"],
        "model_selection": cfg.get("model_selection","l1_delta_average_then_mte"),
    }
    for path in files:
        target = output / "source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha_file(target) != sha_file(path):
            raise ValueError("Implementation changed inside an existing run; use a separate output directory")
        shutil.copyfile(path, target)
    save_json(output / ("runtime_" + stage + ".json"), metadata)
    with (output / "commands.log").open("a", encoding="utf-8") as f:
        f.write(datetime.now(timezone.utc).isoformat() + " " +
                shlex.join([sys.executable, "-B", str(Path(__file__)), *sys.argv[1:]]) + "\n")
    return metadata


def train(cfg, manifest, resume):
    torch = initialize_torch(cfg)
    metadata = record_runtime(cfg, manifest, "train")
    from torch.utils.data import DataLoader
    train_records = [r for r in manifest["records"] if r["split"] == "train"]
    validation = [r for r in manifest["records"] if r["split"] == "validation"]
    dataset = EchoXFlowDataset(train_records, cfg, training=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=cfg["loader_workers"],
                        generator=torch.Generator().manual_seed(cfg["seed"]), pin_memory=True)
    model = make_model(cfg, cfg["checkpoint"], training=True)
    model.train(
        dataloaders={"train": loader}, dataset_size={"train": len(dataset)},
        log_dir=str(Path(cfg["output"]) / "training"), ckpt_path=str(Path(cfg["output"]) / "checkpoints"),
        epochs=cfg["epochs"], q_frame=-2, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        accumulation_steps=cfg["accumulation_steps"], max_points=cfg["max_points"],
        gamma=cfg["gamma"], grad_clip=cfg["grad_clip"],
        validation_fn=lambda: evaluate_model(model, validation, cfg, warmup=False),
        metadata=metadata, resume=resume,
    )


def evaluate_landmarks(model, records, cfg, initialization, destination):
    """共同 SemiEchoTracker 检测器初始化的 10 帧自动定位与传播。"""
    import torch
    from utils.evaluate import landmark_initializations, landmark_point_metrics
    initialization = Path(initialization).resolve()
    if not initialization.is_relative_to(ROOT):
        raise ValueError("Copy the common detector artifact into this project's own inputs first")
    initial = landmark_initializations(initialization)
    prepared = Path(cfg["output"]) / "prepared"
    rows, all_pred, all_ref, all_ids, used, sides = [], [], [], [], set(), []
    if model is not None:
        model.model.eval()
    for item in records:
        with np.load(prepared / item["path"],allow_pickle=False) as data:
            if "landmark_frames" not in data:
                continue
            selected = data["landmark_frames"]
            frames = data["frames"][selected]
            raw_frames = data["frame_indices"][selected]
            times = data["timestamps"][selected]
            reference_m = data["landmark_reference_m"]
        sid = item["sample_id"]
        supplied = initial[sid]
        if not np.array_equal(raw_frames,supplied["raw_frames"]) or not np.allclose(times,supplied["timestamps"],atol=1e-7,rtol=0):
            raise ValueError(f"Common detector and tracker used different actual frames: {sid}")
        grid = item["grid"]
        origin = np.asarray(grid["origin_m"])
        query_xy = (supplied["query_m"]-origin) * (255/grid["side_m"])
        if model is None:
            prediction_m = np.broadcast_to(supplied["query_m"],reference_m.shape).copy()
        else:
            video = torch.from_numpy(np.repeat(frames[...,None],3,axis=-1)).unsqueeze(0).to(model.device)
            query = torch.zeros((1,3,3),device=model.device)
            query[0,:,1:] = torch.from_numpy(query_xy/255).to(model.device)
            with torch.inference_mode():
                prediction = model.infer(video,query)[0].permute(1,0,2).cpu().numpy()
            prediction_m = prediction * grid["side_m"] + origin
        prediction_m[0] = supplied["query_m"]
        measured, error = landmark_point_metrics(prediction_m,reference_m,grid["side_m"])
        rows.append(dict(id=sid,exam_id=item["exam_id"],**measured))
        all_pred.append(prediction_m);all_ref.append(reference_m);all_ids.append(sid);used.add(sid)
        sides.append(grid["side_m"])
    if used != set(initial):
        raise ValueError("Common detector artifact must cover the exact three-landmark split")
    metrics, error = landmark_point_metrics(np.stack(all_pred),np.stack(all_ref),np.asarray(sides))
    result = dict(model="共同检测器初始化＋EchoTracker2" if model else "共同检测器初始化＋静止点",
        initialization_sha256=sha_file(initialization),initialization_source="SemiEchoTracker public DINOv2 detector",
        prepared_manifest_sha256=sha_file(prepared/"manifest.json"),sequences=rows,**metrics)
    save_npz(Path(destination)/"predictions.npz",ids=np.asarray(all_ids),tracks_m=np.stack(all_pred),
             reference_m=np.stack(all_ref),error_mm=error)
    save_json(Path(destination)/"metrics.json",result)
    return result


def benchmark_model(model, records, cfg, destination, initialization=None):
    """固定 batch 1，前三视频预热后对完整划分测三遍 CPU 输入到 CPU 预测。"""
    import torch
    from utils.evaluate import landmark_initializations
    if model is None:
        raise ValueError("Benchmark requires a trained model")
    model.model.eval()
    records = sorted(records, key=lambda r: r["sample_id"])
    initial = None
    if initialization:
        initialization = Path(initialization).resolve()
        if not initialization.is_relative_to(ROOT):
            raise ValueError("Use an independent local copy of detector predictions")
        initial = landmark_initializations(initialization)
        if set(initial) != {r["sample_id"] for r in records}:
            raise ValueError("Detector predictions must cover the exact split")

    def prepare(item):
        with np.load(Path(cfg["output"])/"prepared"/item["path"], allow_pickle=False) as data:
            if initial is None:
                keep = data["valid"][0] & data["valid"][1:].any(0) & (data["point_indices"] % 5 == 2)
                frames, query_xy = data["frames"], data["trajs"][0, keep] / 255
            else:
                selected, supplied = data["landmark_frames"], initial[item["sample_id"]]
                if (not np.array_equal(data["frame_indices"][selected], supplied["raw_frames"])
                        or not np.allclose(data["timestamps"][selected], supplied["timestamps"], atol=1e-7, rtol=0)):
                    raise ValueError("Detector and tracker frames differ")
                frames = data["frames"][selected]
                query_xy = (supplied["query_m"]-np.asarray(item["grid"]["origin_m"])) / item["grid"]["side_m"]
        video = torch.from_numpy(np.repeat(frames[..., None], 3, axis=-1)).unsqueeze(0)
        query = torch.zeros((1, len(query_xy), 3), dtype=torch.float32)
        query[0, :, 1:] = torch.from_numpy(query_xy)
        return video, query

    def infer(video, query):
        prediction = model.infer(video.to(model.device), query.to(model.device))[0].permute(1, 0, 2)
        prediction[0] = query[0, :, 1:].to(model.device)
        return prediction.cpu().numpy()

    with torch.inference_mode():
        for item in records[:3]:
            infer(*prepare(item))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rows = {r["sample_id"]: dict(id=r["sample_id"], seconds=[]) for r in records}
        for repeat in range(3):
            for item in records:
                video, query = prepare(item)
                torch.cuda.synchronize()
                started = time.perf_counter()
                prediction = infer(video, query)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                if not np.isfinite(prediction).all():
                    raise FloatingPointError("Nonfinite benchmark prediction")
                row = rows[item["sample_id"]]
                row.update(frames=video.shape[1], query_points=query.shape[1])
                row["seconds"].append(elapsed)
            print(json.dumps(dict(benchmark_pass=repeat+1, videos=len(records))), flush=True)
    rows = list(rows.values())
    for row in rows:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    props = torch.cuda.get_device_properties(0)
    result = dict(task="landmarks" if initial else "cycle_midwall", repeats=3, batch_size=1,
        warmup_ids=[r["sample_id"] for r in records[:3]], videos=rows,
        timing="prepared CPU native input to CPU prediction; includes transfers/features/tracking; excludes disk and metrics",
        ait_seconds=float(np.mean([r["mean_seconds"] for r in rows])),
        milliseconds_per_frame=1000*sum(r["mean_seconds"] for r in rows)/sum(r["frames"] for r in rows),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=dict(name=props.name, uuid=str(props.uuid)), torch_version=torch.__version__,
        resolution=256, precision="native FP32", initialization_sha256=sha_file(initialization) if initial else None)
    save_json(Path(destination)/"benchmark.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--config", default=str(ROOT / "echoxflow_cycle3.json"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--model", nargs="+", choices=("pretrained", "finetuned", "static"),
                        default=["pretrained", "finetuned", "static"])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--landmark-initialization", type=Path, help="Local copy of common detector predictions.npz")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--benchmark",action="store_true",help="Three-pass timing separate from precision evaluation")
    args = parser.parse_args()
    cfg = config_from_file(args.config)
    for key in ("seed","gpu_uuid"):
        if getattr(args,key) is not None:
            cfg[key] = getattr(args,key)
    if args.output is not None:
        cfg["output"] = str((ROOT/args.output).resolve())
    if args.landmark_initialization and (args.command != "evaluate" or not cfg.get("cycle_protocol")):
        raise ValueError("Common detector initialization requires cycle-protocol evaluation")
    if args.benchmark and (args.command != "evaluate" or not cfg.get("cycle_protocol")):
        raise ValueError("Benchmark requires cycle-protocol evaluation")
    if args.command == "prepare":
        prepare(cfg)
        return
    manifest = load_manifest(cfg)
    if args.command == "train":
        train(cfg, manifest, args.resume)
        return
    torch = initialize_torch(cfg)
    records = [r for r in manifest["records"] if r["split"] == args.split]
    for name in args.model:
        path = (Path(cfg["checkpoint"]) if name == "pretrained" else
                args.checkpoint or Path(cfg["output"]) / "checkpoints/best.pth")
        model = None if name == "static" else make_model(cfg, path)
        destination = Path(cfg["output"]) / "evaluation" / args.split / name
        if args.landmark_initialization:
            destination = destination / "common_detector_landmarks"
        runtime = record_runtime(cfg, manifest, "evaluate",
            destination / ("benchmark_execution" if args.benchmark else "execution"))
        if args.benchmark:
            metrics = benchmark_model(model, records, cfg, destination, args.landmark_initialization)
            metrics.update(checkpoint_sha256=sha_file(path), split=args.split,
                           prepared_manifest_sha256=runtime["prepared_manifest_sha256"],
                           source_sha256=runtime["source_sha256"])
            save_json(destination/"benchmark.json", metrics)
            print(json.dumps({k:v for k,v in metrics.items() if k not in ("videos", "source_sha256")}), flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        if args.landmark_initialization:
            metrics = evaluate_landmarks(model,records,cfg,args.landmark_initialization,destination)
        else:
            metrics = evaluate_model(model, records, cfg, destination=destination)
        save_json(destination / "provenance.json", {
            "model": name, "checkpoint": str(path) if model else None,
            "checkpoint_sha256": sha_file(path) if model else None,
            "config_sha256": runtime["config_sha256"],
            "prepared_manifest_sha256": runtime["prepared_manifest_sha256"],
            "query_frame": 0, "coordinate_scale": "256x256 pixels, 0..255",
        })
        print(json.dumps({"model": name, **metrics}, ensure_ascii=False), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
