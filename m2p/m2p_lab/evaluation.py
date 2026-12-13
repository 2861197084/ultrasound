from __future__ import annotations

import ast
import csv
import hashlib
from io import BytesIO
import json
import pickle

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from . import runtime
from .runtime import ROOT, atomic_json, event, guard_disk, file_sha


def evaluation_fingerprint(model, raw):
    state_hash = hashlib.sha256()
    for name, value in sorted(model.adapter_state().items()):
        state_hash.update(name.encode())
        state_hash.update(value.numpy().tobytes())
    return dict(adapter_sha256=state_hash.hexdigest(), base_sha256=file_sha(ROOT / "assets/dinov2_vitb14_pretrain.pth"),
                source={name: file_sha(ROOT / "m2p_lab" / name) for name in ("model.py", "geometry.py", "evaluation.py")},
                eval_size=model.config["eval_size"], argmax_radius=model.config["argmax_radius"], raw=raw,
                torch=str(torch.__version__), tapnet_commit=model.config["tapnet_commit"])


def official_metrics():
    """Use unchanged upstream NumPy functions without importing TF/JAX stacks."""
    source = (ROOT / "assets/tapvid_evaluation_datasets.py").read_text()
    tree = ast.parse(source)
    wanted = {"sample_queries_first", "compute_tapvid_metrics"}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if len(functions) != len(wanted):
        raise RuntimeError("Upstream TAP-Vid functions changed")
    module = ast.Module(body=ast.parse("from __future__ import annotations").body + functions, type_ignores=[])
    scope = {"np": np}
    exec(compile(ast.fix_missing_locations(module), "official_tapvid_functions", "exec"), scope)
    return scope["sample_queries_first"], scope["compute_tapvid_metrics"]


def decode_video(value):
    if isinstance(value, np.ndarray) and value.ndim == 4:
        return value
    return np.stack([np.asarray(Image.open(BytesIO(frame)).convert("RGB")) for frame in value])


def benchmark_path(name):
    found = list((ROOT.parent / "data/benchmarks").rglob("*.pkl"))
    candidates = [p for p in found if ("davis" in p.name.lower()) == (name == "davis")
                  and (name == "davis" or "stack" in p.name.lower())]
    if len(candidates) != 1:
        raise RuntimeError(f"Cannot locate {name} benchmark: {candidates}")
    return candidates[0]


@torch.inference_mode()
def evaluate_benchmarks(model, label, raw=False, limit=None):
    model.eval()
    sample_first, metric_fn = official_metrics()
    destination = runtime.RUN / "evaluation" / label
    destination.mkdir(parents=True, exist_ok=True)
    fingerprint = evaluation_fingerprint(model, raw)
    existing = destination / "summary.json"
    metadata = destination / "fingerprint.json"
    if limit is None and existing.exists() and metadata.exists() and json.loads(metadata.read_text()) == fingerprint:
        previous = json.loads(existing.read_text())
        if previous.get("davis", {}).get("videos") == 30 and previous.get("rgb_stacking", {}).get("videos") == 50:
            event("benchmark_reused", model=label)
            return previous
    summaries = {}
    for name in ("davis", "rgb_stacking"):
        # These are the official, checksum-recorded DeepMind dataset pickles.
        with benchmark_path(name).open("rb") as handle:
            raw_data = pickle.load(handle)
        entries = sorted(raw_data.items()) if isinstance(raw_data, dict) else [(str(i), r) for i, r in enumerate(raw_data)]
        expected_count = 30 if name == "davis" else 50
        if len(entries) != expected_count:
            raise RuntimeError(f"Unexpected {name} video count: {len(entries)}")
        if limit is not None:
            entries = entries[:limit]
        rows = []
        for video_id, example in entries:
            frames = decode_video(example["video"])
            normalized_points = np.asarray(example["points"], dtype=np.float32)
            batch = sample_first(np.asarray(example["occluded"], dtype=bool), normalized_points * 256, frames)
            q = batch["query_points"][0]
            query = torch.from_numpy(q[:, [0, 2, 1]].copy()).float()
            query[:, 1:] *= model.config["eval_size"] / 256
            images = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255
            images = F.interpolate(images, (model.config["eval_size"],) * 2, mode="bilinear", align_corners=False)
            tracks, confidence = model.track(images, query, raw=raw)
            prediction = tracks.numpy().transpose(1, 0, 2)[None] * (256 / model.config["eval_size"])
            # delta_avg does not depend on predicted visibility. Do not publish
            # AJ/OA for this feature-matching baseline without an occlusion model.
            measured = metric_fn(batch["query_points"], batch["occluded"], batch["target_points"],
                                  np.zeros_like(batch["occluded"]), prediction, query_mode="first")
            row = dict(video=str(video_id), **{k: float(v[0]) * 100 for k, v in measured.items()
                                              if k.startswith("pts_within_") or k == "average_pts_within_thresh"})
            rows.append(row)
            np.savez_compressed(destination / f"{name}_{video_id}_tracks.npz", tracks_xy=prediction[0],
                                query_tyx=q, confidence=confidence.numpy().T)
            atomic_json(destination / (name + "_progress.json"), dict(completed=len(rows), total=len(entries), last=row))
            event("benchmark_video", model=label, dataset=name, completed=len(rows), total=len(entries), **row)
        summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "video"}
        summary.update(videos=len(rows), smoke_subset=limit is not None, query_mode="first", feature_map=[32, 32], evaluation_coordinate_size=256,
                       reported_metrics="Visible-point localization only; no calibrated occlusion prediction")
        atomic_json(destination / (name + ".json"), dict(summary=summary, videos=rows))
        with (destination / (name + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summaries[name] = summary
        guard_disk(model.config)
        del raw_data
    atomic_json(destination / "summary.json", summaries)
    atomic_json(destination / "fingerprint.json", fingerprint)
    return summaries


def reference_queries(points_m, reference_valid, grid, size):
    """First valid position for each middle-wall point with a future target."""
    from .echoxflow import physical_to_pixels
    valid = np.asarray(reference_valid, bool) & np.isfinite(points_m).all(-1)
    ids = np.flatnonzero(valid.sum(0) >= 2)
    if not len(ids):
        raise ValueError("No reference point has a query and a future valid target")
    first = valid[:, ids].argmax(0)
    xy = physical_to_pixels(points_m[first, ids], grid, size)
    return np.column_stack((first, xy)).astype(np.float32), ids


def echo_point_metrics(predicted_xy, reference_m, reference_valid, query_times, grid, size):
    from .echoxflow import pixels_to_physical
    prediction = np.asarray(predicted_xy)
    reference = np.asarray(reference_m)
    if prediction.shape != reference.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid predicted trajectories")
    after_query = np.arange(len(prediction))[:, None] > np.asarray(query_times)[None]
    eligible = after_query & np.asarray(reference_valid, bool) & np.isfinite(reference).all(-1)
    if not eligible.any():
        raise ValueError("No evaluable target positions")
    predicted_m = pixels_to_physical(prediction, grid, size)
    errors_m = np.linalg.norm(predicted_m - reference, axis=-1)[eligible]
    errors_256 = errors_m * (256 / grid["side_m"])
    scores = {f"pck_{threshold}": float((errors_256 < threshold).mean() * 100) for threshold in (1, 2, 4, 8, 16)}
    return dict(epe_mm=float(errors_m.mean() * 1000), pck_average=float(np.mean(list(scores.values()))), **scores,
                evaluated_positions=int(eligible.sum()), possible_positions=int(after_query.sum()),
                query_points=prediction.shape[1])


def aggregate_echo_records(rows):
    keys = ("epe_mm", "pck_average", "pck_1", "pck_2", "pck_4", "pck_8", "pck_16")
    exams = []
    for exam in sorted({row["exam_id"] for row in rows}):
        selected = [row for row in rows if row["exam_id"] == exam]
        exams.append(dict(exam_id=exam, sequences=len(selected),
                          **{key: float(np.mean([row[key] for row in selected])) for key in keys}))
    return dict(exams=exams, metrics={key: float(np.mean([row[key] for row in exams])) for key in keys},
                sequences=len(rows), examinations=len(exams),
                evaluated_positions=sum(row["evaluated_positions"] for row in rows),
                possible_positions=sum(row["possible_positions"] for row in rows),
                query_points=sum(row["query_points"] for row in rows))


@torch.inference_mode()
def evaluate_echoxflow(model, manifest, label, raw=False, split="test"):
    import zarr
    if split not in ("validation", "test"):
        raise ValueError("EchoXFlow evaluation requires validation or test split")
    records = [record for record in manifest["records"] if record["split"] == split]
    if not records:
        raise ValueError(f"EchoXFlow evaluation split is empty: {split}")
    destination = runtime.RUN / "evaluation"
    if split != "test":
        destination = destination / split
    destination = destination / label
    destination.mkdir(parents=True, exist_ok=True)
    fingerprint = evaluation_fingerprint(model, raw)
    fingerprint.update(data_fingerprint=manifest["fingerprint"], coordinate_size=256,
                       echo_source=file_sha(ROOT / "m2p_lab/echoxflow.py"))
    if split != "test":
        fingerprint["split"] = split
    summary_path, identity_path = destination / "summary.json", destination / "fingerprint.json"
    if summary_path.exists():
        if not identity_path.exists() or json.loads(identity_path.read_text()) != fingerprint:
            raise RuntimeError("Saved EchoXFlow evaluation differs from the current model/data/protocol")
        previous = json.loads(summary_path.read_text())
        if [row["id"] for row in previous["sequences"]] != [record["id"] for record in records]:
            raise RuntimeError(f"Saved evaluation does not cover the fixed {split} set")
        event("echo_evaluation_reused", model=label, sequences=len(records))
        return previous
    atomic_json(identity_path, fingerprint)
    rows = []
    size = model.config["eval_size"]
    cycle_mode = bool(model.config.get("cycle_protocol"))
    for number, record in enumerate(records, 1):
        group = zarr.open_group(str(runtime.RUN / record["cache"]), mode="r")
        references, valid = group["reference_points_m"][:], group["reference_valid"][:]
        if cycle_mode:
            from .echoxflow import physical_to_pixels, pixels_to_physical
            ids = np.flatnonzero(valid[0] & valid[1:].any(0))
            queries = np.column_stack((np.zeros(len(ids)), physical_to_pixels(references[0, ids], record["grid"], size))).astype(np.float32)
        else:
            queries, ids = reference_queries(references, valid, record["grid"], size)
        # Targets remain outside the model; only the query positions enter track().
        video = torch.from_numpy(group["frames"][:]).unsqueeze(1).expand(-1, 3, -1, -1).float() / 255
        tracks, confidence = model.track(video, torch.from_numpy(queries), raw=raw,
                                         chunk_size=model.config.get("eval_chunk_size", 1))
        if cycle_mode:
            measured = cycle_point_metrics(pixels_to_physical(tracks.numpy(), record["grid"], size),
                references[:, ids], valid[:, ids], np.asarray(record["wall_layers"])[ids],
                record["es_index"], record.get("comparison_frame_indices", record["mask_frame_indices"]),
                record["grid"]["side_m"], include_displacement="comparison_frame_indices" in record)
        else:
            measured = echo_point_metrics(tracks.numpy(), references[:, ids], valid[:, ids],
                                          queries[:, 0], record["grid"], size)
        row = dict(id=record["id"], exam_id=record["exam_id"], view=record["view"], **measured)
        rows.append(row)
        extra = dict(raw_frame_indices=np.arange(record["first_video_frame"], record["first_video_frame"]+record["frames"]),
                     timestamps=group["timestamps"][:]) if cycle_mode else {}
        np.savez_compressed(destination / (record["id"] + "_tracks.npz"), tracks_xy=tracks.numpy(),
                            query_txy=queries, reference_point_indices=ids, confidence=confidence.numpy(), **extra)
        atomic_json(destination / "progress.json", dict(completed=number, total=len(records), last=row))
        event("echo_evaluation_video", model=label, completed=number, total=len(records), **row)
        del video, tracks, confidence
    aggregate = aggregate_cycle_records(rows) if cycle_mode else aggregate_echo_records(rows)
    result = dict(summary={k: v for k, v in aggregate.items() if k != "exams"}, exams=aggregate["exams"], sequences=rows,
                  data_fingerprint=manifest["fingerprint"], query_mode="ED1" if cycle_mode else "first_valid",
                  normalized_coordinate_size=256, metric_aggregation="sequence mean then examination mean",
                  reference_kind=manifest["reference_kind"], masks_used_at_inference=False, split=split)
    atomic_json(summary_path, result)
    guard_disk(model.config)
    event("echo_evaluation_finished", model=label, **result["summary"])
    return result


def compare_echoxflow(baseline, trained, cfg):
    if baseline["data_fingerprint"] != trained["data_fingerprint"]:
        raise ValueError("Cannot compare evaluations on different data")
    if [row["id"] for row in baseline["sequences"]] != [row["id"] for row in trained["sequences"]]:
        raise ValueError("Cannot compare different test sequences")
    before, after = baseline["exams"], trained["exams"]
    if [row["exam_id"] for row in before] != [row["exam_id"] for row in after]:
        raise ValueError("Cannot pair different examinations")
    rng = np.random.default_rng(cfg["seed"])
    indices = rng.integers(len(before), size=(cfg["bootstrap_samples"], len(before)))
    changes = {}
    for key in baseline["summary"]["metrics"]:
        differences = np.array([(b["strata"]["whole/midwall"][key] - a["strata"]["whole/midwall"][key])
                                if "strata" in a else b[key] - a[key] for a, b in zip(before, after)])
        interval = np.quantile(differences[indices].mean(1), [0.025, 0.975])
        changes[key] = dict(trained_minus_baseline=float(differences.mean()), ci95=interval.tolist())
    return dict(baseline=baseline["summary"], trained=trained["summary"], paired_changes=changes,
                bootstrap_unit="examination", bootstrap_samples=cfg["bootstrap_samples"], seed=cfg["seed"],
                data_fingerprint=baseline["data_fingerprint"], reference_kind=baseline["reference_kind"])


def cycle_point_metrics(prediction_m, reference_m, reference_valid, wall_layer, es_index,
                        mask_indices, side_m, *, include_displacement=False):
    """共同周期指标；mask_indices 是评测排除位置，不是训练标注访问表。"""
    pred, ref = np.asarray(prediction_m), np.asarray(reference_m)
    valid = np.asarray(reference_valid, bool).copy()
    layers = np.asarray(wall_layer)
    if pred.shape != ref.shape or pred.shape[:-1] != valid.shape or pred.ndim != 3:
        raise ValueError("Expected matching [T,N,2] tracks and [T,N] validity")
    if pred.shape[-1] != 2 or layers.shape != (pred.shape[1],) or side_m <= 0:
        raise ValueError("Invalid coordinate scale or wall layers")
    if not np.isfinite(pred).all() or not np.isfinite(ref[valid]).all():
        raise ValueError("Nonfinite predicted or valid reference coordinates")
    if not 0 < es_index < len(pred) - 1:
        raise ValueError("ES must lie strictly inside the full cardiac cycle")
    valid &= valid[0:1]
    valid[0] = False
    delta = np.where(valid[..., None], pred - ref, 0)
    l2_mm = np.linalg.norm(delta, axis=-1) * 1000
    canonical = delta * (256 / side_m)
    distances = {"l1": np.abs(canonical).sum(-1), "l2": np.linalg.norm(canonical, axis=-1)}
    times = np.arange(len(pred))
    phases = {"whole": times > 0, "systole": (times > 0) & (times <= es_index),
              "diastole": times > es_index, "unlabelled": ~np.isin(times, mask_indices) & (times > 0)}
    groups = {"midwall": layers == 2, "all_layers": np.ones(len(layers), bool),
              "boundary": np.isin(layers, [0, 4]), "internal": np.isin(layers, [1, 2, 3])}
    strata, selections = {}, []
    for phase, selected_times in phases.items():
        for group, selected_points in groups.items():
            eligible = valid & selected_times[:, None] & selected_points[None]
            selections.append((f"{phase}/{group}", eligible))
    displacement_thresholds = None
    if include_displacement:
        midwall = valid & (layers == 2)[None]
        displacement = np.linalg.norm(ref - ref[0:1], axis=-1) * 1000
        displacement_thresholds = np.quantile(displacement[midwall], [.25, .5, .75]).tolist()
        selections.append(("displacement_q4/midwall", midwall & (displacement >= displacement_thresholds[-1])))
    for name, eligible in selections:
        if not eligible.any():
            continue
        scores = {"epe_mm": float(l2_mm[eligible].mean()),
                      "evaluated_positions": int(eligible.sum()),
                      "query_points": int((eligible.any(0)).sum())}
        for threshold in (2, 3, 4):
            scores[f"sdr_{threshold}_mm"] = float((l2_mm[eligible] <= threshold).mean())
        for norm, error in distances.items():
            thresholds = (1, 2, 4) if norm == "l1" else (1, 2, 4, 8, 16)
            for threshold in thresholds:
                scores[f"{norm}_delta_{threshold}"] = float((error[eligible] < threshold).mean())
            scores[f"{norm}_delta_avg"] = float(np.mean([scores[f"{norm}_delta_{x}"] for x in thresholds]))
            scores[f"{norm}_mte"] = float(np.mean([np.median(error[eligible[:, p], p])
                    for p in range(len(layers)) if eligible[:, p].any()]))
            scores[f"{norm}_mean_error"] = float(error[eligible].mean())
        strata[name] = scores
    if "whole/midwall" not in strata:
        raise ValueError("No valid middle-wall positions after excluding the query")
    result = {**strata["whole/midwall"], "strata": strata}
    if include_displacement:
        result["displacement_thresholds_mm"] = displacement_thresholds
    return result


def aggregate_cycle_records(rows):
    """先视频均值，再检查等权；保存每个检查，供配对 bootstrap 使用。"""
    if not rows:
        raise ValueError("No cycle evaluation records")
    metric_keys = [k for k in rows[0]["strata"]["whole/midwall"]
                   if k not in ("evaluated_positions", "query_points")]
    strata_names = sorted(set.intersection(*(set(row["strata"]) for row in rows)))
    exams = []
    for exam_id in sorted({row["exam_id"] for row in rows}):
        selected = [row for row in rows if row["exam_id"] == exam_id]
        strata = {name: {key: float(np.mean([row["strata"][name][key] for row in selected]))
                         for key in metric_keys} for name in strata_names}
        exams.append({"exam_id": exam_id, "sequences": len(selected), "strata": strata})
    strata = {name: {key: float(np.mean([exam["strata"][name][key] for exam in exams]))
                     for key in metric_keys} for name in strata_names}
    return {"metrics": strata["whole/midwall"], "strata": strata, "exams": exams,
            "sequences": len(rows), "examinations": len(exams),
            "evaluated_positions": sum(row["evaluated_positions"] for row in rows),
            "query_points": sum(row["query_points"] for row in rows)}


def landmark_initializations(path):
    """读取共同检测器输出，只将 ED 预测转换为查询点；不读取参考坐标。"""
    with np.load(path, allow_pickle=False) as data:
        ids = data["patient_name"].astype(str)
        prediction, transforms = data["pred"], data["input_to_mm"]
        frames, times = data["frame_indices"], data["timestamps_seconds"]
    if (len(set(ids)) != len(ids) or prediction.shape != (len(ids),10,3,2)
            or transforms.shape != (len(ids),3,3) or frames.shape != (len(ids),10)
            or times.shape != (len(ids),10) or not np.isfinite(prediction).all()):
        raise ValueError("Invalid common detector prediction artifact")
    query_m = (np.einsum("nij,nkj->nki",transforms[:,:2,:2],prediction[:,0]) + transforms[:,None,:2,2])/1000
    return {sid: dict(query_m=query_m[i], raw_frames=frames[i], timestamps=times[i]) for i,sid in enumerate(ids)}


@torch.inference_mode()
def benchmark_echoxflow(model, manifest, split, initialization=None):
    """独立计时：CPU 原生输入到 CPU 预测；前三视频预热，完整划分三遍。"""
    from pathlib import Path
    import time
    import zarr
    from .echoxflow import physical_to_pixels
    records = sorted((r for r in manifest["records"] if r["split"] == split), key=lambda r: r["id"])
    initial = None
    if initialization is not None:
        initialization = Path(initialization).resolve()
        if not initialization.is_relative_to(ROOT):
            raise ValueError("Use an independent local copy of detector predictions")
        initial = landmark_initializations(initialization)
        if set(initial) != {r["id"] for r in records}:
            raise ValueError("Detector predictions must cover the exact split")
    size = model.config["eval_size"]
    model.eval()

    def prepare(record):
        group = zarr.open_group(str(runtime.RUN / record["cache"]), mode="r")
        frames = group["frames"][:]
        if initial is None:
            valid = group["reference_valid"][:]
            ids = np.flatnonzero(valid[0] & valid[1:].any(0) & (np.asarray(record["wall_layers"]) == 2))
            xy = group["reference_points_m"][:][0, ids]
        else:
            selected = group["landmark_frames"][:]
            supplied = initial[record["id"]]
            if (not np.array_equal(selected + record["first_video_frame"], supplied["raw_frames"])
                    or not np.allclose(group["timestamps"][:][selected], supplied["timestamps"], atol=1e-7, rtol=0)):
                raise ValueError("Detector and tracker frames differ")
            frames, xy = frames[selected], supplied["query_m"]
        queries = np.column_stack((np.zeros(len(xy)), physical_to_pixels(xy, record["grid"], size))).astype(np.float32)
        video = torch.from_numpy(frames).unsqueeze(1).expand(-1, 3, -1, -1).float() / 255
        return video, torch.from_numpy(queries)

    def infer(video, queries):
        tracks, _ = model.track(video, queries, chunk_size=model.config.get("eval_chunk_size", 1))
        return tracks.cpu().numpy()

    for record in records[:3]:
        infer(*prepare(record))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = {r["id"]: dict(id=r["id"], seconds=[]) for r in records}
    for repeat in range(3):
        for record in records:
            video, queries = prepare(record)
            torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = infer(video, queries)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if not np.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite benchmark prediction")
            row = rows[record["id"]]
            row.update(frames=len(video), query_points=len(queries))
            row["seconds"].append(elapsed)
        print(json.dumps(dict(benchmark_pass=repeat+1, videos=len(records))), flush=True)
    rows = list(rows.values())
    for row in rows:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    props = torch.cuda.get_device_properties(0)
    result = dict(split=split, task="landmarks" if initial else "cycle_midwall", repeats=3,
        warmup_ids=[r["id"] for r in records[:3]], videos=rows, batch_size=1,
        timing="prepared CPU native input to CPU prediction; includes transfers/features/tracking; excludes disk and metrics",
        ait_seconds=float(np.mean([r["mean_seconds"] for r in rows])),
        milliseconds_per_frame=1000*sum(r["mean_seconds"] for r in rows)/sum(r["frames"] for r in rows),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=dict(name=props.name, uuid=str(props.uuid)), torch_version=torch.__version__,
        eval_size=size, precision="native BF16 autocast / FP32 coordinates", eval_chunk_size=model.config.get("eval_chunk_size", 1),
        checkpoint_sha256=file_sha(runtime.RUN/"echoxflow/best.pt"),
        manifest_sha256=file_sha(runtime.RUN/"echoxflow_manifest.json"),
        initialization_sha256=file_sha(initialization) if initial else None,
        source_sha256={p.name:file_sha(p) for p in (ROOT/"m2p_lab").glob("*.py")})
    destination = runtime.RUN/"evaluation"/"benchmark"/split
    atomic_json(destination/(result["task"]+".json"), result)
    return result


def landmark_point_metrics(prediction_m, reference_m, side_m=None):
    difference = np.asarray(prediction_m)-np.asarray(reference_m)
    error = np.linalg.norm(difference,axis=-1)*1000
    if error.ndim not in (2,3) or error.shape[-2:] != (10,3) or not np.isfinite(error).all():
        raise ValueError("Three-landmark evaluation requires finite [10,3,2] tracks")
    distances = {}
    if side_m is not None:
        scale = np.asarray(side_m)
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Physical side must be positive and finite")
        canonical = difference*256/(scale[..., None, None, None] if scale.ndim else scale)
        distances = dict(l1=np.abs(canonical).sum(-1), l2=np.linalg.norm(canonical, axis=-1))
    def summarize(times, points):
        values = error[..., times, :][..., points]
        result = dict(mre_mm=float(values.mean()), std_mm=float(values.std(ddof=0)),
            sdr_percent={f"{x}mm":float((values<=x).mean()*100) for x in (2,3,4)})
        for norm, distance in distances.items():
            selected = distance[..., times, :][..., points]
            thresholds = (1,2,4) if norm == "l1" else (1,2,4,8,16)
            for threshold in thresholds:
                result[f"{norm}_delta_{threshold}"] = float((selected < threshold).mean())
            result[f"{norm}_delta_avg"] = float(np.mean([result[f"{norm}_delta_{t}"] for t in thresholds]))
            result[f"{norm}_mte"] = float(np.median(selected, axis=-2).mean())
        return result
    return dict(all_frames=summarize(slice(None), slice(None)), endpoint=summarize([0,-1], slice(None)),
                middle=summarize(slice(1,-1), slice(None)),
                per_point={str(i):summarize(slice(None), slice(i,i+1)) for i in range(3)}), error


@torch.inference_mode()
def evaluate_landmarks(model, manifest, initialization, split="test"):
    """共同检测器初始化 + M2P；副表不使用真实初始点。"""
    from pathlib import Path
    import zarr
    from .echoxflow import physical_to_pixels, pixels_to_physical
    path = Path(initialization).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Copy the common detector artifact into this project's own inputs first")
    initial = landmark_initializations(path)
    destination = runtime.RUN / "evaluation" / ("landmarks_" + split)
    destination.mkdir(parents=True, exist_ok=True)
    size = model.config["eval_size"]
    rows, all_pred, all_ref, all_ids, used, sides = [], [], [], [], set(), []
    for record in manifest["records"]:
        if record["split"] != split:
            continue
        group = zarr.open_group(str(runtime.RUN / record["cache"]), mode="r")
        if "landmark_frames" not in group:
            continue
        sid = record["id"]
        selected = group["landmark_frames"][:]
        supplied = initial[sid]
        raw_frames = selected + record["first_video_frame"]
        if not np.array_equal(raw_frames, supplied["raw_frames"]) or not np.allclose(group["timestamps"][:][selected], supplied["timestamps"], atol=1e-7, rtol=0):
            raise ValueError(f"Common detector and tracker used different actual frames: {sid}")
        query = np.column_stack((np.zeros(3), physical_to_pixels(supplied["query_m"],record["grid"],size))).astype(np.float32)
        video = torch.from_numpy(group["frames"][:][selected]).unsqueeze(1).expand(-1,3,-1,-1).float()/255
        prediction, confidence = model.track(video,torch.from_numpy(query),chunk_size=model.config.get("eval_chunk_size",1))
        prediction_m = pixels_to_physical(prediction.numpy(),record["grid"],size)
        reference_m = group["landmark_reference_m"][:]
        metrics, errors = landmark_point_metrics(prediction_m,reference_m,record["grid"]["side_m"])
        rows.append(dict(id=sid,exam_id=record["exam_id"],**metrics))
        all_pred.append(prediction_m);all_ref.append(reference_m);all_ids.append(sid);used.add(sid)
        sides.append(record["grid"]["side_m"])
    if used != set(initial):
        raise ValueError("Common detector artifact must cover the exact three-landmark split")
    measured, error = landmark_point_metrics(np.stack(all_pred),np.stack(all_ref),np.asarray(sides))
    result = dict(model="共同检测器初始化＋M2P-DINOv2-B/14", split=split,
        initialization_sha256=file_sha(path), initialization_source="SemiEchoTracker public DINOv2 detector",
        checkpoint_sha256=file_sha(runtime.RUN / "echoxflow/best.pt"), data_fingerprint=manifest["fingerprint"],
        **measured, sequences=rows)
    np.savez_compressed(destination / "predictions.npz", ids=np.asarray(all_ids), tracks_m=np.stack(all_pred),
                        reference_m=np.stack(all_ref), error_mm=error)
    atomic_json(destination / "metrics.json",result)
    return result


@torch.inference_mode()
def validation_cycle_epe(model, manifest):
    """独立验证读取器：ED₁ 中层点，整周期 EPE；不保存预测，不参与反传。"""
    import zarr
    from .echoxflow import physical_to_pixels, pixels_to_physical
    was_training = model.training
    model.eval()
    rows = []
    size = model.config["eval_size"]
    try:
        for record in manifest["records"]:
            if record["split"] != "validation":
                continue
            group = zarr.open_group(str(runtime.RUN / record["cache"]), mode="r")
            references, valid = group["reference_points_m"][:], group["reference_valid"][:]
            ids = np.flatnonzero((np.asarray(record["wall_layers"])==2) & valid[0] & valid[1:].any(0))
            queries = np.column_stack((np.zeros(len(ids)),physical_to_pixels(references[0,ids],record["grid"],size))).astype(np.float32)
            video = torch.from_numpy(group["frames"][:]).unsqueeze(1).expand(-1,3,-1,-1).float()/255
            prediction, _ = model.track(video,torch.from_numpy(queries),chunk_size=model.config.get("eval_chunk_size",1))
            prediction_m = pixels_to_physical(prediction.numpy(),record["grid"],size)
            eligible = valid[:,ids].copy();eligible[0] = False
            errors = np.linalg.norm(prediction_m-references[:,ids],axis=-1)[eligible]*1000
            if not len(errors) or not np.isfinite(errors).all():
                raise ValueError(f"Invalid cycle validation prediction: {record['id']}")
            rows.append(dict(id=record["id"],exam_id=record["exam_id"],epe_mm=float(errors.mean())))
    finally:
        model.train(was_training)
    if not rows:
        raise ValueError("No independent cycle validation cases")
    exams = {exam:np.mean([row["epe_mm"] for row in rows if row["exam_id"]==exam])
             for exam in {row["exam_id"] for row in rows}}
    return float(np.mean(list(exams.values())))
