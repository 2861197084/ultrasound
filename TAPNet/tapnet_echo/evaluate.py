"""完整验证/测试、Synthetic CAMUS 外部评测与原生推理成本。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

from .data import ROOT, CycleDataset, save_json, save_npz, sha256
from .metrics import aggregate, video_metrics


def prediction_sets(predictor, sample, *, all_layers=True):
    main_ids = np.flatnonzero((sample["wall_layer"] == 2) & sample["valid"][0])
    main = np.broadcast_to(sample["tracks"][0, sample["wall_layer"] == 2],
                           (len(sample["frames"]), int((sample["wall_layer"] == 2).sum()), 2)).copy()
    main_indices = np.flatnonzero(sample["wall_layer"] == 2)
    selected = np.searchsorted(main_indices, main_ids)
    main[:, selected] = predictor(sample["frames"], sample["tracks"][0, main_ids])
    tracks = None
    all_ids = np.flatnonzero(sample["valid"][0])
    if all_layers:
        tracks = np.broadcast_to(sample["tracks"][0], sample["tracks"].shape).copy()
        tracks[:, all_ids] = predictor(sample["frames"], sample["tracks"][0, all_ids])
    return main, tracks, main_ids, all_ids


def evaluate_dataset(predictor, dataset, output=None, *, all_layers=True, bootstrap=0, external=False):
    videos, began = [], time.monotonic()
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
    for index in range(len(dataset)):
        sample = dataset[index]
        path = None if output is None else output/(sample["id"]+".npz")
        if path is not None and path.exists():
            with np.load(path) as saved:
                main, tracks = saved["main_tracks"], saved["tracks"] if all_layers else None
                if not np.array_equal(saved["raw_frame_indices"], sample["raw_frame_indices"]):
                    raise ValueError("Cached prediction frame identity changed")
        else:
            main, tracks, main_ids, all_ids = prediction_sets(predictor, sample, all_layers=all_layers)
            if path is not None:
                arrays = dict(main_tracks=main, main_query_indices=main_ids, all_query_indices=all_ids,
                              reference_mm=sample["reference_mm"], valid=sample["valid"],
                              wall_layer=sample["wall_layer"], raw_frame_indices=sample["raw_frame_indices"],
                              timestamps=sample["timestamps"], pixel_to_mm=sample["pixel_to_mm"],
                              phase_indices=sample["phase_indices"])
                if not external:
                    arrays["five_anchor_indices"] = sample["five_anchor_indices"]
                if tracks is not None:
                    arrays["tracks"] = tracks
                save_npz(path, **arrays)
        row = video_metrics(sample, main, tracks, external=external)
        if external:
            row["preprocessing"] = sample["preprocessing"]
        videos.append(row)
        if (index+1) % 10 == 0 or index+1 == len(dataset):
            label = getattr(dataset, "split", getattr(dataset, "variant", "dataset"))
            print(json.dumps(dict(evaluating=label, videos=index+1, total=len(dataset),
                                  elapsed_seconds=round(time.monotonic()-began, 2))), flush=True)
    result = aggregate(videos, bootstrap=bootstrap)
    result["evaluation_seconds"] = time.monotonic()-began
    return result


def benchmark(predictor, dataset, *, replicates=5000):
    # 所有输入形状预编译，不将 JAX 编译纳入模型推理延时。
    compilation_started = time.monotonic()
    for index in range(len(dataset)):
        sample = dataset[index]
        ids = np.flatnonzero((sample["wall_layer"] == 2) & sample["valid"][0])
        predictor(sample["frames"], sample["tracks"][0, ids])
    compilation_and_signature_warmup_seconds = time.monotonic()-compilation_started
    for index in range(min(3, len(dataset))):
        sample = dataset[index]
        ids = np.flatnonzero((sample["wall_layer"] == 2) & sample["valid"][0])
        predictor(sample["frames"], sample["tracks"][0, ids])
    videos = [dict(id=row["id"], exam_id=row["exam_id"], frames=row["frames"], seconds=[]) for row in dataset.records]
    for repeat in range(3):
        for index in range(len(dataset)):
            sample = dataset[index]
            ids = np.flatnonzero((sample["wall_layer"] == 2) & sample["valid"][0])
            start = time.perf_counter()
            predictor(sample["frames"], sample["tracks"][0, ids])
            videos[index]["seconds"].append(time.perf_counter()-start)
        print(json.dumps(dict(benchmark=dataset.split, repeat=repeat+1, videos=len(dataset))), flush=True)
    for video in videos:
        video["mean_seconds"] = float(np.mean(video["seconds"]))
    exams = sorted({row["exam_id"] for row in videos})
    cluster_time = np.asarray([sum(row["mean_seconds"] for row in videos if row["exam_id"] == exam) for exam in exams])
    cluster_count = np.asarray([sum(row["exam_id"] == exam for row in videos) for exam in exams])
    cluster_frames = np.asarray([sum(row["frames"] for row in videos if row["exam_id"] == exam) for exam in exams])
    draws = np.random.default_rng(0).integers(len(exams), size=(replicates, len(exams)))
    ait = cluster_time[draws].sum(1)/cluster_count[draws].sum(1)
    ms_frame = 1000*cluster_time[draws].sum(1)/cluster_frames[draws].sum(1)
    from .model import memory_statistics
    return dict(videos=videos, video_count=len(videos), exam_count=len(exams),
                ait_seconds=float(cluster_time.sum()/cluster_count.sum()),
                milliseconds_per_frame=float(1000*cluster_time.sum()/cluster_frames.sum()),
                ci95=dict(ait_seconds=np.quantile(ait, [.025, .975]).tolist(),
                          milliseconds_per_frame=np.quantile(ms_frame, [.025, .975]).tolist()),
                memory=memory_statistics(), repeats=3, warmup="all signatures compiled, then first three sorted videos",
                compilation_and_signature_warmup_seconds=compilation_and_signature_warmup_seconds,
                timing_scope="native CPU uint8 frames and queries to CPU tracks; H2D, inference, D2H included; disk and metrics excluded")


def protocol():
    return dict(aggregation="video mean, then examination equal weight", resolution=256,
        bootstrap=dict(unit="examination", samples=5000, seed=0, interval="percentile 95%"),
        cycle="ED1 to ED2, true ED1 query excluded from scores",
        main_queries="middle-wall only; all-layer diagnostics inferred separately",
        epe="Euclidean physical error, mm", sdr=dict(thresholds_mm=[2, 3, 4], comparison="<="),
        canonical_coordinates="physical FOV side maps to 256; native pixels 0..255",
        l1_delta=dict(thresholds=[1, 2, 4], comparison="<"),
        l2_delta=dict(thresholds=[1, 2, 4, 8, 16], comparison="<"),
        mte="per-point temporal median, then point mean",
        common_unlabelled="exclude ED1, timestamp systolic midpoint, ES, timestamp diastolic midpoint, ED2",
        displacement_q4="per-video valid nonquery midwall GT displacement >= its 75th percentile, independently of common exclusions",
        external="98 Synthetic CAMUS cases each variant; complete provided sequence; final frame has no ED2 claim")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--stage", choices=("final", "benchmark"), default="final")
    parser.add_argument("--wait-for-gpu", action="store_true")
    args = parser.parse_args()
    if args.stage == "benchmark":
        # 不把其他训练任务的GPU竞争写成原生AIT；加载JAX前等待，避免占用显存阻塞队列。
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or "," in visible:
            raise ValueError("Standalone benchmark requires one explicit GPU UUID in CUDA_VISIBLE_DEVICES")
        while True:
            lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
            occupied = [line.strip() for line in lines.splitlines() if line.split(",")[0].strip() == visible
                        and int(line.split(",")[1]) != os.getpid()]
            if not occupied:
                break
            if not args.wait_for_gpu:
                print(json.dumps(dict(status="accuracy_complete_benchmark_pending", occupied_by=occupied,
                                      continuation="rerun evaluate --stage benchmark on an idle GPU")), flush=True)
                return
            print(json.dumps(dict(stage="benchmark_queue", waiting_for=occupied)), flush=True)
            time.sleep(30)
    from .model import Predictor, load_checkpoint
    run = args.run.resolve()
    config = json.loads((run/"run.json").read_text())["config"]
    checkpoint = run/"best.pkl"
    weights = load_checkpoint(checkpoint)
    predictor = Predictor(weights["params"], weights["state"], config["eval_query_chunk"])
    output = run/"evaluation"
    output.mkdir(exist_ok=True)
    identity = dict(checkpoint_sha256=sha256(checkpoint), source_sha256={p.name: sha256(p) for p in (ROOT/"tapnet_echo").glob("*.py")},
                    data_manifest_sha256=sha256(ROOT/config["data_root"]/"manifest.json"))
    identity_path = output/"identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Evaluation code, checkpoint or data changed; use a fresh evaluation directory")
    save_json(identity_path, identity)
    if not (output/"source.tar.gz").exists():
        with tarfile.open(output/"source.tar.gz", "w:gz") as archive:
            for path in (ROOT/"tapnet_echo").glob("*.py"):
                archive.add(path, arcname=str(path.relative_to(ROOT)))
    result_path = output/"complete_metrics.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
    else:
        result = dict(model="TAP-Net", checkpoint=dict(path=str(checkpoint), sha256=identity["checkpoint_sha256"]),
                      protocol=protocol(), splits={}, external={}, source_sha256=identity["source_sha256"],
                      timestamp=datetime.now(timezone.utc).isoformat(), completion="accuracy_in_progress")
    if args.stage == "final":
        for split in ("test", "validation"):
            if split not in result["splits"]:
                dataset = CycleDataset(split, ROOT/config["data_root"])
                value = evaluate_dataset(predictor, dataset, output/split/"predictions",
                                         bootstrap=config["bootstrap_replicates"])
                result["splits"][split] = dict(cycle=value)
                save_json(result_path, result)
        from .synthetic_camus import SyntheticCAMUSDataset
        for variant in ("clean", "artifact"):
            if variant not in result["external"]:
                dataset = SyntheticCAMUSDataset(image_size=256, variant=variant)
                if len(dataset) != 98:
                    raise ValueError("Expected 98 paired Synthetic CAMUS cases")
                result["external"][variant] = evaluate_dataset(predictor, dataset, output/("synthetic_"+variant)/"predictions",
                    bootstrap=config["bootstrap_replicates"], external=True)
                save_json(result_path, result)
        result["completion"] = "accuracy_complete_benchmark_pending"
        save_json(result_path, result)
        # 替换进程以释放训练/全层推理上下文；独立记录中层推理显存。
        os.execv(sys.executable, [sys.executable, "-B", "-u", "-m", "tapnet_echo.evaluate", "--run", str(run), "--stage", "benchmark"])
    else:
        visible = os.environ["CUDA_VISIBLE_DEVICES"]
        gpu_lines = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
                                             "--format=csv,noheader,nounits"], text=True)
        result["benchmark_execution"] = dict(command=[sys.executable, *sys.orig_argv[1:]],
            cuda_visible_devices=visible, idle_gpu_verified_before_jax_load=True,
            gpu_metadata=[line.strip() for line in gpu_lines.splitlines() if line.split(",")[0].strip() == visible],
            started_at=datetime.now(timezone.utc).isoformat())
        for split in ("validation", "test"):
            if "benchmark" not in result["splits"][split]:
                result["splits"][split]["benchmark"] = benchmark(predictor, CycleDataset(split, ROOT/config["data_root"]),
                                                                  replicates=config["bootstrap_replicates"])
                save_json(result_path, result)
        result["completion"] = "complete"
        save_json(result_path, result)
        print(json.dumps(dict(status="complete", result=str(result_path))), flush=True)


if __name__ == "__main__":
    main()
