"""MyoTracker 完整原模型的全轨迹监督训练与独立评测入口。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time
import zipfile

import numpy as np

from data import ROOT, TrainingDataset, config, load_sample, prepare, save_json, sha256
from metrics import aggregate, cycle, timing_summary


def initialize(cfg):
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg["gpu"]
    sys.path.insert(0, str(ROOT / "vendor"))
    import torch
    from myotracker.network.myotracker import MyoTracker
    # 官方模块导入时固定seed0；导入后再设置实验种子。
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.backends.cudnn.benchmark = False
    if cfg.get("gpu_memory_limit_gib"):
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_limit_gib"] * 2**30 /
                                                   torch.cuda.get_device_properties(0).total_memory)
    model = MyoTracker(input_shape=(cfg["frames"], 1, 256, 256)).cuda()
    if sum(p.numel() for p in model.parameters()) != 316450:
        raise ValueError("Unexpected official model parameter count")
    return torch, model


def provenance(cfg, manifest):
    import torch
    files = list(ROOT.glob("*.py")) + list((ROOT / "vendor/myotracker/network").glob("*.py"))
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), command=shlex.join(sys.argv),
                working_directory=str(ROOT), config=cfg, parameters=316450,
                initialization="random; no pretrained weights loaded", data_identity=manifest["identity"],
                cohort=manifest["counts"], prepared_manifest_sha256=sha256(Path(cfg["prepared"]) / "manifest.json"),
                code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files},
                environment=dict(python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    device=torch.cuda.get_device_name(0), gpu_uuid=cfg["gpu"],
                    packages={distribution.metadata["Name"]: distribution.version
                              for distribution in importlib.metadata.distributions()}))


def loss_function(prediction, target, valid, cfg):
    weight = valid.to(prediction.dtype)
    position = ((prediction - target).abs() * weight[..., None]).sum((1, 2, 3)) / (2 * weight.sum((1, 2)))
    flow_valid = valid[:, 1:] & valid[:, :-1]
    denominator = flow_valid.sum((1, 2))
    if (denominator == 0).any():
        raise ValueError("Training clip has no adjacent valid trajectory references")
    flow = (((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs()
            * flow_valid[..., None]).sum((1, 2, 3)) / (2 * denominator)
    result = cfg["position_loss_weight"] * position.mean() + cfg["flow_loss_weight"] * flow.mean()
    return result, position.mean(), flow.mean()


def infer(model, images, queries):
    import torch
    frames = torch.as_tensor(images[:, None], device="cuda", dtype=torch.float32)[None] / 255
    query = torch.as_tensor(queries, device="cuda", dtype=torch.float32)[None]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    with torch.inference_mode():
        tracks = model(frames, query)[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    memory = dict(allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    result = tracks.cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite model inference")
    result[0] = queries
    return result, seconds, memory


def evaluate(model, records, cfg, destination=None, full=True, bootstrap=0):
    model.eval()
    videos = []
    began = time.monotonic()
    if destination:
        destination = Path(destination)
        (destination / "predictions").mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records):
        sample = load_sample(cfg["prepared"], record)
        all_ids = np.flatnonzero(sample["valid"][0] & sample["valid"][1:].any(0))
        main_ids = all_ids[sample["layers"][all_ids] == 2]
        main, seconds, memory = infer(model, sample["images"], sample["points_px"][0, main_ids])
        if full:
            tracks, all_seconds, all_memory = infer(model, sample["images"], sample["points_px"][0, all_ids])
        else:
            tracks, all_ids, all_seconds, all_memory = main, main_ids, None, None
        row = cycle(sample, tracks, all_ids, main, main_ids)
        if not full:
            row["strata"] = {name: value for name, value in row["strata"].items() if name.endswith("/midwall")}
            row["evaluation_identity"].pop("all_query_ids")
        row["inference"] = dict(main_seconds=seconds, main_memory=memory, all_seconds=all_seconds, all_memory=all_memory)
        videos.append(row)
        if destination:
            np.savez_compressed(destination / "predictions" / (record["id"] + ".npz"),
                tracks=tracks, main_tracks=main, point_indices=all_ids, main_point_indices=main_ids,
                raw_frame_indices=sample["raw_frame_indices"], timestamps=sample["timestamps"],
                origin_m=np.array(sample["grid"]["origin_m"]), side_m=sample["grid"]["side_m"],
                reference_mm=sample["points_mm"], reference_valid=sample["valid"], layers=sample["layers"])
        if full and ((index + 1) % 20 == 0 or index + 1 == len(records)):
            print(json.dumps(dict(evaluation=record["split"], completed=index + 1, videos=len(records))), flush=True)
    result = aggregate(videos, bootstrap=bootstrap)
    result.update(evaluation_seconds=time.monotonic() - began, precision="float32",
                  query_policy="midwall_only_main; all_layer_separate" if full else "midwall_only_main",
                  dataset="EchoXFlow", split=records[0]["split"], data_revision=cfg["data_revision"])
    if destination:
        save_json(destination / "metrics.json", result)
    return result


def external_evaluate(model, cfg, variant, destination):
    from synthetic import SyntheticCAMUS
    dataset = SyntheticCAMUS(ROOT.parents[1] / "data/synthetic_camus", variant, size=256)
    if len(dataset) != 98:
        raise ValueError("Expected 98 paired SyntheticCAMUS cases")
    destination = Path(destination)
    (destination / "predictions").mkdir(parents=True, exist_ok=True)
    videos, preprocessing = [], []
    began = time.monotonic()
    for index, source in enumerate(dataset):
        sample = dict(source, points_mm=source["reference_m"] * 1000,
                      grid=dict(side_m=source["side_m"], origin_m=source["origin_m"].tolist()),
                      phase_frame_indices=np.array([0, source["es_index"], -1]), mask_frame_indices=np.array([], int),
                      raw_frame_indices=np.arange(len(source["images"])), timestamps=source["time"])
        all_ids = np.flatnonzero(sample["valid"][0] & sample["valid"][1:].any(0))
        main_ids = all_ids[sample["layers"][all_ids] == 2]
        main, seconds, memory = infer(model, sample["images"], sample["points_px"][0, main_ids])
        tracks, all_seconds, all_memory = infer(model, sample["images"], sample["points_px"][0, all_ids])
        row = cycle(sample, tracks, all_ids, main, main_ids, external=True)
        row["inference"] = dict(main_seconds=seconds, main_memory=memory, all_seconds=all_seconds, all_memory=all_memory)
        videos.append(row)
        preprocessing.append(source["preprocessing"])
        np.savez_compressed(destination / "predictions" / (sample["id"] + ".npz"),
                            tracks=tracks, main_tracks=main, point_indices=all_ids, main_point_indices=main_ids,
                            reference_mm=sample["points_mm"], reference_valid=sample["valid"], layers=sample["layers"],
                            origin_m=source["origin_m"], side_m=source["side_m"], time=source["time"])
        if (index + 1) % 20 == 0 or index + 1 == len(dataset):
            print(json.dumps(dict(external=variant, completed=index + 1, videos=len(dataset))), flush=True)
    result = aggregate(videos, bootstrap=5000)
    result.update(dataset="SyntheticCAMUS", variant=variant, external_test=True,
                  source_manifest_sha256=dataset.manifest_sha256, preprocessing=preprocessing,
                  evaluation_seconds=time.monotonic() - began, precision="float32",
                  query_policy="midwall_only_main; all_layer_separate", time_axis="normalized_frame_index_not_seconds")
    save_json(destination / "metrics.json", result)
    return result


def benchmark(model, records, cfg, destination, update_complete=False):
    import torch
    model.eval()
    samples = [load_sample(cfg["prepared"], r) for r in sorted(records, key=lambda row: row["id"])]
    def native_infer(sample, ids):
        # 原生CPU uint8输入→CPU轨迹：计入转换、H2D、完整模型和D2H。
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        frames = torch.as_tensor(sample["images"][:, None], device="cuda", dtype=torch.float32)[None] / 255
        query = torch.as_tensor(sample["points_px"][0, ids], device="cuda", dtype=torch.float32)[None]
        with torch.inference_mode():
            output = model(frames, query)[0].cpu().numpy()
        output[0] = sample["points_px"][0, ids]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite benchmark prediction")
        return seconds, dict(allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                             reserved_gib=torch.cuda.max_memory_reserved() / 2**30)

    for sample in samples[:3]:
        ids = np.flatnonzero(sample["valid"][0] & sample["valid"][1:].any(0) & (sample["layers"] == 2))
        native_infer(sample, ids)
    rows = {s["id"]: dict(id=s["id"], exam_id=s["exam_id"], frames=len(s["images"]),
                         query_points=int((s["valid"][0] & s["valid"][1:].any(0) & (s["layers"] == 2)).sum()),
                         seconds=[], memory=[]) for s in samples}
    torch.cuda.empty_cache()
    for repeat in range(3):
        for sample in samples:
            ids = np.flatnonzero(sample["valid"][0] & sample["valid"][1:].any(0) & (sample["layers"] == 2))
            seconds, memory = native_infer(sample, ids)
            rows[sample["id"]]["seconds"].append(seconds)
            rows[sample["id"]]["memory"].append(memory)
    values = list(rows.values())
    for row in values:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    result = dict(**timing_summary(values), videos=values, video_count=len(values), exam_count=len({v["exam_id"] for v in values}),
                  peak_allocated_gib=max(m["allocated_gib"] for v in values for m in v["memory"]),
                  peak_reserved_gib=max(m["reserved_gib"] for v in values for m in v["memory"]),
                  parameters=316450, gpu_uuid=cfg["gpu"], precision="float32", batch_size=1,
                  environment=dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
                      cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), threads=torch.get_num_threads(),
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                      matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32),
                  checkpoint_sha256=sha256(Path(destination).parent.parent / "best.pt"),
                  warmup="first 3 sorted videos", repeats=3, query_set="midwall_only",
                  timing="native CPU uint8 input to CPU tracks; includes conversion, H2D, encoder, forward, D2H; excludes disk and metrics",
                  code_sha256={name: sha256(ROOT / name) for name in ("experiment.py", "data.py", "metrics.py")},
                  command=shlex.join(sys.argv), working_directory=str(ROOT),
                  measured_utc=datetime.now(timezone.utc).isoformat())
    save_json(Path(destination) / "benchmark.json", result)
    complete_path = Path(destination).parent / "complete_metrics.json"
    if update_complete and complete_path.exists():
        complete = json.loads(complete_path.read_text())
        if complete["checkpoint_sha256"] != result["checkpoint_sha256"]:
            raise ValueError("Benchmark and accuracy checkpoints differ")
        complete["splits"][Path(destination).name]["benchmark"] = dict(
            path=str((Path(destination) / "benchmark.json").relative_to(ROOT)),
            **{key: result[key] for key in ("mean_seconds", "milliseconds_per_frame", "ci95",
               "peak_allocated_gib", "peak_reserved_gib", "gpu_uuid", "environment", "timing", "measured_utc")})
        save_json(complete_path, complete)
    return result


def save_checkpoint(path, model, optimizer, scheduler, step, best, cfg, info):
    import torch
    temporary = path.with_suffix(".part")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    step=step, best_validation_epe_mm=best, config=cfg, provenance=info,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), temporary)
    temporary.replace(path)


def train(model, cfg, manifest, run, resume=False):
    import torch
    if cfg["batch_size"] % cfg["microbatch"]:
        raise ValueError("Effective batch size must be divisible by microbatch")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "last.pt").exists() and not resume:
        raise ValueError("Existing run needs --resume")
    info = provenance(cfg, manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg["lr_gamma"])
    start, best = 0, float("inf")
    if resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        for key in ("seed", "batch_size", "frames", "points", "learning_rate", "lr_gamma", "precision"):
            if state["config"][key] != cfg[key]:
                raise ValueError(f"Resume configuration differs: {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best = state["step"], state["best_validation_epe_mm"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        if start >= cfg["steps"]:
            model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
            del optimizer, scheduler, state
            torch.cuda.empty_cache()
            final_evaluation(model, cfg, manifest, run)
            return
    else:
        save_json(run / "config.json", cfg)
        with zipfile.ZipFile(run / "code_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in [*info["code_sha256"], "requirements.txt", "configs/echoxflow.json",
                         "configs/echoxflow_cycle_protocol.json", "vendor/LICENSE"]:
                archive.write(ROOT / name, name)
        info["code_snapshot"] = "code_snapshot.zip"
        info["code_snapshot_sha256"] = sha256(run / "code_snapshot.zip")
        info["requirements_sha256"] = sha256(ROOT / "requirements.txt")
        save_json(run / "provenance.json", info)
    records = [r for r in manifest["records"] if r["split"] == "train"]
    validation = [r for r in manifest["records"] if r["split"] == "validation"]
    dataset = TrainingDataset(cfg, records)
    subset = torch.utils.data.Subset(dataset, range(start * cfg["batch_size"], len(dataset)))
    loader = torch.utils.data.DataLoader(subset, batch_size=cfg["microbatch"], shuffle=False,
        num_workers=cfg["workers"], pin_memory=True, persistent_workers=cfg["workers"] > 0)
    iterator = iter(loader)
    accumulation = cfg["batch_size"] // cfg["microbatch"]
    began = time.monotonic()
    values = []
    peak = 0.
    with (run / "train.jsonl").open("a", buffering=1) as logfile:
        for step in range(start + 1, cfg["steps"] + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            components = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(accumulation):
                frames, target, valid = [value.cuda(non_blocking=True) for value in next(iterator)]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["precision"] == "bfloat16"):
                    prediction = model(frames, target[:, 0])
                    loss, position, flow = loss_function(prediction.float(), target, valid, cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at step {step}")
                (loss / accumulation).backward()
                components.append([float(loss.detach()), float(position.detach()), float(flow.detach())])
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Nonfinite gradients at step {step}")
            optimizer.step()
            scheduler.step()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            values.append(np.mean(components, axis=0))
            if step % cfg["log_interval"] == 0 or step == start + 1:
                means = np.mean(values, axis=0)
                row = dict(step=step, loss=float(means[0]), position_l1_px=float(means[1]), flow_l1_px=float(means[2]),
                           learning_rate=scheduler.get_last_lr()[0], elapsed_seconds=time.monotonic() - began,
                           updates_per_second=(step - start) / (time.monotonic() - began), peak_allocated_gib=peak)
                logfile.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                values = []
            if step % cfg["validation_interval"] == 0 or step == cfg["steps"]:
                result = evaluate(model, validation, cfg, full=False)
                score = result["summary"]["whole/midwall"]["epe_mm"]
                improved = score < best
                if improved:
                    best = score
                    save_checkpoint(run / "best.pt", model, optimizer, scheduler, step, best, cfg, info)
                    save_json(run / "best_validation.json", dict(step=step, **result))
                save_checkpoint(run / "last.pt", model, optimizer, scheduler, step, best, cfg, info)
                row = dict(step=step, validation_epe_mm=score, best_epe_mm=best, improved=improved,
                           validation_videos=result["video_count"], validation_exams=result["exam_count"],
                           elapsed_seconds=time.monotonic() - began)
                logfile.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
    save_json(run / "training_summary.json", dict(steps=cfg["steps"], start_step=start,
        completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - began,
        effective_training_examples=cfg["steps"] * cfg["batch_size"],
        equivalent_epochs=cfg["steps"] * cfg["batch_size"] / len(records),
        peak_allocated_gib=peak, best_validation_epe_mm=best))
    del iterator, loader, dataset, optimizer, scheduler, frames, target, valid, prediction, loss, position, flow
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
    model.eval()
    torch.cuda.empty_cache()
    final_evaluation(model, cfg, manifest, run)


def final_evaluation(model, cfg, manifest, run):
    results = {}
    # 每个正式训练结束立即完成完整test，再补完整validation和外部验证。
    for split in ("test", "validation"):
        records = [r for r in manifest["records"] if r["split"] == split]
        dest = run / "evaluation" / split
        results[split] = evaluate(model, records, cfg, dest, bootstrap=5000)
        results[split]["benchmark"] = benchmark(model, records, cfg, dest)
    for variant in ("clean", "artifact"):
        results[f"synthetic_{variant}"] = external_evaluate(model, cfg, variant, run / "evaluation" / f"synthetic_{variant}")
    save_json(run / "evaluation" / "complete_metrics.json", dict(model="MyoTracker", checkpoint_sha256=sha256(run / "best.pt"),
        protocol=dict(aggregation="video mean then examination equal weight", query="ED1 excluded from scoring",
            main_query="midwall-only independent forward", other_layers="separate all-layer forward",
            common_unlabelled="excludes ED1, systole midpoint, ES, diastole midpoint, ED2",
            q4="per-video valid midwall GT displacement >= q75", canonical="physical FOV maps to 256",
            sdr="L2 mm <= 2/3/4", l1_delta="strict < 1/2/4", l2_delta="strict < 1/2/4/8/16",
            mte="per-point temporal median then mean", bootstrap="5000 examination resamples, seed0"),
        splits={name: dict(summary=r["summary"], ci95=r["ci95"], video_count=r["video_count"], exam_count=r["exam_count"],
                           metrics_path=str((run / "evaluation" / name / "metrics.json").relative_to(ROOT)))
                for name, r in results.items()}))
    print(json.dumps(dict(complete=True, run=str(run))), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "train", "evaluate", "benchmark"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/echoxflow.json")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--gpu-memory-limit-gib", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    cfg = config(args.config)
    for key in ("seed", "gpu", "steps", "microbatch", "gpu_memory_limit_gib"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    manifest = prepare(cfg)
    if args.command == "prepare":
        return
    run = (args.run or ROOT / "runs" / f"cycle_seed{cfg['seed']}").resolve()
    torch, model = initialize(cfg)
    if args.command == "train":
        train(model, cfg, manifest, run, args.resume)
    else:
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
        if args.command == "evaluate":
            final_evaluation(model, cfg, manifest, run)
        else:
            benchmark(model, [r for r in manifest["records"] if r["split"] == args.split], cfg,
                      run / "evaluation" / args.split, update_complete=True)


if __name__ == "__main__":
    main()
