"""原版 TAP-Net 全轨迹监督微调、验证选模与可恢复训练。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tarfile
import time

import numpy as np

from .data import ROOT, CycleDataset, save_json, sha256


def provenance(config, seed):
    files = list((ROOT/"tapnet_echo").glob("*.py")) + [ROOT/"configs/full_trajectory.json", ROOT/"requirements.txt"]
    for relative in ("models/tapnet_model.py", "models/tsm_resnet.py", "models/tsm_utils.py", "utils/model_utils.py", "utils/transforms.py", "utils/optimizers.py"):
        files.append(ROOT/"vendor/tapnet/tapnet"/relative)
    return dict(config=config, seed=seed,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in files},
        upstream=dict(url="https://github.com/google-deepmind/tapnet", revision="730cda1c730877cfedbe01bf87fb1cadb78a565d",
                      model="TAP-Net TSM-ResNet18 + cost-volume regressor"),
        initialization=dict(path=config["initialization"], sha256=sha256(ROOT/config["initialization"]),
                            url="https://storage.googleapis.com/dm-tapnet/checkpoint.npy", pretraining="official Kubric"),
        data_manifest_sha256=sha256(ROOT/config["data_root"]/"manifest.json"),
        environment=dict(python=sys.version, packages={name: importlib.metadata.version(name) for name in
            ("jax", "jaxlib", "dm-haiku", "optax", "chex", "numpy", "scipy", "zarr")},
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            xla_mem_fraction=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
            xla_preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")),
        command=[sys.executable, *sys.orig_argv[1:]], started_at=datetime.now(timezone.utc).isoformat())


def smoke(config, output):
    import jax
    from .model import Predictor, load_initial, make_optimizer, make_train_step, memory_statistics, transformed_model, training_batch
    from .evaluate import prediction_sets
    params, state = load_initial(ROOT/config["initialization"])
    original = {key: {name: np.asarray(value).copy() for name, value in values.items()} for key, values in params.items()}
    dataset = CycleDataset("train", ROOT/config["data_root"])
    model = transformed_model(config["train_query_chunk"], config["rematerialize"])
    optimizer, _ = make_optimizer(params, config, len(dataset))
    opt_state = optimizer.init(params)
    step = make_train_step(model, optimizer)
    rng = np.random.default_rng(0)
    sample = dataset[0]
    batch, exposure = training_batch(sample, rng, config)
    history = []
    for number in range(3):
        started = time.monotonic()
        params, state, opt_state, loss, grad = step(params, state, opt_state, jax.random.PRNGKey(number), batch)
        values = dict(step=number+1, loss=float(loss), gradient_norm=float(grad), seconds=time.monotonic()-started)
        if not np.isfinite(values["loss"]) or not np.isfinite(values["gradient_norm"]):
            raise FloatingPointError("Nonfinite smoke update")
        history.append(values)
        print(json.dumps(values), flush=True)
    from .model import frozen
    max_frozen_change = max(float(np.max(abs(np.asarray(value)-original[module][name])))
        for module, values in params.items() if frozen(module) for name, value in values.items())
    train_change = max(float(np.max(abs(np.asarray(value)-original[module][name])))
        for module, values in params.items() if not frozen(module) for name, value in values.items())
    if max_frozen_change != 0 or train_change <= 0:
        raise ValueError("Frozen-head/update identity failed")
    dataset = CycleDataset("validation", ROOT/config["data_root"])
    longest = max(range(len(dataset)), key=lambda i: dataset.records[i]["frames"])
    example = dataset[longest]
    prediction = Predictor(params, state, config["eval_query_chunk"])
    main, all_tracks, main_ids, all_ids = prediction_sets(prediction, example)
    query_error = float(np.max(abs(all_tracks[0, all_ids]-example["tracks"][0, all_ids])))
    if query_error > 2e-5 or not np.isfinite(main).all() or not np.isfinite(all_tracks).all():
        raise ValueError("Full-cycle output/query identity failed")
    result = dict(status="passed", training=history, exposure=exposure, longest_validation_frames=len(example["frames"]),
                  all_shape=list(all_tracks.shape), main_shape=list(main.shape), query_identity_max_error=query_error,
                  frozen_head_max_change=max_frozen_change, trainable_max_change=train_change, memory=memory_statistics())
    if output:
        save_json(output, result)
    print(json.dumps(result), flush=True)


def train(config, seed, run, resume):
    import jax
    import jax.numpy as jnp
    from .model import Predictor, load_checkpoint, load_initial, make_optimizer, make_train_step, memory_statistics, save_checkpoint, transformed_model, training_batch
    from .evaluate import evaluate_dataset
    train_data = CycleDataset("train", ROOT/config["data_root"])
    validation = CycleDataset("validation", ROOT/config["data_root"])
    identity = provenance(config, seed)
    if resume:
        previous = json.loads((run/"run.json").read_text())
        for key in ("config", "seed", "source_sha256", "upstream", "initialization", "data_manifest_sha256"):
            if previous[key] != identity[key]:
                raise ValueError(f"Resume identity changed: {key}")
        checkpoint = load_checkpoint(run/"last.pkl")
        params, state = jax.tree.map(jnp.asarray, checkpoint["params"]), jax.tree.map(jnp.asarray, checkpoint["state"])
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint.pop("rng_state")
        key = jnp.asarray(checkpoint.pop("jax_key"))
        history_path = run/"history.jsonl"
        if history_path.exists():
            lines = [line for line in history_path.read_text().splitlines()
                     if json.loads(line)["step"] <= checkpoint["step"]]
            history_path.write_text("\n".join(lines)+("\n" if lines else ""))
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"Existing run requires --resume: {run}")
        run.mkdir(parents=True, exist_ok=True)
        save_json(run/"run.json", identity)
        with tarfile.open(run/"source.tar.gz", "w:gz") as archive:
            paths = list(identity["source_sha256"])+["configs/echoxflow_cycle3_protocol.json", "vendor/tapnet/LICENSE"]
            for relative in paths:
                archive.add(ROOT/relative, arcname=relative)
        params, state = load_initial(ROOT/config["initialization"])
        rng = np.random.default_rng(seed)
        key = jax.random.PRNGKey(seed)
        checkpoint = dict(epoch=0, cursor=0, order=None, step=0, best_epe=float("inf"), best_epoch=None,
                          initial_validation=False, train_seconds=0.0, validation_seconds=0.0,
                          frames_seen=0, supervised_positions_seen=0, unique_points_seen=0)
    model = transformed_model(config["train_query_chunk"], config["rematerialize"])
    optimizer, schedule = make_optimizer(params, config, len(train_data))
    opt_state = jax.tree.map(jnp.asarray, checkpoint.pop("opt_state")) if resume else optimizer.init(params)
    step_fn = make_train_step(model, optimizer)
    predictor = Predictor(params, state, config["eval_query_chunk"])

    def log(value):
        with (run/"history.jsonl").open("a") as stream:
            stream.write(json.dumps(value, allow_nan=False)+"\n")

    def save_last():
        save_checkpoint(run/"last.pkl", {**checkpoint, "params": params, "state": state, "opt_state": opt_state,
                                         "rng_state": rng.bit_generator.state, "jax_key": key})

    def validate(epoch):
        started = time.monotonic()
        predictor.params, predictor.state = params, state
        result = evaluate_dataset(predictor, validation, all_layers=False)
        epe = result["summary"]["metrics"]["whole/midwall"]["epe_mm"]
        checkpoint["validation_seconds"] += time.monotonic()-started
        if epe < checkpoint["best_epe"]:
            checkpoint["best_epe"], checkpoint["best_epoch"] = epe, epoch
            save_checkpoint(run/"best.pkl", dict(params=params, state=state, epoch=epoch, step=checkpoint["step"], validation_epe_mm=epe))
            save_json(run/"best_validation.json", result)
        entry = dict(stage="validation", epoch=epoch, step=checkpoint["step"], epe_mm=epe,
                     best_epe_mm=checkpoint["best_epe"], best_epoch=checkpoint["best_epoch"],
                     validation_seconds=checkpoint["validation_seconds"], memory=memory_statistics())
        log(entry)
        print(json.dumps(entry), flush=True)

    if not checkpoint["initial_validation"]:
        validate(0)
        checkpoint["initial_validation"] = True
        save_last()
    last_print = time.monotonic()
    while checkpoint["epoch"] < config["epochs"]:
        if checkpoint["order"] is None:
            checkpoint["order"] = rng.permutation(len(train_data))
        while checkpoint["cursor"] < len(train_data):
            index = int(checkpoint["order"][checkpoint["cursor"]])
            batch, exposure = training_batch(train_data[index], rng, config)
            key, update_key = jax.random.split(key)
            started = time.monotonic()
            params, state, opt_state, loss, grad = step_fn(params, state, opt_state, update_key, batch)
            value, gradient = float(loss), float(grad)
            if not np.isfinite(value) or not np.isfinite(gradient):
                raise FloatingPointError(f"Nonfinite update at {checkpoint['step']}")
            checkpoint["train_seconds"] += time.monotonic()-started
            checkpoint["cursor"] += 1
            checkpoint["step"] += 1
            checkpoint["frames_seen"] += exposure["frames"]
            checkpoint["supervised_positions_seen"] += exposure["supervised_positions"]
            checkpoint["unique_points_seen"] += exposure["unique_points"]
            entry = dict(stage="train", epoch=checkpoint["epoch"]+1, step=checkpoint["step"],
                         cursor=checkpoint["cursor"], id=train_data.records[index]["id"], loss=value,
                         gradient_norm=gradient, learning_rate=float(schedule(checkpoint["step"]-1)),
                         train_seconds=checkpoint["train_seconds"], **exposure)
            log(entry)
            if time.monotonic()-last_print >= 30 or checkpoint["cursor"] == len(train_data):
                print(json.dumps(entry), flush=True)
                last_print = time.monotonic()
            if checkpoint["step"] % config["checkpoint_interval"] == 0:
                save_last()
        validate(checkpoint["epoch"]+1)
        checkpoint["epoch"] += 1
        checkpoint["cursor"], checkpoint["order"] = 0, None
        save_last()
        save_json(run/"selection.json", {key: checkpoint[key] for key in (
            "epoch", "step", "best_epe", "best_epoch", "train_seconds", "validation_seconds", "frames_seen", "supervised_positions_seen", "unique_points_seen")})
    print(json.dumps(dict(status="training_complete", best_epoch=checkpoint["best_epoch"], best_epe_mm=checkpoint["best_epe"])), flush=True)
    # 训练退出后立即以best运行完整验证/最终测试和外部测试；替换进程释放优化器与编译占用。
    os.execv(sys.executable, [sys.executable, "-B", "-u", "-m", "tapnet_echo.evaluate", "--run", str(run)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"configs/full_trajectory.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke:
        smoke(config, args.smoke_output)
    else:
        run = args.run or ROOT/"runs"/f"cycle_fullsup_seed{args.seed}"
        train(config, args.seed, run.resolve(), args.resume)


if __name__ == "__main__":
    main()
