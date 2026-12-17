"""完整周期训练、验证选模与恢复。每段视频对应一次更新。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch

from maskecho.data.datasets import SparseMaskDataset
from maskecho.evaluation.cycle import evaluate_sequence
from maskecho.geometry.observations import sample_observations
from maskecho.losses.motion import MotionLoss
from maskecho.training.checkpoints import TrainingCheckpoint, atomic_checkpoint, open_training_run
from maskecho.training.initialization import initialize_cycle_model
from maskecho.training.optimization import (
    motion_optimizer,
    motion_schedule,
    setup_training,
)
from maskecho.training.sampling import cycle_order, training_exam_subset
from maskecho.training.settings import configure_cycle
from maskecho.training.step import sequence_update
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import TrainingProgress


def cycle_datasets(cfg):
    root = ROOT / cfg["data_root"]
    phase_calibration = cfg.get("calibration_mode") in (
        "cardiac_basis",
        "anchor_interpolation",
        "anchor_only",
    )
    train = SparseMaskDataset(
        root,
        "train",
        image_range=cfg.get("training_image_range", "full_cycle"),
        include_phase_indices=phase_calibration,
    )
    validation = SparseMaskDataset(root, "validation", include_phase_indices=phase_calibration)
    if not len(train) or not len(validation):
        raise ValueError("Training and validation cohorts must both be present")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != 2:
        raise ValueError("Whole-cycle training requires the separately prepared schema2 data")
    if cfg.get("train_exams") is not None:
        train.records = training_exam_subset(
            train.records, cfg["train_exams"], cfg.get("data_seed", cfg["seed"])
        )
    if cfg.get("paired_warp", "none") != "none" and (
        train.mask_count != 5
        or manifest["provenance"]["config"]["mask_selection"] != "ED_systolemid_ES_diastolemid_ED2"
    ):
        raise ValueError("Paired warp requires the fixed five-mask myocardial cycle")
    endpoint_weight = cfg.get("endpoint_geometry_weight")
    if endpoint_weight is not None:
        if not math.isfinite(endpoint_weight) or not 0 <= endpoint_weight <= 1:
            raise ValueError("Endpoint geometry weight must be finite and in [0, 1]")
        if (
            train.mask_count != 5
            or validation.mask_count != 5
            or manifest["provenance"]["config"]["mask_selection"] != "ED_systolemid_ES_diastolemid_ED2"
        ):
            raise ValueError("Endpoint geometry weighting requires fixed ED/mid/ES/mid/ED2 masks")
    return train, validation, manifest, phase_calibration


def cycle_metadata(cfg, device, train, validation, manifest, phase_calibration):
    root = ROOT / cfg["data_root"]
    info = provenance(cfg, source_files())
    if phase_calibration:
        info["phase_indices_sha256"] = sha256(root / "phase_indices.json")
    info.update(
        updates_per_epoch=sum(r["split"] == "train" for r in manifest["records"]),
        data_fingerprint=manifest["fingerprint"],
        manifest_sha256=sha256(root / "manifest.json"),
        training_file_sha256={
            r["id"]: sha256(root / r["training_file"]) for r in train.records + validation.records
        },
        validation_reference_sha256={
            r["id"]: sha256(root / "evaluation" / f"{r['id']}.npz") for r in validation.records
        },
        backbone_sha256=sha256(ROOT / cfg["backbone_weights"]),
        backbone_source_sha256={
            str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / cfg["backbone_repo"]).rglob("*.py")
        },
        train_records=train.records,
        validation_records=validation.records,
        validation_reference_use="仅验证选模；训练读取器、损失和校准器不读取点参考",
        label_budget=f"每视频固定{train.mask_count}张mask；完整轮廓仅用于离线时相元数据",
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    return info


def cycle_checkpoint(model, cfg, state, info):
    return dict(
        model=model.trainable_state(),
        config=cfg,
        epoch=state["epoch"],
        backbone_sha256=info["backbone_sha256"],
        best_epe_mm=state["best_epe_mm"],
    )


def restore_cycle(checkpoint, run):
    saved = checkpoint.restore()
    state, history = saved["progress"], saved["history"]
    best_checkpoint = None
    if state["best_epe_mm"] is not None:
        best_checkpoint = saved.get("selected_checkpoint")
        if best_checkpoint is None:
            best_checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        if (
            best_checkpoint["epoch"] != state["best_epoch"]
            or best_checkpoint["best_epe_mm"] != state["best_epe_mm"]
        ):
            raise ValueError("Selected checkpoint does not match training progress")
        atomic_checkpoint(run / "best.pt", best_checkpoint)
    checkpoint.restore_history(history)
    return state, history, best_checkpoint


def export_cycle_model(run, model, validation, cfg, device, state, parent, evaluation_progress):
    schedule_mode = cfg.get("learning_rate_schedule", "cosine")
    selected = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model.load_trainable_state(selected["model"])
    result = evaluate_sequence(
        model,
        validation,
        cfg,
        device,
        output_dir=run / "predictions",
        progress_desc=f"Export best checkpoint epoch={state['best_epoch']}",
        **evaluation_progress,
    )
    if not math.isclose(
        result["proposal"]["summary"]["full/midwall"]["epe_mm"], state["best_epe_mm"], abs_tol=1e-6
    ):
        raise ValueError("Exported best checkpoint disagrees with model selection")
    write_json(run / "validation.json", result)
    write_json(
        run / "selection.json",
        dict(
            best_epoch=state["best_epoch"],
            best_epe_mm=state["best_epe_mm"],
            checkpoint_sha256=sha256(run / "best.pt"),
            completed_epochs=state["epoch"],
            updates=state["global_step"],
            stop_reason="validation_plateau" if state.get("stopped_early") else "maximum_epochs",
            maximum_epochs=cfg["epochs"],
            learning_rate_schedule=schedule_mode,
            image_exposures=state["image_exposures"],
            training_seconds=state["training_seconds"],
            sample_order_sha256=state["order_sha256"],
            cumulative_epochs=parent.get("parent_epochs", 0) + state["epoch"],
            cumulative_updates=parent.get("parent_updates", 0) + state["global_step"],
            cumulative_image_exposures=parent.get("parent_image_exposures", 0) + state["image_exposures"],
            cumulative_training_seconds=parent.get("parent_training_seconds", 0.0)
            + state["training_seconds"],
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda"
            else None,
        ),
    )
    print(
        json.dumps(
            dict(
                completed=True,
                epochs=state["epoch"],
                updates=state["global_step"],
                best_epoch=state["best_epoch"],
                best_epe_mm=state["best_epe_mm"],
            )
        ),
        flush=True,
    )


def run_sequence(cfg, args):
    evaluation_progress = dict(progress=args.progress, progress_interval=args.progress_interval)
    cfg = configure_cycle(cfg, args)
    schedule_mode = cfg.get("learning_rate_schedule", "cosine")
    device = setup_training(cfg, args)
    run = ROOT / cfg["run_dir"]
    train, validation, manifest, phase_calibration = cycle_datasets(cfg)
    info = cycle_metadata(cfg, device, train, validation, manifest, phase_calibration)
    model, teacher, parent_sample_rng = initialize_cycle_model(cfg, info, device)
    open_training_run(run, info, args.resume)
    optimizer = motion_optimizer(model, cfg)
    updates = info["updates_per_epoch"]
    steps = cfg["epochs"] * updates
    scheduler = motion_schedule(optimizer, cfg, steps, cfg["warmup_epochs"] * updates)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    rng = np.random.default_rng(cfg.get("data_seed", cfg["seed"]))
    if parent_sample_rng is not None:
        rng.bit_generator.state = parent_sample_rng
    parent = info.get("initialization", {})
    state = dict(
        global_step=0,
        epoch=0,
        order=[],
        position=0,
        best_epe_mm=None,
        order_sha256=hashlib.sha256(b"").hexdigest(),
        image_exposures=0,
        training_seconds=0.0,
    )
    history, best_checkpoint = [], None
    checkpoint = TrainingCheckpoint(run, model, optimizer, scheduler, rng, device)
    if args.resume:
        state, history, best_checkpoint = restore_cycle(checkpoint, run)
    elif parent or (cfg.get("pretrained_checkpoint") and schedule_mode == "validation_plateau"):
        # 新分支从相同输出起步；保留第0轮，允许续训没有收益时选择初始模型。
        evaluation = evaluate_sequence(
            model, validation, cfg, device, progress_desc="Validation epoch=0", **evaluation_progress
        )
        (run / "validation").mkdir(exist_ok=True)
        write_json(run / "validation" / "epoch_000.json", evaluation)
        state["best_epe_mm"] = evaluation["proposal"]["summary"]["full/midwall"]["epe_mm"]
        state["best_epoch"] = 0
        if schedule_mode == "validation_plateau":
            scheduler.validate(state["best_epe_mm"], 0)
        best_checkpoint = copy.deepcopy(cycle_checkpoint(model, cfg, state, info))
        atomic_checkpoint(run / "best.pt", best_checkpoint)
        checkpoint.save(
            cycle_checkpoint(model, cfg, state, info), state, history, selected_checkpoint=best_checkpoint
        )
        if args.progress != "off":
            print(
                f"Validation epoch=0 EPE={state['best_epe_mm']:.6f} mm "
                f"best={state['best_epe_mm']:.6f} mm (epoch=0)",
                file=sys.stderr,
                flush=True,
            )
    observations = {}
    print(
        json.dumps(
            dict(
                started=True,
                variant=cfg["variant"],
                training_videos=len(train),
                updates_per_epoch=updates,
                validation_videos=len(validation),
                total_updates=steps,
                **{k: info[k] for k in ("parameters", "trainable_parameters")},
            )
        ),
        flush=True,
    )
    with TrainingProgress(
        steps,
        "Train",
        initial=state["global_step"],
        history=history,
        best=state["best_epe_mm"],
        best_at=state.get("best_epoch"),
        mode=args.progress,
        interval=args.progress_interval,
        epoch=f"{state['epoch'] + int(state['position'] < updates)}/{cfg['epochs']}",
        video=f"{state['position']}/{updates}",
        **(dict(parent_epochs=parent["parent_epochs"]) if parent else {}),
    ) as display:
        while state["global_step"] < steps and not state.get("stopped_early", False):
            if state["position"] == len(state["order"]):
                state["order"] = cycle_order(len(train), updates, rng)
                state["position"] = 0
            sample = train[state["order"][state["position"]]]
            if sample["id"] not in observations:
                observations[sample["id"]] = sample_observations(
                    sample, include_arc=cfg.get("wall_arc_weight", 0.0) > 0
                )
            began = time.monotonic()
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            result = sequence_update(
                model,
                sample,
                cfg,
                optimizer,
                loss_fn,
                device,
                observations[sample["id"]],
                update_index=parent.get("parent_updates", 0) + state["global_step"] + 1,
                teacher=teacher,
            )
            scheduler.step()
            state["training_seconds"] += time.monotonic() - began
            state["global_step"] += 1
            state["position"] += 1
            state["image_exposures"] += result["frames"]
            state["order_sha256"] = hashlib.sha256(
                bytes.fromhex(state["order_sha256"]) + sample["id"].encode()
            ).hexdigest()
            epoch_end = state["position"] == updates
            row = dict(
                global_step=state["global_step"],
                epoch=state["epoch"] + int(epoch_end),
                id=sample["id"],
                seconds=time.monotonic() - began,
                learning_rates=learning_rates,
                **result,
            )
            display.step(
                result["loss"]["total"],
                learning_rates,
                epoch=f"{state['epoch'] + 1}/{cfg['epochs']}",
                video=f"{state['position']}/{updates}",
            )
            if parent:
                row.update(
                    cumulative_updates=parent["parent_updates"] + state["global_step"],
                    learning_rates=learning_rates,
                )
            improved = False
            if epoch_end:
                state["epoch"] += 1
                if state["epoch"] % cfg["validation_interval"] == 0 or state["global_step"] == steps:
                    with display.paused():
                        evaluation = evaluate_sequence(
                            model,
                            validation,
                            cfg,
                            device,
                            progress_desc=f"Validation epoch={state['epoch']}",
                            **evaluation_progress,
                        )
                        (run / "validation").mkdir(exist_ok=True)
                        write_json(run / "validation" / f"epoch_{state['epoch']:03d}.json", evaluation)
                        score = evaluation["proposal"]["summary"]["full/midwall"]["epe_mm"]
                        row["validation_epe_mm"] = score
                        if schedule_mode == "validation_plateau":
                            row["convergence"] = scheduler.validate(score, state["epoch"])
                            state["stopped_early"] = row["convergence"]["stop"]
                        improved = state["best_epe_mm"] is None or score < state["best_epe_mm"]
                        if improved:
                            state["best_epe_mm"] = score
                            state["best_epoch"] = state["epoch"]
                        display.validation(
                            state["epoch"],
                            score,
                            state["best_epe_mm"],
                            state["best_epoch"],
                            improved=improved,
                            extra=f"stagnant={scheduler.stagnant_epochs}"
                            if schedule_mode == "validation_plateau"
                            else "",
                        )
            checkpoint.record(row, history, echo=args.progress == "off")
            if improved or epoch_end or state["global_step"] % cfg["checkpoint_interval"] == 0:
                saved = cycle_checkpoint(model, cfg, state, info)
                if improved:
                    best_checkpoint = copy.deepcopy(saved)
                    atomic_checkpoint(run / "best.pt", best_checkpoint)
                checkpoint.save(saved, state, history, selected_checkpoint=best_checkpoint)
        display.complete("validation_plateau" if state.get("stopped_early") else "maximum_epochs")
    export_cycle_model(run, model, validation, cfg, device, state, parent, evaluation_progress)
