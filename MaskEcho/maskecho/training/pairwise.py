"""按帧对训练运动原型，支持按遍历轮次或固定步数设置预算。"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from maskecho.data.datasets import ThreeMaskDataset
from maskecho.data.geometry_cache import (
    GeometryCache,
    prototype_samples,
    training_targets,
)
from maskecho.evaluation.pairwise import evaluate, validation_references
from maskecho.evaluation.preview import render_geometry_review, render_tracking
from maskecho.geometry.correction import GeometryCorrector
from maskecho.losses.motion import MotionLoss
from maskecho.models.matching import MotionProposal
from maskecho.training.checkpoints import atomic_checkpoint
from maskecho.training.optimization import (
    learning_rate_multiplier,
    setup_training,
)
from maskecho.training.pairwise_steps import (
    checkpoint_state,
    train_step_budget,
    train_update,
    training_totals,
)
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import TrainingProgress


def validate_pairwise_config(cfg):
    if (
        cfg.get("sequence_mode")
        or cfg.get("synthetic_correspondence_weight", 0.0) != 0
        or "synthetic_correspondence_mode" in cfg
        or "temporal_deformation_weight" in cfg
        or "temporal_deformation_mode" in cfg
        or cfg.get("endpoint_geometry_weight") is not None
    ):
        raise ValueError("Use cycle training with a sequence_mode config")
    if "max_steps" in cfg:
        maximum = cfg["max_steps"]
        if not isinstance(maximum, int) or not 0 <= cfg["warmup_steps"] < maximum:
            raise ValueError("Step training requires 0 <= warmup_steps < max_steps")
        for key in ("validation_steps", "milestone_steps"):
            values = cfg[key]
            if (
                values != sorted(set(values))
                or not values
                or values[-1] != maximum
                or any(not isinstance(s, int) or s <= 0 for s in values)
            ):
                raise ValueError(f"{key} must be sorted distinct positive updates ending at max_steps")
        if not set(cfg["milestone_steps"]) <= set(cfg["validation_steps"]):
            raise ValueError("Every budget milestone requires validation")
    train_correction = cfg.get("train_correction", False)
    selection_modes = cfg.get("selection_modes", ["proposal"])
    primary_mode = "safeguarded" if train_correction else "proposal"
    if (
        primary_mode not in selection_modes
        or len(set(selection_modes)) != len(selection_modes)
        or set(selection_modes) - {"proposal", "safeguarded"}
    ):
        raise ValueError("Selection modes must include the training deployment mode")
    data_seed, target_seed = cfg.get("data_seed", cfg["seed"]), cfg.get("target_seed", cfg["seed"])
    if (cfg["image_size"], cfg["grid_size"], cfg["micro_batch_size"], cfg["accumulation_steps"]) != (
        448,
        29,
        1,
        4,
    ):
        raise ValueError("This prototype uses 448 px, 29 controls, four sequential single-pair microbatches")
    return train_correction, primary_mode, selection_modes, data_seed, target_seed


def prepare_pairwise_data(cfg, args, device, data_seed, target_seed, primary_mode, selection_modes):
    root, run = ROOT / cfg["data_root"], ROOT / cfg["run_dir"]
    train, train_records = prototype_samples(root, "train", cfg["train_exams"], data_seed)
    validation, validation_records = prototype_samples(root, "validation", cfg["validation_exams"], data_seed)
    # 沿用上一轮固定六段，用于检查封口候选；只读取训练侧图像和三个 mask。
    review_ids = [
        s["id"]
        for s in json.loads(
            (ROOT / cfg.get("geometry_review", "runs/geometry_unet_seed0/review/selection.json")).read_text()
        )["samples"]
    ]
    review_dataset = ThreeMaskDataset(root, "validation")
    review_dataset.records = [r for r in review_dataset.records if r["id"] in review_ids]
    reviews = {s["id"]: s for s in (review_dataset[i] for i in range(len(review_dataset)))}
    review_samples = [reviews[key] for key in review_ids]
    all_samples = list({s["id"]: s for s in train + validation + review_samples}.values())
    info = provenance(cfg, source_files())
    info.update(
        backbone_sha256=sha256(ROOT / cfg["backbone_weights"]),
        geometry_sha256=sha256(ROOT / cfg["geometry_checkpoint"]),
        backbone_source_sha256={
            str(p.relative_to(ROOT)): sha256(p) for p in (ROOT / cfg["backbone_repo"]).rglob("*.py")
        },
        backbone_url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        data_fingerprint=json.loads((root / "manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root / "training" / f"{s['id']}.npz") for s in all_samples},
        train_records=train_records,
        validation_records=validation_records,
        supervision={
            s["id"]: dict(
                local_indices=s["mask_frame_indices"].tolist(),
                raw_indices=s["raw_frame_indices"][s["mask_frame_indices"]].tolist(),
            )
            for s in train + validation
        },
        geometry_pretraining=dict(videos=163, masks=489, checkpoint=cfg["geometry_checkpoint"]),
        validation_reference_use="仅验证 EPE 选模型与评估；不进入训练样本和损失",
        geometry_review_ids=review_ids,
        data_seed=data_seed,
        target_seed=target_seed,
        selection_modes=selection_modes,
        primary_mode=primary_mode,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    if args.resume:
        original = json.loads((run / "run.json").read_text())
        for key in (
            "config",
            "source_sha256",
            "data_fingerprint",
            "data_sha256",
            "geometry_sha256",
            "backbone_sha256",
            "backbone_source_sha256",
        ):
            if info[key] != original[key]:
                raise ValueError(f"Resume mismatch: {key}")
    else:
        run.mkdir(parents=True, exist_ok=False)
        save_run(run, info)
    cache = GeometryCache(cfg, root)
    cache.prepare(all_samples, device)
    geometries = {s["id"]: cache.load(s) for s in all_samples}
    render_geometry_review(review_samples, geometries, run)
    geometry_status = {}
    for sample in train + validation:
        for o in geometries[sample["id"]]:
            key = str(o["status"])
            geometry_status[key] = geometry_status.get(key, 0) + 1
    write_json(
        run / "geometry_cache.json",
        dict(
            fingerprint=cache.fingerprint,
            directory=str(cache.directory),
            status_counts=geometry_status,
            frames=sum(geometry_status.values()),
            mean_valid_boundary_fraction=float(
                np.mean([float(o["valid_fraction"]) for s in train + validation for o in geometries[s["id"]]])
            ),
        ),
    )
    # 首次构建缓存会实例化冻结 U-Net；运动初始化不得取决于缓存是否已有。
    torch.manual_seed(cfg["seed"])
    return train, validation, geometries, info, geometry_status


def export_pairwise_models(
    run,
    cfg,
    model,
    device,
    validation,
    geometries,
    info,
    data_seed,
    primary_mode,
    selection_modes,
    best_by_mode,
    evaluation_options,
):
    root = ROOT / cfg["data_root"]
    selections, evaluated_epochs = {}, {}
    for mode in [primary_mode] + [m for m in selection_modes if m != primary_mode]:
        checkpoint = run / ("best.pt" if mode == primary_mode else f"best_{mode}.pt")
        best = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if best["epoch"] in evaluated_epochs:
            entry = evaluated_epochs[best["epoch"]].copy()
        else:
            prediction_dir = run / ("predictions" if mode == primary_mode else f"predictions_{mode}")
            result_path = run / ("validation.json" if mode == primary_mode else f"validation_{mode}.json")
            model.load_trainable_state(best["model"])
            result = evaluate(
                model,
                validation,
                None,
                geometries,
                cfg,
                device,
                paired=True,
                output_dir=prediction_dir,
                safeguard=cfg.get("evaluate_safeguard", False),
                modes=("proposal", "safeguarded") if "safeguarded" in selection_modes else None,
                **evaluation_options,
            )
            result.update(
                best_epoch=best["epoch"],
                selection_mode=mode,
                checkpoint_sha256=sha256(checkpoint),
                geometry_sha256=info["geometry_sha256"],
                backbone_sha256=info["backbone_sha256"],
                peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2
                if device.type == "cuda"
                else None,
            )
            write_json(result_path, result)
            entry = dict(epoch=best["epoch"], result=result_path.name, predictions=prediction_dir.name)
            evaluated_epochs[best["epoch"]] = entry.copy()
        selections[mode] = dict(
            entry,
            checkpoint=checkpoint.name,
            checkpoint_sha256=sha256(checkpoint),
            selected_epe_mm=best_by_mode[mode],
        )
    if "selection_modes" in cfg:
        write_json(run / "selection.json", dict(primary_mode=primary_mode, modes=selections))
    if cfg["preview_videos"]:
        references = validation_references(root, [s["id"] for s in validation])
        comparisons = (
            {
                "直接输出": (run / "predictions", "proposal"),
                "带步长检查校正": (run / "predictions", "safeguarded"),
            }
            if "safeguarded" in selection_modes
            else None
        )
        render_tracking(
            validation, references, run / "predictions", run, data_seed, cfg["preview_videos"], comparisons
        )
    result = json.loads((run / "validation.json").read_text())
    print(
        json.dumps(
            dict(
                completed=True,
                best_epoch=result["best_epoch"],
                summary=result["summary"],
                solver_iteration_limits=result["solver_iteration_limits"],
                geometry_unavailable_frames=result["geometry_unavailable_frames"],
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


def run_pairwise(cfg, args):
    train_correction, primary_mode, selection_modes, data_seed, target_seed = validate_pairwise_config(cfg)
    device = setup_training(cfg, args)
    rng = np.random.default_rng(cfg["seed"])
    run = ROOT / cfg["run_dir"]
    train, validation, geometries, info, geometry_status = prepare_pairwise_data(
        cfg, args, device, data_seed, target_seed, primary_mode, selection_modes
    )
    model = MotionProposal(cfg).to(device)
    initial_digest = hashlib.sha256()
    full_digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad:
            content = name.encode() + value.detach().cpu().numpy().tobytes()
            full_digest.update(content)
            if not name.startswith("refinement."):
                initial_digest.update(content)
    if not args.resume:
        info["initial_shared_parameter_sha256"] = initial_digest.hexdigest()
        info["initial_trainable_parameter_sha256"] = full_digest.hexdigest()
        info["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        write_json(run / "run.json", info)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    corrector = (
        GeometryCorrector(**dict(cfg["correction"], step_safeguard=True)) if train_correction else None
    )
    lora, head = [], []
    for name, value in model.named_parameters():
        if value.requires_grad:
            (lora if name.startswith("backbone.") else head).append(value)
    optimizer = torch.optim.AdamW(
        [dict(params=lora, lr=cfg["lora_learning_rate"]), dict(params=head, lr=cfg["head_learning_rate"])],
        weight_decay=cfg["weight_decay"],
    )
    warmup = cfg["warmup_steps"] if "max_steps" in cfg else cfg["warmup_epochs"] * len(train)
    steps = cfg["max_steps"] if "max_steps" in cfg else cfg["epochs"] * len(train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, warmup, steps)
    )
    print(
        json.dumps(
            dict(
                training_videos=len(train),
                validation_videos=len(validation),
                trainable_parameters=sum(p.numel() for p in lora + head),
                geometry_status=geometry_status,
            )
        ),
        flush=True,
    )
    evaluation_options = dict(progress=args.progress, progress_interval=args.progress_interval)
    if "max_steps" in cfg:
        train_step_budget(
            model,
            train,
            validation,
            geometries,
            cfg,
            device,
            optimizer,
            scheduler,
            loss_fn,
            corrector,
            rng,
            info,
            run,
            args.resume,
            **evaluation_options,
        )
        return
    best_epe, start_epoch, history = float("inf"), 0, []
    best_by_mode = {mode: float("inf") for mode in selection_modes}
    if args.resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_trainable_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        rng.bit_generator.state = state["sample_rng"]
        start_epoch, best_epe = state["epoch"], state["best_epe_mm"]
        best_by_mode = state.get("best_by_mode", {"proposal": best_epe})
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        if len(history) != start_epoch:
            raise ValueError("History/checkpoint mismatch")
    selected_epoch = next(
        (
            r["epoch"]
            for r in history
            if "validation" in r and r["validation"][primary_mode]["epe_mm"] == best_epe
        ),
        None,
    )
    with TrainingProgress(
        steps,
        "Pairs",
        initial=start_epoch * len(train),
        history=history,
        primary=primary_mode,
        mode=args.progress,
        interval=args.progress_interval,
        best=best_epe,
        best_at=selected_epoch,
    ) as display:
        for epoch in range(start_epoch, cfg["epochs"]):
            began = time.monotonic()
            model.train()
            totals, matching_totals, solver_totals = training_totals()
            order_digest = hashlib.sha256()
            for position, sample_index in enumerate(rng.permutation(len(train)), 1):
                before = totals["total"]
                rates = [group["lr"] for group in optimizer.param_groups]
                sample = train[int(sample_index)]
                targets = training_targets(sample, epoch, target_seed)
                order_digest.update(json.dumps([sample["id"], targets]).encode())
                train_update(
                    model,
                    sample,
                    geometries[sample["id"]],
                    targets,
                    cfg,
                    device,
                    optimizer,
                    scheduler,
                    loss_fn,
                    corrector,
                    totals,
                    matching_totals,
                    solver_totals,
                )
                display.step(
                    totals["total"] - before,
                    rates,
                    epoch=f"{epoch + 1}/{cfg['epochs']}",
                    video=f"{position}/{len(train)}",
                )
            row = dict(
                epoch=epoch + 1,
                **{k: v / len(train) for k, v in totals.items()},
                lora_lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[1]["lr"],
                training_seconds=time.monotonic() - began,
                sample_order_sha256=order_digest.hexdigest(),
            )
            if corrector is not None:
                row["solver"] = solver_totals
            if model.head_type == "local_refine":
                row["matching"] = matching_totals
            improved_modes = []
            if (epoch + 1) % cfg["validation_interval"] == 0 or epoch + 1 == cfg["epochs"]:
                with display.paused():
                    validation_result = evaluate(
                        model,
                        validation,
                        None,
                        geometries,
                        cfg,
                        device,
                        modes=("proposal", "safeguarded") if "safeguarded" in selection_modes else None,
                        **evaluation_options,
                    )
                    row["validation"] = validation_result["summary"]
                    for mode in selection_modes:
                        epe = row["validation"][mode]["epe_mm"]
                        if epe < best_by_mode[mode]:
                            improved_modes.append(mode)
                            best_by_mode[mode] = epe
                    best_epe = best_by_mode[primary_mode]
                    if primary_mode in improved_modes:
                        selected_epoch = epoch + 1
                    display.validation(
                        epoch + 1,
                        row["validation"][primary_mode]["epe_mm"],
                        best_epe,
                        selected_epoch,
                        improved=primary_mode in improved_modes,
                    )
            history.append(row)
            with (run / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            state = checkpoint_state(model, cfg, epoch + 1, info, best_epe)
            state.update(selection_mode=primary_mode, best_by_mode=best_by_mode.copy())
            for mode in improved_modes:
                if "selection_modes" in cfg:
                    torch.save(
                        dict(state, selection_mode=mode, best_epe_mm=best_by_mode[mode]),
                        run / f"best_{mode}.pt",
                    )
            if primary_mode in improved_modes:
                torch.save(state, run / "best.pt")
            state.update(
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                sample_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            )
            atomic_checkpoint(run / "last.pt", state)
            if args.progress == "off":
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    export_pairwise_models(
        run,
        cfg,
        model,
        device,
        validation,
        geometries,
        info,
        data_seed,
        primary_mode,
        selection_modes,
        best_by_mode,
        evaluation_options,
    )
