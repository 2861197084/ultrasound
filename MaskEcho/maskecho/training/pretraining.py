"""CAMUS 区域预训练与纯图像合成运动预训练，按更新步调度与恢复。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time

import numpy as np
import torch

from maskecho.data.datasets import SparseMaskDataset, load_echo_manifest
from maskecho.data.multisource.appearance import AppearanceDataset
from maskecho.data.multisource.dataset import CamusMaskDataset
from maskecho.evaluation.cycle import evaluate_sequence
from maskecho.geometry.observations import sample_observations
from maskecho.losses.correspondence import image_motion_loss
from maskecho.losses.motion import MotionLoss
from maskecho.models.matching import MotionProposal
from maskecho.training.checkpoints import TrainingCheckpoint, atomic_checkpoint, open_training_run
from maskecho.training.optimization import (
    motion_optimizer,
    motion_schedule,
    setup_training,
)
from maskecho.training.sampling import (
    SourceQuotaSampler,
    next_pretraining_index,
    source_sampling,
)
from maskecho.training.settings import configure_pretraining
from maskecho.training.step import sequence_update
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import TrainingProgress


def pretraining_data(cfg, device, rng, *, progress="off", progress_interval=30.0):
    """按来源设定抽样概率。核验清单、图像指纹及验证队列隔离后才构造模型。"""
    steps = cfg["max_steps"]
    validation_driven = cfg["selection_mode"] == "validation_best"
    require_full_coverage = cfg.get("require_full_coverage", False)
    root = ROOT / cfg["data_root"]
    image_only = "image_source" in cfg
    if image_only:
        train = AppearanceDataset(
            root,
            ROOT / cfg["heldout_data_root"],
            source=cfg["image_source"],
            count=cfg["image_videos"],
            seed=cfg.get("data_seed", cfg["seed"]),
            workers=cfg["cpu_threads"],
            progress=progress,
            progress_interval=progress_interval,
        )
        if steps < len(train):
            raise ValueError("Image pretraining budget cannot cover the selected videos")
        files, manifest_sha256 = train.training_file_sha256, train.manifest_sha256
    else:
        train = CamusMaskDataset(root, split="train", sources=cfg.get("sources"))
        files = {record["id"]: sha256(root / record["training_file"]) for record in train.records}
        if any(files[record["id"]] != record["sha256"] for record in train.records):
            raise ValueError("A pretraining file does not match the frozen manifest SHA256")
        manifest_sha256 = sha256(root / "manifest.json")
    sources, groups, probabilities = source_sampling(train.records)
    sampling_mode = cfg.get("sampling_mode", "with_replacement")
    if sampling_mode not in ("with_replacement", "source_quota_permutation"):
        raise ValueError("Unknown pretraining sampling mode")
    sampler = (
        SourceQuotaSampler(train.records, steps, rng) if sampling_mode == "source_quota_permutation" else None
    )
    if require_full_coverage and sampler is None:
        raise ValueError("Full-coverage selection requires source quota permutation sampling")
    if sampler is not None:
        sources, probabilities = sampler.sources, sampler.probabilities
    manifest = train.manifest
    declared = set(manifest["sources"])
    selected = declared if cfg.get("sources") is None else set(cfg["sources"])
    if (
        declared != {row["dataset_id"] for row in manifest["records"]}
        or not selected <= declared
        or selected != set(sources)
    ):
        raise ValueError("Manifest source declarations and selected training sources do not match")
    audit = manifest.get("image_audit", {})
    heldout = load_echo_manifest(ROOT / cfg["heldout_data_root"])
    heldout_count = sum(r["split"] in ("validation", "test") for r in heldout["records"])
    if (
        audit.get("passed") is not True
        or audit.get("cache_records_checked") != len(manifest["records"])
        or not heldout_count
        or audit.get("echoxflow_heldout_records") != heldout_count
        or audit.get("matches") != []
        or audit.get("echoxflow_manifest_fingerprint") != heldout["fingerprint"]
    ):
        raise ValueError("Pretraining data have not passed the current EchoXFlow isolation audit")
    info = provenance(cfg, source_files())
    info.update(
        data_fingerprint=manifest["fingerprint"],
        audited_target_fingerprint=heldout["fingerprint"],
        manifest_sha256=manifest_sha256,
        image_audit=audit,
        training_file_sha256=files,
        train_records=train.records,
        backbone_sha256=sha256(ROOT / cfg["backbone_weights"]),
        backbone_source_sha256={
            str(path.relative_to(ROOT)): sha256(path) for path in (ROOT / cfg["backbone_repo"]).rglob("*.py")
        },
        source_sampling={
            source: dict(
                eligible_samples=len(groups[source]),
                probability=float(probability),
                **(
                    dict(eligible_groups=len(sampler.groups[source]), updates=sampler.quotas[source])
                    if sampler
                    else {}
                ),
            )
            for source, probability in zip(sources, probabilities)
        },
        source_sampling_rule=(
            "sqrt(unique_source_groups); largest_remainder_quotas; shuffled_no_replacement_cycles; alternate_variants"
            if sampler
            else "sqrt(eligible_source_count); uniform_with_replacement_within_source"
        ),
        reference_use=(
            "训练梯度不读取点轨迹；仅EchoXFlow验证轨迹用于降学习率、早停和选模"
            if validation_driven
            else "不读取任何真实点轨迹；固定更新预算选择last，无验证选模"
        ),
        label_budget=(
            "每段训练视频固定一张真实底图，不读标注；监督只来自程序生成的二维形变"
            if image_only
            else "CAMUS 官方训练集每个合格病例仅用两张人工心肌标注，帧号见冻结清单"
        ),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    validation = None
    if validation_driven:
        validation_root = ROOT / cfg["validation_data_root"]
        validation = SparseMaskDataset(validation_root, "validation")
        validation_manifest = load_echo_manifest(validation_root)
        if (
            not len(validation)
            or validation.schema != 2
            or validation_manifest["fingerprint"] != heldout["fingerprint"]
        ):
            raise ValueError("Pretraining validation must use the audited full-cycle target cohort")
        info["validation"] = dict(
            data_fingerprint=validation_manifest["fingerprint"],
            manifest_sha256=sha256(validation_root / "manifest.json"),
            records=validation.records,
            training_file_sha256={
                r["id"]: sha256(validation_root / r["training_file"]) for r in validation.records
            },
            reference_file_sha256={
                r["id"]: sha256(validation_root / "evaluation" / f"{r['id']}.npz") for r in validation.records
            },
        )
    return train, validation, sampler, sources, groups, probabilities, info


def image_update(model, sample, cfg, optimizer, device, update_index):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, stats = image_motion_loss(model, sample, cfg, device, update_index)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite image motion loss: {sample['id']}")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return dict(
        loss=dict(total=float(loss.detach())),
        gradient_norm=float(norm),
        frames=cfg["image_motion"]["frames"],
        image_motion=stats,
    )


def restore_pretraining(checkpoint, run, sampler, validation_driven):
    saved = checkpoint.restore()
    best_checkpoint = None
    if sampler is not None:
        sampler.load_state_dict(saved["sampling_state"])
    state, history = saved["progress"], saved["history"]
    if validation_driven:
        state.setdefault("scheduling_checks", state["validation_checks"])
        best_checkpoint = saved["selected_checkpoint"]
        if best_checkpoint is None:
            if (
                state["best_step"] is not None
                or state["best_epe_mm"] is not None
                or state.get("selection_eligible", False)
            ):
                raise ValueError("Missing selected checkpoint after selection eligibility")
            # 原子 last.pt 是恢复依据；清除尚未提交到 last.pt 的较晚 best.pt。
            (run / "best.pt").unlink(missing_ok=True)
        else:
            if best_checkpoint["global_step"] != state["best_step"]:
                raise ValueError("Selected checkpoint does not match pretraining progress")
            atomic_checkpoint(run / "best.pt", best_checkpoint)
    if sum(state["source_draws"].values()) != state["global_step"]:
        raise ValueError("Pretraining scheduler/sampler progress does not match checkpoint")
    if sampler is not None and sampler.state["position"] != state["global_step"]:
        raise ValueError("Source quota cursor does not match checkpoint")
    checkpoint.restore_history(history)
    return state, history, best_checkpoint


def run_pretraining(cfg, args):
    cfg = configure_pretraining(cfg, args)
    validation_driven = cfg["selection_mode"] == "validation_best"
    require_full_coverage = cfg.get("require_full_coverage", False)
    steps, warmup = cfg["max_steps"], cfg["warmup_steps"]
    if validation_driven:
        interval, minimum = cfg["validation_interval_steps"], cfg["min_steps"]
        scheduling_interval = cfg.get("scheduling_interval_steps", interval)
        selection_minimum = cfg.get("selection_min_steps", minimum if require_full_coverage else 0)
    device = setup_training(cfg, args)
    run = ROOT / cfg["run_dir"]
    rng = np.random.default_rng(cfg.get("data_seed", cfg["seed"]))
    train, validation, sampler, sources, groups, probabilities, info = pretraining_data(
        cfg, device, rng, progress=args.progress, progress_interval=args.progress_interval
    )
    model = MotionProposal(cfg).to(device)
    initial = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            initial.update(name.encode() + parameter.detach().cpu().numpy().tobytes())
    info.update(
        initial_parameter_sha256=initial.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    open_training_run(run, info, args.resume)
    optimizer = motion_optimizer(model, cfg)
    scheduler = motion_schedule(optimizer, cfg, steps, warmup)
    image_only = "image_source" in cfg
    loss_fn = None if image_only else MotionLoss(cfg["loss"]).to(device)
    state = dict(
        global_step=0,
        source_draws={source: 0 for source in sources},
        image_exposures=0,
        order_sha256=hashlib.sha256(b"").hexdigest(),
        training_seconds=0.0,
        peak_allocated_mib=0.0 if device.type == "cuda" else None,
    )
    if validation_driven:
        state.update(
            best_epe_mm=None, best_step=None, validation_checks=0, scheduling_checks=0, stopped_early=False
        )
    history, best_checkpoint = [], None
    checkpoint = TrainingCheckpoint(run, model, optimizer, scheduler, rng, device)
    if args.resume:
        state, history, best_checkpoint = restore_pretraining(checkpoint, run, sampler, validation_driven)

    def model_checkpoint():
        return dict(
            model=model.trainable_state(),
            config=cfg,
            global_step=state["global_step"],
            backbone_sha256=info["backbone_sha256"],
            data_fingerprint=info["data_fingerprint"],
            audited_target_fingerprint=info["audited_target_fingerprint"],
            **(dict(data_coverage=sampler.coverage()) if require_full_coverage else {}),
        )

    def save_last():
        extra = {"sampling_state": sampler.state_dict() if sampler is not None else None}
        if validation_driven:
            extra["selected_checkpoint"] = best_checkpoint
        checkpoint.save(model_checkpoint(), state, history, **extra)

    def validate():

        nonlocal best_checkpoint
        result = evaluate_sequence(
            model,
            validation,
            cfg,
            device,
            progress=args.progress,
            progress_interval=args.progress_interval,
            progress_desc=f"Validation step {state['global_step']}",
        )
        (run / "validation").mkdir(exist_ok=True)
        score = result["proposal"]["summary"]["full/midwall"]["epe_mm"]
        if not math.isfinite(score):
            raise FloatingPointError("Validation EPE must be finite")
        state["validation_checks"] += int(state["global_step"] > 0)
        scheduling_due = state["global_step"] % scheduling_interval == 0 or (
            scheduling_interval == interval and state["global_step"] == steps
        )
        convergence = None
        if scheduling_due:
            state["scheduling_checks"] += int(state["global_step"] > 0)
            convergence = scheduler.validate(score, state["scheduling_checks"])
        eligible = state["global_step"] >= selection_minimum and (
            not require_full_coverage or sampler.coverage()["complete"]
        )
        state["selection_eligible"] = eligible
        state["stopped_early"] = (
            eligible and state["global_step"] >= minimum and scheduling_due and convergence["stop"]
        )
        if eligible and (state["best_epe_mm"] is None or score < state["best_epe_mm"]):
            state.update(best_epe_mm=score, best_step=state["global_step"])
            best_checkpoint = copy.deepcopy(dict(**model_checkpoint(), best_epe_mm=score))
            atomic_checkpoint(run / "best.pt", best_checkpoint)
        if require_full_coverage:
            result.update(selection_eligible=eligible, data_coverage=sampler.coverage())
        result.update(scheduling_check=scheduling_due, scheduling_checks=state["scheduling_checks"])
        write_json(run / "validation" / f"step_{state['global_step']:06d}.json", result)
        return dict(
            validation_epe_mm=score,
            convergence=convergence,
            selection_eligible=eligible,
            scheduling_check=scheduling_due,
            scheduling_checks=state["scheduling_checks"],
        )

    if validation_driven and not args.resume:
        initial_validation = validate()
        save_last()
        print(json.dumps(dict(initial_validation=initial_validation)), flush=True)
    print(
        json.dumps(
            dict(
                started=True,
                total_updates=steps,
                training_videos=len(train),
                source_sampling=info["source_sampling"],
                parameters=info["parameters"],
                trainable_parameters=info["trainable_parameters"],
            )
        ),
        flush=True,
    )
    with TrainingProgress(
        steps,
        "Pretrain",
        initial=state["global_step"],
        history=history,
        index="step",
        best=state.get("best_epe_mm"),
        best_at=state.get("best_step"),
        mode=args.progress,
        interval=args.progress_interval,
    ) as display:
        while state["global_step"] < steps and not state.get("stopped_early", False):
            source, index = (
                sampler.next()
                if sampler is not None
                else next_pretraining_index(sources, groups, probabilities, rng)
            )
            sample = train[index]
            began = time.monotonic()
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            update_index = state["global_step"] + 1
            if image_only:
                result = image_update(model, sample, cfg, optimizer, device, update_index)
            else:
                result = sequence_update(
                    model,
                    sample,
                    cfg,
                    optimizer,
                    loss_fn,
                    device,
                    sample_observations(sample),
                    update_index=update_index,
                )
            scheduler.step()
            elapsed = time.monotonic() - began
            state["global_step"] += 1
            state["source_draws"][source] += 1
            state["image_exposures"] += result["frames"]
            state["training_seconds"] += elapsed
            if device.type == "cuda":
                state["peak_allocated_mib"] = max(
                    state["peak_allocated_mib"], torch.cuda.max_memory_allocated(device) / 1024**2
                )
            state["order_sha256"] = hashlib.sha256(
                bytes.fromhex(state["order_sha256"]) + sample["id"].encode()
            ).hexdigest()
            row = dict(
                global_step=state["global_step"],
                dataset_id=source,
                id=sample["id"],
                seconds=elapsed,
                learning_rates=learning_rates,
                annotations=0 if image_only else len(sample["mask_frame_indices"]),
                sampling_group=train.records[index].get("sampling_group", sample["id"]),
                **result,
            )
            if image_only:
                display.fields["synthetic_EPE"] = f"{result['image_motion']['synthetic_epe_px']:.2f}px"
            display.step(result["loss"]["total"], learning_rates, source=source)
            validation_due = validation_driven and (
                state["global_step"] % interval == 0 or state["global_step"] == steps
            )
            if validation_due:
                with display.paused():
                    row.update(validate())
                    display.validation(
                        state["global_step"],
                        row["validation_epe_mm"],
                        state["best_epe_mm"],
                        state["best_step"],
                        improved=state["best_step"] == state["global_step"],
                        eligible=row["selection_eligible"],
                        extra=f"stagnant={scheduler.stagnant_epochs}",
                    )
            checkpoint.record(row, history, echo=args.progress == "off")
            if (
                validation_due
                or state["global_step"] % cfg["checkpoint_interval"] == 0
                or state["global_step"] == steps
            ):
                save_last()
        stop_reason = "validation_plateau" if state.get("stopped_early") else "maximum_steps"
        display.complete(stop_reason)
    selected = "best.pt" if validation_driven else "final.pt"
    if validation_driven and best_checkpoint is None:
        raise RuntimeError("Pretraining budget ended without a checkpoint eligible for selection")
    if not validation_driven:
        atomic_checkpoint(run / selected, model_checkpoint())
    selection = dict(
        completed=True,
        selection=cfg["selection_mode"],
        checkpoint=selected,
        checkpoint_sha256=sha256(run / selected),
        stop_reason=stop_reason,
        maximum_updates=steps,
        updates=state["global_step"],
        source_draws=state["source_draws"],
        sample_order_sha256=state["order_sha256"],
        image_exposures=state["image_exposures"],
        training_seconds=state["training_seconds"],
        peak_allocated_mib=state["peak_allocated_mib"],
        unique_video_records=len({row["id"] for row in history}),
        unique_sampling_groups=len({(row["dataset_id"], row["sampling_group"]) for row in history}),
        annotation_exposures=sum(row["annotations"] for row in history),
    )
    if image_only:
        if selection["unique_video_records"] != len(train) or not sampler.coverage()["complete"]:
            raise ValueError("Image pretraining ended with incomplete video coverage")
        selection.update(
            real_image_exposures=state["global_step"],
            generated_image_exposures=state["image_exposures"] - state["global_step"],
            data_coverage=sampler.coverage(),
        )
    if validation_driven:
        used = history[: state["best_step"]]
        selection.update(
            best_step=state["best_step"],
            best_epe_mm=state["best_epe_mm"],
            validation_file=f"validation/step_{state['best_step']:06d}.json",
            selected_exposure=dict(
                updates=state["best_step"],
                unique_video_records=len({row["id"] for row in used}),
                unique_sampling_groups=len({(row["dataset_id"], row["sampling_group"]) for row in used}),
                annotation_exposures=sum(row["annotations"] for row in used),
                image_exposures=sum(row["frames"] for row in used),
                source_draws={source: sum(row["dataset_id"] == source for row in used) for source in sources},
            ),
        )
    if require_full_coverage:
        selection.update(
            data_coverage=sampler.coverage(), selected_data_coverage=best_checkpoint["data_coverage"]
        )
    write_json(run / "selection.json", selection)
    print(json.dumps(selection), flush=True)
