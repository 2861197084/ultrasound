from __future__ import annotations

import csv
import hashlib
from collections import deque
from itertools import islice
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .model import objective, teacher_targets
from . import runtime
from .runtime import atomic_json, event, guard_disk, save_best, save_training_state, status
from .recovery import capture_rng, restore_rng


def fixed_validation_subset(dataset, name, strict=False):
    valid, excluded = [], []
    for index in range(len(dataset)):
        try:
            sample = dataset[index]
            if all(torch.isfinite(v).all() for v in sample.values() if isinstance(v, torch.Tensor)):
                valid.append(index)
            else:
                if strict:
                    raise ValueError(f"Nonfinite validation pair: {index}")
                excluded.append(dict(index=index, reason="nonfinite_pair"))
        except (ValueError, RuntimeError) as error:
            if strict:
                raise
            excluded.append(dict(index=index, reason=str(error)))
    if not valid:
        raise RuntimeError("No valid independent validation pairs")
    atomic_json(runtime.RUN / name / "validation_selection.json", dict(indices=valid, exclusions=excluded,
                policy="Fixed seed and fixed pairs; exclusions determined before optimization"))
    return Subset(dataset, valid)


def loader(dataset, cfg, batch_size, workers=None):
    count = cfg["loader_workers"] if workers is None else workers
    options = dict(batch_size=batch_size, num_workers=count, shuffle=False, pin_memory=True)
    if cfg.get("early_stopping"):
        # Worker creation must not consume the dropout RNG on exact recovery.
        options["generator"] = torch.Generator().manual_seed(cfg["seed"])
    if count:
        options.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1)
    return DataLoader(dataset, **options)


def gpu_batch(batch, begin=0, end=None):
    return {key: value[begin:end].to("cuda:0", non_blocking=True) for key, value in batch.items()
            if isinstance(value, torch.Tensor)}


@torch.no_grad()
def validate(model, teacher, val_loader):
    model.eval()
    totals, count = {}, 0
    for batch in val_loader:
        n = batch["image0"].shape[0]
        _, values = objective(model, teacher, gpu_batch(batch))
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value) * n
        count += n
    result = {key: value / count for key, value in totals.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise RuntimeError("Nonfinite validation objective")
    model.train()
    return result


def accumulated_step(model, teacher, optimizer, batch, micro_batch):
    total_size = len(batch["image0"])
    if total_size < 1 or micro_batch < 1:
        raise ValueError("Batch sizes must be positive")
    # Transfer each tensor once; only the student activations are micro-batched.
    full_batch = gpu_batch(batch)
    while True:
        optimizer.zero_grad(set_to_none=True)
        sums = {}
        prepared_targets = []
        try:
            for begin in range(0, total_size, micro_batch):
                end = min(total_size, begin + micro_batch)
                part = {key: value[begin:end] for key, value in full_batch.items()}
                prepared_targets.append(teacher_targets(teacher, part, model.config))
            valid_count = torch.stack([target[1].sum() for target in prepared_targets]).sum().clamp_min(1)
            for begin in range(0, total_size, micro_batch):
                end = min(total_size, begin + micro_batch)
                weight = (end - begin) / total_size
                part = {key: value[begin:end] for key, value in full_batch.items()}
                # After multiplication by weight, every valid LSC group has the
                # same denominator across the whole effective batch. MLC/MBC
                # retain their ordinary per-sample mean weighting.
                loss, values = objective(model, teacher, part,
                                         targets=prepared_targets[begin // micro_batch],
                                         lsc_denominator=valid_count * weight)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training objective")
                (loss * weight).backward()
                for key, value in values.items():
                    sums[key] = sums.get(key, 0) + value * weight
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
                raise RuntimeError("Missing or nonfinite gradients")
            optimizer.step()
            return {key: float(value) for key, value in sums.items()}, micro_batch
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            if micro_batch == 1 or model.config.get("allow_micro_batch_fallback") is False:
                raise
            micro_batch = 1
            loss = values = None
            sums.clear()
            prepared_targets.clear()
            torch.cuda.empty_cache()
            event("micro_batch_reduced", new_micro_batch=1, accumulation=total_size)


class PlateauStopping:
    """One learning-rate reduction followed by validation-based early stopping."""
    def __init__(self, cfg, state=None):
        self.cfg = cfg["early_stopping"]
        self.latest_decay_step = cfg["decay_step"]
        self.state = dict(significant_best=None, bad_validations=0, decay_step=None)
        if state is not None:
            self.state.update(state)

    def observe(self, step, score):
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite early-stopping metric")
        state, cfg = self.state, self.cfg
        if state["significant_best"] is None or state["significant_best"] - score >= cfg["min_delta_mm"] - 1e-12:
            state.update(significant_best=score, bad_validations=0)
        else:
            state["bad_validations"] += 1
        if state["decay_step"] is None:
            if step <= cfg["min_steps"] and step < self.latest_decay_step:
                state["bad_validations"] = 0
                return None
            if step >= self.latest_decay_step or state["bad_validations"] >= cfg["patience"]:
                state.update(decay_step=step, bad_validations=0)
                return "reduce_lr"
        elif step - state["decay_step"] >= cfg["min_steps_after_decay"] and state["bad_validations"] >= cfg["patience"]:
            return "early_stopping"
        return None


def train(model, teacher, train_data, validation_data, cfg, name, steps, validation_every, provenance,
          recovery=None, point_validation=None, resume_state=None):
    out = runtime.RUN / name
    out.mkdir(parents=True, exist_ok=True)
    adaptive = bool(cfg.get("early_stopping"))
    if adaptive and point_validation is None:
        raise ValueError("Early stopping requires independent point validation")
    if adaptive and recovery and resume_state is None:
        raise ValueError("Early-stopping runs require --resume-last, not --resume-best")
    model.train()
    teacher.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    start_step = recovery["restored_step"] if recovery else 0
    completed_resume = bool(resume_state and resume_state["stop_reason"])
    if not 0 <= start_step <= steps or (start_step == steps and not completed_resume):
        raise ValueError("Invalid training start step")
    elapsed_before = recovery["lineage_seconds_before_resume"] if recovery else 0
    initial_lr = cfg["learning_rate"] * (cfg["decay_factor"] if not adaptive and start_step >= cfg["decay_step"] else 1)
    optimizer = torch.optim.AdamW(parameters, lr=initial_lr, weight_decay=cfg["weight_decay"])
    milestone = cfg["decay_step"] - start_step
    scheduler = None if adaptive else torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[milestone] if milestone > 0 else [], gamma=cfg["decay_factor"])
    controller = PlateauStopping(cfg, resume_state["controller"] if resume_state else None) if adaptive else None
    records = getattr(train_data, "records", [])
    access = {record["id"]: [0] * record["frames"] for record in records} if cfg.get("cycle_mask_policy") == "all_available" else {}
    sample_digest = "0" * 64
    training_seconds = validation_seconds = 0.0
    training_wall_before = 0.0
    early_losses, recent_losses = [], deque(maxlen=20)
    previous_peak = 0.0
    best_path = out / "best.pt"
    if resume_state:
        model.load_adapter(resume_state["adapter"])
        optimizer.load_state_dict(resume_state["optimizer"])
        access = resume_state["mask_access_counts"]
        sample_digest = resume_state["sample_order_sha256"]
        training_seconds = resume_state["timing"]["update_seconds"]
        validation_seconds = resume_state["timing"]["validation_seconds"]
        training_wall_before = resume_state["timing"]["training_wall_seconds"]
        previous_peak = resume_state["peak_allocated_gib"]
        early_losses = resume_state["early_losses"]
        recent_losses.extend(resume_state["recent_losses"])
        # A crash between best and last commits must not retain a future best.
        save_training_state(best_path, resume_state["best_checkpoint"], cfg)
    if recovery:
        train_data = Subset(train_data, range(start_step * cfg["effective_batch"], steps * cfg["effective_batch"]))
    data_loader = loader(train_data, cfg, cfg["effective_batch"])
    val_loader = loader(validation_data, cfg, cfg["micro_batch"]) if validation_data is not None else None
    selection_key = "point_epe_mm" if point_validation is not None else "total"
    best_score = resume_state["best_score"] if resume_state else (recovery["checkpoint_validation"][selection_key] if recovery else math.inf)
    best_step = resume_state["best_step"] if resume_state else (start_step if recovery else None)
    micro_batch = cfg["micro_batch"]
    if resume_state:
        restore_rng(resume_state["rng"])
    started = time.monotonic()
    segment_validation_seconds = 0.0
    if cfg.get("cycle_protocol"):
        torch.cuda.reset_peak_memory_stats()
    baseline_b = next(p for key, p in model.named_parameters() if key.endswith(".b")).detach().clone()
    csv_path = out / "training.csv"
    stop_reason = resume_state["stop_reason"] if completed_resume else None
    step = start_step
    progress = tqdm(total=steps, initial=start_step, desc="M2P train", unit="update", dynamic_ncols=True,
                    mininterval=1, disable=cfg.get("progress", "log") != "bar")
    try:
        with csv_path.open("a" if recovery else "w", newline="", buffering=1) as handle:
            writer = None
            batches = () if completed_resume else islice(data_loader, steps - start_step)
            for step, batch in enumerate(batches, start=start_step + 1):
                before = time.monotonic()
                metrics, micro_batch = accumulated_step(model, teacher, optimizer, batch, micro_batch)
                update_seconds = time.monotonic() - before
                training_seconds += update_seconds
                if scheduler is not None:
                    scheduler.step()
                if access:
                    for record_id, indices in zip(batch["record_id"], batch["pair_frame_indices"].tolist()):
                        for index in indices:
                            access[record_id][index] += 1
                        sample_digest = hashlib.sha256(bytes.fromhex(sample_digest) +
                            json.dumps([record_id, indices], separators=(",", ":")).encode()).hexdigest()
                row = dict(step=step, seconds=elapsed_before + time.monotonic() - started, step_seconds=update_seconds,
                           lr=optimizer.param_groups[0]["lr"], micro_batch=micro_batch, **metrics)
                if cfg.get("cycle_protocol"):
                    row.update(training_image_access=step*cfg["effective_batch"]*2,
                               peak_allocated_gib=max(previous_peak, torch.cuda.max_memory_allocated()/2**30))
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if not recovery:
                        writer.writeheader()
                writer.writerow(row)
                progress.update(1)
                progress.set_postfix(loss=f"{metrics['total']:.4f}", best="--" if best_step is None else f"{best_score:.4f}", refresh=False)
                if step <= start_step + 10 or step % cfg["log_every"] == 0 or step == steps:
                    event("training", experiment=name, **row)
                    status("training", experiment=name, step=step, total_steps=steps,
                           **({"recovery": recovery} if recovery else {}), **{k: v for k, v in row.items() if k != "step"})
                    guard_disk(cfg)
                if len(early_losses) < 20:
                    early_losses.append(metrics["total"])
                recent_losses.append(metrics["total"])
                if val_loader and (step % validation_every == 0 or step == steps):
                    before_validation = time.monotonic()
                    validation = validate(model, teacher, val_loader)
                    if point_validation is not None:
                        validation["point_epe_mm"] = point_validation()
                    elapsed_validation = time.monotonic() - before_validation
                    validation_seconds += elapsed_validation
                    segment_validation_seconds += elapsed_validation
                    with (out / "validation.jsonl").open("a") as f:
                        f.write(json.dumps(dict(step=step, **validation)) + "\n")
                    event("validation", experiment=name, step=step, validation_seconds=elapsed_validation, **validation)
                    if validation[selection_key] < best_score:
                        save_best(model, best_path, cfg, step, validation, provenance)
                        best_score, best_step = validation[selection_key], step
                    if controller:
                        action = controller.observe(step, validation[selection_key])
                        if action == "reduce_lr":
                            for group in optimizer.param_groups:
                                group["lr"] = cfg["learning_rate"] * cfg["decay_factor"]
                            event("learning_rate_reduced", step=step, lr=optimizer.param_groups[0]["lr"])
                        elif action == "early_stopping":
                            stop_reason = action
                        if step == steps:
                            stop_reason = stop_reason or "maximum_updates"
                        timing = dict(wall_seconds=elapsed_before + time.monotonic() - started,
                                      update_seconds=training_seconds, validation_seconds=validation_seconds,
                                      training_wall_seconds=training_wall_before + time.monotonic() - started - segment_validation_seconds)
                        save_training_state(out / "last.pt", dict(format="m2p-training-v1", adapter=model.adapter_state(),
                            optimizer=optimizer.state_dict(), controller=controller.state, rng=capture_rng(),
                            step=step, config=cfg, validation=validation, provenance=provenance,
                            best_score=best_score, best_step=best_step,
                            best_checkpoint=torch.load(best_path, map_location="cpu", weights_only=True),
                            mask_access_counts=access, sample_order_sha256=sample_digest, timing=timing,
                            early_losses=early_losses, recent_losses=list(recent_losses), stop_reason=stop_reason,
                            peak_allocated_gib=max(previous_peak, torch.cuda.max_memory_allocated()/2**30) if cfg.get("cycle_protocol") else 0), cfg)
                        event("last_saved", step=step, best_step=best_step, controller=controller.state, stop_reason=stop_reason)
                    if stop_reason:
                        break
    finally:
        progress.close()
    if step < steps and stop_reason is None:
        raise RuntimeError(f"Training loader exhausted before requested updates: {step}/{steps}")
    stop_reason = stop_reason or "maximum_updates"
    delta = float((next(p for key, p in model.named_parameters() if key.endswith(".b")).detach() - baseline_b).abs().max())
    if delta <= 0 and step > start_step:
        raise RuntimeError("LoRA parameters did not update")
    segment_seconds = time.monotonic() - started
    result = dict(experiment=name, steps=step, maximum_steps=steps, stop_reason=stop_reason,
                  seconds=segment_seconds + (recovery["previous_compute_seconds"] if recovery else 0), micro_batch=micro_batch,
                  trainable_parameters=sum(p.numel() for p in parameters), max_lora_b_change=delta,
                  best_validation=None if not math.isfinite(best_score) else best_score, best_step=best_step, selection_metric=selection_key,
                  early_mean_loss=float(np.mean(early_losses)), late_mean_loss=float(np.mean(recent_losses)),
                  estimated_150k_hours=segment_seconds / max(1, step-start_step) * 150000 / 3600)
    if cfg.get("cycle_protocol"):
        result.update(total_parameters=sum(p.numel() for p in model.parameters()),
            training_image_access=step*cfg["effective_batch"]*2,
            student_and_teacher_encoder_frames=step*cfg["effective_batch"]*4,
            peak_allocated_gib=max(previous_peak, torch.cuda.max_memory_allocated()/2**30),
            timing_scope="training and scheduled validation; excludes data preparation")
    if adaptive:
        result.update(training_update_seconds=training_seconds, validation_seconds=validation_seconds,
                      training_wall_seconds=training_wall_before + segment_seconds - segment_validation_seconds,
                      controller=controller.state, sample_order_sha256=sample_digest,
                      available_training_masks=sum(len(r["train_indices"]) for r in records),
                      visited_training_masks=sum(sum(count > 0 for count in row) for row in access.values()),
                      mask_exposures=sum(sum(row) for row in access.values()))
        atomic_json(out / "mask_access_counts.json", access)
    if recovery:
        result.update(recovery=recovery, exact_uninterrupted_run=False, exact_state_resume=resume_state is not None,
                      restored_from_step=start_step, updates_this_segment=step-start_step, segment_seconds=segment_seconds,
                      lineage_seconds=elapsed_before+segment_seconds,
                      actual_compute_updates=step+recovery["discarded_updates"], early_loss_scope="retained trajectory" if resume_state else "current resumed segment")
        result["actual_training_image_access"] = (step + recovery["discarded_updates"]) * cfg["effective_batch"] * 2
    atomic_json(out / "summary.json", result)
    event("training_finished", **result)
    del data_loader, val_loader, optimizer, scheduler
    return result
