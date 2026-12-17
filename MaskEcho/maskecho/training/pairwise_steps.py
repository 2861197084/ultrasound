"""帧对采样、微批更新与固定更新步数下的原型选模。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from maskecho.data.geometry_cache import (
    training_targets,
)
from maskecho.evaluation.pairwise import evaluate
from maskecho.geometry.calibration import apply_geometry, observation_tensors
from maskecho.training.checkpoints import atomic_checkpoint
from maskecho.utils.experiment import (
    sha256,
    write_json,
)
from maskecho.utils.progress import TrainingProgress


def training_inputs(sample, observations, device):
    images = torch.from_numpy(sample["images"]).to(device).float() / 255
    sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device).float()
    masks = {
        int(t): torch.from_numpy(m)[None].to(device).float()
        for t, m in zip(sample["mask_frame_indices"], sample["masks"])
    }
    roi = (distance_transform_edt(~sample["masks"][0, 0]) <= 16) & sample["sector_mask"]
    roi = torch.from_numpy(roi)[None, None].to(device).float()
    distance = distance_transform_edt(~sample["sector_mask"]).astype(np.float32)
    distance = torch.from_numpy(distance)[None, None].to(device)
    geometry = [observation_tensors(o, device) for o in observations]
    return images, sector, masks, roi, distance, geometry


def checkpoint_state(model, cfg, epoch, hashes, best_epe):
    return dict(
        model=model.trainable_state(),
        config=cfg,
        epoch=epoch,
        best_epe_mm=best_epe,
        backbone_sha256=hashes["backbone_sha256"],
        geometry_sha256=hashes["geometry_sha256"],
    )


def update_solver_totals(totals, status, initial, corrected):
    """训练时只累计求解行为，不读取点参考或重复导出全部迭代轨迹。"""
    totals["frames"] += 1
    totals[status["status"]] = totals.get(status["status"], 0) + 1
    for key in ("active_before", "active_after"):
        totals[key] += status.get(key, 0)
    for key in ("residual_before_px", "residual_after_px"):
        if status.get(key) is not None:
            totals[key + "_sum"] += status[key]
    delta = (corrected - initial).detach()
    totals["correction_rms_px_sum"] += float(delta.square().mean().sqrt())
    totals["correction_max_px"] = max(totals["correction_max_px"], float(delta.norm(dim=0).max()))
    for step in status["steps"]:
        totals["steps"] += 1
        totals["cg_iterations"] += step.get("iterations", 0)
        totals["iteration_limits"] += step["status"] == "iteration_limit"
        totals["rejected_steps"] += step.get("update_status") == "rejected"
        totals["shortened_steps"] += 0 < step.get("step_scale", 1.0) < 1


def training_totals():
    return (
        dict(
            total=0.0, image=0.0, mask=0.0, boundary=0.0, bending=0.0, outside=0.0, active_boundary_points=0.0
        ),
        dict(local_source_nodes=0, local_unavailable_nodes=0),
        dict(
            frames=0,
            active_before=0,
            active_after=0,
            residual_before_px_sum=0.0,
            residual_after_px_sum=0.0,
            correction_rms_px_sum=0.0,
            correction_max_px=0.0,
            steps=0,
            cg_iterations=0,
            iteration_limits=0,
            rejected_steps=0,
            shortened_steps=0,
        ),
    )


def train_update(
    model,
    sample,
    observations,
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
):
    """一次视频更新固定累积四个帧对；epoch 与 step 模式共用同一计算路径。"""
    images, sector, masks, roi, distance, geometry = training_inputs(sample, observations, device)
    optimizer.zero_grad(set_to_none=True)
    for t in targets:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            grid = model(images[:1], images[t : t + 1], sector)[0]
        for key, value in model.last_matching_status.items():
            matching_totals[key] += value
        output_grid = grid
        if corrector is not None:
            output_grid, status = apply_geometry(
                grid, geometry[0], geometry[t], corrector, sector[0, 0], device=cfg.get("correction_device")
            )
            update_solver_totals(solver_totals, status, grid, output_grid)
        loss, values = loss_fn(
            output_grid,
            images[:1],
            images[t : t + 1],
            masks[0],
            masks.get(t),
            sector,
            roi,
            distance,
            geometry[0],
            geometry[t],
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss: {sample['id']}, frame {t}")
        (loss / 4).backward()
        for key, value in values.items():
            totals[key] += value / (2 if key == "mask" else 4)
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], cfg["gradient_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()


def next_training_sample(sampler, rng, samples, target_seed):
    """检查点直接保存排列、游标与遍历编号，支持数据遍历中途恢复。"""
    if sampler["position"] == len(sampler["order"]):
        sampler["cycle"] += 1
        sampler["order"] = rng.permutation(len(samples)).tolist()
        sampler["position"] = 0
    sample = samples[sampler["order"][sampler["position"]]]
    targets = training_targets(sample, sampler["cycle"], target_seed)
    sampler["position"] += 1
    content = json.dumps([sample["id"], targets]).encode()
    sampler["order_sha256"] = hashlib.sha256(bytes.fromhex(sampler["order_sha256"]) + content).hexdigest()
    return sample, targets


def train_step_budget(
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
    resume,
    *,
    progress="off",
    progress_interval=30.0,
):
    """固定更新预算的训练、恢复和独立预算选模；不改变旧 epoch 入口。"""
    max_steps = cfg["max_steps"]
    validation_steps, milestones = cfg["validation_steps"], cfg["milestone_steps"]
    modes = cfg["selection_modes"]
    primary = "safeguarded" if cfg.get("train_correction", False) else "proposal"
    target_seed = cfg.get("target_seed", cfg["seed"])
    # 固定每 33 次更新保存进度；与视频数量无关，额外覆盖验证/预算边界。
    boundaries = sorted(set(range(33, max_steps + 1, 33)) | set(validation_steps) | set(milestones))
    sampler = dict(cycle=-1, order=[], position=0, order_sha256=hashlib.sha256(b"").hexdigest())
    best = {
        str(budget): {mode: dict(epe_mm=float("inf"), global_step=None) for mode in modes}
        for budget in milestones
    }
    global_step, history = 0, []
    if resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_trainable_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        rng.bit_generator.state = state["sample_rng"]
        global_step, sampler = state["global_step"], state["sampler"]
        best, history = state["best_by_budget"], state["history"]
        # last.pt 为原子恢复依据，覆盖可能在中断时尚未同步的文本日志。
        (run / "history.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in history)
        )
        if scheduler.last_epoch != global_step:
            raise ValueError("Scheduler/checkpoint update count mismatch")
    (run / "validation").mkdir(exist_ok=True)
    evaluation_options = dict(progress=progress, progress_interval=progress_interval)
    current = best[str(max_steps)][primary]
    with TrainingProgress(
        max_steps,
        "Pairs",
        initial=global_step,
        history=history,
        primary=primary,
        mode=progress,
        interval=progress_interval,
        best=current["epe_mm"],
        best_at=current["global_step"],
        index="step",
    ) as display:
        for stop in boundaries:
            if stop <= global_step:
                continue
            began, start = time.monotonic(), global_step
            model.train()
            totals, matching, solver = training_totals()
            first_lr = [g["lr"] for g in optimizer.param_groups]
            while global_step < stop:
                sample, targets = next_training_sample(sampler, rng, train, target_seed)
                before = totals["total"]
                last_lr = [g["lr"] for g in optimizer.param_groups]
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
                    matching,
                    solver,
                )
                global_step += 1
                display.step(totals["total"] - before, last_lr, video=f"{sampler['position']}/{len(train)}")
            row = dict(
                global_step=global_step,
                updates=global_step - start,
                completed_traversals=global_step // len(train),
                traversal_position=sampler["position"],
                sample_order_sha256=sampler["order_sha256"],
                **{k: v / (global_step - start) for k, v in totals.items()},
                first_update_lrs=first_lr,
                last_update_lrs=last_lr,
                next_update_lrs=[g["lr"] for g in optimizer.param_groups],
                training_seconds=time.monotonic() - began,
                matching=matching,
            )
            if corrector is not None:
                row["solver"] = solver
            improved = []
            if global_step in validation_steps:
                predictions = (
                    run / "predictions" / f"step_{global_step:06d}" if global_step in milestones else None
                )
                with display.paused():
                    result = evaluate(
                        model,
                        validation,
                        None,
                        geometries,
                        cfg,
                        device,
                        modes=modes,
                        output_dir=predictions,
                        **evaluation_options,
                    )
                    result.update(
                        global_step=global_step,
                        geometry_sha256=info["geometry_sha256"],
                        backbone_sha256=info["backbone_sha256"],
                    )
                    write_json(run / "validation" / f"step_{global_step:06d}.json", result)
                    row.update(validation=result["summary"], validation_seconds=result["evaluation_seconds"])
                    for budget in milestones:
                        if global_step <= budget:
                            for mode in modes:
                                epe = result["summary"][mode]["epe_mm"]
                                if epe < best[str(budget)][mode]["epe_mm"]:
                                    best[str(budget)][mode] = dict(epe_mm=epe, global_step=global_step)
                                    improved.append((budget, mode))
                    current = best[str(max_steps)][primary]
                    display.validation(
                        global_step,
                        result["summary"][primary]["epe_mm"],
                        current["epe_mm"],
                        current["global_step"],
                        improved=(max_steps, primary) in improved,
                    )
            history.append(row)
            state = checkpoint_state(
                model, cfg, global_step // len(train), info, best[str(max_steps)][primary]["epe_mm"]
            )
            state.update(global_step=global_step, selection_mode=primary)
            for budget, mode in improved:
                atomic_checkpoint(
                    run / f"best_{budget}_{mode}.pt",
                    dict(
                        state,
                        selection_mode=mode,
                        selection_budget=budget,
                        best_epe_mm=best[str(budget)][mode]["epe_mm"],
                    ),
                )
            state.update(
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                sampler=sampler,
                sample_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                best_by_budget=best,
                history=history,
            )
            if global_step in milestones:
                atomic_checkpoint(run / f"step_{global_step:06d}.pt", state)
            atomic_checkpoint(run / "last.pt", state)
            with (run / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if progress == "off":
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    # 只为固定预算及确实入选的权重导出预测，同一更新次数不重复评估。
    exported = set(milestones)
    selections = {}
    for budget in milestones:
        fixed = run / f"step_{budget:06d}.pt"
        selections[str(budget)] = dict(
            fixed=dict(
                global_step=budget,
                checkpoint=fixed.name,
                checkpoint_sha256=sha256(fixed),
                result=f"validation/step_{budget:06d}.json",
                predictions=f"predictions/step_{budget:06d}",
            ),
            best={},
        )
        for mode in modes:
            selected = best[str(budget)][mode]
            step = selected["global_step"]
            checkpoint = run / f"best_{budget}_{mode}.pt"
            if step not in exported:
                model.load_trainable_state(
                    torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
                )
                result = evaluate(
                    model,
                    validation,
                    None,
                    geometries,
                    cfg,
                    device,
                    modes=modes,
                    output_dir=run / "predictions" / f"step_{step:06d}",
                    **evaluation_options,
                )
                if not math.isclose(result["summary"][mode]["epe_mm"], selected["epe_mm"], abs_tol=1e-6):
                    raise ValueError("Exported checkpoint disagrees with model selection")
                result.update(
                    global_step=step,
                    geometry_sha256=info["geometry_sha256"],
                    backbone_sha256=info["backbone_sha256"],
                )
                write_json(run / "validation" / f"step_{step:06d}.json", result)
                exported.add(step)
            selections[str(budget)]["best"][mode] = dict(
                selected,
                checkpoint=checkpoint.name,
                checkpoint_sha256=sha256(checkpoint),
                result=f"validation/step_{step:06d}.json",
                predictions=f"predictions/step_{step:06d}",
            )
    write_json(
        run / "selection.json",
        dict(
            primary_mode=primary,
            budgets=selections,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda"
            else None,
        ),
    )
    print(
        json.dumps(dict(completed=True, global_step=global_step, best_by_budget=best), ensure_ascii=False),
        flush=True,
    )
