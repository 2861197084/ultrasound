"""固定三帧弱监督追踪原型；训练一套权重，独立验证校正前后。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from .correction import GeometryCorrector
from .dataset import ThreeMaskDataset
from .evaluate_motion import evaluate, render_geometry_review, render_tracking, validation_references
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .motion import MotionProposal, apply_geometry, observation_tensors
from .motion_data import GeometryCache, prototype_samples, training_targets
from .motion_loss import MotionLoss


def training_inputs(sample, observations, device):
    images = torch.from_numpy(sample["images"]).to(device).float()/255
    sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device).float()
    masks = {int(t): torch.from_numpy(m)[None].to(device).float()
             for t, m in zip(sample["mask_frame_indices"], sample["masks"])}
    roi = (distance_transform_edt(~sample["masks"][0, 0]) <= 16) & sample["sector_mask"]
    roi = torch.from_numpy(roi)[None, None].to(device).float()
    distance = distance_transform_edt(~sample["sector_mask"]).astype(np.float32)
    distance = torch.from_numpy(distance)[None, None].to(device)
    geometry = [observation_tensors(o, device) for o in observations]
    return images, sector, masks, roi, distance, geometry


def checkpoint_state(model, cfg, epoch, hashes, best_epe):
    return dict(model=model.trainable_state(), config=cfg, epoch=epoch, best_epe_mm=best_epe,
                backbone_sha256=hashes["backbone_sha256"], geometry_sha256=hashes["geometry_sha256"])


def update_solver_totals(totals, status, initial, corrected):
    """训练时只累计求解行为，不读取点参考或重复导出全部迭代轨迹。"""
    totals["frames"] += 1
    totals[status["status"]] = totals.get(status["status"], 0)+1
    for key in ("active_before", "active_after"):
        totals[key] += status.get(key, 0)
    for key in ("residual_before_px", "residual_after_px"):
        if status.get(key) is not None:
            totals[key+"_sum"] += status[key]
    delta = (corrected-initial).detach()
    totals["correction_rms_px_sum"] += float(delta.square().mean().sqrt())
    totals["correction_max_px"] = max(totals["correction_max_px"], float(delta.norm(dim=0).max()))
    for step in status["steps"]:
        totals["steps"] += 1
        totals["cg_iterations"] += step.get("iterations", 0)
        totals["iteration_limits"] += step["status"] == "iteration_limit"
        totals["rejected_steps"] += step.get("update_status") == "rejected"
        totals["shortened_steps"] += 0 < step.get("step_scale", 1.) < 1


def training_totals():
    return (dict(total=0., image=0., mask=0., boundary=0., bending=0., outside=0., active_boundary_points=0.),
            dict(local_source_nodes=0, local_unavailable_nodes=0),
            dict(frames=0, active_before=0, active_after=0, residual_before_px_sum=0.,
                 residual_after_px_sum=0., correction_rms_px_sum=0., correction_max_px=0., steps=0,
                 cg_iterations=0, iteration_limits=0, rejected_steps=0, shortened_steps=0))


def train_update(model, sample, observations, targets, cfg, device, optimizer, scheduler,
                 loss_fn, corrector, totals, matching_totals, solver_totals):
    """一次视频更新固定累积四个帧对；epoch 与 step 模式共用同一计算路径。"""
    images, sector, masks, roi, distance, geometry = training_inputs(sample, observations, device)
    optimizer.zero_grad(set_to_none=True)
    for t in targets:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            grid = model(images[:1], images[t:t+1], sector)[0]
        for key, value in model.last_matching_status.items():
            matching_totals[key] += value
        output_grid = grid
        if corrector is not None:
            output_grid, status = apply_geometry(grid, geometry[0], geometry[t], corrector, sector[0, 0],
                                                 device=cfg.get("correction_device"))
            update_solver_totals(solver_totals, status, grid, output_grid)
        loss, values = loss_fn(output_grid, images[:1], images[t:t+1], masks[0], masks.get(t),
                              sector, roi, distance, geometry[0], geometry[t])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss: {sample["id"]}, frame {t}')
        (loss/4).backward()
        for key, value in values.items():
            totals[key] += value/(2 if key == "mask" else 4)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                  cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()


def learning_rate_multiplier(step, warmup, steps):
    if step < warmup:
        return (step+1)/warmup
    return .5*(1+math.cos(math.pi*(step-warmup)/(steps-warmup)))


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
    sampler["order_sha256"] = hashlib.sha256(bytes.fromhex(sampler["order_sha256"])+content).hexdigest()
    return sample, targets


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_step_budget(model, train, validation, geometries, cfg, device, optimizer, scheduler,
                      loss_fn, corrector, rng, info, run, resume):
    """固定更新预算的训练、恢复和独立预算选模；不改变旧 epoch 入口。"""
    max_steps = cfg["max_steps"]
    validation_steps, milestones = cfg["validation_steps"], cfg["milestone_steps"]
    modes = cfg["selection_modes"]
    primary = "safeguarded" if cfg.get("train_correction", False) else "proposal"
    target_seed = cfg.get("target_seed", cfg["seed"])
    # 固定每 33 次更新保存进度；与视频数量无关，额外覆盖验证/预算边界。
    boundaries = sorted(set(range(33, max_steps+1, 33)) | set(validation_steps) | set(milestones))
    sampler = dict(cycle=-1, order=[], position=0, order_sha256=hashlib.sha256(b"").hexdigest())
    best = {str(budget): {mode: dict(epe_mm=float("inf"), global_step=None) for mode in modes}
            for budget in milestones}
    global_step, history = 0, []
    if resume:
        state = torch.load(run/"last.pt", map_location="cpu", weights_only=False)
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
        (run/"history.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in history))
        if scheduler.last_epoch != global_step:
            raise ValueError("Scheduler/checkpoint update count mismatch")
    (run/"validation").mkdir(exist_ok=True)
    for stop in boundaries:
        if stop <= global_step:
            continue
        began, start = time.monotonic(), global_step
        model.train()
        totals, matching, solver = training_totals()
        first_lr = [g["lr"] for g in optimizer.param_groups]
        while global_step < stop:
            sample, targets = next_training_sample(sampler, rng, train, target_seed)
            last_lr = [g["lr"] for g in optimizer.param_groups]
            train_update(model, sample, geometries[sample["id"]], targets, cfg, device,
                         optimizer, scheduler, loss_fn, corrector, totals, matching, solver)
            global_step += 1
        row = dict(global_step=global_step, updates=global_step-start,
                   completed_traversals=global_step//len(train), traversal_position=sampler["position"],
                   sample_order_sha256=sampler["order_sha256"],
                   **{k: v/(global_step-start) for k, v in totals.items()},
                   first_update_lrs=first_lr, last_update_lrs=last_lr,
                   next_update_lrs=[g["lr"] for g in optimizer.param_groups],
                   training_seconds=time.monotonic()-began, matching=matching)
        if corrector is not None:
            row["solver"] = solver
        improved = []
        if global_step in validation_steps:
            predictions = run/"predictions"/f"step_{global_step:06d}" if global_step in milestones else None
            result = evaluate(model, validation, None, geometries, cfg, device, modes=modes, output_dir=predictions)
            result.update(global_step=global_step, geometry_sha256=info["geometry_sha256"],
                          backbone_sha256=info["backbone_sha256"])
            write_json(run/"validation"/f"step_{global_step:06d}.json", result)
            row.update(validation=result["summary"], validation_seconds=result["evaluation_seconds"])
            for budget in milestones:
                if global_step <= budget:
                    for mode in modes:
                        epe = result["summary"][mode]["epe_mm"]
                        if epe < best[str(budget)][mode]["epe_mm"]:
                            best[str(budget)][mode] = dict(epe_mm=epe, global_step=global_step)
                            improved.append((budget, mode))
        history.append(row)
        state = checkpoint_state(model, cfg, global_step//len(train), info, best[str(max_steps)][primary]["epe_mm"])
        state.update(global_step=global_step, selection_mode=primary)
        for budget, mode in improved:
            atomic_checkpoint(run/f"best_{budget}_{mode}.pt", dict(state, selection_mode=mode,
                selection_budget=budget, best_epe_mm=best[str(budget)][mode]["epe_mm"]))
        state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), sampler=sampler,
                     sample_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     best_by_budget=best, history=history)
        if global_step in milestones:
            atomic_checkpoint(run/f"step_{global_step:06d}.pt", state)
        atomic_checkpoint(run/"last.pt", state)
        with (run/"history.jsonl").open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    # 只为固定预算及确实入选的权重导出预测，同一更新次数不重复评估。
    exported = set(milestones)
    selections = {}
    for budget in milestones:
        fixed = run/f"step_{budget:06d}.pt"
        selections[str(budget)] = dict(fixed=dict(global_step=budget, checkpoint=fixed.name,
            checkpoint_sha256=sha256(fixed), result=f"validation/step_{budget:06d}.json",
            predictions=f"predictions/step_{budget:06d}"), best={})
        for mode in modes:
            selected = best[str(budget)][mode]
            step = selected["global_step"]
            checkpoint = run/f"best_{budget}_{mode}.pt"
            if step not in exported:
                model.load_trainable_state(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
                result = evaluate(model, validation, None, geometries, cfg, device, modes=modes,
                                  output_dir=run/"predictions"/f"step_{step:06d}")
                if not math.isclose(result["summary"][mode]["epe_mm"], selected["epe_mm"], abs_tol=1e-6):
                    raise ValueError("Exported checkpoint disagrees with model selection")
                result.update(global_step=step, geometry_sha256=info["geometry_sha256"],
                              backbone_sha256=info["backbone_sha256"])
                write_json(run/"validation"/f"step_{step:06d}.json", result)
                exported.add(step)
            selections[str(budget)]["best"][mode] = dict(selected, checkpoint=checkpoint.name,
                checkpoint_sha256=sha256(checkpoint), result=f"validation/step_{step:06d}.json",
                predictions=f"predictions/step_{step:06d}")
    write_json(run/"selection.json", dict(primary_mode=primary, budgets=selections,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else None))
    print(json.dumps(dict(completed=True, global_step=global_step, best_by_budget=best), ensure_ascii=False), flush=True)


def main():
    from .progress import add_progress_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    add_progress_arguments(parser)
    parser.add_argument("--config", default="configs/motion_cycle3.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--warm-start", help="整周期新阶段：加载完整轮次检查点权重，重置优化器并延续样本顺序")
    initialization.add_argument("--pretrained-checkpoint",
                                help="跨数据集初始化：加载已完成预训练的权重，重置优化器与样本随机流")
    parser.add_argument("--pretrain", action="store_true", help="使用pretraining配置执行多源mask预训练，支持固定预算或验证选模")
    parser.add_argument("--epochs", type=int, help="本次训练阶段的完整遍历次数")
    parser.add_argument("--learning-rate-schedule", choices=("cosine", "validation_plateau"),
                        help="整周期训练的学习率日程；固定预算比较使用 cosine")
    parser.add_argument("--lora-learning-rate", type=float)
    parser.add_argument("--head-learning-rate", type=float)
    parser.add_argument("--refinement-steps", type=int, choices=(1, 2, 3),
                        help="共享参数的局部匹配细化次数，每次按更新位移重新取样")
    parser.add_argument("--refinement-features", choices=("stride8", "stride4_residual"),
                        help="第二次细化可叠加零初始化的stride4局部特征残差")
    parser.add_argument("--refinement-context", choices=("ed", "ed_adjacent"),
                        help="第二次细化的ED参照，或额外沿初步轨迹读取前后邻帧相关性")
    parser.add_argument("--refinement-matching", choices=("point", "deformed_patch"),
                        help="中心匹配，或在两次细化中加入随预测位移场形变的九点邻域匹配")
    parser.add_argument("--refinement-resampling", choices=("updated", "initial"),
                        help="每步按新位移重新匹配，或两次更新复用初始粗位移处的图像匹配信息")
    parser.add_argument("--synthetic-correspondence-weight", type=float,
                        help="已知合成形变的对应监督权重；0为关闭，推理结构不变")
    parser.add_argument("--synthetic-correspondence-mode", choices=("features", "final", "stages"),
                        help="监督局部特征、最终位移，或粗预测和全部细化阶段；默认features")
    parser.add_argument("--paired-warp", choices=("none", "random", "interior_random", "tangent"),
                        help="五张心肌标注的续训对照，默认关闭。普通、内部随机、内部沿壁形变")
    parser.add_argument("--paired-warp-weight", type=float, help="双向扰动位移差损失的固定权重")
    parser.add_argument("--temporal-deformation-weight", type=float,
                        help="整周期心肌形变时间加速度损失权重；0为关闭")
    parser.add_argument("--temporal-deformation-mode", choices=("strain", "coordinates"),
                        help="心肌内材料边相对长度，或相同节点的视野归一化坐标平滑对照")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--data-root", help="本项目已冻结的数据缓存目录")
    parser.add_argument("--training-image-range", choices=("full_cycle", "ed_es"),
                        help="整周期协议中的训练图像访问对照；验证始终保留完整周期")
    parser.add_argument("--train-exams", type=int)
    parser.add_argument("--train-correction", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gpu-memory-fraction", type=float, help="仅限制本进程分配器，不改变批量或模型")
    parser.add_argument("--variant", choices=("P0", "P1", "P2", "P3", "P4"))
    parser.add_argument("--temporal-head", choices=("none", "bidirectional_gru"),
                        help="整周期架构消融；省略时沿用P0无时序头、P1至P4双向GRU")
    parser.add_argument("--pairwise-aux-weight", type=float, help="帧对分支辅助目标，主辅损失按1+w归一化")
    parser.add_argument("--image-adjacent-weight", type=float,
                        help="整周期图像目标中相邻帧LNCC的比例，剩余权重用于ED到各帧LNCC")
    parser.add_argument("--endpoint-geometry-weight", type=float,
                        help="五张mask几何目标中原ES/ED2均值的权重，剩余权重用于两中点；总权重为1")
    parser.add_argument("--temporal-sampling", choices=("fixed", "trajectory"),
                        help="时序特征读取固定ED坐标或停止坐标梯度的运动提议位置")
    parser.add_argument("--temporal-learning-rate", type=float, help="可选独立时序头学习率")
    parser.add_argument("--correction-device", choices=("cpu",), help="P2几何损失或P3/P4校准独立在CPU计算")
    parser.add_argument("--calibration-mode", choices=("independent", "block_diagonal", "joint",
                                                      "cardiac_basis", "anchor_interpolation", "anchor_only"),
                        help="P3/P4求解方式；anchor_only只校准标注帧，anchor_interpolation向其余帧传播校正")
    parser.add_argument("--calibration-cg-steps", type=int, help="P3/P4每次CG求解的迭代上限，收敛容差保持配置值")
    parser.add_argument("--constraint-weight", type=float, help="P2约束目标的整体权重")
    parser.add_argument("--distillation-weight", type=float, help="P3/P4校准轨迹学习目标的整体权重")
    parser.add_argument("--distillation-scope", choices=("sector", "myocardial_neighborhood"),
                        help="P3/P4蒸馏作用范围；心肌邻域沿用原扇区分母")
    parser.add_argument("--temporal-constraint-weight", type=float,
                        help="P2/P3/P4相邻帧图像对应约束的权重")
    parser.add_argument("--remove-component", choices=("structure", "region", "boundary"))
    args = parser.parse_args()
    cfg = json.loads((ROOT/args.config).read_text())
    pretraining = cfg.pop("pretraining", None)
    if args.pretrain:
        if pretraining is None:
            raise ValueError("Multisource pretraining requires a pretraining configuration section")
        cfg.update(pretraining)
    if pretraining is not None and args.run_dir is None:
        args.run_dir = cfg["run_dir"]
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.run_dir is not None:
        cfg["run_dir"] = args.run_dir
    if args.train_exams is not None:
        cfg["train_exams"] = args.train_exams
    if args.train_correction is not None:
        cfg["train_correction"] = args.train_correction
    if (args.learning_rate_schedule is not None or args.paired_warp is not None or
            args.paired_warp_weight is not None or cfg.get("paired_warp", "none") != "none" or
            cfg.get("paired_warp_weight", 0.)) and (args.pretrain or not cfg.get("sequence_mode")):
        parser.error("These schedule and paired-warp options require whole-cycle target training")
    if args.learning_rate_schedule is not None:
        cfg["learning_rate_schedule"] = args.learning_rate_schedule
        if args.learning_rate_schedule == "cosine":
            cfg.pop("validation_schedule", None)
        elif "validation_schedule" not in cfg:
            parser.error("validation_plateau requires validation_schedule settings")
    for key in ("epochs", "lora_learning_rate", "head_learning_rate", "refinement_steps", "refinement_features",
                "refinement_context", "refinement_matching", "refinement_resampling", "synthetic_correspondence_weight", "data_root",
                "synthetic_correspondence_mode", "paired_warp", "paired_warp_weight",
                "temporal_deformation_weight", "temporal_deformation_mode"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.pretrain:
        from .pretrain_motion import run_pretraining
        run_pretraining(cfg, args)
        return
    if cfg.get("sequence_mode", False):
        from .train_sequence import run_sequence
        run_sequence(cfg, args)
        return
    if (args.variant or args.remove_component or args.warm_start or args.pretrained_checkpoint or args.temporal_sampling
            or args.temporal_learning_rate or args.temporal_constraint_weight is not None
            or args.distillation_scope is not None or args.training_image_range is not None
            or args.calibration_cg_steps is not None or args.image_adjacent_weight is not None
            or cfg.get("synthetic_correspondence_weight", 0.) != 0
            or "synthetic_correspondence_mode" in cfg
            or "temporal_deformation_weight" in cfg or "temporal_deformation_mode" in cfg
            or args.endpoint_geometry_weight is not None or cfg.get("endpoint_geometry_weight") is not None):
        raise ValueError("Sequence variants require a sequence_mode config")
    if "max_steps" in cfg:
        maximum = cfg["max_steps"]
        if not isinstance(maximum, int) or not 0 <= cfg["warmup_steps"] < maximum:
            raise ValueError("Step training requires 0 <= warmup_steps < max_steps")
        for key in ("validation_steps", "milestone_steps"):
            values = cfg[key]
            if values != sorted(set(values)) or not values or values[-1] != maximum or any(
                    not isinstance(s, int) or s <= 0 for s in values):
                raise ValueError(f"{key} must be sorted distinct positive updates ending at max_steps")
        if not set(cfg["milestone_steps"]) <= set(cfg["validation_steps"]):
            raise ValueError("Every budget milestone requires validation")
    train_correction = cfg.get("train_correction", False)
    selection_modes = cfg.get("selection_modes", ["proposal"])
    primary_mode = "safeguarded" if train_correction else "proposal"
    if (primary_mode not in selection_modes or len(set(selection_modes)) != len(selection_modes)
            or set(selection_modes)-{"proposal", "safeguarded"}):
        raise ValueError("Selection modes must include the training deployment mode")
    data_seed, target_seed = cfg.get("data_seed", cfg["seed"]), cfg.get("target_seed", cfg["seed"])
    if (cfg["image_size"], cfg["grid_size"], cfg["micro_batch_size"], cfg["accumulation_steps"]) != (448, 29, 1, 4):
        raise ValueError("This prototype uses 448 px, 29 controls, four sequential single-pair microbatches")
    device = torch.device(args.device)
    if args.gpu_memory_fraction is not None:
        if device.type != "cuda" or not 0 < args.gpu_memory_fraction <= 1:
            raise ValueError("GPU memory fraction requires CUDA and a value in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    torch.set_num_threads(cfg["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    root, run = ROOT/cfg["data_root"], ROOT/cfg["run_dir"]
    train, train_records = prototype_samples(root, "train", cfg["train_exams"], data_seed)
    validation, validation_records = prototype_samples(root, "validation", cfg["validation_exams"], data_seed)
    # 沿用上一轮固定六段，用于检查封口候选；只读取训练侧图像和三个 mask。
    review_ids = [s["id"] for s in json.loads((ROOT/"runs/geometry_unet_seed0/review/selection.json").read_text())["samples"]]
    review_dataset = ThreeMaskDataset(root, "validation")
    review_dataset.records = [r for r in review_dataset.records if r["id"] in review_ids]
    reviews = {s["id"]: s for s in (review_dataset[i] for i in range(len(review_dataset)))}
    review_samples = [reviews[key] for key in review_ids]
    all_samples = list({s["id"]: s for s in train+validation+review_samples}.values())
    sources = ["maskecho/"+name for name in ("__init__.py", "train_motion.py", "motion.py", "motion_loss.py",
        "motion_data.py", "observations.py", "evaluate_motion.py", "dataset.py", "correction.py",
        "segmentation.py", "train_geometry.py", "experiment.py", "progress.py")]
    sources += ["requirements-train.txt", "requirements-data.txt"]
    info = provenance(cfg, sources)
    info.update(backbone_sha256=sha256(ROOT/cfg["backbone_weights"]),
        geometry_sha256=sha256(ROOT/cfg["geometry_checkpoint"]),
        backbone_source_sha256={str(p.relative_to(ROOT)): sha256(p)
            for p in (ROOT/cfg["backbone_repo"]).rglob("*.py")},
        backbone_url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        data_fingerprint=json.loads((root/"manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root/"training"/f'{s["id"]}.npz') for s in all_samples},
        train_records=train_records, validation_records=validation_records,
        supervision={s["id"]: dict(local_indices=s["mask_frame_indices"].tolist(),
             raw_indices=s["raw_frame_indices"][s["mask_frame_indices"]].tolist()) for s in train+validation},
        geometry_pretraining=dict(videos=163, masks=489, checkpoint=cfg["geometry_checkpoint"]),
        validation_reference_use="仅验证 EPE 选模型与评估；不进入训练样本和损失",
        geometry_review_ids=review_ids, data_seed=data_seed, target_seed=target_seed,
        selection_modes=selection_modes, primary_mode=primary_mode, gpu_memory_fraction=args.gpu_memory_fraction)
    if args.resume:
        original = json.loads((run/"run.json").read_text())
        for key in ("config", "source_sha256", "data_fingerprint", "data_sha256", "geometry_sha256", "backbone_sha256", "backbone_source_sha256"):
            if info[key] != original[key]:
                raise ValueError(f'Resume mismatch: {key}')
    else:
        run.mkdir(parents=True, exist_ok=False)
        save_run(run, info)
    cache = GeometryCache(cfg, root)
    cache.prepare(all_samples, device)
    geometries = {s["id"]: cache.load(s) for s in all_samples}
    render_geometry_review(review_samples, geometries, run)
    geometry_status = {}
    for sample in train+validation:
        for o in geometries[sample["id"]]:
            key = str(o["status"])
            geometry_status[key] = geometry_status.get(key, 0)+1
    write_json(run/"geometry_cache.json", dict(fingerprint=cache.fingerprint, directory=str(cache.directory),
        status_counts=geometry_status, frames=sum(geometry_status.values()),
        mean_valid_boundary_fraction=float(np.mean([float(o["valid_fraction"])
            for s in train+validation for o in geometries[s["id"]]]))))
    # 首次构建缓存会实例化冻结 U-Net；运动初始化不得取决于缓存是否已有。
    torch.manual_seed(cfg["seed"])
    model = MotionProposal(cfg).to(device)
    initial_digest = hashlib.sha256()
    full_digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad:
            content = name.encode()+value.detach().cpu().numpy().tobytes()
            full_digest.update(content)
            if not name.startswith("refinement."):
                initial_digest.update(content)
    if not args.resume:
        info["initial_shared_parameter_sha256"] = initial_digest.hexdigest()
        info["initial_trainable_parameter_sha256"] = full_digest.hexdigest()
        info["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        write_json(run/"run.json", info)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=True)) if train_correction else None
    lora, head = [], []
    for name, value in model.named_parameters():
        if value.requires_grad:
            (lora if name.startswith("backbone.") else head).append(value)
    optimizer = torch.optim.AdamW([dict(params=lora, lr=cfg["lora_learning_rate"]),
                                  dict(params=head, lr=cfg["head_learning_rate"])], weight_decay=cfg["weight_decay"])
    warmup = cfg["warmup_steps"] if "max_steps" in cfg else cfg["warmup_epochs"]*len(train)
    steps = cfg["max_steps"] if "max_steps" in cfg else cfg["epochs"]*len(train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_multiplier(step, warmup, steps))
    print(json.dumps(dict(training_videos=len(train), validation_videos=len(validation),
        trainable_parameters=sum(p.numel() for p in lora+head), geometry_status=geometry_status)), flush=True)
    if "max_steps" in cfg:
        train_step_budget(model, train, validation, geometries, cfg, device, optimizer, scheduler,
                          loss_fn, corrector, rng, info, run, args.resume)
        return
    best_epe, start_epoch, history = float("inf"), 0, []
    best_by_mode = {mode: float("inf") for mode in selection_modes}
    if args.resume:
        state = torch.load(run/"last.pt", map_location="cpu", weights_only=False)
        model.load_trainable_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        rng.bit_generator.state = state["sample_rng"]
        start_epoch, best_epe = state["epoch"], state["best_epe_mm"]
        best_by_mode = state.get("best_by_mode", {"proposal": best_epe})
        history = [json.loads(line) for line in (run/"history.jsonl").read_text().splitlines()]
        if len(history) != start_epoch:
            raise ValueError("History/checkpoint mismatch")
    for epoch in range(start_epoch, cfg["epochs"]):
        began = time.monotonic()
        model.train()
        totals, matching_totals, solver_totals = training_totals()
        order_digest = hashlib.sha256()
        for sample_index in rng.permutation(len(train)):
            sample = train[int(sample_index)]
            targets = training_targets(sample, epoch, target_seed)
            order_digest.update(json.dumps([sample["id"], targets]).encode())
            train_update(model, sample, geometries[sample["id"]], targets, cfg, device,
                         optimizer, scheduler, loss_fn, corrector, totals, matching_totals, solver_totals)
        row = dict(epoch=epoch+1, **{k: v/len(train) for k, v in totals.items()},
                   lora_lr=optimizer.param_groups[0]["lr"], head_lr=optimizer.param_groups[1]["lr"],
                   training_seconds=time.monotonic()-began, sample_order_sha256=order_digest.hexdigest())
        if corrector is not None:
            row["solver"] = solver_totals
        if model.head_type == "local_refine":
            row["matching"] = matching_totals
        improved_modes = []
        if (epoch+1) % cfg["validation_interval"] == 0 or epoch+1 == cfg["epochs"]:
            validation_result = evaluate(model, validation, None, geometries, cfg, device,
                modes=("proposal", "safeguarded") if "safeguarded" in selection_modes else None)
            row["validation"] = validation_result["summary"]
            for mode in selection_modes:
                epe = row["validation"][mode]["epe_mm"]
                if epe < best_by_mode[mode]:
                    improved_modes.append(mode)
                    best_by_mode[mode] = epe
            best_epe = best_by_mode[primary_mode]
        history.append(row)
        with (run/"history.jsonl").open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        state = checkpoint_state(model, cfg, epoch+1, info, best_epe)
        state.update(selection_mode=primary_mode, best_by_mode=best_by_mode.copy())
        for mode in improved_modes:
            if "selection_modes" in cfg:
                torch.save(dict(state, selection_mode=mode, best_epe_mm=best_by_mode[mode]), run/f"best_{mode}.pt")
        if primary_mode in improved_modes:
            torch.save(state, run/"best.pt")
        state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            sample_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        temporary = run/"last.tmp"
        torch.save(state, temporary)
        temporary.replace(run/"last.pt")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    selections, evaluated_epochs = {}, {}
    for mode in [primary_mode]+[m for m in selection_modes if m != primary_mode]:
        checkpoint = run/("best.pt" if mode == primary_mode else f"best_{mode}.pt")
        best = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if best["epoch"] in evaluated_epochs:
            entry = evaluated_epochs[best["epoch"]].copy()
        else:
            prediction_dir = run/("predictions" if mode == primary_mode else f"predictions_{mode}")
            result_path = run/("validation.json" if mode == primary_mode else f"validation_{mode}.json")
            model.load_trainable_state(best["model"])
            result = evaluate(model, validation, None, geometries, cfg, device, paired=True, output_dir=prediction_dir,
                safeguard=cfg.get("evaluate_safeguard", False),
                modes=("proposal", "safeguarded") if "safeguarded" in selection_modes else None)
            result.update(best_epoch=best["epoch"], selection_mode=mode, checkpoint_sha256=sha256(checkpoint),
                geometry_sha256=info["geometry_sha256"], backbone_sha256=info["backbone_sha256"],
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else None)
            write_json(result_path, result)
            entry = dict(epoch=best["epoch"], result=result_path.name, predictions=prediction_dir.name)
            evaluated_epochs[best["epoch"]] = entry.copy()
        selections[mode] = dict(entry, checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint),
                                selected_epe_mm=best_by_mode[mode])
    if "selection_modes" in cfg:
        write_json(run/"selection.json", dict(primary_mode=primary_mode, modes=selections))
    if cfg["preview_videos"]:
        references = validation_references(root, [s["id"] for s in validation])
        comparisons = {"直接输出": (run/"predictions", "proposal"), "带步长检查校正": (run/"predictions", "safeguarded")} if "safeguarded" in selection_modes else None
        render_tracking(validation, references, run/"predictions", run, data_seed, cfg["preview_videos"], comparisons)
    result = json.loads((run/"validation.json").read_text())
    print(json.dumps(dict(completed=True, best_epoch=result["best_epoch"], summary=result["summary"],
        solver_iteration_limits=result["solver_iteration_limits"],
        geometry_unavailable_frames=result["geometry_unavailable_frames"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
