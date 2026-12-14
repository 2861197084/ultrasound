"""整周期训练实现，由既有 train_motion 入口选择；只读取固定稀疏 mask。"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .correction import bilinear_sample, control_coordinates
from .correspondence import SYNTHETIC_CORRESPONDENCE, synthetic_correspondence_loss
from .dataset import SparseMaskDataset
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .motion import MotionProposal, observation_tensors
from .motion_loss import MotionLoss, dense_mapping, local_ncc_loss, sample_image, temporal_deformation_loss
from .observations import matching_roi, sample_observations
from .paired_warp import MODES as WARP_MODES, PAIRED_WARP, paired_warp_loss
from .progress import Progress
from .trajectory import TrajectoryConstraints, TrajectoryCorrector


class ValidationSchedule:
    """逐更新 warmup，之后只由验证 EPE 降学习率和判断停滞。"""
    def __init__(self, optimizer, warmup_steps, settings):
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_epoch = 0
        self.stagnant_epochs = 0
        self.min_epochs = settings["min_epochs"]
        self.stop_patience = settings["stop_patience"]
        if (self.warmup_steps < 0 or self.min_epochs < 1 or self.stop_patience < 1
                or settings["reduce_patience"] < 1 or not 0 < settings["factor"] < 1
                or not math.isfinite(settings["min_delta_mm"]) or settings["min_delta_mm"] <= 0
                or len(settings["min_lrs"]) != len(self.base_lrs)
                or any(not 0 < lower <= upper for lower, upper in zip(settings["min_lrs"], self.base_lrs))):
            raise ValueError("Invalid validation-driven learning-rate settings")
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
            factor=settings["factor"], patience=settings["reduce_patience"]-1,
            threshold=settings["min_delta_mm"], threshold_mode="abs", min_lr=settings["min_lrs"])
        if self.warmup_steps:
            for group, base in zip(optimizer.param_groups, self.base_lrs):
                group["lr"] = base/self.warmup_steps

    def step(self):
        self.last_epoch += 1
        if self.last_epoch <= self.warmup_steps:
            for group, base in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base*min(1., (self.last_epoch+1)/max(1, self.warmup_steps))

    def validate(self, score, epoch):
        if not math.isfinite(score):
            raise FloatingPointError("Validation EPE must be finite")
        meaningful = self.plateau.is_better(score, self.plateau.best)
        self.stagnant_epochs = 0 if meaningful else self.stagnant_epochs+1
        before = [group["lr"] for group in self.optimizer.param_groups]
        self.plateau.step(score)
        after = [group["lr"] for group in self.optimizer.param_groups]
        return dict(meaningful_improvement=meaningful, stagnant_epochs=self.stagnant_epochs,
                    learning_rate_reduced=after != before, next_learning_rates=after,
                    stop=epoch >= self.min_epochs and self.stagnant_epochs >= self.stop_patience)

    def state_dict(self):
        return dict(last_epoch=self.last_epoch, stagnant_epochs=self.stagnant_epochs,
                    plateau=self.plateau.state_dict())

    def load_state_dict(self, state):
        self.last_epoch = state["last_epoch"]
        self.stagnant_epochs = state["stagnant_epochs"]
        self.plateau.load_state_dict(state["plateau"])


def constraint_inputs(sample, features, cfg, observations=None):
    return TrajectoryConstraints.from_masks(sample["masks"], sample["mask_frame_indices"],
        torch.as_tensor(sample["sector_mask"], device=features.device), features,
        observations=observations, **cfg["trajectory_constraints"])


def sequence_update(model, sample, cfg, optimizer, loss_fn, device, observations=None, *,
                    update_index=0, teacher=None, backward_only=False):
    """逐帧累积网格梯度，最后一次反传网络，避免保留T份高分辨率LNCC图。"""
    model.train()
    if backward_only:
        model.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    images = torch.as_tensor(sample["images"], device=device).float()/255
    sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
    times = torch.as_tensor(sample["timestamps"], device=device)
    indices = [int(t) for t in sample["mask_frame_indices"]]
    endpoint_weight = cfg.get("endpoint_geometry_weight")
    if endpoint_weight is not None and (len(indices) != 5 or not math.isfinite(endpoint_weight)
                                        or not 0 <= endpoint_weight <= 1):
        raise ValueError("Endpoint geometry weight requires five masks and a finite value in [0, 1]")
    masks = {t: torch.as_tensor(mask, device=device).float()[None]
             for t, mask in zip(indices, sample["masks"])}
    if observations is None:
        observations = sample_observations(sample)
    geometry = {t: observation_tensors(obs, device) for t, obs in zip(indices, observations)}
    roi = torch.as_tensor(matching_roi(sample, 0), device=device)[None, None].float()
    sector_distance = torch.as_tensor(distance_transform_edt(~sample["sector_mask"]).astype(np.float32),
                                     device=device)[None, None]
    auxiliary_weight = cfg.get("pairwise_auxiliary_weight", 0.)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model.forward_sequence(images, sector, times, encode_chunk_size=cfg["encode_chunk_size"],
                                        return_features=cfg["variant"] in ("P2", "P3", "P4"),
                                        return_components=auxiliary_weight > 0)
    grids = output["grids"].float()
    if grids.shape[0] != len(images) or not torch.isfinite(grids).all() or grids[0].count_nonzero():
        raise ValueError("Sequence output must be finite, complete and identity at query time")
    proxy = grids.detach().requires_grad_(True)
    branches = [(grids, proxy, 1/(1+auxiliary_weight))]
    if auxiliary_weight:
        pairwise = output["pairwise_grids"].float()
        branches.append((pairwise, pairwise.detach().requires_grad_(True), auxiliary_weight/(1+auxiliary_weight)))
    values = dict(image=0., mask=0., boundary=0., bending=0., outside=0., constraint=0., distillation=0.)
    adjacent_weight = cfg.get("image_adjacent_weight", 0.)
    if adjacent_weight:
        values.update(image_ed=0., image_adjacent=0.)
    branch_losses = []
    for _, branch, branch_weight in branches:
        branch_loss = 0.
        for t in range(1, len(images)):
            _, components = loss_fn(branch[t], images[:1], images[t:t+1], masks[0], masks.get(t), sector,
                roi, sector_distance, geometry[0], geometry.get(t, {"status": "unlabeled"}), return_components=True,
                mask_semantics=sample.get("mask_semantics", "myocardium"))
            if adjacent_weight:
                # 两帧均按各自提议变换到ED坐标；梯度同时连接相邻时刻，查询帧仍固定为恒等映射。
                previous = sample_image(images[t-1:t], dense_mapping(branch[t-1], loss_fn.coordinates))
                current = sample_image(images[t:t+1], dense_mapping(branch[t], loss_fn.coordinates))
                adjacent = local_ncc_loss(previous, current, roi)
                values["image_ed"] += float(components["image"].detach())*branch_weight/(len(images)-1)
                values["image_adjacent"] += float(adjacent.detach())*branch_weight/(len(images)-1)
                components["image"] = (1-adjacent_weight)*components["image"]+adjacent_weight*adjacent
            # 旧MotionLoss中的mask系数2是四帧采样补偿；整周期按实际标注目标数归一化。
            geometry_weight = 1/(len(indices)-1)
            if endpoint_weight is not None and t in masks:
                geometry_weight = endpoint_weight/2 if t in (indices[2], indices[4]) else (1-endpoint_weight)/2
            weights = dict(image=1/(len(images)-1), mask=geometry_weight/2,
                           boundary=geometry_weight, bending=1/(len(images)-1), outside=1/(len(images)-1))
            loss = sum(components[key]*weight for key, weight in weights.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite sequence loss: {sample["id"]}, frame {t}')
            (branch_weight*loss).backward()
            branch_loss += float(loss.detach())
            for key, weight in weights.items():
                values[key] += float(components[key].detach())*weight*branch_weight
        branch_losses.append(branch_loss)
    if auxiliary_weight:
        values.update(proposal_objective=branch_losses[0], pairwise_objective=branch_losses[1])
    solver = None
    if cfg["variant"] in ("P2", "P3", "P4"):
        correction_device = torch.device(cfg.get("correction_device", str(device)))
        constraints = constraint_inputs(sample, output["local_features"].to(correction_device), cfg, observations)
        if cfg["variant"] == "P2":
            # 与校准对照在同一设备选择几何观测；跨设备拷贝保留回到图像网格的梯度。
            constrained, components = constraints.loss(proxy.to(correction_device))
            constrained = cfg["constraint_weight"]*constrained
            constrained.backward()
            values["constraint"] = float(constrained.detach())
            values.update({f"constraint_{key}": float(value.detach()) for key, value in components.items()})
        else:
            corrector = TrajectoryCorrector(**cfg["trajectory_correction"])
            corrected = corrector(proxy.detach().to(correction_device), constraints,
                mode=cfg.get("calibration_mode", "independent" if cfg["variant"] == "P3" else "joint"),
                timestamps=sample["timestamps"], phase_frame_indices=sample.get("phase_frame_indices"))
            nodes = control_coordinates(proxy[0], images.shape[-2:]).reshape(-1, 2)
            active = (bilinear_sample(sector[0].float(), nodes)[:, 0] > .999).reshape(*proxy.shape[-2:])
            target = corrected.corrected.detach().to(device)
            squared_difference = (proxy[1:]-target[1:]).square()
            if cfg.get("distillation_scope", "sector") == "myocardial_neighborhood":
                support = (bilinear_sample(roi[0], nodes)[:, 0] > .999).reshape(*proxy.shape[-2:])
                # 只移除邻域外监督，保留原扇区节点分母，避免同时放大邻域内梯度。
                squared_difference = squared_difference*support
            distillation = cfg["distillation_weight"]*squared_difference[..., active].mean()
            distillation.backward()
            values["distillation"] = float(distillation.detach())
            solver = dict(steps=len(corrected.steps),
                mode=cfg.get("calibration_mode", "independent" if cfg["variant"] == "P3" else "joint"),
                normalization=cfg["trajectory_correction"].get("normalization", "legacy"),
                accepted_steps=sum(s["accepted"] for s in corrected.steps),
                cg_iterations=sum(s["iterations"] for s in corrected.steps),
                iteration_limits=sum(s["status"] == "iteration_limit" for s in corrected.steps),
                constraints_before=corrected.before, constraints_after=corrected.after,
                correction_rms_px=float((target-grids.detach()).square().mean().sqrt()),
                correction_max_px=float((target-grids.detach()).norm(dim=1).max()))
    deformation = None
    if cfg.get("temporal_deformation_weight", 0.) > 0:
        auxiliary, deformation = temporal_deformation_loss(proxy, times, masks[0][0, 0].bool() & sector[0, 0],
            mode=cfg.get("temporal_deformation_mode", "strain"))
        auxiliary = cfg["temporal_deformation_weight"]*auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f'Nonfinite temporal deformation loss: {sample["id"]}')
        auxiliary.backward()
        values["temporal_deformation"] = float(auxiliary.detach())
    if any(branch.grad is None or not torch.isfinite(branch.grad).all() for _, branch, _ in branches):
        raise FloatingPointError("Nonfinite/missing grid gradient")
    torch.autograd.backward([grid for grid, _, _ in branches], [branch.grad for _, branch, _ in branches])
    correspondence = None
    if cfg.get("synthetic_correspondence_weight", 0.) > 0:
        auxiliary, correspondence = synthetic_correspondence_loss(model, images, sector, sample,
            cfg["synthetic_correspondence"], cfg["seed"], update_index,
            mode=cfg.get("synthetic_correspondence_mode", "features"))
        auxiliary = cfg["synthetic_correspondence_weight"]*auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f'Nonfinite synthetic correspondence loss: {sample["id"]}')
        auxiliary.backward()
        values["synthetic_correspondence"] = float(auxiliary.detach())
    paired = None
    if cfg.get("paired_warp", "none") != "none":
        if teacher is None or teacher is model:
            raise ValueError("Paired warp requires the frozen common starting model")
        auxiliary, paired = paired_warp_loss(model, teacher, images, sector, sample, observations,
            cfg["paired_warp_settings"], cfg["seed"], update_index, cfg["paired_warp"])
        auxiliary = cfg["paired_warp_weight"]*auxiliary
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f'Nonfinite paired loss: {sample["id"]}')
        auxiliary.backward()
        values["paired_warp"] = float(auxiliary.detach())
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters,
        float("inf") if backward_only else cfg["gradient_clip"], error_if_nonfinite=True)
    if not backward_only:
        optimizer.step()
    values["total"] = sum(values[key] for key in ("image", "mask", "boundary", "bending", "outside", "constraint", "distillation"))
    values["total"] += values.get("synthetic_correspondence", 0.)
    values["total"] += values.get("temporal_deformation", 0.)
    if paired is not None:
        values["total"] += values["paired_warp"]
    result = dict(loss=values, gradient_norm=float(gradient_norm), frames=len(images), solver=solver)
    if correspondence is not None:
        result["synthetic_correspondence"] = correspondence
    if paired is not None:
        result["paired_warp"] = paired
    if deformation is not None:
        result["temporal_deformation"] = deformation
    return result


def initialize_sequence_from_checkpoint(model, path, info):
    """同一数据协议下开启新阶段；允许完整时序分支或零初始化匹配残差。"""
    path = Path(path).resolve()
    previous = json.loads((path.parent/"run.json").read_text())
    for key in ("data_fingerprint", "training_file_sha256", "backbone_sha256", "backbone_source_sha256"):
        if info[key] != previous[key]:
            raise ValueError(f"Warm-start mismatch: {key}")
    if info["config"].get("training_image_range", "full_cycle") != previous["config"].get("training_image_range", "full_cycle"):
        raise ValueError("Warm-start mismatch: training_image_range")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["config"] != previous["config"] or saved["backbone_sha256"] != info["backbone_sha256"]:
        raise ValueError("Warm-start checkpoint does not match its run metadata")
    if info["config"].get("paired_warp", "none") != "none":
        # 共同起点必须独立从公开骨干训练。形状相同的参数也可能采用不同的匹配算法。
        allowed = {"run_dir", "epochs", "lora_learning_rate", "head_learning_rate",
                   "warm_start_checkpoint", "paired_warp", "paired_warp_settings", "paired_warp_weight"}
        base, current = previous["config"], info["config"]
        if (previous.get("initialization") or previous.get("pretrained_initialization")
                or base.get("paired_warp", "none") != "none"
                or any(base.get(key) != current.get(key) for key in (base.keys() | current.keys()) - allowed)):
            raise ValueError("Paired warp requires an unaugmented common start with identical model and data")
    progress = saved["progress"]
    count = len(info["train_records"])
    if (progress["epoch"] < 1 or saved["epoch"] != progress["epoch"]
            or progress["position"] != len(progress["order"]) or len(progress["order"]) != count
            or progress["global_step"] != progress["epoch"]*count):
        raise ValueError("Warm-start requires a checkpoint at the end of a complete training epoch")
    names = {name for name, value in model.named_parameters() if value.requires_grad}
    missing, unexpected = names-set(saved["model"]), set(saved["model"])-names
    if unexpected or any(not name.startswith(("temporal.", "fine_projection.", "adjacent_projection.")) for name in missing):
        raise ValueError("Warm-start parameter mismatch outside a new temporal or matching branch")
    for prefix, config_key, old_default, module in (
            ("temporal.", "temporal_head", "none", model.temporal),
            ("fine_projection.", "refinement_features", "stride8", getattr(model, "fine_projection", None)),
            ("adjacent_projection.", "refinement_context", "ed", getattr(model, "adjacent_projection", None))):
        added = {name for name in missing if name.startswith(prefix)}
        if added and (saved["config"].get(config_key, old_default) != old_default or module is None
                      or added != {name for name in names if name.startswith(prefix)}):
            raise ValueError("Warm-start only permits a complete new temporal or matching branch")
        if added and prefix in ("fine_projection.", "adjacent_projection.") and any(p.count_nonzero() for p in module.parameters()):
            raise ValueError("Warm-start matching residual must be zero initialized")
    model.load_state_dict(saved["model"], strict=False)
    parent = previous.get("initialization", {})
    initialization = dict(checkpoint=str(path), checkpoint_sha256=sha256(path),
        run_sha256=sha256(path.parent/"run.json"), new_parameters=sorted(missing),
        optimizer="reset", sample_order="continue_parent", parent_variant=saved["config"]["variant"],
        parent_epochs=parent.get("parent_epochs", 0)+progress["epoch"],
        parent_updates=parent.get("parent_updates", 0)+progress["global_step"],
        parent_image_exposures=parent.get("parent_image_exposures", 0)+progress["image_exposures"],
        parent_training_seconds=parent.get("parent_training_seconds", 0.)+progress["training_seconds"])
    return initialization, saved["sample_rng"]


def initialize_pretrained_sequence(model, path, info):
    """跨数据集只迁移匹配结构的权重；数据身份和优化器不沿用预训练。"""
    path = Path(path).resolve()
    previous = json.loads((path.parent/"run.json").read_text())
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if previous["config"].get("training_stage") != "multisource_pretraining":
        raise ValueError("Pretrained initialization requires a multisource pretraining run")
    for key in ("backbone_sha256", "backbone_source_sha256"):
        if info[key] != previous[key]:
            raise ValueError(f"Pretrained initialization mismatch: {key}")
    if (saved["config"] != previous["config"] or saved["backbone_sha256"] != info["backbone_sha256"]
            or saved["data_fingerprint"] != previous["data_fingerprint"]):
        raise ValueError("Pretrained checkpoint does not match its run metadata")
    selection_mode = saved["config"].get("selection_mode", "last")
    completed_updates = saved["global_step"]
    if selection_mode == "last":
        if saved["global_step"] != saved["config"]["max_steps"]:
            raise ValueError("Pretrained initialization requires the completed fixed update budget")
    elif selection_mode == "validation_best":
        selection_path = path.parent/"selection.json"
        if not selection_path.is_file():
            raise ValueError("Pretrained initialization requires a completed pretraining selection record")
        selection = json.loads(selection_path.read_text())
        completed_updates = selection["updates"]
        selection_minimum = saved["config"].get("selection_min_steps",
            saved["config"]["min_steps"] if saved["config"].get("require_full_coverage", False) else 0)
        if (selection.get("completed") is not True or selection.get("selection") != selection_mode
                or selection["checkpoint"] != path.name or selection["checkpoint_sha256"] != sha256(path)
                or selection["best_step"] != saved["global_step"]
                or selection["best_epe_mm"] != saved["best_epe_mm"]
                or not selection_minimum <= saved["global_step"] <= completed_updates <= saved["config"]["max_steps"]
                or completed_updates < saved["config"]["min_steps"]
                or selection["stop_reason"] not in ("validation_plateau", "maximum_steps")
                or (selection["stop_reason"] == "maximum_steps" and completed_updates != saved["config"]["max_steps"])):
            raise ValueError("Pretrained selection record does not match the completed stage and checkpoint")
        if previous.get("validation", {}).get("data_fingerprint") != info["data_fingerprint"]:
            raise ValueError("Pretrained model selection used a different target validation cohort")
        validation = json.loads((path.parent/selection["validation_file"]).read_text())
        if validation["proposal"]["summary"]["full/midwall"]["epe_mm"] != selection["best_epe_mm"]:
            raise ValueError("Pretrained selection score does not match the validation result")
        if saved["config"].get("require_full_coverage", False):
            coverage = saved.get("data_coverage", {})
            records = previous["train_records"]
            groups = {(r["dataset_id"], r.get("sampling_group", r["id"])) for r in records}
            if (coverage.get("complete") is not True
                    or coverage.get("eligible_records") != len(records)
                    or coverage.get("unique_records") != len(records)
                    or coverage.get("eligible_groups") != len(groups)
                    or coverage.get("unique_groups") != len(groups)
                    or coverage.get("first_full_coverage_step") is None
                    or not 1 <= coverage["first_full_coverage_step"] <= saved["global_step"]
                    or selection.get("selected_data_coverage") != coverage
                    or validation.get("selection_eligible") is not True
                    or validation.get("data_coverage") != coverage):
                raise ValueError("Pretrained checkpoint has not verified full record and variant coverage")
    else:
        raise ValueError("Unknown pretrained checkpoint selection mode")
    defaults = dict(sequence_mode=False, image_size=448, grid_size=29, lora_rank=None, lora_alpha=None,
        backbone_revision=None, correlation_temperature=None, motion_head="direct", temporal_head="none",
        refinement_steps=1, refinement_features="stride8", refinement_context="ed",
        refinement_matching="point", refinement_resampling="updated", refinement_statistics="none",
        refinement_aggregation="none", aggregation_dim=32, aggregation_sigma_px=64., aggregation_eps=1e-3,
        temporal_sampling="fixed")
    for key, default in defaults.items():
        if info["config"].get(key, default) != saved["config"].get(key, default):
            raise ValueError(f"Pretrained architecture mismatch: {key}")
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if set(parameters) != set(saved["model"]) or any(
            parameters[name].shape != value.shape or parameters[name].dtype != value.dtype
            for name, value in saved["model"].items()):
        raise ValueError("Pretrained trainable parameter names, shapes or dtypes do not match")
    model.load_trainable_state(saved["model"])
    return dict(checkpoint=str(path), checkpoint_sha256=sha256(path), run_sha256=sha256(path.parent/"run.json"),
        data_fingerprint=previous["data_fingerprint"], updates=saved["global_step"], selection=selection_mode,
        completed_updates=completed_updates,
        optimizer="reset", sample_order="reset", sample_seed=info["config"].get("data_seed", info["config"]["seed"]))


def configure_paired_warp(cfg):
    mode, weight = cfg.get("paired_warp", "none"), cfg.get("paired_warp_weight", 0.)
    if mode not in ("none", *WARP_MODES) or not math.isfinite(weight) or weight < 0 or (mode == "none") != (weight == 0):
        raise ValueError("Paired warp requires a known mode and positive finite weight, or none and zero")
    if mode == "none":
        return
    if (not cfg.get("warm_start_checkpoint") or cfg.get("pretrained_checkpoint")
            or cfg["variant"] != "P0" or cfg["temporal_head"] != "none"
            or cfg.get("refinement_context", "ed") != "ed"
            or cfg.get("training_image_range", "full_cycle") != "full_cycle"
            or cfg.get("synthetic_correspondence_weight", 0.) != 0):
        raise ValueError("Paired warp requires full-cycle ED pairwise P0 warm-start without synthetic supervision")
    cfg["paired_warp_settings"] = dict(PAIRED_WARP)


def run_sequence(cfg, args):
    from .evaluate_motion import evaluate_sequence
    from .train_motion import atomic_checkpoint, learning_rate_multiplier
    evaluation_progress = dict(progress=args.progress, progress_interval=args.progress_interval)
    cfg = dict(cfg)
    cfg["variant"] = args.variant or cfg["variant"]
    cfg["temporal_head"] = args.temporal_head or ("none" if cfg["variant"] == "P0" else "bidirectional_gru")
    cfg["temporal_sampling"] = args.temporal_sampling or cfg.get("temporal_sampling", "fixed")
    if args.training_image_range is not None:
        cfg["training_image_range"] = args.training_image_range
    if cfg.get("training_image_range", "full_cycle") == "ed_es" and cfg["temporal_head"] != "none":
        raise ValueError("The image-access comparison uses a pairwise head to keep time encoding unchanged")
    if args.temporal_learning_rate is not None:
        cfg["temporal_learning_rate"] = args.temporal_learning_rate
    if args.warm_start:
        cfg["warm_start_checkpoint"] = str((ROOT/args.warm_start).resolve())
    if args.pretrained_checkpoint:
        cfg["pretrained_checkpoint"] = str((ROOT/args.pretrained_checkpoint).resolve())
    if cfg.get("warm_start_checkpoint") and cfg.get("pretrained_checkpoint"):
        raise ValueError("Warm-start and cross-dataset pretrained initialization are mutually exclusive")
    configure_paired_warp(cfg)
    if cfg["temporal_head"] == "none" and (cfg["temporal_sampling"] != "fixed" or "temporal_learning_rate" in cfg):
        raise ValueError("Temporal sampling/learning-rate options require a temporal head")
    if args.pairwise_aux_weight is not None:
        cfg["pairwise_auxiliary_weight"] = args.pairwise_aux_weight
    auxiliary_weight = cfg.get("pairwise_auxiliary_weight", 0.)
    if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0 or (auxiliary_weight and cfg["temporal_head"] == "none"):
        raise ValueError("Pairwise auxiliary weight must be finite/nonnegative and requires a temporal head")
    if args.image_adjacent_weight is not None:
        cfg["image_adjacent_weight"] = args.image_adjacent_weight
    if args.endpoint_geometry_weight is not None:
        cfg["endpoint_geometry_weight"] = args.endpoint_geometry_weight
    adjacent_weight = cfg.get("image_adjacent_weight", 0.)
    if not math.isfinite(adjacent_weight) or not 0 <= adjacent_weight <= 1:
        raise ValueError("Image adjacent weight must be finite and in [0, 1]")
    deformation_weight = cfg.get("temporal_deformation_weight", 0.)
    if not math.isfinite(deformation_weight) or deformation_weight < 0:
        raise ValueError("Temporal deformation weight must be finite and nonnegative")
    if cfg.get("temporal_deformation_mode", "strain") not in ("strain", "coordinates"):
        raise ValueError("Temporal deformation mode must be strain or coordinates")
    if deformation_weight:
        if cfg.get("training_image_range", "full_cycle") != "full_cycle":
            raise ValueError("Temporal deformation requires full-cycle training images")
        cfg.setdefault("temporal_deformation_mode", "strain")
    correspondence_weight = cfg.get("synthetic_correspondence_weight", 0.)
    if not math.isfinite(correspondence_weight) or correspondence_weight < 0:
        raise ValueError("Synthetic correspondence weight must be finite and nonnegative")
    correspondence_mode = cfg.get("synthetic_correspondence_mode", "features")
    if correspondence_mode not in ("features", "final", "stages"):
        raise ValueError("Synthetic correspondence mode must be features, final or stages")
    if correspondence_weight:
        if correspondence_mode == "features" and cfg.get("refinement_features", "stride8") != "stride8":
            raise ValueError("Synthetic correspondence supervises stride8 local features")
        if correspondence_mode != "features" and (cfg.get("temporal_head", "none") != "none"
                                                  or cfg.get("refinement_context", "ed") != "ed"):
            raise ValueError("Synthetic prediction supervision requires the ED pairwise image network")
        cfg["synthetic_correspondence"] = dict(SYNTHETIC_CORRESPONDENCE)
    if args.correction_device:
        cfg["correction_device"] = args.correction_device
    if args.calibration_mode:
        if cfg["variant"] not in ("P3", "P4"):
            raise ValueError("Calibration mode requires P3/P4")
        cfg["calibration_mode"] = args.calibration_mode
    if args.calibration_cg_steps is not None:
        if cfg["variant"] not in ("P3", "P4") or args.calibration_cg_steps < 1:
            raise ValueError("Calibration CG limit requires P3/P4 and a positive integer")
        cfg["trajectory_correction"]["cg_steps"] = args.calibration_cg_steps
    phase_calibration = cfg.get("calibration_mode") in ("cardiac_basis", "anchor_interpolation", "anchor_only")
    if phase_calibration and (cfg.get("training_image_range", "full_cycle") != "full_cycle"
                             or cfg["trajectory_correction"].get("normalization") != "initial"):
        raise ValueError("Phase calibration requires full-cycle images and fixed initial normalization")
    if args.distillation_scope is not None:
        if cfg["variant"] not in ("P3", "P4"):
            raise ValueError("Distillation scope requires P3/P4")
        cfg["distillation_scope"] = args.distillation_scope
    if (cfg.get("distillation_scope", "sector") not in ("sector", "myocardial_neighborhood")
            or (cfg.get("distillation_scope", "sector") != "sector" and cfg["variant"] not in ("P3", "P4"))):
        raise ValueError("Invalid distillation scope for this variant")
    if args.temporal_constraint_weight is not None:
        if (cfg["variant"] not in ("P2", "P3", "P4")
                or not math.isfinite(args.temporal_constraint_weight) or args.temporal_constraint_weight < 0):
            raise ValueError("Temporal constraint weight requires P2/P3/P4 and a finite nonnegative value")
        cfg["trajectory_constraints"]["weights"]["temporal"] = args.temporal_constraint_weight
    if cfg.get("calibration_mode") == "anchor_only" and cfg["trajectory_constraints"]["weights"]["temporal"] != 0:
        raise ValueError("Anchor-only calibration requires zero temporal weight")
    for argument, key, variants in ((args.constraint_weight, "constraint_weight", ("P2",)),
                                    (args.distillation_weight, "distillation_weight", ("P3", "P4"))):
        if argument is not None:
            if cfg["variant"] not in variants or not math.isfinite(argument) or argument < 0:
                raise ValueError(f"{key} requires {variants} and a finite nonnegative value")
            cfg[key] = argument
    component = args.remove_component
    if component:
        if cfg["variant"] != "P4":
            raise ValueError("Component ablation is defined for P4")
        cfg["trajectory_constraints"]["weights"][component] = 0.
        if component == "boundary":
            cfg["trajectory_constraints"]["weights"]["relative"] = 0.
        cfg["removed_component"] = component
    suffix = f"_without_{component}" if component else ""
    if args.run_dir is None:
        cfg["run_dir"] = f'runs/cycle3_{cfg["variant"].lower()}{suffix}_seed{cfg["seed"]}'
    if cfg["epochs"] < 1 or cfg["sequence_mode"] is not True or not 0 <= cfg["warmup_epochs"] < cfg["epochs"]:
        raise ValueError("Sequence configuration requires positive epochs")
    schedule_mode = cfg.get("learning_rate_schedule", "cosine")
    if schedule_mode not in ("cosine", "validation_plateau"):
        raise ValueError("Unknown sequence learning-rate schedule")
    if schedule_mode == "validation_plateau" and cfg["validation_interval"] != 1:
        raise ValueError("Validation-driven stopping requires validation every epoch")
    if any(not math.isfinite(cfg[key]) or cfg[key] <= 0 for key in
           ("lora_learning_rate", "head_learning_rate", *(["temporal_learning_rate"] if "temporal_learning_rate" in cfg else []))):
        raise ValueError("Learning rates must be finite and positive")
    device = torch.device(args.device)
    if args.gpu_memory_fraction is not None:
        if device.type != "cuda" or not 0 < args.gpu_memory_fraction <= 1:
            raise ValueError("Memory fraction requires CUDA and a value in (0,1]")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    torch.set_num_threads(cfg["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    root, run = ROOT/cfg["data_root"], ROOT/cfg["run_dir"]
    train = SparseMaskDataset(root, "train", image_range=cfg.get("training_image_range", "full_cycle"),
                             include_phase_indices=phase_calibration)
    validation = SparseMaskDataset(root, "validation", include_phase_indices=phase_calibration)
    if not len(train) or not len(validation):
        raise ValueError("Training and validation cohorts must both be present")
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["schema"] != 2:
        raise ValueError("Whole-cycle training requires the separately prepared schema2 data")
    if cfg.get("paired_warp", "none") != "none" and (
            train.mask_count != 5 or manifest["provenance"]["config"]["mask_selection"] != "ED_systolemid_ES_diastolemid_ED2"):
        raise ValueError("Paired warp requires the fixed five-mask myocardial cycle")
    endpoint_weight = cfg.get("endpoint_geometry_weight")
    if endpoint_weight is not None:
        if not math.isfinite(endpoint_weight) or not 0 <= endpoint_weight <= 1:
            raise ValueError("Endpoint geometry weight must be finite and in [0, 1]")
        if (train.mask_count != 5 or validation.mask_count != 5
                or manifest["provenance"]["config"]["mask_selection"] != "ED_systolemid_ES_diastolemid_ED2"):
            raise ValueError("Endpoint geometry weighting requires fixed ED/mid/ES/mid/ED2 masks")
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT/"maskecho").glob("*.py"))]
    info = provenance(cfg, sources+["requirements-train.txt", "requirements-data.txt"])
    if phase_calibration:
        info["phase_indices_sha256"] = sha256(root/"phase_indices.json")
    info.update(data_fingerprint=manifest["fingerprint"], manifest_sha256=sha256(root/"manifest.json"),
        training_file_sha256={r["id"]: sha256(root/r["training_file"]) for r in train.records+validation.records},
        backbone_sha256=sha256(ROOT/cfg["backbone_weights"]),
        backbone_source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (ROOT/cfg["backbone_repo"]).rglob("*.py")},
        train_records=train.records, validation_records=validation.records,
        validation_reference_use="仅验证选模；训练读取器、损失和校准器不读取点参考",
        label_budget=f"每视频固定{train.mask_count}张mask；完整轮廓仅用于离线时相元数据",
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    model = MotionProposal(cfg).to(device)
    parent_sample_rng = None
    if cfg.get("warm_start_checkpoint"):
        info["initialization"], parent_sample_rng = initialize_sequence_from_checkpoint(
            model, cfg["warm_start_checkpoint"], info)
    if cfg.get("pretrained_checkpoint"):
        info["pretrained_initialization"] = initialize_pretrained_sequence(model, cfg["pretrained_checkpoint"], info)
    # 必须在恢复学生断点前复制父模型。深拷贝不消耗随机流，也不把教师参数加入优化器。
    teacher = None
    if cfg.get("paired_warp", "none") != "none":
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        info["paired_teacher_sha256"] = info["initialization"]["checkpoint_sha256"]
    shared_digest, initial_digest = hashlib.sha256(), hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            content = name.encode()+parameter.detach().cpu().numpy().tobytes()
            initial_digest.update(content)
            if not name.startswith(("temporal.", "fine_projection.", "adjacent_projection.", "patch_projection.",
                                    "refinement.statistics_projection.", "refinement.aggregation.")):
                shared_digest.update(content)
    info.update(initial_shared_parameter_sha256=shared_digest.hexdigest(),
                initial_parameter_sha256=initial_digest.hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if args.resume:
        previous = json.loads((run/"run.json").read_text())
        for key in ("config", "source_sha256", "data_fingerprint", "training_file_sha256", "backbone_sha256", "backbone_source_sha256"):
            if info[key] != previous[key]:
                raise ValueError(f"Resume mismatch: {key}")
        if info.get("initialization") != previous.get("initialization"):
            raise ValueError("Resume mismatch: initialization")
        if info.get("pretrained_initialization") != previous.get("pretrained_initialization"):
            raise ValueError("Resume mismatch: pretrained_initialization")
        if info.get("phase_indices_sha256") != previous.get("phase_indices_sha256"):
            raise ValueError("Resume mismatch: phase_indices_sha256")
    else:
        run.mkdir(parents=True, exist_ok=False)
        save_run(run, info)
    lora, head, temporal = [], [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = (lora if name.startswith("backbone.") else temporal
                     if name.startswith("temporal.") and "temporal_learning_rate" in cfg else head)
            group.append(parameter)
    groups = [dict(params=lora, lr=cfg["lora_learning_rate"]), dict(params=head, lr=cfg["head_learning_rate"])]
    if temporal:
        groups.append(dict(params=temporal, lr=cfg["temporal_learning_rate"]))
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"]*len(train)
    scheduler = (ValidationSchedule(optimizer, cfg["warmup_epochs"]*len(train), cfg["validation_schedule"])
                 if schedule_mode == "validation_plateau" else torch.optim.lr_scheduler.LambdaLR(optimizer,
                     lambda step: learning_rate_multiplier(step, cfg["warmup_epochs"]*len(train), steps)))
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    rng = np.random.default_rng(cfg.get("data_seed", cfg["seed"]))
    if parent_sample_rng is not None:
        rng.bit_generator.state = parent_sample_rng
    parent = info.get("initialization", {})
    state = dict(global_step=0, epoch=0, order=[], position=0, best_epe_mm=None,
                 order_sha256=hashlib.sha256(b"").hexdigest(), image_exposures=0, training_seconds=0.)
    history, best_checkpoint = [], None
    if args.resume:
        saved = torch.load(run/"last.pt", map_location="cpu", weights_only=False)
        model.load_trainable_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        rng.bit_generator.state = saved["sample_rng"]
        state, history = saved["progress"], saved["history"]
        if state["best_epe_mm"] is not None:
            best_checkpoint = saved.get("selected_checkpoint")
            if best_checkpoint is None:
                best_checkpoint = torch.load(run/"best.pt", map_location="cpu", weights_only=False)
            if (best_checkpoint["epoch"] != state["best_epoch"]
                    or best_checkpoint["best_epe_mm"] != state["best_epe_mm"]):
                raise ValueError("Selected checkpoint does not match training progress")
            atomic_checkpoint(run/"best.pt", best_checkpoint)
        (run/"history.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in history))
        if scheduler.last_epoch != state["global_step"]:
            raise ValueError("Scheduler progress does not match checkpoint")
    elif parent or (cfg.get("pretrained_checkpoint") and schedule_mode == "validation_plateau"):
        # 新分支从相同输出起步；保留第0轮，允许续训没有收益时选择初始模型。
        evaluation = evaluate_sequence(model, validation, cfg, device,
                                       progress_desc="Validation epoch=0", **evaluation_progress)
        (run/"validation").mkdir(exist_ok=True)
        write_json(run/"validation"/"epoch_000.json", evaluation)
        state["best_epe_mm"] = evaluation["proposal"]["summary"]["full/midwall"]["epe_mm"]
        state["best_epoch"] = 0
        if schedule_mode == "validation_plateau":
            scheduler.validate(state["best_epe_mm"], 0)
        best_checkpoint = copy.deepcopy(dict(model=model.trainable_state(), config=cfg, epoch=0,
            backbone_sha256=info["backbone_sha256"], best_epe_mm=state["best_epe_mm"]))
        atomic_checkpoint(run/"best.pt", best_checkpoint)
        atomic_checkpoint(run/"last.pt", dict(model=model.trainable_state(), config=cfg, epoch=0,
            backbone_sha256=info["backbone_sha256"], best_epe_mm=state["best_epe_mm"],
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), progress=state,
            history=history, selected_checkpoint=best_checkpoint,
            sample_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            python_rng=random.getstate(), numpy_rng=np.random.get_state()))
        if args.progress != "off":
            print(f'Validation epoch=0 EPE={state["best_epe_mm"]:.6f} mm '
                  f'best={state["best_epe_mm"]:.6f} mm (epoch=0)', file=sys.stderr, flush=True)
    observations = {}
    print(json.dumps(dict(started=True, variant=cfg["variant"], training_videos=len(train),
        validation_videos=len(validation), total_updates=steps, **{k: info[k] for k in ("parameters", "trainable_parameters")})), flush=True)
    with Progress(steps, "Train", initial=state["global_step"], unit="update",
                  mode=args.progress, interval=args.progress_interval,
                  epoch=f'{state["epoch"]+int(state["position"] < len(train))}/{cfg["epochs"]}',
                  video=f'{state["position"]}/{len(train)}',
                  **(dict(parent_epochs=parent["parent_epochs"]) if parent else {})) as display:
        while state["global_step"] < steps and not state.get("stopped_early", False):
            if state["position"] == len(state["order"]):
                state["order"] = rng.permutation(len(train)).tolist()
                state["position"] = 0
            sample = train[state["order"][state["position"]]]
            if sample["id"] not in observations:
                observations[sample["id"]] = sample_observations(sample)
            began = time.monotonic()
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            result = sequence_update(model, sample, cfg, optimizer, loss_fn, device, observations[sample["id"]],
                                     update_index=parent.get("parent_updates", 0)+state["global_step"]+1,
                                     teacher=teacher)
            scheduler.step()
            state["training_seconds"] += time.monotonic()-began
            state["global_step"] += 1
            state["position"] += 1
            state["image_exposures"] += result["frames"]
            state["order_sha256"] = hashlib.sha256(bytes.fromhex(state["order_sha256"])+sample["id"].encode()).hexdigest()
            epoch_end = state["position"] == len(train)
            row = dict(global_step=state["global_step"], epoch=state["epoch"]+int(epoch_end), id=sample["id"],
                       seconds=time.monotonic()-began, learning_rates=learning_rates, **result)
            display.update(epoch=f'{state["epoch"]+1}/{cfg["epochs"]}',
                           video=f'{state["position"]}/{len(train)}', loss=f'{result["loss"]["total"]:.6f}')
            if parent:
                row.update(cumulative_updates=parent["parent_updates"]+state["global_step"],
                           learning_rates=learning_rates)
            improved = False
            if epoch_end:
                state["epoch"] += 1
                if state["epoch"] % cfg["validation_interval"] == 0 or state["global_step"] == steps:
                    with display.paused():
                        evaluation = evaluate_sequence(model, validation, cfg, device,
                            progress_desc=f'Validation epoch={state["epoch"]}', **evaluation_progress)
                        (run/"validation").mkdir(exist_ok=True)
                        write_json(run/"validation"/f'epoch_{state["epoch"]:03d}.json', evaluation)
                        score = evaluation["proposal"]["summary"]["full/midwall"]["epe_mm"]
                        row["validation_epe_mm"] = score
                        if schedule_mode == "validation_plateau":
                            row["convergence"] = scheduler.validate(score, state["epoch"])
                            state["stopped_early"] = row["convergence"]["stop"]
                        improved = state["best_epe_mm"] is None or score < state["best_epe_mm"]
                        if improved:
                            state["best_epe_mm"] = score
                            state["best_epoch"] = state["epoch"]
                        display.write(f'Validation epoch={state["epoch"]} EPE={score:.6f} mm '
                                      f'best={state["best_epe_mm"]:.6f} mm (epoch={state["best_epoch"]})')
            history.append(row)
            with (run/"history.jsonl").open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            if args.progress == "off":
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
            if improved or epoch_end or state["global_step"] % cfg["checkpoint_interval"] == 0:
                saved = dict(model=model.trainable_state(), config=cfg, epoch=state["epoch"],
                             backbone_sha256=info["backbone_sha256"], best_epe_mm=state["best_epe_mm"])
                if improved:
                    best_checkpoint = copy.deepcopy(saved)
                    atomic_checkpoint(run/"best.pt", best_checkpoint)
                saved.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), progress=state,
                    history=history, selected_checkpoint=best_checkpoint,
                    sample_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    python_rng=random.getstate(), numpy_rng=np.random.get_state())
                atomic_checkpoint(run/"last.pt", saved)
        display.complete("validation_plateau" if state.get("stopped_early") else "maximum_epochs")
    selected = torch.load(run/"best.pt", map_location="cpu", weights_only=False)
    model.load_trainable_state(selected["model"])
    result = evaluate_sequence(model, validation, cfg, device, output_dir=run/"predictions",
                               progress_desc=f'Export best checkpoint epoch={state["best_epoch"]}',
                               **evaluation_progress)
    if not math.isclose(result["proposal"]["summary"]["full/midwall"]["epe_mm"], state["best_epe_mm"], abs_tol=1e-6):
        raise ValueError("Exported best checkpoint disagrees with model selection")
    write_json(run/"validation.json", result)
    write_json(run/"selection.json", dict(best_epoch=state["best_epoch"], best_epe_mm=state["best_epe_mm"],
        checkpoint_sha256=sha256(run/"best.pt"), completed_epochs=state["epoch"], updates=state["global_step"],
        stop_reason="validation_plateau" if state.get("stopped_early") else "maximum_epochs",
        maximum_epochs=cfg["epochs"], learning_rate_schedule=schedule_mode,
        image_exposures=state["image_exposures"], training_seconds=state["training_seconds"],
        sample_order_sha256=state["order_sha256"],
        cumulative_epochs=parent.get("parent_epochs", 0)+state["epoch"],
        cumulative_updates=parent.get("parent_updates", 0)+state["global_step"],
        cumulative_image_exposures=parent.get("parent_image_exposures", 0)+state["image_exposures"],
        cumulative_training_seconds=parent.get("parent_training_seconds", 0.)+state["training_seconds"],
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else None))
    print(json.dumps(dict(completed=True, epochs=state["epoch"], updates=state["global_step"],
                          best_epoch=state["best_epoch"], best_epe_mm=state["best_epe_mm"])), flush=True)
