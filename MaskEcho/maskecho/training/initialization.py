"""验证父模型、数据与权重兼容性，切换训练阶段并冻结教师。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from maskecho.models.matching import MotionProposal
from maskecho.utils.experiment import sha256


def initialize_sequence_from_checkpoint(model, path, info):
    """同一数据协议下开启新阶段；允许完整时序分支或零初始化匹配残差。"""
    path = Path(path).resolve()
    previous = json.loads((path.parent / "run.json").read_text())
    for key in ("data_fingerprint", "training_file_sha256", "backbone_sha256", "backbone_source_sha256"):
        if info[key] != previous[key]:
            raise ValueError(f"Warm-start mismatch: {key}")
    if info["config"].get("training_image_range", "full_cycle") != previous["config"].get(
        "training_image_range", "full_cycle"
    ):
        raise ValueError("Warm-start mismatch: training_image_range")
    if previous["config"].get("temporal_head") == "patch_correlation":
        for option in ("patch_pyramid", "patch_smoothing"):
            if previous["config"].get(option, False) != info["config"].get(option, False):
                raise ValueError(f"Warm-start mismatch: {option}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["config"] != previous["config"] or saved["backbone_sha256"] != info["backbone_sha256"]:
        raise ValueError("Warm-start checkpoint does not match its run metadata")
    if info["config"].get("paired_warp", "none") != "none":
        # 共同起点必须独立从公开骨干训练。形状相同的参数也可能采用不同的匹配算法。
        allowed = {
            "run_dir",
            "epochs",
            "lora_learning_rate",
            "head_learning_rate",
            "warm_start_checkpoint",
            "paired_warp",
            "paired_warp_settings",
            "paired_warp_weight",
        }
        base, current = previous["config"], info["config"]
        if (
            previous.get("initialization")
            or previous.get("pretrained_initialization")
            or base.get("paired_warp", "none") != "none"
            or any(base.get(key) != current.get(key) for key in (base.keys() | current.keys()) - allowed)
        ):
            raise ValueError("Paired warp requires an unaugmented common start with identical model and data")
    progress = saved["progress"]
    count = info.get("updates_per_epoch", len(info["train_records"]))
    if (
        previous.get("updates_per_epoch", len(info["train_records"])) != count
        or progress["epoch"] < 1
        or saved["epoch"] != progress["epoch"]
        or progress["position"] != len(progress["order"])
        or len(progress["order"]) != count
        or progress["global_step"] != progress["epoch"] * count
    ):
        raise ValueError("Warm-start requires a checkpoint at the end of a complete training epoch")
    names = {name for name, value in model.named_parameters() if value.requires_grad}
    missing, unexpected = names - set(saved["model"]), set(saved["model"]) - names
    if unexpected or any(
        not name.startswith(("temporal.", "fine_projection.", "adjacent_projection.")) for name in missing
    ):
        raise ValueError("Warm-start parameter mismatch outside a new temporal or matching branch")
    for prefix, config_key, old_default, module in (
        ("temporal.", "temporal_head", "none", model.temporal),
        ("fine_projection.", "refinement_features", "stride8", getattr(model, "fine_projection", None)),
        ("adjacent_projection.", "refinement_context", "ed", getattr(model, "adjacent_projection", None)),
    ):
        added = {name for name in missing if name.startswith(prefix)}
        if added and (
            saved["config"].get(config_key, old_default) != old_default
            or module is None
            or added != {name for name in names if name.startswith(prefix)}
        ):
            raise ValueError("Warm-start only permits a complete new temporal or matching branch")
        if (
            added
            and prefix in ("fine_projection.", "adjacent_projection.")
            and any(p.count_nonzero() for p in module.parameters())
        ):
            raise ValueError("Warm-start matching residual must be zero initialized")
    model.load_state_dict(saved["model"], strict=False)
    parent = previous.get("initialization", {})
    initialization = dict(
        checkpoint=str(path),
        checkpoint_sha256=sha256(path),
        run_sha256=sha256(path.parent / "run.json"),
        new_parameters=sorted(missing),
        optimizer="reset",
        sample_order="continue_parent",
        parent_variant=saved["config"]["variant"],
        parent_epochs=parent.get("parent_epochs", 0) + progress["epoch"],
        parent_updates=parent.get("parent_updates", 0) + progress["global_step"],
        parent_image_exposures=parent.get("parent_image_exposures", 0) + progress["image_exposures"],
        parent_training_seconds=parent.get("parent_training_seconds", 0.0) + progress["training_seconds"],
    )
    return initialization, saved["sample_rng"]


def initialize_pretrained_sequence(model, path, info):
    """只迁移匹配结构的权重，重置优化器并核对留出集、选模记录和模型配置。"""
    path = Path(path).resolve()
    previous = json.loads((path.parent / "run.json").read_text())
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if previous["config"].get("training_stage") != "multisource_pretraining":
        raise ValueError("Pretrained initialization requires a multisource pretraining run")
    for key in ("backbone_sha256", "backbone_source_sha256"):
        if info[key] != previous[key]:
            raise ValueError(f"Pretrained initialization mismatch: {key}")
    if (
        saved["config"] != previous["config"]
        or saved["backbone_sha256"] != info["backbone_sha256"]
        or saved["data_fingerprint"] != previous["data_fingerprint"]
        or saved.get("audited_target_fingerprint") != previous.get("audited_target_fingerprint")
    ):
        raise ValueError("Pretrained checkpoint does not match its run metadata")
    if previous.get("audited_target_fingerprint") != info["data_fingerprint"]:
        raise ValueError("Pretraining isolation audit used a different target cohort")
    selection_mode = saved["config"].get("selection_mode", "last")
    completed_updates = saved["global_step"]
    if selection_mode == "last" and completed_updates != saved["config"]["max_steps"]:
        raise ValueError("Pretrained initialization requires the completed fixed update budget")
    selection_path = path.parent / "selection.json"
    if not selection_path.is_file():
        raise ValueError("Pretrained initialization requires a completed pretraining selection record")
    selection = json.loads(selection_path.read_text())
    if (
        selection.get("completed") is not True
        or selection.get("selection") != selection_mode
        or selection.get("checkpoint") != path.name
        or selection.get("checkpoint_sha256") != sha256(path)
    ):
        raise ValueError("Pretrained selection record does not match the completed stage and checkpoint")
    if selection_mode == "last":
        if selection.get("updates") != completed_updates:
            raise ValueError("Pretrained final checkpoint differs from the completed selection")
        if "image_source" in saved["config"] and (
            selection.get("annotation_exposures") != 0
            or selection.get("unique_video_records") != len(previous["train_records"])
            or selection.get("data_coverage", {}).get("complete") is not True
        ):
            raise ValueError("Image pretraining requires coverage of every selected video without labels")
    elif selection_mode == "validation_best":
        completed_updates = selection["updates"]
        selection_minimum = saved["config"].get(
            "selection_min_steps",
            saved["config"]["min_steps"] if saved["config"].get("require_full_coverage", False) else 0,
        )
        if (
            selection["best_step"] != saved["global_step"]
            or selection["best_epe_mm"] != saved["best_epe_mm"]
            or not selection_minimum
            <= saved["global_step"]
            <= completed_updates
            <= saved["config"]["max_steps"]
            or completed_updates < saved["config"]["min_steps"]
            or selection["stop_reason"] not in ("validation_plateau", "maximum_steps")
            or (
                selection["stop_reason"] == "maximum_steps"
                and completed_updates != saved["config"]["max_steps"]
            )
        ):
            raise ValueError("Pretrained selection record does not match the completed stage and checkpoint")
        if previous.get("validation", {}).get("data_fingerprint") != info["data_fingerprint"]:
            raise ValueError("Pretrained model selection used a different target validation cohort")
        validation = json.loads((path.parent / selection["validation_file"]).read_text())
        if validation["proposal"]["summary"]["full/midwall"]["epe_mm"] != selection["best_epe_mm"]:
            raise ValueError("Pretrained selection score does not match the validation result")
        if saved["config"].get("require_full_coverage", False):
            coverage = saved.get("data_coverage", {})
            records = previous["train_records"]
            groups = {(r["dataset_id"], r.get("sampling_group", r["id"])) for r in records}
            if (
                coverage.get("complete") is not True
                or coverage.get("eligible_records") != len(records)
                or coverage.get("unique_records") != len(records)
                or coverage.get("eligible_groups") != len(groups)
                or coverage.get("unique_groups") != len(groups)
                or coverage.get("first_full_coverage_step") is None
                or not 1 <= coverage["first_full_coverage_step"] <= saved["global_step"]
                or selection.get("selected_data_coverage") != coverage
                or validation.get("selection_eligible") is not True
                or validation.get("data_coverage") != coverage
            ):
                raise ValueError("Pretrained checkpoint has not verified full record and variant coverage")
    else:
        raise ValueError("Unknown pretrained checkpoint selection mode")
    defaults = dict(
        sequence_mode=False,
        image_size=448,
        grid_size=29,
        lora_rank=None,
        lora_alpha=None,
        backbone_revision=None,
        correlation_temperature=None,
        motion_head="direct",
        temporal_head="none",
        temporal_hidden=64,
        patch_pyramid=False,
        patch_smoothing=False,
        refinement_steps=1,
        refinement_features="stride8",
        refinement_context="ed",
        refinement_matching="point",
        refinement_resampling="updated",
        refinement_statistics="none",
        refinement_aggregation="none",
        aggregation_dim=32,
        aggregation_sigma_px=64.0,
        aggregation_eps=1e-3,
        temporal_sampling="fixed",
    )
    for key, default in defaults.items():
        if info["config"].get(key, default) != saved["config"].get(key, default):
            raise ValueError(f"Pretrained architecture mismatch: {key}")
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if set(parameters) != set(saved["model"]) or any(
        parameters[name].shape != value.shape or parameters[name].dtype != value.dtype
        for name, value in saved["model"].items()
    ):
        raise ValueError("Pretrained trainable parameter names, shapes or dtypes do not match")
    model.load_trainable_state(saved["model"])
    return dict(
        checkpoint=str(path),
        checkpoint_sha256=sha256(path),
        run_sha256=sha256(path.parent / "run.json"),
        data_fingerprint=previous["data_fingerprint"],
        updates=saved["global_step"],
        selection=selection_mode,
        completed_updates=completed_updates,
        optimizer="reset",
        sample_order="reset",
        sample_seed=info["config"].get("data_seed", info["config"]["seed"]),
    )


def initialize_cycle_model(cfg, info, device):
    model = MotionProposal(cfg).to(device)
    parent_sample_rng = None
    if cfg.get("warm_start_checkpoint"):
        info["initialization"], parent_sample_rng = initialize_sequence_from_checkpoint(
            model, cfg["warm_start_checkpoint"], info
        )
    if cfg.get("pretrained_checkpoint"):
        info["pretrained_initialization"] = initialize_pretrained_sequence(
            model, cfg["pretrained_checkpoint"], info
        )
    # 必须在恢复学生断点前复制父模型。深拷贝不消耗随机流，也不把教师参数加入优化器。
    teacher = None
    if cfg.get("paired_warp", "none") != "none":
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        info["paired_teacher_sha256"] = info["initialization"]["checkpoint_sha256"]
    shared_digest, initial_digest = hashlib.sha256(), hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            content = name.encode() + parameter.detach().cpu().numpy().tobytes()
            initial_digest.update(content)
            if not name.startswith(
                (
                    "temporal.",
                    "fine_projection.",
                    "adjacent_projection.",
                    "patch_projection.",
                    "refinement.statistics_projection.",
                    "refinement.aggregation.",
                )
            ):
                shared_digest.update(content)
    info.update(
        initial_shared_parameter_sha256=shared_digest.hexdigest(),
        initial_parameter_sha256=initial_digest.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    return model, teacher, parent_sample_rng
