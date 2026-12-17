"""解析训练阶段的覆盖参数，校验监督、初始化、预算和调度的兼容性。"""

from __future__ import annotations

import math

from maskecho.augmentation.correspondence import IMAGE_MOTION, SYNTHETIC_CORRESPONDENCE
from maskecho.augmentation.paired_warp import MODES as WARP_MODES
from maskecho.augmentation.paired_warp import PAIRED_WARP
from maskecho.utils.experiment import ROOT


def configure_paired_warp(cfg):
    mode, weight = cfg.get("paired_warp", "none"), cfg.get("paired_warp_weight", 0.0)
    if (
        mode not in ("none", *WARP_MODES)
        or not math.isfinite(weight)
        or weight < 0
        or (mode == "none") != (weight == 0)
    ):
        raise ValueError("Paired warp requires a known mode and positive finite weight, or none and zero")
    if mode == "none":
        return
    if (
        not cfg.get("warm_start_checkpoint")
        or cfg.get("pretrained_checkpoint")
        or cfg["variant"] != "P0"
        or cfg["temporal_head"] != "none"
        or cfg.get("refinement_context", "ed") != "ed"
        or cfg.get("training_image_range", "full_cycle") != "full_cycle"
        or cfg.get("synthetic_correspondence_weight", 0.0) != 0
    ):
        raise ValueError(
            "Paired warp requires full-cycle ED pairwise P0 warm-start without synthetic supervision"
        )
    cfg["paired_warp_settings"] = dict(PAIRED_WARP)


def configure_temporal(cfg, args):
    if getattr(args, "train_frame_batch", None) is not None:
        cfg["train_frame_batch"] = args.train_frame_batch
    batch = cfg.get("train_frame_batch", 1)
    if type(batch) is not int or batch < 1:
        raise ValueError("train_frame_batch must be a positive integer")
    previous_variant = cfg["variant"]
    cfg["variant"] = args.variant or cfg["variant"]
    default_head = "none" if cfg["variant"] == "P0" else "bidirectional_gru"
    if previous_variant == cfg["variant"]:
        default_head = cfg.get("temporal_head", default_head)
    cfg["temporal_head"] = args.temporal_head or default_head
    patch = cfg["temporal_head"] == "patch_correlation"
    cfg["temporal_sampling"] = getattr(args, "temporal_sampling", None) or cfg.get(
        "temporal_sampling", "trajectory" if patch else "fixed"
    )
    if patch and cfg["temporal_sampling"] != "trajectory":
        raise ValueError("Patch correlation requires trajectory sampling")
    if patch and cfg["variant"] == "P0":
        raise ValueError("Patch correlation requires a temporal variant such as P1")
    for option in ("patch_pyramid", "patch_smoothing"):
        if getattr(args, option, False):
            cfg[option] = True
        if not isinstance(cfg.get(option, False), bool) or (cfg.get(option) and not patch):
            raise ValueError(f"{option} must be boolean and requires patch_correlation")


def configure_cycle(cfg, args):
    cfg = dict(cfg)
    configure_temporal(cfg, args)
    if args.training_image_range is not None:
        cfg["training_image_range"] = args.training_image_range
    if cfg.get("training_image_range", "full_cycle") == "ed_es" and cfg["temporal_head"] != "none":
        raise ValueError("The image-access comparison uses a pairwise head to keep time encoding unchanged")
    if args.temporal_learning_rate is not None:
        cfg["temporal_learning_rate"] = args.temporal_learning_rate
    if args.warm_start:
        cfg["warm_start_checkpoint"] = str((ROOT / args.warm_start).resolve())
    if args.pretrained_checkpoint:
        cfg["pretrained_checkpoint"] = str((ROOT / args.pretrained_checkpoint).resolve())
    if cfg.get("warm_start_checkpoint") and cfg.get("pretrained_checkpoint"):
        raise ValueError("Warm-start and pretrained initialization are mutually exclusive")
    configure_paired_warp(cfg)
    if cfg["temporal_head"] == "none" and (
        cfg["temporal_sampling"] != "fixed" or "temporal_learning_rate" in cfg
    ):
        raise ValueError("Temporal sampling/learning-rate options require a temporal head")
    if args.pairwise_aux_weight is not None:
        cfg["pairwise_auxiliary_weight"] = args.pairwise_aux_weight
    auxiliary_weight = cfg.get("pairwise_auxiliary_weight", 0.0)
    if (
        not math.isfinite(auxiliary_weight)
        or auxiliary_weight < 0
        or (auxiliary_weight and cfg["temporal_head"] == "none")
    ):
        raise ValueError("Pairwise auxiliary weight must be finite/nonnegative and requires a temporal head")
    if args.image_adjacent_weight is not None:
        cfg["image_adjacent_weight"] = args.image_adjacent_weight
    if args.endpoint_geometry_weight is not None:
        cfg["endpoint_geometry_weight"] = args.endpoint_geometry_weight
    if getattr(args, "wall_arc_weight", None) is not None:
        cfg["wall_arc_weight"] = args.wall_arc_weight
    arc_weight = cfg.get("wall_arc_weight", 0.0)
    if not math.isfinite(arc_weight) or arc_weight < 0:
        raise ValueError("Wall arc weight must be finite and nonnegative")
    adjacent_weight = cfg.get("image_adjacent_weight", 0.0)
    if not math.isfinite(adjacent_weight) or not 0 <= adjacent_weight <= 1:
        raise ValueError("Image adjacent weight must be finite and in [0, 1]")
    deformation_weight = cfg.get("temporal_deformation_weight", 0.0)
    if not math.isfinite(deformation_weight) or deformation_weight < 0:
        raise ValueError("Temporal deformation weight must be finite and nonnegative")
    if cfg.get("temporal_deformation_mode", "strain") not in ("strain", "coordinates"):
        raise ValueError("Temporal deformation mode must be strain or coordinates")
    if deformation_weight:
        if cfg.get("training_image_range", "full_cycle") != "full_cycle":
            raise ValueError("Temporal deformation requires full-cycle training images")
        cfg.setdefault("temporal_deformation_mode", "strain")
    correspondence_weight = cfg.get("synthetic_correspondence_weight", 0.0)
    if not math.isfinite(correspondence_weight) or correspondence_weight < 0:
        raise ValueError("Synthetic correspondence weight must be finite and nonnegative")
    correspondence_mode = cfg.get("synthetic_correspondence_mode", "features")
    if correspondence_mode not in ("features", "final", "stages"):
        raise ValueError("Synthetic correspondence mode must be features, final or stages")
    if correspondence_weight:
        if correspondence_mode == "features" and cfg.get("refinement_features", "stride8") != "stride8":
            raise ValueError("Synthetic correspondence supervises stride8 local features")
        if correspondence_mode != "features" and (
            cfg.get("temporal_head", "none") != "none" or cfg.get("refinement_context", "ed") != "ed"
        ):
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
    phase_calibration = cfg.get("calibration_mode") in (
        "cardiac_basis",
        "anchor_interpolation",
        "anchor_only",
    )
    if phase_calibration and (
        cfg.get("training_image_range", "full_cycle") != "full_cycle"
        or cfg["trajectory_correction"].get("normalization") != "initial"
    ):
        raise ValueError("Phase calibration requires full-cycle images and fixed initial normalization")
    if args.distillation_scope is not None:
        if cfg["variant"] not in ("P3", "P4"):
            raise ValueError("Distillation scope requires P3/P4")
        cfg["distillation_scope"] = args.distillation_scope
    if cfg.get("distillation_scope", "sector") not in ("sector", "myocardial_neighborhood") or (
        cfg.get("distillation_scope", "sector") != "sector" and cfg["variant"] not in ("P3", "P4")
    ):
        raise ValueError("Invalid distillation scope for this variant")
    if args.temporal_constraint_weight is not None:
        if (
            cfg["variant"] not in ("P2", "P3", "P4")
            or not math.isfinite(args.temporal_constraint_weight)
            or args.temporal_constraint_weight < 0
        ):
            raise ValueError("Temporal constraint weight requires P2/P3/P4 and a finite nonnegative value")
        cfg["trajectory_constraints"]["weights"]["temporal"] = args.temporal_constraint_weight
    if (
        cfg.get("calibration_mode") == "anchor_only"
        and cfg["trajectory_constraints"]["weights"]["temporal"] != 0
    ):
        raise ValueError("Anchor-only calibration requires zero temporal weight")
    for argument, key, variants in (
        (args.constraint_weight, "constraint_weight", ("P2",)),
        (args.distillation_weight, "distillation_weight", ("P3", "P4")),
    ):
        if argument is not None:
            if cfg["variant"] not in variants or not math.isfinite(argument) or argument < 0:
                raise ValueError(f"{key} requires {variants} and a finite nonnegative value")
            cfg[key] = argument
    component = args.remove_component
    if component:
        if cfg["variant"] != "P4":
            raise ValueError("Component ablation is defined for P4")
        cfg["trajectory_constraints"]["weights"][component] = 0.0
        if component == "boundary":
            cfg["trajectory_constraints"]["weights"]["relative"] = 0.0
        cfg["removed_component"] = component
    if cfg["epochs"] < 1 or cfg["sequence_mode"] is not True or not 0 <= cfg["warmup_epochs"] < cfg["epochs"]:
        raise ValueError("Sequence configuration requires positive epochs")
    schedule_mode = cfg.get("learning_rate_schedule", "cosine")
    if schedule_mode not in ("cosine", "validation_plateau"):
        raise ValueError("Unknown sequence learning-rate schedule")
    if schedule_mode == "validation_plateau" and cfg["validation_interval"] != 1:
        raise ValueError("Validation-driven stopping requires validation every epoch")
    if any(
        not math.isfinite(cfg[key]) or cfg[key] <= 0
        for key in (
            "lora_learning_rate",
            "head_learning_rate",
            *(["temporal_learning_rate"] if "temporal_learning_rate" in cfg else []),
        )
    ):
        raise ValueError("Learning rates must be finite and positive")
    return cfg


def configure_pretraining(cfg, args):
    cfg = dict(cfg)
    configure_temporal(cfg, args)
    cfg.update(
        training_stage="multisource_pretraining",
        selection_mode=cfg.get("selection_mode", "last"),
    )
    validation_driven = cfg["selection_mode"] == "validation_best"
    require_full_coverage = cfg.get("require_full_coverage", False)
    if require_full_coverage and not validation_driven:
        raise ValueError("Full-coverage selection requires validation-best pretraining")
    if cfg["selection_mode"] not in ("last", "validation_best"):
        raise ValueError("Unknown pretraining selection mode")
    if cfg.get("learning_rate_schedule", "cosine") != (
        "validation_plateau" if validation_driven else "cosine"
    ):
        raise ValueError("Pretraining selection and learning-rate schedule must agree")
    for key in ("epochs", "warmup_epochs", "validation_interval"):
        cfg.pop(key, None)
    if (
        args.warm_start
        or args.pretrained_checkpoint
        or cfg.get("warm_start_checkpoint")
        or cfg.get("pretrained_checkpoint")
    ):
        raise ValueError("Multisource pretraining starts from the public backbone; use --resume to continue")
    if (
        (cfg["variant"], cfg["temporal_head"], cfg["temporal_sampling"])
        not in (("P0", "none", "fixed"), ("P1", "patch_correlation", "trajectory"))
        or not cfg.get("sequence_mode")
        or cfg["motion_head"] != "local_refine"
        or cfg.get("refinement_steps") not in (2, 3)
        or cfg.get("refinement_features", "stride8") != "stride8"
        or cfg.get("refinement_context", "ed") != "ed"
        or cfg.get("refinement_matching", "point") != "point"
        or cfg.get("refinement_resampling", "updated") != "updated"
    ):
        raise ValueError(
            "Pretraining requires P0 or patch_correlation P1 with two or three stride8 ED point-refinement steps"
        )
    if any(
        cfg.get(key, 0.0)
        for key in (
            "temporal_deformation_weight",
            "pairwise_auxiliary_weight",
            "image_adjacent_weight",
            "train_correction",
        )
    ):
        raise ValueError("Pretraining does not use auxiliary cycle losses or calibration")
    if "image_source" in cfg:
        count = cfg["image_videos"]
        if (
            cfg["image_source"] not in ("echonet", "echoxflow")
            or cfg["sources"] != [cfg["image_source"]]
            or validation_driven
            or cfg.get("sampling_mode") != "source_quota_permutation"
            or cfg.get("endpoint_geometry_weight") is not None
            or cfg.get("synthetic_correspondence_weight", 0) != 0
            or (count is not None and (type(count) is not int or not 1 <= count <= cfg["max_steps"]))
        ):
            raise ValueError(
                "Image pretraining requires a single source, fixed budget covering all selected videos and no mask loss"
            )
        cfg["image_motion"] = dict(IMAGE_MOTION)
        cfg.pop("loss", None)
    elif (
        cfg.get("endpoint_geometry_weight") is not None
        or cfg.get("synthetic_correspondence_mode", "features") != "features"
        or not math.isfinite(cfg["synthetic_correspondence_weight"])
        or cfg["synthetic_correspondence_weight"] <= 0
    ):
        raise ValueError(
            "Multisource pretraining requires the synthetic features objective and equal anchor weights"
        )
    if (cfg["image_size"], cfg["grid_size"], cfg["lora_rank"]) != (448, 29, 8):
        raise ValueError("Multisource pretraining uses 448px images, 29 controls and rank8 LoRA")
    steps, warmup = cfg["max_steps"], cfg["warmup_steps"]
    if not isinstance(steps, int) or not isinstance(warmup, int) or not 0 <= warmup < steps:
        raise ValueError("Pretraining requires 0 <= warmup_steps < max_steps")
    if validation_driven:
        interval, minimum = cfg["validation_interval_steps"], cfg["min_steps"]
        scheduling_interval = cfg.get("scheduling_interval_steps", interval)
        selection_minimum = cfg.get("selection_min_steps", minimum if require_full_coverage else 0)
        if (
            not isinstance(interval, int)
            or not isinstance(scheduling_interval, int)
            or not isinstance(minimum, int)
            or not 0 < interval <= scheduling_interval <= steps
            or scheduling_interval % interval
            or not warmup < scheduling_interval
            or not 0 < minimum <= steps
        ):
            raise ValueError("Invalid pretraining validation/scheduling interval or minimum update budget")
        if not isinstance(selection_minimum, int) or not 0 <= selection_minimum <= steps:
            raise ValueError("Invalid pretraining minimum selection budget")
        if cfg["validation_schedule"]["min_epochs"] != math.ceil(minimum / scheduling_interval):
            raise ValueError("Pretraining minimum scheduling count must match min_steps")
    if not isinstance(cfg["checkpoint_interval"], int) or cfg["checkpoint_interval"] < 1:
        raise ValueError("Checkpoint interval must be a positive number of updates")
    for key in ("lora_learning_rate", "head_learning_rate"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("Learning rates must be finite and positive")
    if "image_source" not in cfg:
        cfg["synthetic_correspondence"] = dict(SYNTHETIC_CORRESPONDENCE)
        cfg["synthetic_correspondence_mode"] = "features"
    return cfg
