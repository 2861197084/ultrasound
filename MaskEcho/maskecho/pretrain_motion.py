"""多源成人A4C稀疏mask预训练；梯度仅来自弱监督，可用目标验证EPE选模。"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time

import numpy as np
import torch

from .correspondence import SYNTHETIC_CORRESPONDENCE
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .motion import MotionProposal
from .motion_loss import MotionLoss
from .observations import sample_observations
from .progress import Progress
from .train_sequence import ValidationSchedule, sequence_update


def source_sampling(records):
    """按冻结的合格视频数平方根抽来源，来源内有放回均匀抽视频。"""
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(record["dataset_id"], []).append(index)
    if not groups:
        raise ValueError("Multisource pretraining has no eligible training samples")
    sources = sorted(groups)
    weights = np.sqrt([len(groups[source]) for source in sources])
    probabilities = weights/weights.sum()
    return sources, groups, probabilities


def next_pretraining_index(sources, groups, probabilities, rng):
    source = sources[int(rng.choice(len(sources), p=probabilities))]
    return source, int(rng.choice(groups[source]))


class SourceQuotaSampler:
    """固定来源配额，来源内无放回轮转；同病例的合成版本交替读取。"""
    def __init__(self, records, steps, rng):
        self.rng = rng
        self.groups = {}
        for index, record in enumerate(records):
            self.groups.setdefault(record["dataset_id"], {}).setdefault(
                record.get("sampling_group", record["id"]), []).append(index)
        self.sources = sorted(self.groups)
        if not self.sources:
            raise ValueError("Quota sampling requires nonempty sources")
        for source in self.sources:
            for group, indices in self.groups[source].items():
                indices.sort(key=lambda i: (records[i].get("variant") != "clean", records[i]["id"]))
                if len(indices) > 1 and (source != "synthetic_camus" or
                        sorted(records[i].get("variant", "") for i in indices) != ["artifact", "clean"]):
                    raise ValueError(f"Unexpected repeated sampling group: {source}/{group}")
        counts = np.array([len(self.groups[source]) for source in self.sources])
        self.probabilities = np.sqrt(counts)/np.sqrt(counts).sum()
        ideal = steps*self.probabilities
        counts = np.floor(ideal).astype(np.int64)
        for index in np.argsort(-(ideal-counts), kind="stable")[:steps-int(counts.sum())]:
            counts[index] += 1
        self.quotas = dict(zip(self.sources, map(int, counts)))
        self.record_count = len(records)
        self.group_count = sum(len(groups) for groups in self.groups.values())
        source_order = np.repeat(np.arange(len(self.sources)), counts)
        rng.shuffle(source_order)
        self.state = dict(source_order=source_order.tolist(), position=0,
            orders={source: [] for source in self.sources},
            cursors={source: 0 for source in self.sources},
            visits={source: {group: 0 for group in self.groups[source]} for source in self.sources},
            unique_records=0, unique_groups=0, first_full_coverage_step=None)

    def next(self):
        state = self.state
        if state["position"] >= len(state["source_order"]):
            raise StopIteration("Pretraining source quotas exhausted")
        source = self.sources[state["source_order"][state["position"]]]
        if state["cursors"][source] == len(state["orders"][source]):
            keys = sorted(self.groups[source])
            state["orders"][source] = [keys[i] for i in self.rng.permutation(len(keys))]
            state["cursors"][source] = 0
        group = state["orders"][source][state["cursors"][source]]
        variants = self.groups[source][group]
        index = variants[state["visits"][source][group] % len(variants)]
        state["unique_records"] += int(state["visits"][source][group] < len(variants))
        state["unique_groups"] += int(state["visits"][source][group] == 0)
        state["visits"][source][group] += 1
        state["cursors"][source] += 1
        state["position"] += 1
        if state["unique_records"] == self.record_count and state["first_full_coverage_step"] is None:
            state["first_full_coverage_step"] = state["position"]
        return source, index

    def coverage(self):
        return dict(eligible_records=self.record_count, eligible_groups=self.group_count,
                    unique_records=self.state["unique_records"], unique_groups=self.state["unique_groups"],
                    complete=self.state["unique_records"] == self.record_count,
                    first_full_coverage_step=self.state["first_full_coverage_step"])

    def state_dict(self):
        return copy.deepcopy(self.state)

    def load_state_dict(self, state):
        if (len(state["source_order"]) != sum(self.quotas.values())
                or {self.sources[i]: state["source_order"].count(i) for i in range(len(self.sources))} != self.quotas
                or set(state["orders"]) != set(self.sources)):
            raise ValueError("Sampling state does not match frozen source quotas")
        records = sum(min(state["visits"][source][group], len(indices))
                      for source, groups in self.groups.items() for group, indices in groups.items())
        groups = sum(value > 0 for visits in state["visits"].values() for value in visits.values())
        if (state["unique_records"] != records or state["unique_groups"] != groups
                or (records == self.record_count) != (state["first_full_coverage_step"] is not None)
                or (state["first_full_coverage_step"] is not None
                    and not 1 <= state["first_full_coverage_step"] <= state["position"])):
            raise ValueError("Sampling coverage does not match record visits")
        self.state = copy.deepcopy(state)


def run_pretraining(cfg, args):
    from .pretraining_data import MultisourceMaskDataset
    from .train_motion import atomic_checkpoint, learning_rate_multiplier

    cfg = dict(cfg)
    cfg.update(training_stage="multisource_pretraining", selection_mode=cfg.get("selection_mode", "last"),
               variant=args.variant or cfg["variant"], temporal_head=args.temporal_head or cfg["temporal_head"])
    validation_driven = cfg["selection_mode"] == "validation_best"
    require_full_coverage = cfg.get("require_full_coverage", False)
    if require_full_coverage and not validation_driven:
        raise ValueError("Full-coverage selection requires validation-best pretraining")
    if cfg["selection_mode"] not in ("last", "validation_best"):
        raise ValueError("Unknown pretraining selection mode")
    if cfg.get("learning_rate_schedule", "cosine") != ("validation_plateau" if validation_driven else "cosine"):
        raise ValueError("Pretraining selection and learning-rate schedule must agree")
    for key in ("epochs", "warmup_epochs", "validation_interval"):
        cfg.pop(key, None)
    if args.warm_start or args.pretrained_checkpoint or cfg.get("warm_start_checkpoint") or cfg.get("pretrained_checkpoint"):
        raise ValueError("Multisource pretraining starts from the public backbone; use --resume to continue")
    if (cfg["variant"] != "P0" or cfg["temporal_head"] != "none" or not cfg.get("sequence_mode")
            or cfg["motion_head"] != "local_refine" or cfg.get("refinement_steps") not in (2, 3)
            or cfg.get("refinement_features", "stride8") != "stride8"
            or cfg.get("refinement_context", "ed") != "ed"
            or cfg.get("refinement_matching", "point") != "point"
            or cfg.get("refinement_resampling", "updated") != "updated"):
        raise ValueError("Multisource pretraining requires P0 with two or three stride8 ED point-refinement steps")
    if any(cfg.get(key, 0.) for key in ("temporal_deformation_weight", "pairwise_auxiliary_weight",
                                      "image_adjacent_weight", "train_correction")):
        raise ValueError("Multisource pretraining only uses the mask/image and synthetic feature objectives")
    if (cfg.get("endpoint_geometry_weight") is not None
            or cfg.get("synthetic_correspondence_mode", "features") != "features"
            or not math.isfinite(cfg["synthetic_correspondence_weight"])
            or cfg["synthetic_correspondence_weight"] <= 0):
        raise ValueError("Multisource pretraining requires the synthetic features objective and equal anchor weights")
    if (cfg["image_size"], cfg["grid_size"], cfg["lora_rank"]) != (448, 29, 8):
        raise ValueError("Multisource pretraining uses 448px images, 29 controls and rank8 LoRA")
    steps, warmup = cfg["max_steps"], cfg["warmup_steps"]
    if not isinstance(steps, int) or not isinstance(warmup, int) or not 0 <= warmup < steps:
        raise ValueError("Pretraining requires 0 <= warmup_steps < max_steps")
    if validation_driven:
        interval, minimum = cfg["validation_interval_steps"], cfg["min_steps"]
        scheduling_interval = cfg.get("scheduling_interval_steps", interval)
        selection_minimum = cfg.get("selection_min_steps", minimum if require_full_coverage else 0)
        if (not isinstance(interval, int) or not isinstance(scheduling_interval, int)
                or not isinstance(minimum, int) or not 0 < interval <= scheduling_interval <= steps
                or scheduling_interval % interval or not warmup < scheduling_interval
                or not 0 < minimum <= steps):
            raise ValueError("Invalid pretraining validation/scheduling interval or minimum update budget")
        if not isinstance(selection_minimum, int) or not 0 <= selection_minimum <= steps:
            raise ValueError("Invalid pretraining minimum selection budget")
        if cfg["validation_schedule"]["min_epochs"] != math.ceil(minimum/scheduling_interval):
            raise ValueError("Pretraining minimum scheduling count must match min_steps")
    if not isinstance(cfg["checkpoint_interval"], int) or cfg["checkpoint_interval"] < 1:
        raise ValueError("Checkpoint interval must be a positive number of updates")
    for key in ("lora_learning_rate", "head_learning_rate"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("Learning rates must be finite and positive")
    cfg["synthetic_correspondence"] = dict(SYNTHETIC_CORRESPONDENCE)
    cfg["synthetic_correspondence_mode"] = "features"
    cfg["temporal_sampling"] = "fixed"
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
    train = MultisourceMaskDataset(root, split="train", sources=cfg.get("sources"))
    sources, groups, probabilities = source_sampling(train.records)
    rng = np.random.default_rng(cfg.get("data_seed", cfg["seed"]))
    sampling_mode = cfg.get("sampling_mode", "with_replacement")
    if sampling_mode not in ("with_replacement", "source_quota_permutation"):
        raise ValueError("Unknown pretraining sampling mode")
    sampler = SourceQuotaSampler(train.records, steps, rng) if sampling_mode == "source_quota_permutation" else None
    if require_full_coverage and sampler is None:
        raise ValueError("Full-coverage selection requires source quota permutation sampling")
    if sampler is not None:
        sources, probabilities = sampler.sources, sampler.probabilities
    manifest = json.loads((root/"manifest.json").read_text())
    if validation_driven and manifest["schema"] != "multisource_sparse_masks_v2":
        raise ValueError("Validation-driven pretraining requires the audited v2 data manifest")
    if manifest["schema"] == "multisource_sparse_masks_v2":
        supported = {"echonet_dynamic", "camus", "cardiacudc", "synthetic_camus", "segrwma", "hmcqu"}
        declared = set(manifest["sources"])
        selected_sources = declared if cfg.get("sources") is None else set(cfg["sources"])
        if (not declared or not declared <= supported
                or declared != {record["dataset_id"] for record in manifest["records"]}
                or not selected_sources <= declared or set(sources) != selected_sources):
            raise ValueError("The v2 manifest source declarations and selected training sources do not match")
        audit = manifest.get("image_audit", {})
        heldout = json.loads((ROOT/cfg["heldout_data_root"]/"manifest.json").read_text())
        heldout_count = sum(r["split"] in ("validation", "test") for r in heldout["records"])
        if (audit.get("passed") is not True or audit.get("cache_records_checked") != len(manifest["records"])
                or audit.get("echoxflow_heldout_records") != heldout_count or audit.get("matches") != []
                or audit.get("echoxflow_manifest_fingerprint") != heldout["fingerprint"]):
            raise ValueError("The v2 data have not passed the frozen EchoXFlow isolation audit")
    files = {record["id"]: sha256(root/record["training_file"]) for record in train.records}
    if any(files[record["id"]] != record["sha256"] for record in train.records):
        raise ValueError("A pretraining file does not match the frozen manifest SHA256")
    source_files = [str(path.relative_to(ROOT)) for path in sorted((ROOT/"maskecho").glob("*.py"))]
    info = provenance(cfg, source_files+["requirements-train.txt", "requirements-data.txt"])
    info.update(data_fingerprint=manifest["fingerprint"], manifest_sha256=sha256(root/"manifest.json"),
        training_file_sha256=files, train_records=train.records,
        backbone_sha256=sha256(ROOT/cfg["backbone_weights"]),
        backbone_source_sha256={str(path.relative_to(ROOT)): sha256(path)
            for path in (ROOT/cfg["backbone_repo"]).rglob("*.py")},
        source_sampling={source: dict(eligible_samples=len(groups[source]), probability=float(probability),
                         **(dict(eligible_groups=len(sampler.groups[source]), updates=sampler.quotas[source])
                            if sampler else {}))
                         for source, probability in zip(sources, probabilities)},
        source_sampling_rule=("sqrt(unique_source_groups); largest_remainder_quotas; shuffled_no_replacement_cycles; alternate_variants"
                              if sampler else "sqrt(eligible_source_count); uniform_with_replacement_within_source"),
        reference_use=("训练梯度不读取点轨迹；仅EchoXFlow验证轨迹用于降学习率、早停和选模"
                       if validation_driven else "不读取任何真实点轨迹；固定更新预算选择last，无验证选模"),
        label_budget=("每段最多16真实帧，2至16张区域或轮廓标注，具体帧号由冻结清单确定"
                      if manifest["schema"] == "multisource_sparse_masks_v2" else
                      "按真实时间排序的两标注端点片段，每段仅两张端点mask；图像帧由冻结数据配置确定"),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    validation = None
    if validation_driven:
        from .dataset import SparseMaskDataset
        validation_root = ROOT/cfg["validation_data_root"]
        validation = SparseMaskDataset(validation_root, "validation")
        validation_manifest = json.loads((validation_root/"manifest.json").read_text())
        if (not len(validation) or validation.schema != 2
                or validation_manifest["fingerprint"] != heldout["fingerprint"]):
            raise ValueError("Pretraining validation must use the audited full-cycle target cohort")
        info["validation"] = dict(data_fingerprint=validation_manifest["fingerprint"],
            manifest_sha256=sha256(validation_root/"manifest.json"), records=validation.records,
            training_file_sha256={r["id"]: sha256(validation_root/r["training_file"]) for r in validation.records},
            reference_file_sha256={r["id"]: sha256(validation_root/"evaluation"/f'{r["id"]}.npz')
                                   for r in validation.records})
    model = MotionProposal(cfg).to(device)
    initial = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            initial.update(name.encode()+parameter.detach().cpu().numpy().tobytes())
    info.update(initial_parameter_sha256=initial.hexdigest(), parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if args.resume:
        previous = json.loads((run/"run.json").read_text())
        for key in ("config", "source_sha256", "data_fingerprint", "manifest_sha256", "training_file_sha256",
                    "backbone_sha256", "backbone_source_sha256", "source_sampling", "initial_parameter_sha256"):
            if info[key] != previous[key]:
                raise ValueError(f"Resume mismatch: {key}")
        if info.get("validation") != previous.get("validation"):
            raise ValueError("Resume mismatch: validation cohort")
    else:
        run.mkdir(parents=True, exist_ok=False)
        save_run(run, info)
    lora, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (lora if name.startswith("backbone.") else head).append(parameter)
    optimizer = torch.optim.AdamW([dict(params=lora, lr=cfg["lora_learning_rate"]),
        dict(params=head, lr=cfg["head_learning_rate"])], weight_decay=cfg["weight_decay"])
    scheduler = (ValidationSchedule(optimizer, warmup, cfg["validation_schedule"])
                 if validation_driven else torch.optim.lr_scheduler.LambdaLR(optimizer,
                     lambda step: learning_rate_multiplier(step, warmup, steps)))
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    state = dict(global_step=0, source_draws={source: 0 for source in sources}, image_exposures=0,
                 order_sha256=hashlib.sha256(b"").hexdigest(), training_seconds=0.,
                 peak_allocated_mib=0. if device.type == "cuda" else None)
    if validation_driven:
        state.update(best_epe_mm=None, best_step=None, validation_checks=0, scheduling_checks=0,
                     stopped_early=False)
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
        if sampler is not None:
            sampler.load_state_dict(saved["sampling_state"])
        state, history = saved["progress"], saved["history"]
        if validation_driven:
            state.setdefault("scheduling_checks", state["validation_checks"])
            best_checkpoint = saved["selected_checkpoint"]
            if best_checkpoint is None:
                if (state["best_step"] is not None or state["best_epe_mm"] is not None
                        or state.get("selection_eligible", False)):
                    raise ValueError("Missing selected checkpoint after selection eligibility")
                # 原子 last.pt 是恢复依据；清除尚未提交到 last.pt 的较晚 best.pt。
                (run/"best.pt").unlink(missing_ok=True)
            else:
                if best_checkpoint["global_step"] != state["best_step"]:
                    raise ValueError("Selected checkpoint does not match pretraining progress")
                atomic_checkpoint(run/"best.pt", best_checkpoint)
        if scheduler.last_epoch != state["global_step"] or sum(state["source_draws"].values()) != state["global_step"]:
            raise ValueError("Pretraining scheduler/sampler progress does not match checkpoint")
        if sampler is not None and sampler.state["position"] != state["global_step"]:
            raise ValueError("Source quota cursor does not match checkpoint")
        (run/"history.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n" for row in history))

    def model_checkpoint():
        return dict(model=model.trainable_state(), config=cfg, global_step=state["global_step"],
                    backbone_sha256=info["backbone_sha256"], data_fingerprint=info["data_fingerprint"],
                    **(dict(data_coverage=sampler.coverage()) if require_full_coverage else {}))

    def save_last():
        saved = dict(**model_checkpoint(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            progress=state, history=history, sample_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            sampling_state=sampler.state_dict() if sampler is not None else None,
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            python_rng=random.getstate(), numpy_rng=np.random.get_state())
        if validation_driven:
            saved["selected_checkpoint"] = best_checkpoint
        atomic_checkpoint(run/"last.pt", saved)

    def validate():
        from .evaluate_motion import evaluate_sequence
        nonlocal best_checkpoint
        result = evaluate_sequence(model, validation, cfg, device, progress=args.progress,
            progress_interval=args.progress_interval, progress_desc=f'Validation step {state["global_step"]}')
        (run/"validation").mkdir(exist_ok=True)
        score = result["proposal"]["summary"]["full/midwall"]["epe_mm"]
        if not math.isfinite(score):
            raise FloatingPointError("Validation EPE must be finite")
        state["validation_checks"] += int(state["global_step"] > 0)
        scheduling_due = (state["global_step"] % scheduling_interval == 0
                          or (scheduling_interval == interval and state["global_step"] == steps))
        convergence = None
        if scheduling_due:
            state["scheduling_checks"] += int(state["global_step"] > 0)
            convergence = scheduler.validate(score, state["scheduling_checks"])
        eligible = (state["global_step"] >= selection_minimum
                    and (not require_full_coverage or sampler.coverage()["complete"]))
        state["selection_eligible"] = eligible
        state["stopped_early"] = (eligible and state["global_step"] >= minimum
                                  and scheduling_due and convergence["stop"])
        if eligible and (state["best_epe_mm"] is None or score < state["best_epe_mm"]):
            state.update(best_epe_mm=score, best_step=state["global_step"])
            best_checkpoint = copy.deepcopy(dict(**model_checkpoint(), best_epe_mm=score))
            atomic_checkpoint(run/"best.pt", best_checkpoint)
        if require_full_coverage:
            result.update(selection_eligible=eligible, data_coverage=sampler.coverage())
        result.update(scheduling_check=scheduling_due, scheduling_checks=state["scheduling_checks"])
        write_json(run/"validation"/f'step_{state["global_step"]:06d}.json', result)
        return dict(validation_epe_mm=score, convergence=convergence, selection_eligible=eligible,
                    scheduling_check=scheduling_due, scheduling_checks=state["scheduling_checks"])

    if validation_driven and not args.resume:
        initial_validation = validate()
        save_last()
        print(json.dumps(dict(initial_validation=initial_validation)), flush=True)
    print(json.dumps(dict(started=True, total_updates=steps, training_videos=len(train),
        source_sampling=info["source_sampling"], parameters=info["parameters"],
        trainable_parameters=info["trainable_parameters"])), flush=True)
    with Progress(steps, "Pretrain", initial=state["global_step"], unit="update",
                  mode=args.progress, interval=args.progress_interval) as display:
        while state["global_step"] < steps and not state.get("stopped_early", False):
            source, index = sampler.next() if sampler is not None else next_pretraining_index(sources, groups, probabilities, rng)
            sample = train[index]
            began = time.monotonic()
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            result = sequence_update(model, sample, cfg, optimizer, loss_fn, device, sample_observations(sample),
                                     update_index=state["global_step"]+1)
            scheduler.step()
            elapsed = time.monotonic()-began
            state["global_step"] += 1
            state["source_draws"][source] += 1
            state["image_exposures"] += result["frames"]
            state["training_seconds"] += elapsed
            if device.type == "cuda":
                state["peak_allocated_mib"] = max(state["peak_allocated_mib"],
                    torch.cuda.max_memory_allocated(device)/1024**2)
            state["order_sha256"] = hashlib.sha256(bytes.fromhex(state["order_sha256"])+sample["id"].encode()).hexdigest()
            row = dict(global_step=state["global_step"], dataset_id=source, id=sample["id"], seconds=elapsed,
                       learning_rates=learning_rates, annotations=len(sample["mask_frame_indices"]),
                       sampling_group=train.records[index].get("sampling_group", sample["id"]), **result)
            display.update(source=source, loss=f'{result["loss"]["total"]:.6f}')
            validation_due = validation_driven and (state["global_step"] % interval == 0 or state["global_step"] == steps)
            if validation_due:
                with display.paused():
                    row.update(validate())
                    display.write(f'Validation step {state["global_step"]}: EPE={row["validation_epe_mm"]:.6f} mm; '
                                  f'best step={state["best_step"]}; stagnant={scheduler.stagnant_epochs}')
            history.append(row)
            with (run/"history.jsonl").open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            if args.progress == "off":
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
            if validation_due or state["global_step"] % cfg["checkpoint_interval"] == 0 or state["global_step"] == steps:
                save_last()
        stop_reason = "validation_plateau" if state.get("stopped_early") else "maximum_steps"
        display.complete(stop_reason)
    selected = "best.pt" if validation_driven else "final.pt"
    if validation_driven and best_checkpoint is None:
        raise RuntimeError("Pretraining budget ended without a checkpoint eligible for selection")
    if not validation_driven:
        atomic_checkpoint(run/selected, model_checkpoint())
    selection = dict(completed=True, selection=cfg["selection_mode"], checkpoint=selected,
        checkpoint_sha256=sha256(run/selected), stop_reason=stop_reason, maximum_updates=steps,
        updates=state["global_step"], source_draws=state["source_draws"], sample_order_sha256=state["order_sha256"],
        image_exposures=state["image_exposures"], training_seconds=state["training_seconds"],
        peak_allocated_mib=state["peak_allocated_mib"],
        unique_video_records=len({row["id"] for row in history}),
        unique_sampling_groups=len({(row["dataset_id"], row["sampling_group"]) for row in history}),
        annotation_exposures=sum(row["annotations"] for row in history))
    if validation_driven:
        used = history[:state["best_step"]]
        selection.update(best_step=state["best_step"], best_epe_mm=state["best_epe_mm"],
            validation_file=f'validation/step_{state["best_step"]:06d}.json',
            selected_exposure=dict(updates=state["best_step"],
                unique_video_records=len({row["id"] for row in used}),
                unique_sampling_groups=len({(row["dataset_id"], row["sampling_group"]) for row in used}),
                annotation_exposures=sum(row["annotations"] for row in used),
                image_exposures=sum(row["frames"] for row in used),
                source_draws={source: sum(row["dataset_id"] == source for row in used) for source in sources}))
    if require_full_coverage:
        selection.update(data_coverage=sampler.coverage(), selected_data_coverage=best_checkpoint["data_coverage"])
    write_json(run/"selection.json", selection)
    print(json.dumps(selection), flush=True)
