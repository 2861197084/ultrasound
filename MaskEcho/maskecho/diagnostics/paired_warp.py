"""冻结教师，在训练子集标定成对形变的损失权重。"""

from __future__ import annotations

import copy
import json

import numpy as np
import torch

from maskecho.augmentation.paired_warp import MODES, PAIRED_WARP
from maskecho.data.datasets import SparseMaskDataset
from maskecho.geometry.observations import sample_observations
from maskecho.losses.motion import MotionLoss
from maskecho.losses.paired_warp import paired_warp_loss
from maskecho.models.tracker import MaskEchoTracker
from maskecho.training.step import sequence_update
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    verify_snapshot,
    write_json,
)


def paired_gradient_calibration(args):
    """固定父模型，以续训顺序前 16 段训练视频的梯度范数中位数标定共同权重，不更新参数。"""

    checkpoint, output = ROOT / args.checkpoint, ROOT / args.output_dir
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    parent = json.loads((checkpoint.parent / "run.json").read_text())
    cfg, progress = saved["config"], saved["progress"]
    root, device = ROOT / cfg["data_root"], torch.device(args.device)
    train = SparseMaskDataset(root, "train")
    if (
        cfg != parent["config"]
        or parent.get("initialization")
        or parent.get("pretrained_initialization")
        or cfg["variant"] != "P0"
        or cfg["temporal_head"] != "none"
        or cfg.get("refinement_context", "ed") != "ed"
        or cfg.get("paired_warp", "none") != "none"
        or cfg.get("synthetic_correspondence_weight", 0.0)
        or train.mask_count != 5
        or len(train) < 16
        or parent["train_records"] != train.records
        or progress["epoch"] != cfg["epochs"]
        or progress["position"] != len(train)
        or progress["global_step"] != len(train) * cfg["epochs"]
        or sha256(root / "manifest.json") != parent["manifest_sha256"]
    ):
        raise ValueError("Calibration requires a completed, unaugmented five-mask common start")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MaskEchoTracker.from_checkpoint(checkpoint, device).motion
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["sample_rng"]
    first = rng.permutation(len(train))[:16]
    verify_snapshot(checkpoint.parent, parent)
    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(checkpoint),
        parent_run_sha256=sha256(checkpoint.parent / "run.json"),
        manifest_sha256=parent["manifest_sha256"],
        paired_warp_settings=PAIRED_WARP,
        split="train",
    )
    rows = []
    for offset, index in enumerate(first, 1):
        record = train.records[index]
        if sha256(root / record["training_file"]) != parent["training_file_sha256"][record["id"]]:
            raise ValueError("Calibration input differs from the common start")
        step = progress["global_step"] + offset
        sample = train[index]
        observations = sample_observations(sample)
        base = sequence_update(
            model, sample, cfg, None, loss_fn, device, observations, update_index=step, backward_only=True
        )
        images = torch.as_tensor(sample["images"], device=device).float() / 255
        sector = torch.as_tensor(sample["sector_mask"], device=device)[None, None]
        row = dict(id=sample["id"], update=step, base_norm=base["gradient_norm"], frames=len(images))
        for mode in MODES:
            model.zero_grad(set_to_none=True)
            loss, stats = paired_warp_loss(
                model, teacher, images, sector, sample, observations, PAIRED_WARP, cfg["seed"], step, mode
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            row[mode] = dict(gradient_norm=float(norm), **stats)
        if len({(row[m]["frame"], row[m]["query_sha256"]) for m in MODES}) != 1:
            raise ValueError("Augmentation controls used different queries")
        rows.append(row)
        print(f"Calibration {offset}/{len(first)} {sample['id']}", flush=True)
    if any(not torch.equal(a, b) for a, b in zip(model.parameters(), teacher.parameters())):
        raise ValueError("Parameters changed during gradient calibration")
    base_norm = float(np.median([r["base_norm"] for r in rows]))
    paired_norm = float(np.median([r[m]["gradient_norm"] for r in rows for m in MODES]))
    if not (0 < base_norm < np.inf and 0 < paired_norm < np.inf):
        raise ValueError("Expected nonzero finite median gradients for both losses")
    result = dict(
        base_median=base_norm,
        pooled_paired_median=paired_norm,
        target_fraction=0.1,
        paired_warp_weight=0.1 * base_norm / paired_norm,
    )
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    write_json(output / "diagnostics.json", dict(**result, samples=rows))
    print(json.dumps(result), flush=True)
