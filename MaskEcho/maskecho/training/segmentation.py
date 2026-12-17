"""训练独立的几何分割网络并按验证集指标保存检查点。"""

from __future__ import annotations

import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from maskecho.data.datasets import SparseMaskDataset, load_echo_manifest
from maskecho.evaluation.preview import render_validation
from maskecho.evaluation.segmentation import validate
from maskecho.losses.segmentation import segmentation_loss
from maskecho.models.segmentation import GeometryPredictor
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import TrainingProgress


class LabeledFrames(Dataset):
    """只保留清单指定的带区域标注帧，元数据不含轨迹。"""

    def __init__(self, root, split):
        if split not in ("train", "validation"):
            raise ValueError("几何训练入口只允许 train / validation")
        source = SparseMaskDataset(root, split)
        self.frames, self.masks, self.sectors, self.metadata = [], [], [], []
        for sample in source:
            sector = torch.from_numpy(sample["sector_mask"][None])
            for label_index, frame_index in enumerate(sample["mask_frame_indices"]):
                mask = sample["masks"][label_index]
                if np.any(mask & ~sample["sector_mask"][None]) or not mask.any():
                    raise ValueError(f"{sample['id']}: empty or out-of-sector supervision")
                self.frames.append(torch.from_numpy(sample["images"][frame_index].copy()))
                self.masks.append(torch.from_numpy(mask.copy()))
                self.sectors.append(sector)
                self.metadata.append(
                    dict(
                        id=sample["id"],
                        exam_id=sample["exam_id"],
                        frame_index=int(frame_index),
                        raw_frame_index=int(sample["raw_frame_indices"][frame_index]),
                        timestamp=float(sample["timestamps"][frame_index]),
                        pixel_to_mm=sample["pixel_to_mm"].tolist(),
                    )
                )

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return dict(image=self.frames[index], mask=self.masks[index], sector=self.sectors[index], index=index)


def augment_batch(images, masks, sectors, cfg):
    """随机正向变换再求逆采样；三者共用坐标，mask / 扇区最近邻。"""
    batch = len(images)
    angle = (torch.rand(batch, device=images.device) * 2 - 1) * np.deg2rad(cfg["rotation_degrees"])
    low, high = cfg["scale_range"]
    scale = low + torch.rand(batch, device=images.device) * (high - low)
    translation = (torch.rand(batch, 2, device=images.device) * 2 - 1) * (2 * cfg["translation_fraction"])
    inverse = torch.stack((angle.cos(), angle.sin(), -angle.sin(), angle.cos()), dim=1).reshape(batch, 2, 2)
    inverse = inverse / scale[:, None, None]
    theta = torch.cat((inverse, -(inverse @ translation[..., None])), dim=2)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", align_corners=False)
    masks = F.grid_sample(masks, grid, mode="nearest", align_corners=False)
    sectors = F.grid_sample(sectors, grid, mode="nearest", align_corners=False)
    if "gain_range" in cfg:
        low, high = cfg["gain_range"]
        gain = low + torch.rand(batch, 1, 1, 1, device=images.device) * (high - low)
        low, high = cfg["gamma_range"]
        gamma = low + torch.rand(batch, 1, 1, 1, device=images.device) * (high - low)
        images = (gain * images.clamp(0, 1).pow(gamma)).clamp(0, 1) * sectors
    return images, masks * sectors, sectors


def save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, best_dice, history_length):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            config=cfg,
            epoch=epoch,
            best_dice=best_dice,
            history_length=history_length,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        ),
        temporary,
    )
    temporary.replace(path)


def run_segmentation(args):
    cfg = json.loads((ROOT / args.config).read_text())
    for key in ("seed", "data_root", "run_dir", "epochs"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if cfg["epochs"] < 1:
        raise ValueError("Segmentation requires a positive number of epochs")
    if cfg["image_size"] != 448 or cfg["threshold"] != 0.5 or cfg["precision"] != "bfloat16":
        raise ValueError("Unsupported geometry protocol")
    device = torch.device(args.device)
    torch.set_num_threads(cfg["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data_root, run = ROOT / cfg["data_root"], ROOT / cfg["run_dir"]
    manifest = load_echo_manifest(data_root)
    count = manifest["provenance"]["config"].get("mask_count", 3)
    train, validation = LabeledFrames(data_root, "train"), LabeledFrames(data_root, "validation")
    for split, dataset in (("train", train), ("validation", validation)):
        size = sum(r["split"] == split for r in manifest["records"])
        if not size or len(dataset) != size * count:
            raise ValueError(f"Missing segmentation annotations for {split}")
    if {r["exam_id"] for r in train.metadata} & {r["exam_id"] for r in validation.metadata}:
        raise ValueError("Segmentation training and validation share an exam")
    info = provenance(cfg, source_files())
    info.update(
        data_fingerprint=manifest["fingerprint"],
        manifest_sha256=sha256(data_root / "manifest.json"),
        masks_per_video=count,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        data_sha256={
            r["training_file"]: sha256(data_root / r["training_file"])
            for r in manifest["records"]
            if r["split"] in ("train", "validation")
        },
        supervision={"train": train.metadata, "validation": validation.metadata},
    )
    if cfg.get("architecture") == "smp_unet_resnet34":
        encoder_sha = sha256(ROOT / cfg["encoder_checkpoint"])
        if encoder_sha != cfg["encoder_checkpoint_sha256"]:
            raise ValueError("Pretrained geometry encoder checksum mismatch")
        info["encoder_pretraining"] = dict(
            path=cfg["encoder_checkpoint"],
            sha256=encoder_sha,
            source=cfg["encoder_pretraining_source"],
            dataset="ImageNet-1K",
        )
        if cfg.get("micro_batch_size", cfg["batch_size"]) != cfg["batch_size"]:
            raise ValueError("ResNet34 BatchNorm protocol requires the full batch; do not split microbatches")
    model = GeometryPredictor.from_config(cfg, initialize_encoder=not args.resume).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    start_epoch, best_dice, history = 0, -1.0, []
    if args.resume:
        original = json.loads((run / "run.json").read_text())
        for key in ("config", "source_sha256", "data_fingerprint", "data_sha256"):
            if info[key] != original[key]:
                raise ValueError(f"Resume mismatch: {key}")
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        start_epoch, best_dice = state["epoch"], state["best_dice"]
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        if len(history) != state["history_length"]:
            raise ValueError("History / checkpoint epoch mismatch")
    else:
        run.mkdir(parents=True, exist_ok=False)
        info["parameters"] = sum(p.numel() for p in model.parameters())
        save_run(run, info)
    loaders = [
        DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            shuffle=i == 0,
            num_workers=cfg["num_workers"],
            pin_memory=device.type == "cuda",
        )
        for i, ds in enumerate((train, validation))
    ]
    batches = len(loaders[0])
    options = dict(progress=args.progress, progress_interval=args.progress_interval)
    selected_epoch = next((r["epoch"] for r in history if r["dice_exam"] == best_dice), None)
    with TrainingProgress(
        cfg["epochs"] * batches,
        "Segment",
        initial=start_epoch * batches,
        mode=args.progress,
        interval=args.progress_interval,
        metric="Dice",
        history=history,
        best=best_dice if history else None,
        best_at=selected_epoch,
    ) as display:
        for epoch in range(start_epoch, cfg["epochs"]):
            began = time.monotonic()
            model.train()
            totals = np.zeros(3)
            for number, batch in enumerate(loaders[0], 1):
                before = totals[0]
                images = batch["image"].to(device).float() / 255
                masks = batch["mask"].to(device).float()
                sectors = batch["sector"].to(device).float()
                images, masks, sectors = augment_batch(images, masks, sectors, cfg)
                optimizer.zero_grad(set_to_none=True)
                micro_size = cfg.get("micro_batch_size", cfg["batch_size"])
                for start in range(0, len(images), micro_size):
                    end = min(start + micro_size, len(images))
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        loss, bce, dice = segmentation_loss(
                            model(images[start:end]), masks[start:end], sectors[start:end]
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss in epoch {epoch + 1}")
                    (loss * (end - start) / len(images)).backward()
                    totals += np.array([loss.item(), bce.item(), dice.item()]) * (end - start)
                if not torch.stack(
                    [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                ).all():
                    raise FloatingPointError(f"Nonfinite geometry gradient in epoch {epoch + 1}")
                optimizer.step()
                display.step(
                    (totals[0] - before) / len(images),
                    [optimizer.param_groups[0]["lr"]],
                    epoch=f"{epoch + 1}/{cfg['epochs']}",
                    batch=f"{number}/{batches}",
                )
            with display.paused():
                metrics, _ = validate(model, loaders[1], device, **options)
                row = dict(
                    epoch=epoch + 1,
                    loss=float(totals[0] / len(train)),
                    bce=float(totals[1] / len(train)),
                    soft_dice_loss=float(totals[2] / len(train)),
                    lr=optimizer.param_groups[0]["lr"],
                    seconds=time.monotonic() - began,
                    **metrics,
                )
                scheduler.step()
                history.append(row)
                improved = metrics["dice_exam"] > best_dice
                best_dice = max(best_dice, metrics["dice_exam"])
                with (run / "history.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                save_checkpoint(
                    run / "last.pt", model, optimizer, scheduler, cfg, epoch + 1, best_dice, len(history)
                )
                if improved:
                    # 最佳文件仅保留冻结推理所需内容，优化状态留在 last.pt。
                    torch.save(
                        dict(model=model.state_dict(), config=cfg, epoch=epoch + 1, dice_exam=best_dice),
                        run / "best.pt",
                    )
                    selected_epoch = epoch + 1
                display.validation(
                    epoch + 1,
                    metrics["dice_exam"],
                    best_dice,
                    selected_epoch,
                    improved=improved,
                    extra=f"epoch_loss={row['loss']:.5g}",
                )
                if args.progress == "off":
                    print(json.dumps(row), flush=True)
                patience = cfg.get("early_stopping_patience")
                if patience:
                    best_epoch = max(r["epoch"] for r in history if r["dice_exam"] == best_dice)
                    if epoch + 1 - best_epoch >= patience:
                        display.complete("validation_plateau")
                        print(
                            json.dumps(dict(early_stopped=True, epoch=epoch + 1, best_epoch=best_epoch)),
                            flush=True,
                        )
                        break
    best = GeometryPredictor.from_checkpoint(run / "best.pt", device)
    summary, rows = validate(best, loaders[1], device, detailed=True, **options)
    summary.update(
        best_epoch=torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"],
        checkpoint_sha256=sha256(run / "best.pt"),
        test_evaluated=False,
        boundary_policy="空预测 Dice=0；距离为 null，距离均值只含非空预测，并单列数量",
    )
    write_json(run / "validation.json", dict(summary=summary, frames=rows))
    render_validation(best, data_root, cfg, run, device, **options)
    print(json.dumps(dict(completed=True, **summary), ensure_ascii=False), flush=True)
