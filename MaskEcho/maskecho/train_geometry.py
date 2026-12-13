"""三帧 mask 监督的几何预测器训练入口；不读取测试集、轨迹或完整轮廓。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
import torch
from torch.utils.data import DataLoader

from .dataset import ThreeMaskDataset
from .experiment import ROOT, provenance, save_run, sha256, write_json
from .segmentation import (GeometryPredictor, LabeledFrames, augment_batch,
                           boundary_metrics_mm, segmentation_loss)


def aggregate(records, key):
    """先三个帧 → 视频，再同检查的视频 → 检查，最后检查等权。"""
    videos = defaultdict(list)
    for row in records:
        if row[key] is not None:
            videos[(row["exam_id"], row["id"])].append(row[key])
    exams = defaultdict(list)
    for (exam, _), values in videos.items():
        exams[exam].append(float(np.mean(values)))
    return float(np.mean([np.mean(v) for v in exams.values()])) if exams else None


@torch.inference_mode()
def validate(model, loader, device, detailed=False):
    model.eval()
    rows = []
    for batch in loader:
        images = batch["image"].to(device).float() / 255
        masks = batch["mask"].to(device)
        sector = batch["sector"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction = model.predict(images, sector)["mask"]
        axes = (1, 2, 3)
        intersection = (prediction & masks).sum(axes)
        dice = (2 * intersection / (prediction.sum(axes) + masks.sum(axes)).clamp_min(1)).cpu().numpy()
        for j, index in enumerate(batch["index"].tolist()):
            meta = loader.dataset.metadata[index]
            row = dict(id=meta["id"], exam_id=meta["exam_id"], frame_index=meta["frame_index"],
                       dice=float(dice[j]), empty_prediction=not bool(prediction[j].any()))
            if detailed:
                row.update(boundary_metrics_mm(prediction[j, 0].cpu().numpy(),
                    masks[j, 0].cpu().numpy(), meta["pixel_to_mm"]))
            rows.append(row)
    result = dict(dice_exam=aggregate(rows, "dice"), frames=len(rows),
                  videos=len({r["id"] for r in rows}), exams=len({r["exam_id"] for r in rows}),
                  empty_predictions=sum(r["empty_prediction"] for r in rows))
    if detailed:
        result.update(assd_mm_exam_nonempty=aggregate(rows, "assd_mm"),
                      hd95_mm_exam_nonempty=aggregate(rows, "hd95_mm"),
                      boundary_distance_frames=sum(r["assd_mm"] is not None for r in rows))
    return result, rows


def prediction_overlay(image, prediction, truth=None):
    rgb = np.repeat(image[..., None], 3, axis=-1).astype(float)
    rgb[prediction] = .65 * rgb[prediction] + .35 * np.array([30, 200, 255])
    pred_edge = prediction & ~binary_erosion(prediction)
    rgb[pred_edge] = [30, 200, 255]
    if truth is not None:
        rgb[truth & ~binary_erosion(truth)] = [255, 210, 30]
    return rgb.clip(0, 255).astype(np.uint8)


@torch.inference_mode()
def render_validation(model, data_root, cfg, run, device):
    """六段固定随机验证视频；每帧预测，真实标注仅在三帧显示。"""
    dataset = ThreeMaskDataset(data_root, "validation")
    chosen = np.random.default_rng(cfg["seed"]).choice(len(dataset), cfg["preview_videos"], replace=False)
    directory = run / "review"
    directory.mkdir(exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    posters, selection = [], []
    for number, index in enumerate(chosen, 1):
        sample = dataset[int(index)]
        predictions = []
        for start in range(0, len(sample["images"]), cfg["batch_size"]):
            images = torch.from_numpy(sample["images"][start:start+cfg["batch_size"]]).to(device).float() / 255
            sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predictions.extend(model.predict(images, sector)["mask"][:, 0].cpu().numpy())
        labels = {int(t): mask[0] for t, mask in zip(sample["mask_frame_indices"], sample["masks"])}
        frames = []
        for frame, (image, prediction) in enumerate(zip(sample["images"][:, 0], predictions)):
            panel = Image.new("RGB", (448, 520), "white")
            panel.paste(Image.fromarray(prediction_overlay(image, prediction, labels.get(frame))), (0, 72))
            draw = ImageDraw.Draw(panel)
            elapsed = 1000 * (sample["timestamps"][frame]-sample["timestamps"][0])
            draw.text((8, 2), f'{number:02d}  {sample["id"]}', font=font, fill="black")
            draw.text((8, 24), f'帧 {frame}/{len(predictions)-1} · {elapsed:.0f} ms · '
                      + ("有三帧真值" if frame in labels else "无真值"), font=font, fill="black")
            draw.text((8, 46), "青：预测；黄：真实 mask（仅三个时刻）", font=font, fill="black")
            frames.append(panel)
        intervals = np.diff(sample["timestamps"]) * 4000  # 四分之一速度
        durations = np.r_[intervals, intervals[-1]].clip(40, 1000).astype(int).tolist()
        frames[0].save(directory / f'{number:02d}.gif', save_all=True, append_images=frames[1:],
                       duration=durations, loop=0)
        poster = Image.new("RGB", (448*3, 520), "white")
        for col, frame in enumerate(sample["mask_frame_indices"]):
            poster.paste(frames[int(frame)], (448*col, 0))
        poster.save(directory / f'{number:02d}.png')
        posters.append(poster)
        selection.append(dict(id=sample["id"], mask_frame_indices=sample["mask_frame_indices"].tolist()))
    overview = Image.new("RGB", (1344, 520*len(posters)), "white")
    for row, poster in enumerate(posters):
        overview.paste(poster, (0, 520*row))
    overview.save(directory / "overview.png")
    write_json(directory / "selection.json", dict(seed=cfg["seed"], split="validation", samples=selection))


def save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, best_dice, history_length):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(), config=cfg, epoch=epoch, best_dice=best_dice,
        history_length=history_length, torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        numpy_rng=np.random.get_state(), python_rng=random.getstate()), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/geometry_unet.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    if cfg["image_size"] != 448 or cfg["threshold"] != .5 or cfg["precision"] != "bfloat16":
        raise ValueError("Unsupported geometry protocol")
    device = torch.device(args.device)
    torch.set_num_threads(cfg["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data_root, run = ROOT / cfg["data_root"], ROOT / cfg["run_dir"]
    train, validation = LabeledFrames(data_root, "train"), LabeledFrames(data_root, "validation")
    if len(train) != 489 or len(validation) != 192:
        raise ValueError("Expected the fixed 163 / 64 video split, three masks each")
    manifest = json.loads((data_root / "manifest.json").read_text())
    info = provenance(cfg, ["maskecho/segmentation.py", "maskecho/train_geometry.py",
        "maskecho/dataset.py", "maskecho/__init__.py", "maskecho/experiment.py", "requirements-train.txt", "requirements-data.txt"])
    info.update(data_fingerprint=manifest["fingerprint"], device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        data_sha256={r["training_file"]: sha256(data_root / r["training_file"])
            for r in manifest["records"] if r["split"] in ("train", "validation")},
        supervision={"train": train.metadata, "validation": validation.metadata})
    if cfg.get("architecture") == "smp_unet_resnet34":
        encoder_sha = sha256(ROOT/cfg["encoder_checkpoint"])
        if encoder_sha != cfg["encoder_checkpoint_sha256"]:
            raise ValueError("Pretrained geometry encoder checksum mismatch")
        info["encoder_pretraining"] = dict(path=cfg["encoder_checkpoint"], sha256=encoder_sha,
            source=cfg["encoder_pretraining_source"], dataset="ImageNet-1K")
        if cfg.get("micro_batch_size", cfg["batch_size"]) != cfg["batch_size"]:
            raise ValueError("ResNet34 BatchNorm protocol requires the full batch; do not split microbatches")
    model = GeometryPredictor.from_config(cfg, initialize_encoder=not args.resume).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    start_epoch, best_dice, history = 0, -1., []
    if args.resume:
        original = json.loads((run / "run.json").read_text())
        for key in ("config", "source_sha256", "data_fingerprint", "data_sha256"):
            if info[key] != original[key]:
                raise ValueError(f'Resume mismatch: {key}')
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
    loaders = [DataLoader(ds, batch_size=cfg["batch_size"], shuffle=i == 0,
                          num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
               for i, ds in enumerate((train, validation))]
    for epoch in range(start_epoch, cfg["epochs"]):
        began = time.monotonic()
        model.train()
        totals = np.zeros(3)
        for batch in loaders[0]:
            images = batch["image"].to(device).float() / 255
            masks = batch["mask"].to(device).float()
            sectors = batch["sector"].to(device).float()
            images, masks, sectors = augment_batch(images, masks, sectors, cfg)
            optimizer.zero_grad(set_to_none=True)
            micro_size = cfg.get("micro_batch_size", cfg["batch_size"])
            for start in range(0, len(images), micro_size):
                end = min(start+micro_size, len(images))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, bce, dice = segmentation_loss(model(images[start:end]), masks[start:end], sectors[start:end])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss in epoch {epoch+1}')
                (loss * (end-start)/len(images)).backward()
                totals += np.array([loss.item(), bce.item(), dice.item()]) * (end-start)
            if not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all():
                raise FloatingPointError(f'Nonfinite geometry gradient in epoch {epoch+1}')
            optimizer.step()
        metrics, _ = validate(model, loaders[1], device)
        row = dict(epoch=epoch+1, loss=float(totals[0]/len(train)), bce=float(totals[1]/len(train)),
                   soft_dice_loss=float(totals[2]/len(train)), lr=optimizer.param_groups[0]["lr"],
                   seconds=time.monotonic()-began, **metrics)
        scheduler.step()
        history.append(row)
        improved = metrics["dice_exam"] > best_dice
        best_dice = max(best_dice, metrics["dice_exam"])
        with (run / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        save_checkpoint(run / "last.pt", model, optimizer, scheduler, cfg, epoch+1, best_dice, len(history))
        if improved:
            # 最佳文件仅保留冻结推理所需内容，优化状态留在 last.pt。
            torch.save(dict(model=model.state_dict(), config=cfg, epoch=epoch+1,
                            dice_exam=best_dice), run / "best.pt")
        print(json.dumps(row), flush=True)
        patience = cfg.get("early_stopping_patience")
        if patience:
            best_epoch = max(r["epoch"] for r in history if r["dice_exam"] == best_dice)
            if epoch+1-best_epoch >= patience:
                print(json.dumps(dict(early_stopped=True, epoch=epoch+1, best_epoch=best_epoch)), flush=True)
                break
    best = GeometryPredictor.from_checkpoint(run / "best.pt", device)
    summary, rows = validate(best, loaders[1], device, detailed=True)
    summary.update(best_epoch=torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"],
                   checkpoint_sha256=sha256(run / "best.pt"), test_evaluated=False,
                   boundary_policy="空预测 Dice=0；距离为 null，距离均值只含非空预测，并单列数量")
    write_json(run / "validation.json", dict(summary=summary, frames=rows))
    render_validation(best, data_root, cfg, run, device)
    print(json.dumps(dict(completed=True, **summary), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
