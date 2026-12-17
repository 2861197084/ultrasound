"""可视化模型预测的边界、几何缓存和运动轨迹。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from maskecho.data.datasets import SparseMaskDataset
from maskecho.utils.experiment import write_json
from maskecho.utils.progress import Progress


def prediction_overlay(image, prediction, truth=None):
    rgb = np.repeat(image[..., None], 3, axis=-1).astype(float)
    rgb[prediction] = 0.65 * rgb[prediction] + 0.35 * np.array([30, 200, 255])
    pred_edge = prediction & ~binary_erosion(prediction)
    rgb[pred_edge] = [30, 200, 255]
    if truth is not None:
        rgb[truth & ~binary_erosion(truth)] = [255, 210, 30]
    return rgb.clip(0, 255).astype(np.uint8)


@torch.inference_mode()
def render_validation(model, data_root, cfg, run, device, *, progress="off", progress_interval=30.0):
    """固定随机验证视频，逐帧预测，仅在标注时刻显示参考区域。"""
    dataset = SparseMaskDataset(data_root, "validation")
    chosen = np.random.default_rng(cfg["seed"]).choice(len(dataset), cfg["preview_videos"], replace=False)
    directory = run / "review"
    directory.mkdir(exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    posters, selection = [], []
    display = Progress(len(chosen), "Render previews", mode=progress, interval=progress_interval)
    for number, index in enumerate(display.track(chosen), 1):
        sample = dataset[int(index)]
        predictions = []
        for start in range(0, len(sample["images"]), cfg["batch_size"]):
            images = (
                torch.from_numpy(sample["images"][start : start + cfg["batch_size"]]).to(device).float() / 255
            )
            sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predictions.extend(model.predict(images, sector)["mask"][:, 0].cpu().numpy())
        labels = {int(t): mask[0] for t, mask in zip(sample["mask_frame_indices"], sample["masks"])}
        frames = []
        for frame, (image, prediction) in enumerate(zip(sample["images"][:, 0], predictions)):
            panel = Image.new("RGB", (448, 520), "white")
            panel.paste(Image.fromarray(prediction_overlay(image, prediction, labels.get(frame))), (0, 72))
            draw = ImageDraw.Draw(panel)
            elapsed = 1000 * (sample["timestamps"][frame] - sample["timestamps"][0])
            draw.text((8, 2), f"{number:02d}  {sample['id']}", font=font, fill="black")
            draw.text(
                (8, 24),
                f"帧 {frame}/{len(predictions) - 1} · {elapsed:.0f} ms · "
                + ("有参考区域" if frame in labels else "无参考区域"),
                font=font,
                fill="black",
            )
            draw.text((8, 46), "青色为预测，黄色为参考区域", font=font, fill="black")
            frames.append(panel)
        intervals = np.diff(sample["timestamps"]) * 4000  # 四分之一速度
        durations = np.r_[intervals, intervals[-1]].clip(40, 1000).astype(int).tolist()
        frames[0].save(
            directory / f"{number:02d}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
        )
        poster = Image.new("RGB", (448 * dataset.mask_count, 520), "white")
        for col, frame in enumerate(sample["mask_frame_indices"]):
            poster.paste(frames[int(frame)], (448 * col, 0))
        poster.save(directory / f"{number:02d}.png")
        posters.append(poster)
        selection.append(dict(id=sample["id"], mask_frame_indices=sample["mask_frame_indices"].tolist()))
    overview = Image.new("RGB", (448 * dataset.mask_count, 520 * len(posters)), "white")
    for row, poster in enumerate(posters):
        overview.paste(poster, (0, 520 * row))
    overview.save(directory / "overview.png")
    write_json(directory / "selection.json", dict(seed=cfg["seed"], split="validation", samples=selection))


def render_tracking(samples, references, prediction_dir, run, seed=0, count=6, comparisons=None):
    """直接展示本次原始点预测；不是由日志拼接实验报告。"""
    directory = Path(run) / "review"
    directory.mkdir(exist_ok=True)
    if comparisons is None:
        comparisons = {
            "原始运动": (prediction_dir, "proposal"),
            "同权重＋校正": (prediction_dir, "corrected"),
        }
    by_exam = {}
    for sample in sorted(samples, key=lambda s: s["id"]):
        by_exam.setdefault(sample["exam_id"], sample)
    chosen = np.random.default_rng(seed).choice(sorted(by_exam), count, replace=False)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    selection = []
    for number, exam in enumerate(chosen, 1):
        sample = by_exam[str(exam)]
        reference = references[sample["id"]]
        lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        points_to_show = np.flatnonzero(reference["wall_layer"] == 2)[::3]
        labels = {int(t): mask[0] for t, mask in zip(sample["mask_frame_indices"], sample["masks"])}
        predictions = {}
        for label, (path, mode) in comparisons.items():
            with np.load(Path(path) / f"{sample['id']}.npz", allow_pickle=False) as saved:
                predictions[label] = saved[f"{mode}_points"]
        frames = []
        for t, image in enumerate(sample["images"][:, 0]):
            panel = Image.new("RGB", (448 * len(comparisons), 514), "white")
            draw = ImageDraw.Draw(panel)
            for column, mode in enumerate(comparisons):
                rgb = np.repeat(image[..., None], 3, axis=-1)
                if t in labels:
                    edge = labels[t] & ~binary_erosion(labels[t])
                    rgb[edge] = [255, 210, 30]
                panel.paste(Image.fromarray(rgb), (column * 448, 66))
                draw.text(
                    (column * 448 + 8, 2),
                    f"{number:02d} · 帧 {t}/{len(sample['images']) - 1} · " + mode,
                    font=font,
                    fill="black",
                )
                draw.text((column * 448 + 8, 24), "青点：预测；白叉：软件点参考", font=font, fill="black")
                draw.text((column * 448 + 8, 44), "黄线：真实 mask，仅三个时刻", font=font, fill="black")
                for point in points_to_show:
                    xy = predictions[mode][t, point] + [column * 448, 66]
                    x, y = xy.tolist()
                    if column * 448 <= x < (column + 1) * 448 and 66 <= y < 514:
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(30, 230, 250))
                    if t in lookup and reference["in_sector"][lookup[t], point]:
                        x, y = (reference["points_px"][lookup[t], point] + [column * 448, 66]).tolist()
                        draw.line((x - 3, y - 3, x + 3, y + 3), fill="white", width=1)
                        draw.line((x - 3, y + 3, x + 3, y - 3), fill="white", width=1)
            frames.append(panel)
        intervals = np.diff(sample["timestamps"]) * 4000
        durations = np.r_[intervals, intervals[-1]].clip(40, 1000).astype(int).tolist()
        frames[0].save(
            directory / f"{number:02d}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
        )
        poster = Image.new("RGB", (1344, 514 * len(comparisons)), "white")
        for col, t in enumerate(sample["mask_frame_indices"]):
            for row in range(len(comparisons)):
                poster.paste(
                    frames[int(t)].crop((row * 448, 0, (row + 1) * 448, 514)), (col * 448, row * 514)
                )
        poster.save(directory / f"{number:02d}.png")
        selection.append(dict(id=sample["id"], exam_id=sample["exam_id"], points=points_to_show.tolist()))
    write_json(directory / "selection.json", dict(seed=seed, samples=selection))


def render_geometry_review(samples, geometries, run):
    """三锚点上的封口候选与有效边界；不读取软件轮廓端点。"""
    directory = Path(run) / "review_geometry"
    directory.mkdir(exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    records = []
    for number, sample in enumerate(samples, 1):
        poster = Image.new("RGB", (1344, 500), "white")
        for column, t in enumerate(sample["mask_frame_indices"]):
            observation = geometries[sample["id"]][int(t)]
            rgb = np.repeat(sample["images"][t, 0, :, :, None], 3, axis=-1)
            mask = sample["masks"][column, 0]
            rgb[mask & ~binary_erosion(mask)] = [255, 210, 30]
            poster.paste(Image.fromarray(rgb), (column * 448, 52))
            draw = ImageDraw.Draw(poster)
            draw.text(
                (column * 448 + 6, 2),
                f"{number:02d} · {int(t)} · {observation['status']}",
                font=font,
                fill="black",
            )
            draw.text(
                (column * 448 + 6, 25),
                f"绿：有效边界；红：排除；比例 {float(observation['valid_fraction']):.2f}",
                font=font,
                fill="black",
            )
            n = int(observation["boundary_count"])
            for xy, valid in zip(observation["boundary"][:n], observation["valid"][:n]):
                x, y = (xy + [column * 448, 52]).tolist()
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(30, 230, 80) if valid else (250, 50, 70))
            if observation["status"] == "ok":
                for xy, radius in zip(observation["endpoints"], observation["cap_radii"]):
                    x, y = (xy + [column * 448, 52]).tolist()
                    draw.ellipse(
                        (x - radius, y - radius, x + radius, y + radius), outline=(240, 90, 230), width=2
                    )
            records.append(
                dict(
                    id=sample["id"],
                    frame=int(t),
                    status=str(observation["status"]),
                    valid_fraction=float(observation["valid_fraction"]),
                )
            )
        poster.save(directory / f"{number:02d}.png")
    write_json(directory / "selection.json", dict(frames=records))
