"""按冻结筛选规则生成 EchoXFlow 数据核查预览。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

FLAG_LABELS = {
    "weak_area_change": "心腔面积变化较弱",
    "preceding_ED_below_cycle_max": "ED 面积低于全段最大值的 90%",
    "ES_at_contour_endpoint": "ES 位于轮廓序列末端",
    "ES_outside_central_cycle_window": "ES 不在轮廓覆盖的 10%–80% 区间",
    "short_ED_ES_interval": "ED→ES 少于 80 ms",
    "QRS_cycle_unavailable": "QRS 不足以估计 RR",
    "ED_far_from_QRS": "ED 距最近 QRS 超过 0.2 RR",
    "contour_coverage_exceeds_one_RR": "轮廓覆盖超过 1.2 RR",
    "ED_ES_interval_near_or_above_RR": "ED→ES 超过 0.8 RR",
    "QRS_deep_inside_ED_ES": "ED→ES 内的 QRS 距 ED 超过 0.2 RR",
    "video_timestamp_gap": "视频时间戳存在较大间隔",
    "label_contour_outside_sector": "标注轮廓部分超出成像扇区",
    "rasterized_wall_area_discrepancy": "栅格 mask 与轮廓壁面积差超过 8%",
    "ED2_unbracketed_peak_with_QRS_coverage": "ED2 峰值在末端或末端平台；下一 QRS 已覆盖，未观察到峰后下降",
}


COLORS = ("#f4bf4f", "#4cc9b0", "#f2799c", "#6ca9f0", "#b58ae5")


def select_examples(records, cfg):
    train = sorted((r for r in records if r["split"] == "train"), key=lambda r: r["id"])
    rng = random.Random(cfg["seed"])
    healthy = [r for r in train if not r["phase"]["flags"]]
    selected = rng.sample(healthy, min(cfg["unflagged_count"], len(healthy)))
    reasons = ["fixed_random_unflagged"] * len(selected)
    flagged = [r for r in train if r["phase"]["flags"]]
    rng.shuffle(flagged)
    covered = set()
    for _ in range(min(3, cfg["count"] - len(selected))):
        if not flagged:
            break
        best = max(flagged, key=lambda r: len(set(r["phase"]["flags"]) - covered))
        selected.append(best)
        reasons.append("flag_coverage")
        covered.update(best["phase"]["flags"])
        flagged.remove(best)
    remaining = [r for r in train if r["id"] not in {s["id"] for s in selected}]
    fill = rng.sample(remaining, min(cfg["count"] - len(selected), len(remaining)))
    selected.extend(fill)
    reasons.extend(["fixed_random_fill"] * len(fill))
    return list(zip(selected, reasons))


def overlay(frame, mask, caps=None):
    rgb = np.repeat(frame[..., None], 3, axis=-1).astype(float)
    rgb[mask] = 0.72 * rgb[mask] + 0.28 * np.array([55, 220, 180])
    rgb[mask & ~binary_erosion(mask)] = [65, 240, 190]
    image = Image.fromarray(np.uint8(rgb.clip(0, 255)))
    if caps is not None:
        draw = ImageDraw.Draw(image)
        for cap in caps:
            draw.line([tuple(p) for p in cap], fill=(255, 175, 60), width=3)
    return image


def render_previews(root: Path, cfg):
    audit = json.loads((root / "audit.json").read_text())
    selected = select_examples(audit["records"], cfg)
    destination = root / "review"
    destination.mkdir(exist_ok=True)
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not font_path.exists():
        raise FileNotFoundError("核查图需要中文字体：安装 fonts-noto-cjk")
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=font_path).get_name(),
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    font = ImageFont.truetype(str(font_path), 17)
    posters, selection = [], []
    for ordinal, (record, reason) in enumerate(selected, 1):
        with np.load(root / record["training_file"], allow_pickle=False) as data:
            frames, masks = data["images"][:, 0], data["masks"][:, 0]
            indices, times, raw_indices = (
                data["mask_frame_indices"],
                data["timestamps"],
                data["raw_frame_indices"],
            )
        phase = record["phase"]
        flags = [FLAG_LABELS[f] for f in phase["flags"]]
        labels = [
            label.replace("₁", "1").replace("₂", "2")
            for label in phase.get("mask_labels", ("ED", "时间中点", "ES"))
        ]
        count = len(indices)
        fig, axes = plt.subplots(
            1, count + 1, figsize=(4 * (count + 1), 4.9), gridspec_kw={"width_ratios": [1] * count + [1.15]}
        )
        for j, ax in enumerate(axes[:count]):
            ax.imshow(overlay(frames[indices[j]], masks[j], record["basal_caps_px"][j]))
            ax.set_title(
                f"{labels[j]} · 原始帧 {raw_indices[indices[j]]}\n{times[indices[j]]:.4f} s", color=COLORS[j]
            )
            ax.axis("off")
        ax = axes[-1]
        origin = phase["contour_times_seconds"][0]
        ct = np.asarray(phase["contour_times_seconds"]) - origin
        ax.plot(ct, np.array(phase["cavity_area_m2"]) * 1e4, color="#b2b9c3", label="原始心腔面积", lw=1)
        ax.plot(ct, np.array(phase["smoothed_cavity_area_m2"]) * 1e4, color="#506b8b", label="三帧中值滤波")
        ax.axvspan(times[0] - origin, times[-1] - origin, color="#4cc9b0", alpha=0.12, label="训练图像区间")
        for j, c in enumerate(phase["contour_indices"]):
            ax.axvline(times[indices[j]] - origin, color=COLORS[j], lw=1)
            ax.scatter(ct[c], phase["smoothed_cavity_area_m2"][c] * 1e4, color=COLORS[j], zorder=4)
        for qrs in phase["qrs_timestamps_seconds"]:
            if ct[0] <= qrs - origin <= ct[-1]:
                ax.axvline(qrs - origin, color="#8d8a98", ls="--", lw=0.8)
        duration = phase.get("ED_ED_seconds", phase["ED_ES_seconds"])
        interval_name = "ED1→ED2" if "ED_ED_seconds" in phase else "ED→ES"
        ax.set(
            xlabel="相对轮廓起点的时间 (s)",
            ylabel="心腔面积 (cm²)",
            title=f"覆盖区间与 {count} 帧标注位置\n{interval_name} {duration * 1000:.0f} ms · {len(frames)} 帧",
        )
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        label_text = "；".join(flags) if flags else "未触发自动核查标记"
        fig.suptitle(f"{ordinal:02d} · {record['id']} · 训练折 {record['fold']}", y=0.99, fontsize=12)
        fig.text(0.02, 0.065, "核查：" + label_text, fontsize=10)
        fig.text(
            0.02,
            0.02,
            "绿色：心肌 mask；橙色：两侧壁端人为封口；灰虚线：QRS。面积曲线仅用于相位核查，不进入训练接口。",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.93))
        poster_name, gif_name = f"{ordinal:02d}.png", f"{ordinal:02d}.gif"
        fig.savefig(destination / poster_name, dpi=120)
        plt.close(fig)
        with Image.open(destination / poster_name) as poster:
            posters.append(poster.copy().resize((1280, 392), Image.Resampling.LANCZOS))
        animation = []
        for i, frame in enumerate(frames):
            matches = np.flatnonzero(indices == i)
            img = (
                overlay(frame, masks[matches[0]], record["basal_caps_px"][matches[0]])
                if len(matches)
                else Image.fromarray(frame).convert("RGB")
            )
            canvas = Image.new("RGB", (448, 548), "#131a23")
            canvas.paste(img, (0, 0))
            draw = ImageDraw.Draw(canvas)
            suffix = labels[matches[0]] + " · 有 mask" if len(matches) else "未标注帧"
            draw.text(
                (10, 452), f"{ordinal:02d} · 原始帧 {raw_indices[i]} · {suffix}", font=font, fill="white"
            )
            draw.text(
                (10, 476),
                f"ED 后 {(times[i] - times[0]) * 1000:.0f} ms · {cfg['playback_speed']:g} 倍速",
                font=font,
                fill="#c4cbd5",
            )
            draw.line((20, 523, 428, 523), fill="#6f7884", width=2)
            positions = 20 + (times[indices] - times[0]) / (times[-1] - times[0]) * 408
            for x, color in zip(positions, COLORS):
                draw.ellipse((x - 4, 519, x + 4, 527), fill=color)
            x = 20 + (times[i] - times[0]) / (times[-1] - times[0]) * 408
            draw.line((x, 513, x, 533), fill="white", width=2)
            animation.append(canvas)
        durations = np.r_[np.diff(times), np.median(np.diff(times))] * 1000 / cfg["playback_speed"]
        animation[0].save(
            destination / gif_name,
            save_all=True,
            append_images=animation[1:],
            duration=np.maximum(20, np.rint(durations / 10) * 10).astype(int).tolist(),
            loop=0,
        )
        selection.append(
            dict(
                number=ordinal,
                id=record["id"],
                reason=reason,
                flags=phase["flags"],
                poster=poster_name,
                animation=gif_name,
            )
        )
    overview = Image.new("RGB", (1280, 392 * len(posters)), "white")
    for i, poster in enumerate(posters):
        overview.paste(poster, (0, i * 392))
    overview.save(destination / "overview.png")
    (destination / "selection.json").write_text(
        json.dumps(dict(config=cfg, records=selection), ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Rendered {len(selected)} training previews: {destination}", flush=True)
