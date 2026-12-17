"""从训练已有的 JSON 记录读取进度，不加载权重，也不写入运行目录。"""

import json
import math
import shutil
import sys
import time
from collections import deque
from datetime import datetime
from statistics import fmean

from tqdm import tqdm
from tqdm.utils import disp_len

from maskecho.utils.experiment import ROOT
from maskecho.utils.progress import learning_rate, percentage, text_bar, validation_score


def trend(values, width=24):
    """每段显示记录均值。纵轴仅在同一行内可比，越高表示数值越大。"""
    if len(values) < 2:
        return ""
    n, bins = len(values), min(width, len(values))
    means = [fmean(values[i * n // bins : (i + 1) * n // bins]) for i in range(bins)]
    low, span = min(means), max(means) - min(means)
    return "".join("▁▂▃▄▅▆▇█"[round(7 * (v - low) / span) if span else 3] for v in means)


def _wrap(line, width):
    """按字段换行，避免把轮次、数值或时间拆开。"""
    rows = []
    for field in line.split("  "):
        if rows and disp_len(rows[-1]) + 2 + disp_len(field) <= width:
            rows[-1] += "  " + field
        else:
            rows.append(field)
    return "\n".join(rows)


class RunProgress:
    def __init__(self, run):
        self.run = run
        self.history = run / "history.jsonl"
        meta = json.loads((run / "run.json").read_text())
        cfg = meta["config"]
        if cfg.get("training_stage") == "motion_fusion":
            raise ValueError("融合系数拟合不产生逐步训练历史，请查看运行终端或 fusion.json")
        self.primary = meta.get("primary_mode")
        self.per_epoch = meta.get("updates_per_epoch")
        self.segmentation = "supervision" in meta and not self.primary
        self.index = "step" if "max_steps" in cfg else "epoch"
        if not self.primary and not self.segmentation and self.index == "epoch" and self.per_epoch is None:
            # 早期整周期训练每轮遍历训练名单一次，还没有独立的更新预算字段。
            self.per_epoch = len(meta.get("train_records", ()))
        if not (self.primary or self.segmentation or self.per_epoch or "source_sampling" in meta):
            raise ValueError(f"{run} 不是 MaskEcho 训练目录")
        self.counter = "global_step" if self.index == "step" or self.per_epoch else "epoch"
        self.unit = "步" if self.counter == "global_step" else "轮"
        self.total = cfg.get("max_steps") or cfg.get("epochs", 0) * (self.per_epoch or 1)
        if self.total <= 0:
            raise ValueError(f"{run} 没有可读的训练预算")
        self.fixed = cfg.get("selection_mode") == "last"
        self.initial_eligible = cfg.get("selection_min_steps", 0) == 0
        self.completion = run / (
            "validation.json"
            if self.segmentation or (self.primary and "selection_modes" not in cfg)
            else "selection.json"
        )
        self._reset()

    def _reset(self):
        self.offset = self.done = 0
        self.last_line = b""
        self.losses, self.scores = [], []
        self.seconds = deque(maxlen=20)
        self.best = self.latest = None
        self.lr = self.synthetic = self.timestamp = ""
        self.finished = False

    def _score(self, at, value, eligible):
        if not math.isfinite(value):
            raise ValueError(f"{self.history} 存在非有限验证值")
        self.scores.append(value)
        self.latest = at
        if eligible and (
            self.best is None or (value > self.best[0] if self.segmentation else value < self.best[0])
        ):
            self.best = value, at

    def _append(self, row):
        done = row[self.counter]
        loss = row.get("loss", row.get("total"))
        if isinstance(loss, dict):
            loss = loss["total"]
        if not self.done < done <= self.total or not math.isfinite(loss):
            raise ValueError(f"训练计数或 loss 异常，位置 {done}")
        if self.per_epoch and row["epoch"] != done // self.per_epoch:
            raise ValueError("历史轮次与每轮更新数不符")
        self.done = done
        self.losses.append(loss)
        rates = row.get("learning_rates") or row.get("last_update_lrs")
        if rates:
            self.lr = learning_rate(rates)
        elif "lr" in row or "head_lr" in row:
            self.lr = f"{row.get('lr', row.get('head_lr')):.2e}"
        if "seconds" in row:
            self.seconds.append(row["seconds"])
        if "image_motion" in row:
            self.synthetic = f"合成 EPE {row['image_motion']['synthetic_epe_px']:.2f}px"
        score = validation_score(row, self.primary)
        if score is not None:
            self._score(
                row["epoch"] if self.index == "epoch" else done,
                score,
                row.get("selection_eligible", True),
            )

    def _read_initial(self):
        if not self.done and not self.scores:
            initial = self.run / "validation" / ("epoch_000.json" if self.per_epoch else "step_000000.json")
            if initial.exists():
                start = json.loads(initial.read_text())
                self._score(
                    0,
                    start["proposal"]["summary"]["full/midwall"]["epe_mm"],
                    start.get("selection_eligible", self.initial_eligible),
                )

    def refresh(self):
        if self.finished:
            return
        exported = self.completion.exists()
        if self.history.exists():
            with self.history.open("rb") as stream:
                # 从 last.pt 恢复时训练器会重写历史，可能同时丢弃上次中断前的末尾记录。
                stream.seek(self.offset - len(self.last_line))
                if stream.read(len(self.last_line)) != self.last_line:
                    self._reset()
                    stream.seek(0)
                self._read_initial()
                for line in stream:
                    # 写入方可能正在追加这一行，留到下次刷新再读。
                    if not line.endswith(b"\n"):
                        break
                    try:
                        self._append(json.loads(line))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(
                            f"{self.history} 偏移 {self.offset} 处无法读取训练记录，{exc}"
                        ) from exc
                    self.offset += len(line)
                    self.last_line = line
            timestamp = datetime.fromtimestamp(self.history.stat().st_mtime).astimezone()
            self.timestamp = timestamp.strftime("%m-%d %H:%M:%S %Z")
        else:
            self._read_initial()
        if exported:
            result = json.loads(self.completion.read_text())
            if not self.done or result.get("updates", self.done) != self.done:
                raise ValueError(f"{self.run} 选模记录和训练步数不一致")
            if "best_epe_mm" in result:
                self.best = result["best_epe_mm"], result[f"best_{self.index}"]
            elif self.segmentation:
                summary = result["summary"]
                self.best = summary["dice_exam"], summary["best_epoch"]
            self.finished = result.get("completed", True)

    def render(self, width=120):
        status = "已导出" if self.finished else "最近记录" if self.done else "等待训练记录"
        if self.finished and self.done < self.total:
            status = "提前停止，已导出"
        label = (
            self.run.relative_to(ROOT / "runs") if self.run.is_relative_to(ROOT / "runs") else self.run.name
        )
        heading = f"{label}  {status}  {self.timestamp}".rstrip()
        bar = f"{percentage(self.done, self.total)}  {self.done}/{self.total} {self.unit}"
        if self.per_epoch and self.done:
            epoch, position = divmod(self.done - 1, self.per_epoch)
            bar += f"  第{epoch + 1}/{self.total // self.per_epoch}轮  {position + 1}/{self.per_epoch}"
        if not self.finished and self.seconds and self.done < self.total:
            bar += "  ETA " + tqdm.format_interval(fmean(self.seconds) * (self.total - self.done))
        bar_width = max(10, min(24, width - disp_len(bar) - 3))
        lines = [heading, f"{text_bar(self.done, self.total, bar_width)} {bar}"]
        if self.losses:
            loss = f"loss {self.losses[-1]:.5g}"
            if self.counter == "global_step" and not self.primary:
                loss += f"  近{min(len(self.losses), 20)}步均值 {fmean(self.losses[-20:]):.5g}"
            if self.lr:
                loss += f"  lr {self.lr}"
            lines.append(f"{loss}  {trend(self.losses)}".rstrip())
        if self.synthetic:
            lines.append(self.synthetic)
        if self.scores:
            name, fmt, unit = (
                ("Dice ↑", "{:.2%}", "轮")
                if self.segmentation
                else ("EPE ↓", "{:.4f}mm", "步" if self.index == "step" else "轮")
            )
            val = f"验证 {name}  第{self.latest}{unit} {fmt.format(self.scores[-1])}"
            if self.best:
                val += f"  最佳 {fmt.format(self.best[0])}（第{self.best[1]}{unit}）"
            else:
                val += "  尚无符合选模条件的结果"
            lines.append(f"{val}  {trend(self.scores)}".rstrip())
        elif self.fixed:
            lines.append("固定步数预训练，使用最后一次更新的权重")
        return "\n".join(_wrap(line, width) for line in lines)


def show_progress(runs, *, watch=False):
    if not runs:
        histories = sorted(
            (ROOT / "runs").rglob("history.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        )
        runs = [p.parent for p in histories[:3]]
    if not runs:
        raise ValueError("没有找到训练历史，请指定包含 run.json 的训练目录")
    views = [RunProgress(ROOT / path) for path in runs]
    previous = None
    live = False
    try:
        while True:
            for view in views:
                view.refresh()
            width = shutil.get_terminal_size().columns - 1 if sys.stdout.isatty() else 120
            screen = "\n\n".join(view.render(width) for view in views)
            finished = not watch or all(view.finished for view in views)
            if not finished and not live and sys.stdout.isatty():
                print("\x1b[?1049h", end="")
                live = True
            if finished:
                break
            if screen != previous or live:
                print(("\x1b[H\x1b[J" if live else "") + screen, flush=True)
                previous = screen
            time.sleep(2)
    except KeyboardInterrupt:
        return
    finally:
        if live:
            print("\x1b[?1049l", end="", flush=True)
    print(screen, flush=True)
