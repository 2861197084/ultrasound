"""训练、推理和诊断共用的终端进度显示。"""

from __future__ import annotations

import argparse
import math
import os
import sys
import textwrap
import time
from collections import deque
from contextlib import contextmanager

from tqdm import tqdm
from tqdm.utils import disp_len, disp_trim


def _terminal_columns(file):
    """tee 的输出流是管道；从同一进程的终端输入或控制终端读取实际宽度。"""
    for stream in (file, sys.stdout, sys.stdin):
        try:
            columns = os.get_terminal_size(stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            continue
        if columns > 0:
            return columns
    try:
        descriptor = os.open("/dev/tty", os.O_RDONLY | os.O_NOCTTY)
    except OSError:
        return None
    try:
        columns = os.get_terminal_size(descriptor).columns
        return columns if columns > 0 else None
    except OSError:
        return None
    finally:
        os.close(descriptor)


class _TerminalBar(tqdm):
    """刷新和清除均按当前终端宽度处理，避免旧宽度的填充空格引发换行。"""

    details = None

    def display(self, msg=None, pos=None):
        columns = _terminal_columns(self.fp)
        if columns is not None:
            self.ncols = max(1, columns - 1)
        if msg is None and self.details is not None:
            width = self.ncols or 79
            fmt = self.format_dict
            details = self.details
            # 给条形本身至少留出八列。分屏时把耗时、速度和 ETA 整体下移。
            available = width - disp_len(f"{self.desc}: 100.0%|| {self.n}/{self.total}")
            if available < disp_len(self.postfix or "") + 10:
                details = f"{self.postfix}  {details}".strip()
                fmt["postfix"] = None
                if available < 8:
                    fmt["prefix"] = disp_trim(self.desc, max(1, disp_len(self.desc) + available - 8))
            lines = textwrap.wrap(details, width=width, break_on_hyphens=False)
            msg = "\n".join([self.format_meter(**fmt), *lines])
        return super().display(msg, pos)

    @staticmethod
    def status_printer(file):
        previous = []

        def print_status(message):
            nonlocal previous
            columns = _terminal_columns(file)
            clear = "\r\x1b[2K"
            # 训练指标可在进度条下占多行，窗口缩小时还需清除终端重排出的行。
            rows = len(previous) + sum((length - 1) // columns for length in previous if columns)
            lines = message.splitlines()
            if columns:
                lines = [disp_trim(line, max(1, columns - 1)) for line in lines]
            file.write(clear + ("\x1b[1A" + clear) * max(0, rows - 1) + "\r\n".join(lines))
            file.flush()
            previous = [max(1, disp_len(line)) for line in lines]

        return print_status


def _interval(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Progress interval must be finite and positive")
    return seconds


def add_progress_arguments(parser):
    parser.add_argument(
        "--progress",
        choices=("auto", "bar", "log", "off"),
        default="auto",
        help="auto 在终端显示动态条，重定向时写逐行日志。bar 支持 tee，log 强制逐行，off 关闭进度显示",
    )
    parser.add_argument(
        "--progress-interval",
        type=_interval,
        default=30.0,
        metavar="SECONDS",
        help="逐行日志间隔，默认 30 秒。阶段开始、结束和验证结果立即输出",
    )


def text_bar(done, total, width=16):
    """不依赖终端控制码，可用于日志和只读查看。"""
    filled = width * done // total if total else width
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def percentage(done, total):
    """最后一次更新前不能因四舍五入提前显示 100%。"""
    return "100.0%" if done == total else f"{min(99.9, 100 * done / total):.1f}%"


class Progress:
    """按已完成工作计数，支持恢复游标和训练/验证之间的计时暂停。"""

    def __init__(
        self, total, desc, *, initial=0, unit="video", mode="auto", interval=30.0, multiline=False, **fields
    ):
        if mode not in ("auto", "bar", "log", "off") or not 0 <= initial <= total:
            raise ValueError("Invalid progress mode or initial count")
        self.file = sys.stderr
        self.mode = ("bar" if self.file.isatty() else "log") if mode == "auto" else mode
        if self.mode == "bar" and _terminal_columns(self.file) is None:
            self.mode = "log"
        self.total, self.n, self.initial = total, initial, initial
        self.desc, self.unit = desc, unit
        self.multiline = multiline
        self.interval = _interval(interval)
        self.fields = fields
        self.bar = None
        self.started = self.last_display = 0.0
        self.paused_seconds = 0.0
        self.paused_at = None
        self.completion_reason = None

    def __enter__(self):
        if self.mode != "off":
            self.started = time.monotonic()
            if self.mode == "bar" and "parent_epochs" in self.fields:
                self.write(f"{self.desc} parent_epochs={self.fields['parent_epochs']}")
            self._open_bar()
            self._display("started", force=True)
        return self

    def _open_bar(self):
        if self.mode == "bar":
            self.bar = _TerminalBar(
                total=self.total,
                initial=self.n,
                desc=self.desc,
                unit=self.unit,
                file=self.file,
                dynamic_ncols=False,
                mininterval=1.0,
                miniters=1,
                leave=False,
                delay=math.inf,
            )

    def _details(self, now, *, compact=False):
        end = self.paused_at if self.paused_at is not None else now
        elapsed = max(0.0, end - self.started - self.paused_seconds)
        rate = (self.n - self.initial) / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - self.n) / rate if rate > 0 else None
        eta = (
            "00:00"
            if self.n == self.total or self.completion_reason
            else tqdm.format_interval(remaining)
            if remaining is not None
            else "?"
        )
        if compact:
            speed = f"{1 / rate:.1f}s/it" if 0 < rate < 1 else f"{rate:.1f}it/s"
            timing = f"{tqdm.format_interval(elapsed)} ETA {eta} {speed}"
            if self.multiline:
                return timing
            names = {"epoch": "e", "video": "v"}
            fields = " ".join(
                f"{names.get(key, key)}={value}"
                for key, value in self.fields.items()
                if key != "parent_epochs"
            )
            # 窄窗口先保留轮次、样本和loss，再显示耗时与速度。
            return (f"{fields} " if fields else "") + timing
        fields = " ".join(f"{key}={value}" for key, value in self.fields.items())
        return f"elapsed={tqdm.format_interval(elapsed)} eta={eta} rate={rate:.3f}{self.unit}/s" + (
            f" {fields}" if fields else ""
        )

    def _display(self, status, *, force=False):
        if self.mode == "off":
            return
        now = time.monotonic()
        interval = 1.0 if self.mode == "bar" else self.interval
        if not force and now - self.last_display < interval:
            return
        self.last_display = now
        details = self._details(now, compact=self.bar is not None)
        if self.bar is not None:
            self.bar.n = self.n
            self.bar.bar_format = (
                "{desc}: " + percentage(self.n, self.total).rjust(6) + "|{bar}| {n_fmt}/{total_fmt}{postfix}"
            )
            if self.multiline:
                self.bar.details = "  ".join(
                    f"{key}={value}" for key, value in self.fields.items() if key != "parent_epochs"
                )
            self.bar.set_postfix_str(details, refresh=False)
            self.bar.refresh()
        elif self.mode == "bar":
            width = max(24, (_terminal_columns(self.file) or 80) - 1)
            message = f"{self.desc} {status} {self.n}/{self.total} {self.unit} {details}"
            print(textwrap.fill(message, width, break_on_hyphens=False), file=self.file, flush=True)
        else:
            print(
                f"{self.desc} {status} {self.n}/{self.total} {self.unit} "
                f"{text_bar(self.n, self.total)} {percentage(self.n, self.total)} {details}",
                file=self.file,
                flush=True,
            )

    def update(self, amount=1, **fields):
        if amount < 0 or self.n + amount > self.total:
            raise ValueError("Progress count outside the declared budget")
        self.n += amount
        self.fields.update(fields)
        if self.paused_at is None and (self.n < self.total or self.bar is not None):
            self._display("running", force=self.n == self.total)

    def track(self, items):
        """完成迭代体后再计数。"""
        with self:
            for item in items:
                yield item
                self.update()

    def write(self, message):
        if self.mode == "bar" and self.bar is not None:
            tqdm.write(message, file=self.file)
        elif self.mode != "off":
            print(message, file=self.file, flush=True)

    def complete(self, reason):
        """正常预算结束或提前停止；保留实际计数，不伪装为跑满预算。"""
        self.completion_reason = reason
        self.fields["stop_reason"] = reason

    def _close_bar(self):
        if self.bar is not None:
            # 手动刷新避免tqdm自身计时把验证耗时计入训练速度。
            self.bar.delay = 0.0
            self.bar.close()
            self.bar = None

    @contextmanager
    def paused(self):
        if self.mode == "off":
            yield
            return
        self._display("paused", force=True)
        self.paused_at = time.monotonic()
        self._close_bar()
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            self.paused_seconds += time.monotonic() - self.paused_at
            self.paused_at = None
            if succeeded and self.n < self.total and not self.completion_reason:
                self._open_bar()
                if self.bar is not None:
                    self._display("running", force=True)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.mode != "off":
            self._close_bar()
            status = (
                "completed"
                if exc_type is None and (self.n == self.total or self.completion_reason)
                else "interrupted"
            )
            self._display(status, force=True)


def validation_score(row, primary=None):
    if primary and "validation" in row:
        return row["validation"][primary]["epe_mm"]
    return row.get("validation_epe_mm", row.get("dice_exam"))


class TrainingProgress(Progress):
    """每步保留最近 20 次更新的损失。选模信息由训练器传入，不在此处重新决策。"""

    def __init__(
        self, *args, history=(), best=None, best_at=None, metric="EPE", index="epoch", primary=None, **kwargs
    ):
        super().__init__(*args, unit="update", multiline=True, **kwargs)
        self.metric, self.index = metric, index
        self.losses = deque(maxlen=20)
        self.last_score = best if best_at == 0 else None
        # 仅整周期和预训练有逐步历史。其他任务的历史是整轮或一段的均值。
        for row in history[-20:]:
            if isinstance(row.get("loss"), dict):
                self._loss(row["loss"]["total"])
        if history and "learning_rates" in history[-1]:
            self.fields["lr"] = learning_rate(history[-1]["learning_rates"])
        for row in reversed(history):
            score = validation_score(row, primary)
            if score is not None:
                self.last_score = score
                break
        if self.last_score is not None:
            self.fields["val_" + metric] = self._score(self.last_score)
        if best is not None and math.isfinite(best):
            self.fields["best"] = self._best(best, best_at)

    def _loss(self, loss):
        self.losses.append(loss)
        self.fields.update(loss=f"{loss:.5g}", avg20=f"{sum(self.losses) / len(self.losses):.5g}")

    def step(self, loss, rates, **fields):
        self._loss(loss)
        self.update(lr=learning_rate(rates), **fields)

    def _score(self, score):
        return f"{score:.4f}mm" if self.metric == "EPE" else f"{score:.2%}"

    def _best(self, best, best_at):
        suffix = f"@{self.index}{best_at}" if best_at is not None else ""
        return self._score(best) + suffix

    def validation(self, at, score, best, best_at, *, improved, eligible=True, extra=""):
        value = self._score(score)
        self.fields["val_" + self.metric] = value
        if best is not None:
            self.fields["best"] = self._best(best, best_at)
        change = ""
        if self.last_score is not None:
            delta = score - self.last_score
            change = f" delta={delta:+.4f}mm" if self.metric == "EPE" else f" delta={100 * delta:+.2f}pp"
        self.last_score = score
        note = " [new best]" if improved else "" if eligible else " [not eligible]"
        self.write(
            f"Validation {self.index}={at} {self.metric}={value}{change} "
            f"best={self.fields.get('best', '-')}{note} {extra}".rstrip()
        )


def learning_rate(rates):
    """多参数组只显示主干以外的运动头学习率，逐组实际值仍写入训练历史。"""
    return f"{rates[1 if len(rates) > 1 else 0]:.2e}"


class ExamMean:
    """用已处理视频估计检查等权均值，同一检查再次出现时更新该检查的贡献。"""

    def __init__(self):
        self.groups = {}

    def add(self, exam_id, value):
        total, count = self.groups.get(exam_id, (0.0, 0))
        self.groups[exam_id] = (total + value, count + 1)
        return sum(s / n for s, n in self.groups.values()) / len(self.groups)

    def midwall(self, video):
        result = video["strata"]["full/midwall"]
        if result is None:
            return {}
        value = self.add(video["exam_id"], result["epe_mm"])
        return dict(EPE=f"{value:.4f}mm")
