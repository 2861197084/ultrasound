"""训练、推理和诊断共用的终端进度显示。"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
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

    def display(self, msg=None, pos=None):
        columns = _terminal_columns(self.fp)
        if columns is not None:
            self.ncols = max(1, columns - 1)
        return super().display(msg, pos)

    @staticmethod
    def status_printer(file):
        previous_length = 0

        def print_status(message):
            nonlocal previous_length
            columns = _terminal_columns(file)
            clear = "\r\x1b[2K"
            if columns is not None:
                # 窗口缩小时，先清除终端重排出来的旧条各行，再回到原条起点。
                wrapped_rows = max(0, (previous_length - 1) // columns)
                clear += "\x1b[1A\r\x1b[2K" * wrapped_rows
                message = disp_trim(message, max(1, columns - 1))
            file.write(clear + message)
            file.flush()
            previous_length = disp_len(message)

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
        help="整周期进度：auto按stderr终端选择；bar支持tee管道，无可用终端时输出日志；off保留原有输出",
    )
    parser.add_argument(
        "--progress-interval",
        type=_interval,
        default=30.0,
        metavar="SECONDS",
        help="进度日志间隔，默认30秒；阶段开始、结束和验证结果立即输出",
    )


class Progress:
    """按已完成工作计数，支持恢复游标和训练/验证之间的计时暂停。"""

    def __init__(self, total, desc, *, initial=0, unit="video", mode="auto", interval=30.0, **fields):
        self.file = sys.stderr
        self.mode = ("bar" if self.file.isatty() else "log") if mode == "auto" else mode
        if self.mode == "bar" and _terminal_columns(self.file) is None:
            self.mode = "log"
        self.total, self.n, self.initial = total, initial, initial
        self.desc, self.unit = desc, unit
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
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}{postfix}",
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
            names = {"epoch": "e", "video": "v"}
            fields = " ".join(
                f"{names.get(key, key)}={value}"
                for key, value in self.fields.items()
                if key != "parent_epochs"
            )
            # 窄窗口先保留轮次、样本和loss，再显示耗时与速度。
            return (f"{fields} " if fields else "") + f"{tqdm.format_interval(elapsed)}<{eta} {rate:.2f}/s"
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
            self.bar.set_postfix_str(details, refresh=False)
            self.bar.refresh()
        else:
            percent = 100 * self.n / self.total if self.total else 100.0
            print(
                f"{self.desc} {status} {self.n}/{self.total} {self.unit} ({percent:.1f}%) {details}",
                file=self.file,
                flush=True,
            )

    def update(self, amount=1, **fields):
        self.n += amount
        self.fields.update(fields)
        if self.paused_at is None and self.n < self.total:
            self._display("running")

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
            if succeeded and self.n < self.total:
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
