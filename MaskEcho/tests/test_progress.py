"""终端、tee管道和窗口缩放下的进度显示回归。"""

import fcntl
import io
import json
import os
import pty
import struct
import tempfile
import termios
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from maskecho.diagnostics.training import RunProgress, show_progress
from maskecho.utils.progress import ExamMean, Progress, TrainingProgress, _terminal_columns


@contextmanager
def piped_terminal(columns=80):
    master, slave = pty.openpty()
    reader, writer = os.pipe()
    os.set_blocking(reader, False)
    output = os.fdopen(writer, "w", encoding="utf-8", buffering=1)
    terminal_input = os.fdopen(os.dup(slave), "r", encoding="utf-8")

    def resize(width):
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, width, 0, 0))

    def drain():
        parts = []
        while True:
            try:
                parts.append(os.read(reader, 65536))
            except BlockingIOError:
                break
        return b"".join(parts).decode("utf-8")

    resize(columns)
    try:
        with (
            patch("sys.stderr", output),
            patch("sys.stdout", io.StringIO()),
            patch("sys.stdin", terminal_input),
        ):
            yield output, resize, drain
    finally:
        output.close()
        terminal_input.close()
        for fd in (reader, master, slave):
            os.close(fd)


class ProgressTerminalTests(unittest.TestCase):
    def test_resumed_training_and_validation_fit_a_split_pane(self):
        history = [dict(loss=dict(total=i), learning_rates=[1e-5, 2e-4]) for i in range(1, 23)]
        history[0].update(validation_epe_mm=1.6)
        with piped_terminal() as (_, resize, drain):
            with TrainingProgress(
                100, "Train", history=history, initial=22, best=1.55, best_at=0, mode="bar"
            ) as display:
                first = drain()
                for field in (
                    "22/100",
                    "avg20=12.5",
                    "lr=2.00e-04",
                    "val_EPE=1.6000mm",
                    "best=1.5500mm@epoch0",
                ):
                    self.assertIn(field, first)
                resize(45)
                display.last_display = 0
                display.step(23, [1e-6, 2e-5], epoch="2/10")
                visible = drain().rsplit("\x1b[2K", 1)[-1]
                for field in ("23/100", "ETA", "loss=23", "avg20=13.5", "epoch=2/10"):
                    self.assertIn(field, visible)
                self.assertTrue(all(len(line) <= 44 for line in visible.splitlines()))
                with display.paused():
                    with Progress(2, "Validation epoch=2", mode="bar", multiline=True) as validation:
                        validation.last_display = 0
                        validation.update(EPE="1.60mm")
                        visible = drain().rsplit("\x1b[2K", 1)[-1]
                        self.assertIn("ETA", visible)
                        self.assertIn("EPE=1.60mm", visible)
                        validation.update()
                    display.validation(2, 1.5, 1.5, 2, improved=True)
                    display.complete("validation_plateau")
                output = drain()
                self.assertIn("delta=-0.1000mm", output)
                self.assertIn("best=1.5000mm@epoch2 [new best]", output)
                self.assertNotIn("Train:", output)

    def test_redirected_training_and_silent_mode(self):
        for mode in ("auto", "off"):
            output = io.StringIO()
            with patch("sys.stderr", output):
                with TrainingProgress(20000, "Segment", initial=19998, metric="Dice", mode=mode) as progress:
                    progress.step(2.0, [0.03])
                    with progress.paused():
                        progress.validation(2, 0.6, 0.6, 2, improved=True)
                        progress.validation(3, 0.55, 0.6, 2, improved=False)
                        progress.complete("validation_plateau")
            text = output.getvalue()
            if mode == "off":
                self.assertEqual(text, "")
                continue
            for field in ("completed 19999/20000", "99.9%", "delta=-5.00pp", "best=60.00%@epoch2"):
                self.assertIn(field, text)
            for field in ("100.0%", "\x1b", "\r"):
                self.assertNotIn(field, text)

    def test_live_epe_weights_exams_not_videos(self):
        running = ExamMean()
        for exam, value in [("a", 2), ("b", 5), ("a", 4)]:
            result = running.midwall({"exam_id": exam, "strata": {"full/midwall": {"epe_mm": value}}})
        self.assertEqual(result, {"EPE": "4.0000mm"})
        self.assertEqual(running.midwall({"exam_id": "c", "strata": {"full/midwall": None}}), {})

    def test_rate_and_eta_ignore_prior_steps_and_validation_time(self):
        output = io.StringIO()
        with (
            patch("sys.stderr", output),
            patch("maskecho.utils.progress.time.monotonic", return_value=10) as clock,
        ):
            with Progress(10, "Train", initial=4, mode="log", interval=1, unit="update") as display:
                clock.return_value = 12
                display.update(2)
                with display.paused():
                    clock.return_value = 72
                clock.return_value = 74
                display.update(2)
                display.update(2)
        line = next(line for line in output.getvalue().splitlines() if "running 8/10" in line)
        self.assertIn("elapsed=00:04 eta=00:02 rate=1.000update/s", line)

    def test_pipe_detects_terminal_and_shrinks_without_old_width_padding(self):
        with piped_terminal() as (output, resize, drain):
            self.assertFalse(output.isatty())
            self.assertEqual(_terminal_columns(output), 80)
            with Progress(
                12560, "Train", mode="bar", epoch="13/80", video="70/157", loss="0.952219"
            ) as display:
                raw = drain()
                self.assertLessEqual(len(raw.rsplit("\x1b[2K", 1)[-1]), 79)
                self.assertIn("loss=0.952219", raw)
                for width in (40, 120, 60):
                    previous_width = display.bar.ncols
                    resize(width)
                    display.last_display = 0
                    display.update()
                    raw = drain()
                    self.assertEqual(display.bar.ncols, width - 1)
                    visible = raw.rsplit("\x1b[2K", 1)[-1]
                    self.assertTrue(visible.startswith("Train:"))
                    self.assertLessEqual(len(visible), width - 1)
                    self.assertNotIn("\n", visible)
                    if previous_width >= width:
                        self.assertIn("\x1b[1A", raw)
                display.complete("validation_plateau")
            ended = drain()
            self.assertIn("completed 3/12560", ended)
            self.assertIn("stop_reason=validation_plateau", ended)

    def test_validation_pause_clears_bar_and_resumes_at_new_width(self):
        with piped_terminal(100) as (_, resize, drain):
            with Progress(100, "Train", mode="bar") as training:
                training.last_display = 0
                training.update(10)
                drain()
                resize(50)
                with training.paused():
                    cleared = drain()
                    self.assertIn("\x1b[2K", cleared)
                    with Progress(2, "Validation", mode="bar") as validation:
                        validation.last_display = 0
                        validation.update()
                        raw = drain()
                        self.assertLessEqual(len(raw.rsplit("\x1b[2K", 1)[-1]), 49)
                        validation.update()
                    training.write("Validation EPE=1.6 mm")
                    raw = drain()
                    self.assertIn("Validation completed 2/2", raw)
                    self.assertIn("Validation EPE=1.6 mm\n", raw)
                resumed = drain()
                self.assertEqual(resumed.count("Train:"), 1)
                self.assertLessEqual(len(resumed.rsplit("\x1b[2K", 1)[-1]), 49)
                training.complete("validation_plateau")

    def test_no_terminal_uses_newline_logs_even_when_bar_requested(self):
        output = io.StringIO()
        with (
            patch("sys.stderr", output),
            patch("maskecho.utils.progress._terminal_columns", return_value=None),
        ):
            with Progress(10, "Train", mode="bar") as display:
                self.assertEqual(display.mode, "log")
                display.update(2)
                display.complete("validation_plateau")
        text = output.getvalue()
        self.assertNotIn("\r", text)
        self.assertNotIn("\x1b", text)
        self.assertIn("completed 2/10", text)

    def test_control_terminal_is_used_when_standard_streams_are_redirected(self):
        master, slave = pty.openpty()
        descriptor = os.dup(slave)
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 72, 0, 0))
            with (
                patch("sys.stdout", io.StringIO()),
                patch("sys.stdin", io.StringIO()),
                patch("maskecho.utils.progress.os.open", return_value=descriptor),
            ):
                self.assertEqual(_terminal_columns(io.StringIO()), 72)
            with self.assertRaises(OSError):
                os.fstat(descriptor)
        finally:
            os.close(master)
            os.close(slave)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.history = self.run / "history.jsonl"

    def write(self, name, **fields):
        (self.run / name).write_text(json.dumps(fields))

    def test_partial_record_and_checkpoint_rewrite(self):
        self.write("run.json", config={"epochs": 3}, train_records=[{}, {}])
        (self.run / "validation").mkdir()
        self.write("validation/epoch_000.json", proposal={"summary": {"full/midwall": {"epe_mm": 1.53}}})
        view = RunProgress(self.run)
        view.refresh()
        self.assertIn("等待训练记录", view.render())
        first = json.dumps(dict(global_step=1, epoch=0, loss={"total": 3})) + "\n"
        second = json.dumps(dict(global_step=2, epoch=1, loss={"total": 4}, validation_epe_mm=1.55))
        self.history.write_text(first + second[:20])
        view.refresh()
        self.assertIn("1/6 步  第1/3轮  1/2", view.render())
        with self.history.open("a") as stream:
            stream.write(second[20:] + "\n")
        view.refresh()
        self.assertIn("最佳 1.5300mm（第0轮）", view.render())
        self.history.write_text(first + second.replace("1.55", "1.43") + "\n")
        view.refresh()
        self.assertEqual(view.scores, [1.53, 1.43])
        self.assertEqual(view.losses, [3, 4])
        self.assertIn("最佳 1.4300mm（第1轮）", view.render())
        self.write("selection.json", updates=3)
        with self.assertRaisesRegex(ValueError, "步数不一致"):
            view.refresh()

    def test_watch_until_early_stop_and_skip_ineligible_scores(self):
        self.write(
            "run.json", config={"max_steps": 4, "selection_mode": "validation_best"}, source_sampling={}
        )
        self.history.write_text(
            json.dumps(
                dict(global_step=1, loss={"total": 1.2}, validation_epe_mm=1.1, selection_eligible=False)
            )
            + "\n"
        )

        def finish(_):
            with self.history.open("a") as file:
                file.write(
                    json.dumps(
                        dict(
                            global_step=2,
                            loss={"total": 1.05},
                            validation_epe_mm=1.3,
                            selection_eligible=True,
                        )
                    )
                    + "\n"
                )
            self.write("selection.json", completed=True, updates=2, best_epe_mm=1.3, best_step=2)

        output = io.StringIO()
        with (
            patch("sys.stdout", output),
            patch("maskecho.diagnostics.training.time.sleep", side_effect=finish) as sleep,
        ):
            show_progress([self.run], watch=True)
        sleep.assert_called_once_with(2)
        text = output.getvalue()
        for field in ("尚无符合选模条件", "提前停止", "50.0%", "最佳 1.3000mm（第2步）"):
            self.assertIn(field, text)
        self.assertNotIn("\x1b", text)
        self.assertEqual(
            {p.name for p in self.run.iterdir()}, {"run.json", "selection.json", "history.jsonl"}
        )

    def test_segmentation_and_fixed_pretraining_have_distinct_metrics(self):
        self.write("run.json", config={"epochs": 4}, supervision={})
        self.history.write_text(
            '{"epoch":1,"loss":0.2,"dice_exam":0.8}\n{"epoch":2,"loss":0.1,"dice_exam":0.7}\n'
        )
        view = RunProgress(self.run)
        view.refresh()
        self.assertIn("验证 Dice ↑  第2轮 70.00%  最佳 80.00%（第1轮）", view.render())
        self.assertNotIn("步均值", view.render())
        self.write("run.json", config={"max_steps": 10, "selection_mode": "last"}, source_sampling={})
        self.history.write_text(
            '{"global_step":1,"loss":{"total":1},"image_motion":{"synthetic_epe_px":0.6}}\n'
        )
        view = RunProgress(self.run)
        view.refresh()
        self.assertIn("合成 EPE 0.60px", view.render())
        self.assertNotIn("最佳", view.render())
        self.assertNotIn("mm", view.render())


if __name__ == "__main__":
    unittest.main()
