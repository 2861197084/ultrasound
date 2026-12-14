"""终端、tee管道和窗口缩放下的进度显示回归。"""

import fcntl
import io
import os
import pty
import struct
import termios
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from maskecho.utils.progress import Progress, _terminal_columns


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


if __name__ == "__main__":
    unittest.main()
