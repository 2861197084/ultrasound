import unittest

import torch

from .tracking import track


class OnlineHistoryTest(unittest.TestCase):
    def test_first_frame_and_last_four_predictions(self):
        histories = []

        class Student(torch.nn.Module):
            def forward(self, past, images, current, *, iters, beautify):
                times = images[0, :, 0, 0, 0]
                torch.testing.assert_close(times, past[0, :, 0, 0])
                histories.append(times.tolist())
                return [past[:, -1] + torch.tensor([1, 0])]

        frames = torch.arange(7, dtype=torch.uint8)[:, None, None].expand(-1, 256, 256)
        xy = torch.tensor([[0.0, 8.5], [1.25, 12.0]])
        result = track(Student().eval(), frames, xy)
        self.assertEqual(histories[0], [0] * 5)
        self.assertEqual(histories[-1], [0, 2, 3, 4, 5])
        torch.testing.assert_close(result[0], xy)
        torch.testing.assert_close(result[-1], xy + torch.tensor([6, 0]))
