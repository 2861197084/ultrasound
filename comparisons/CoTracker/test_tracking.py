import unittest

import torch

from .tracking import track


class CoTrackerTest(unittest.TestCase):
    def test_overlapping_online_windows_restart_between_clips(self):
        class Online(torch.nn.Module):
            step = 8

            def forward(self, video_chunk, is_first_step=False, queries=None):
                if is_first_step:
                    self.xy = queries[0, :, 1:]
                    self.windows = []
                    return None, None
                times = video_chunk[0, :, 0, 0, 0]
                self.windows.append((int(times[0]), int(times[-1])))
                t = torch.arange(int(times[-1]) + 1)
                return self.xy[None, None] + t[None, :, None, None], None

        frames = torch.arange(19, dtype=torch.uint8)[:, None, None].expand(-1, 256, 256)
        xy = torch.tensor([[7.25, 80.5], [9.0, 25.0]])
        model = Online().eval()
        result = track(model, frames, xy)
        self.assertEqual(model.windows, [(0, 15), (8, 18)])
        torch.testing.assert_close(result[-1], xy + 18)
        torch.testing.assert_close(track(model, frames[:3], xy)[-1], xy + 2)
        self.assertEqual(model.windows, [(0, 2)])

    def test_offline_uses_txy_and_keeps_invisible_points(self):
        class Offline(torch.nn.Module):
            v2 = False

            def forward(self, video, queries):
                torch.testing.assert_close(queries, torch.tensor([[[0.0, 15.75, 32.5]]]))
                return queries[:, None, :, 1:].expand(-1, video.size(1), -1, -1), False

        video = torch.zeros(5, 256, 256, dtype=torch.uint8)
        xy = torch.tensor([[15.75, 32.5]])
        torch.testing.assert_close(track(Offline().eval(), video, xy), xy.expand(5, 1, 2))
