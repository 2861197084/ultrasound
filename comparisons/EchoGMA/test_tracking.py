import unittest

import torch

from .tracking import track, track_farneback


class EchoFlowTest(unittest.TestCase):
    def test_native_gma_order_and_iterations(self):
        class GMA(torch.nn.Module):
            def forward(self, first, second, iters, test_mode):
                if iters != 12 or not test_mode or first.shape != (1, 3, 256, 256):
                    raise AssertionError("Unexpected GMA input or settings")
                torch.testing.assert_close(second, first + 1)
                return None, torch.cat((second[:, :1], -first[:, :1]), dim=1)

        video = torch.arange(3, dtype=torch.uint8)[:, None, None].expand(-1, 256, 256)
        points = torch.tensor([[21.25, 53.0]])
        out = track(GMA().eval(), video, points)
        torch.testing.assert_close(out[:, 0], torch.tensor([[21.25, 53.0], [22.25, 53.0], [24.25, 52.0]]))

    def test_farneback_direction(self):
        rng = torch.Generator().manual_seed(8)
        image = torch.randint(256, (256, 256), generator=rng, dtype=torch.uint8)
        frames = torch.stack([image.roll((t, -2 * t), (0, 1)) for t in range(3)])
        xy = torch.tensor([[108.0, 118.0], [160.0, 127.0]])
        result = track_farneback(frames, xy)
        torch.testing.assert_close(result[0], xy)
        torch.testing.assert_close(result[2], xy + torch.tensor([-4, 2]), rtol=0, atol=0.05)
