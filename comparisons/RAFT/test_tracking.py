import unittest

import torch

from .tracking import track


class FlowTest(unittest.TestCase):
    def test_accumulate_at_advected_subpixel_positions(self):
        class HorizontalRamp(torch.nn.Module):
            def forward(self, first, second, *, iters, test_mode):
                torch.testing.assert_close(second, first + 1)
                flow = torch.ones(1, 2, 256, 256)
                flow[:, 0] = torch.arange(256) * 0.5
                return None, flow

        frames = torch.arange(3, dtype=torch.uint8)[:, None, None].expand(-1, 256, 256)
        xy = torch.tensor([[9.0, 30.0], [255.0, 2.0]])
        result = track(HorizontalRamp().eval(), frames, xy)
        torch.testing.assert_close(result[0], xy)
        torch.testing.assert_close(result[-1], torch.tensor([[20.25, 32.0], [510.0, 4.0]]))
