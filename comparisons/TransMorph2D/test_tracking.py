import unittest

import torch

from .tracking import track
from .vendor.network import SpatialTransformer


class TransMorphDirectionTest(unittest.TestCase):
    def test_fixed_channel_and_subpixel_displacement(self):
        class Translation(torch.nn.Module):
            def forward(self, pair):
                moving, fixed = pair.split(1, dim=1)
                field = torch.tensor([2.0, -5.0])[None, :, None, None].expand(1, 2, 256, 256)
                warped = SpatialTransformer((256, 256))(moving, field)
                torch.testing.assert_close(warped, fixed, atol=3e-5, rtol=0)
                return warped, field

        video = torch.zeros(2, 256, 256, dtype=torch.uint8)
        video[0, 80, 40] = video[1, 82, 35] = 255
        xy = torch.tensor([[40.0, 80.0], [57.5, 100.25]])
        result = track(Translation().eval(), video, xy)
        torch.testing.assert_close(result[0], xy)
        torch.testing.assert_close(result[1], xy + torch.tensor([-5, 2]))
