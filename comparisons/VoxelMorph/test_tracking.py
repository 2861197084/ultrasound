import unittest

import torch
from voxelmorph.nn.modules import SpatialTransformer

from .tracking import track


class VoxelMorphDirectionTest(unittest.TestCase):
    def test_read_source_in_first_frame_coordinates(self):
        class Translation(torch.nn.Module):
            def forward(self, source, target, return_field_type):
                # 后两帧的亮点分别向右移 2、4 个像素，向上移 3、6 个像素。
                step = (torch.argmax(source) % 256 - 40) // 2
                field = torch.tensor([-3, 2]).float()[None, :, None, None] * step
                field = field.expand(1, 2, 256, 256)
                torch.testing.assert_close(SpatialTransformer()(source, field), target, atol=3e-5, rtol=0)
                return field

        video = torch.zeros(3, 256, 256, dtype=torch.uint8)
        video[0, 80, 40] = video[1, 77, 42] = video[2, 74, 44] = 255
        xy = torch.tensor([[40.0, 80.0]])
        result = track(Translation().eval(), video, xy)
        torch.testing.assert_close(result[:, 0], torch.tensor([[40.0, 80.0], [42.0, 77.0], [44.0, 74.0]]))
