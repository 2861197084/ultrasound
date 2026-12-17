import unittest

import torch

from .tapir import track


class TapirCoordinatesTest(unittest.TestCase):
    def test_time_and_pixel_centers(self):
        class Translator(torch.nn.Module):
            def forward(self, video, query_points):
                torch.testing.assert_close(query_points, torch.tensor([[[0.0, 9.5, 20.75]]]))
                torch.testing.assert_close(video[0, :, 0, 0, 0], torch.tensor([-1.0, 1.0]))
                return {"tracks": torch.tensor([[[[20.75, 9.5], [22.25, 7.5]]]])}

        frames = torch.zeros(2, 256, 256, dtype=torch.uint8)
        frames[1] = 255
        result = track(Translator().eval(), frames, torch.tensor([[20.25, 9.0]]))
        torch.testing.assert_close(result[:, 0], torch.tensor([[20.25, 9.0], [21.75, 7.0]]))
