import unittest

import numpy as np

from .tracking import track


class PyramidFlowTest(unittest.TestCase):
    def test_given_points_keep_their_order(self):
        image = np.random.default_rng(21).integers(256, size=(256, 256), dtype=np.uint8)
        video = np.stack([np.roll(image, (-2 * t, 4 * t), axis=(0, 1)) for t in range(3)])
        xy = np.array([[82.0, 84.0], [161.0, 142.0]], dtype=np.float32)
        tracks = track(video, xy)
        expected = xy[None] + np.array([[0, 0], [4, -2], [8, -4]])[:, None]
        np.testing.assert_allclose(tracks, expected, atol=0.05)

    def test_rejects_unobservable_motion(self):
        frames = np.zeros((2, 256, 256), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "lost points at frame 1"):
            track(frames, [[100.5, 80.25]])
