import unittest

import numpy as np

from .tracking import track


class TemplateTest(unittest.TestCase):
    def test_asymmetric_shift_and_constant_patch(self):
        image = np.random.default_rng(11).integers(256, size=(256, 256), dtype=np.uint8)
        images = np.stack([np.roll(image, (3 * i, -2 * i), axis=(0, 1)) for i in range(3)])
        xy = [[120, 91]]
        np.testing.assert_equal(track(images, xy)[:, 0], [[120, 91], [118, 94], [116, 97]])
        with self.assertRaisesRegex(ValueError, "constant patch"):
            track(np.zeros_like(images), xy)
