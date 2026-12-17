"""合成位移的方向、随机流与多阶段监督。"""

import unittest

import numpy as np
import torch

from maskecho.augmentation.correspondence import (
    IMAGE_MOTION,
    SYNTHETIC_CORRESPONDENCE,
    backward_coordinates,
    synthetic_clip,
    synthetic_pair,
)
from maskecho.geometry.grid import (
    control_coordinates,
)
from maskecho.losses.correspondence import (
    correspondence_objective,
    prediction_objective,
)
from maskecho.models.refinement import (
    LocalRefinement,
    sample_batched_features,
)


class CorrespondenceTests(unittest.TestCase):
    def test_generated_tracks_follow_the_same_initial_points_in_all_frames(self):
        size = 144
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        image = ((x + 2 * y) / (3 * (size - 1)))[None, None]
        sector = torch.ones_like(image, dtype=torch.bool)
        sector[..., :18] = False
        settings = dict(IMAGE_MOTION, queries=32, noise_std=0, gamma_range=[1, 1], gain_range=[1, 1])
        seed = 71
        video, common, tracks, error = synthetic_clip(image, sector, np.random.default_rng(seed), settings)
        self.assertEqual(tracks.shape, (5, 32, 2))
        self.assertLessEqual(error, settings["max_roundtrip_px"])
        self.assertTrue((tracks[1:] - tracks[0]).abs().max() > 6)
        self.assertFalse((video * ~common).any())
        sampled = sample_batched_features(video, tracks[:, :, None], 1)
        torch.testing.assert_close(sampled, sampled[:1].expand_as(sampled), rtol=0, atol=2e-5)
        repeat = synthetic_clip(image, sector, np.random.default_rng(seed), settings)
        torch.testing.assert_close(tracks, repeat[2], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "support"):
            synthetic_clip(image, torch.zeros_like(sector), np.random.default_rng(seed), settings)

    def test_synthetic_pair_has_exact_physical_correspondence_and_independent_rng(self):
        size = 128
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        image = ((xx + 2 * yy) / (3 * (size - 1)))[None, None]
        sector = torch.ones_like(image, dtype=torch.bool)
        sector[..., :12, :] = False
        roi = torch.zeros_like(sector)
        roi[..., 32:96, 32:96] = True
        settings = dict(
            SYNTHETIC_CORRESPONDENCE, queries=32, noise_std=0.0, gamma_range=[1.0, 1.0], gain_range=[1.0, 1.0]
        )
        before = torch.get_rng_state().clone()
        pair, source, target, candidates, valid = synthetic_pair(
            image, sector, roi, np.random.default_rng(7), settings
        )
        expected = ((source[..., 0] + 2 * source[..., 1]) / (3 * (size - 1)))[:, None]
        actual = sample_batched_features(pair[1:], target, 1)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        repeat = synthetic_pair(image, sector, roi, np.random.default_rng(7), settings)
        for first, second in zip((pair, source, target, candidates, valid), repeat):
            torch.testing.assert_close(first, second, atol=0, rtol=0)
        positives = (candidates - target).abs().lt(4).all(-1)
        self.assertTrue(valid[positives].all())
        self.assertTrue(sample_batched_features(roi.float(), source, 1).min() > 0.999)
        self.assertFalse(pair[1:, :, :12].count_nonzero())
        # target → source方向：目标(40,50)从源(48,42)读取。
        field = backward_coordinates(
            size, torch.eye(2), torch.tensor([8.0, -8.0]), torch.zeros(2), torch.zeros(2)
        )
        torch.testing.assert_close(field[50, 40], torch.tensor([48.0, 42.0]), atol=0, rtol=0)

    def test_correspondence_objective_favors_known_translation_and_trains_both_features(self):
        generator = torch.Generator().manual_seed(91)
        source = torch.randn(1, 128, 32, 32, generator=generator).requires_grad_()
        target = source.detach().roll((-1, 1), (-2, -1)).requires_grad_()
        points = torch.tensor([[[[80.0, 80.0]], [[128.0, 128.0]], [[176.0, 176.0]]]])
        truth = points + torch.tensor([8.0, -8.0])
        candidates = truth + torch.tensor([4.0, -4.0]) + LocalRefinement().offsets[None, None]
        valid = torch.ones(candidates.shape[:-1], dtype=torch.bool)
        correct, stats = correspondence_objective(source, target, points, truth, candidates, valid, 0.07)
        wrong, _ = correspondence_objective(
            source, target.roll((2, 2), (-2, -1)), points, truth, candidates, valid, 0.07
        )
        self.assertEqual(stats["nearest_top5"], 1.0)
        self.assertLess(correct.item(), wrong.item())
        self.assertLess(correct.item(), 0.15)
        gradients = torch.autograd.grad(correct, (source, target))
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.0)
        # 不允许把真实对应周围的软标签移到无效候选上。
        valid[(candidates - truth).abs().lt(4).all(-1)] = False
        with self.assertRaisesRegex(ValueError, "positive support"):
            correspondence_objective(source, target, points, truth, candidates, valid, 0.07)

    def test_prediction_supervision_uses_exact_correspondence_direction_and_selected_stages(self):
        size = 64
        affine = torch.tensor([[1.1, 0.12], [-0.08, 0.93]])
        translation = torch.tensor([3.0, -2.0])
        target = torch.tensor([[18.0, 20.0], [30.0, 33.0], [46.0, 42.0]])
        center = (size - 1) / 2
        source = (target - center) @ affine.T + center + translation
        nodes = control_coordinates(torch.zeros(2, 5, 5), size)
        mapped = (nodes - center - translation) @ torch.linalg.inv(affine).T + center
        correct = (mapped - nodes).permute(2, 0, 1)[None].requires_grad_()
        first = torch.zeros_like(correct, requires_grad=True)
        final_loss, stats = prediction_objective((first, correct), source, target, size)
        self.assertLess(final_loss.item(), 1e-11)
        self.assertLess(stats["stage_epe_px"][-1], 1e-5)
        self.assertGreater(stats["stage_epe_px"][0], 1.0)
        final_gradients = torch.autograd.grad(final_loss, (first, correct), allow_unused=True)
        self.assertIsNone(final_gradients[0])
        stage_loss, _ = prediction_objective((first, correct), source, target, size, supervise_stages=True)
        first_loss, _ = prediction_objective((first,), source, target, size)
        torch.testing.assert_close(stage_loss, (first_loss + final_loss.detach()) / 2)
        gradients = torch.autograd.grad(stage_loss, (first, correct))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(gradients[0].abs().sum().item(), 0.0)
        wrong, _ = prediction_objective((-correct.detach(),), source, target, size)
        self.assertGreater(wrong.item(), first_loss.item())


if __name__ == "__main__":
    unittest.main()
