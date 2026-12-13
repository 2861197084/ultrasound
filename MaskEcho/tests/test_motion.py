"""持续覆盖控制场坐标、增量校正梯度及几何监督边界。"""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np
import torch

from maskecho.correction import GeometryCorrector, control_coordinates, jacobian_determinant, track_points
from maskecho.correspondence import (SYNTHETIC_CORRESPONDENCE, backward_coordinates,
                                    correspondence_objective, prediction_objective, synthetic_pair)
from maskecho.motion import BidirectionalTemporalHead, LocalRefinement, MotionProposal, ReliabilityAggregation
from maskecho.motion import sample_batched_features
from maskecho.segmentation import GeometryPredictor, LabeledFrames, boundary_metrics_mm, mask_geometry, segmentation_loss
from maskecho.train_geometry import aggregate

torch.set_num_threads(2)


class _TemporalSamplingProposal(MotionProposal):
    """已知平移的可导特征与位移；不加载 DINO，仍走真实整序列和时序头路径。"""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.cfg = dict(activation_checkpointing=False)
        self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
        shifts = torch.tensor([[0., 0.], [8., -8.], [16., 8.]])
        self.shifts = torch.nn.Parameter(shifts)
        y, x = torch.meshgrid(torch.arange(56), torch.arange(56), indexing="ij")
        source = (x+2*y)[None]/55+torch.arange(128)[:, None, None]/128
        self.local_features = torch.nn.Parameter(torch.stack([
            source.roll((int(dy/8), int(dx/8)), dims=(-2, -1)) for dx, dy in shifts]))
        self.temporal = BidirectionalTemporalHead(hidden_channels=4)

    def encode(self, images):
        indices = images[:, 0, 0, 0].long()
        return indices[:, None], self.local_features[indices]

    def decode(self, source, target, sector=None):
        return self.shifts[target[0][:, 0]][:, :, None, None].expand(-1, -1, 29, 29)

    @staticmethod
    def video():
        return torch.arange(3, dtype=torch.float32)[:, None, None, None].expand(-1, 1, 448, 448)


class _LocalRefinementProposal(MotionProposal):
    """可学习初始位移与真实局部匹配路径；不加载图像骨干。"""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.cfg = dict(correlation_temperature=.07)
        self.refinement_steps = 1
        coordinates = torch.arange(8, 41, 8).float()*8
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("nodes", torch.stack((xx, yy), dim=-1))

        class Projection(torch.nn.Module):
            def forward(self, value):
                return value.new_zeros(len(value), 128, 32, 32)

        class Coarse(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.displacement = torch.nn.Parameter(torch.tensor([8., 0.]))

            def forward(self, value):
                return self.displacement[None, :, None, None].expand(len(value), -1, *value.shape[-2:])

        self.correlation_projection = Projection()
        self.decoder = Coarse()
        self.refinement = LocalRefinement()


class _AdjacentProposal(_LocalRefinementProposal):
    def __init__(self):
        super().__init__()
        self.refinement_steps = 2
        self.temporal = None
        self.local_features = torch.nn.Parameter(torch.randn(3, 128, 56, 56))
        self.register_buffer("descriptors", torch.nn.functional.normalize(torch.randn(3, 1024, 4), dim=-1))
        self.adjacent_projection = torch.nn.Conv2d(324, 128, 1, bias=False)
        torch.nn.init.zeros_(self.adjacent_projection.weight)
        with torch.no_grad():
            self.refinement.decoder[-1].weight.normal_(std=.005)

    def encode(self, images):
        indices = images[:, 0, 0, 0].long()
        return self.descriptors[indices], self.local_features[indices]


class MotionContractTests(unittest.TestCase):
    def test_aggregation_preserves_shared_initialization_and_learns_all_projections(self):
        torch.manual_seed(0)
        original = LocalRefinement("moments")
        torch.manual_seed(0)
        model = LocalRefinement("moments", "reliability_attention")
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.aggregation.parameters()), 16384)
        with torch.no_grad():
            original.decoder[-1].weight.normal_(std=.01)
        model.load_state_dict(original.state_dict(), strict=False)
        y, x = torch.meshgrid(torch.tensor([128., 192.]), torch.tensor([128., 192.]), indexing="ij")
        nodes = torch.stack((x, y), dim=-1)
        source, target = torch.randn(1, 128, 56, 56), torch.randn(1, 128, 56, 56)
        coarse = torch.zeros(1, 2, 2, 2)
        torch.testing.assert_close(model(source, target, nodes, coarse)[0],
                                   original(source, target, nodes, coarse)[0], atol=0, rtol=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(source, target, nodes, coarse)[0]
            (prediction-torch.tensor([2., -1.])[None, :, None, None]).square().mean().backward()
            optimizer.step()
        for name, parameter in model.aggregation.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.norm(), 0, name)
        model.aggregation.enabled = False
        original.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("aggregation.")})
        torch.testing.assert_close(model(source, target, nodes, coarse)[0],
                                   original(source, target, nodes, coarse)[0], atol=0, rtol=0)

    def test_aggregation_masks_queries_keys_and_detaches_reliability(self):
        aggregation = ReliabilityAggregation()
        with torch.no_grad():
            aggregation.output.weight.normal_(std=.1)
        source = torch.randn(2, 128, 2, 2, requires_grad=True)
        hidden = torch.randn_like(source, requires_grad=True)
        statistics = torch.rand(2, 7, 2, 2, requires_grad=True)
        valid = torch.zeros(2, 81, 2, 2, dtype=torch.bool)
        valid[0, :, 0] = True  # 第二样本全空；第一样本的第二行无效。
        nodes = torch.tensor([[[0., 0.], [16., 0.]], [[0., 16.], [16., 16.]]])
        residual = aggregation(source, hidden, statistics, valid, nodes)
        self.assertTrue(torch.isfinite(residual).all())
        self.assertEqual(residual[1].count_nonzero(), 0)
        self.assertEqual(residual[0, :, 1].count_nonzero(), 0)
        perturbed_source, perturbed_hidden = source.detach().clone(), hidden.detach().clone()
        perturbed_source[:, :, 1] += 100
        perturbed_hidden[:, :, 1] -= 100
        torch.testing.assert_close(aggregation(perturbed_source, perturbed_hidden, statistics, valid, nodes),
                                   residual, atol=0, rtol=0)
        residual.square().sum().backward()
        self.assertIsNone(statistics.grad)
        for gradient in (source.grad, hidden.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertEqual(gradient[:, :, 1].count_nonzero(), 0)
            self.assertEqual(gradient[1].count_nonzero(), 0)

    def test_matching_statistics_have_physical_moments_and_finite_empty_gradient(self):
        head = LocalRefinement("moments")
        correlation = torch.zeros(1, 81, 1, 3, requires_grad=True)
        valid = torch.zeros_like(correlation, dtype=torch.bool)
        valid[..., 0] = True
        valid[:, 44, :, 1] = True  # (16,0) px。
        statistics = head.matching_statistics(correlation, valid)
        torch.testing.assert_close(statistics[0, :, 0, 0],
            torch.tensor([0., 0., 5/12, 0., 5/12, 1., 1.]), atol=1e-6, rtol=0)
        torch.testing.assert_close(statistics[0, :, 0, 1],
            torch.tensor([1., 0., 0., 0., 0., 0., 1/81]), atol=1e-6, rtol=0)
        self.assertEqual(statistics[..., 2].count_nonzero(), 0)
        statistics.square().sum().backward()
        self.assertTrue(torch.isfinite(correlation.grad).all())
        self.assertEqual(correlation.grad[..., 2].count_nonzero(), 0)

    def test_statistics_zero_projection_preserves_output_and_learns(self):
        original, conditioned = LocalRefinement(), LocalRefinement("moments")
        with torch.no_grad():
            original.decoder[-1].weight.normal_(std=.01)
        conditioned.load_state_dict(original.state_dict(), strict=False)
        y, x = torch.meshgrid(torch.tensor([128., 256.]), torch.tensor([128., 256.]), indexing="ij")
        nodes = torch.stack((x, y), dim=-1)
        source, target = torch.randn(1, 128, 56, 56), torch.randn(1, 128, 56, 56)
        coarse = torch.zeros(1, 2, 2, 2)
        before = original(source, target, nodes, coarse)[0]
        after = conditioned(source, target, nodes, coarse)[0]
        torch.testing.assert_close(after, before, atol=0, rtol=0)
        after.square().sum().backward()
        gradient = conditioned.statistics_projection.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.norm(), 0)

    def test_synthetic_pair_has_exact_physical_correspondence_and_independent_rng(self):
        size = 128
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        image = ((xx+2*yy)/(3*(size-1)))[None, None]
        sector = torch.ones_like(image, dtype=torch.bool)
        sector[..., :12, :] = False
        roi = torch.zeros_like(sector)
        roi[..., 32:96, 32:96] = True
        settings = dict(SYNTHETIC_CORRESPONDENCE, queries=32, noise_std=0., gamma_range=[1., 1.], gain_range=[1., 1.])
        before = torch.get_rng_state().clone()
        pair, source, target, candidates, valid = synthetic_pair(image, sector, roi, np.random.default_rng(7), settings)
        expected = ((source[..., 0]+2*source[..., 1])/(3*(size-1)))[:, None]
        actual = sample_batched_features(pair[1:], target, 1)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        repeat = synthetic_pair(image, sector, roi, np.random.default_rng(7), settings)
        for first, second in zip((pair, source, target, candidates, valid), repeat):
            torch.testing.assert_close(first, second, atol=0, rtol=0)
        positives = (candidates-target).abs().lt(4).all(-1)
        self.assertTrue(valid[positives].all())
        self.assertTrue(sample_batched_features(roi.float(), source, 1).min() > .999)
        self.assertFalse(pair[1:, :, :12].count_nonzero())
        # target → source方向：目标(40,50)从源(48,42)读取。
        field = backward_coordinates(size, torch.eye(2), torch.tensor([8., -8.]), torch.zeros(2), torch.zeros(2))
        torch.testing.assert_close(field[50, 40], torch.tensor([48., 42.]), atol=0, rtol=0)

    def test_correspondence_objective_favors_known_translation_and_trains_both_features(self):
        generator = torch.Generator().manual_seed(91)
        source = torch.randn(1, 128, 32, 32, generator=generator).requires_grad_()
        target = source.detach().roll((-1, 1), (-2, -1)).requires_grad_()
        points = torch.tensor([[[[80., 80.]], [[128., 128.]], [[176., 176.]]]])
        truth = points+torch.tensor([8., -8.])
        candidates = truth+torch.tensor([4., -4.])+LocalRefinement().offsets[None, None]
        valid = torch.ones(candidates.shape[:-1], dtype=torch.bool)
        correct, stats = correspondence_objective(source, target, points, truth, candidates, valid, .07)
        wrong, _ = correspondence_objective(source, target.roll((2, 2), (-2, -1)), points, truth, candidates, valid, .07)
        self.assertEqual(stats["nearest_top5"], 1.)
        self.assertLess(correct.item(), wrong.item())
        self.assertLess(correct.item(), .15)
        gradients = torch.autograd.grad(correct, (source, target))
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.)
        # 不允许把真实对应周围的软标签移到无效候选上。
        valid[(candidates-truth).abs().lt(4).all(-1)] = False
        with self.assertRaisesRegex(ValueError, "positive support"):
            correspondence_objective(source, target, points, truth, candidates, valid, .07)

    def test_prediction_supervision_uses_exact_correspondence_direction_and_selected_stages(self):
        size = 64
        affine = torch.tensor([[1.1, .12], [-.08, .93]])
        translation = torch.tensor([3., -2.])
        target = torch.tensor([[18., 20.], [30., 33.], [46., 42.]])
        center = (size-1)/2
        source = (target-center) @ affine.T+center+translation
        nodes = control_coordinates(torch.zeros(2, 5, 5), size)
        mapped = (nodes-center-translation) @ torch.linalg.inv(affine).T+center
        correct = (mapped-nodes).permute(2, 0, 1)[None].requires_grad_()
        first = torch.zeros_like(correct, requires_grad=True)
        final_loss, stats = prediction_objective((first, correct), source, target, size)
        self.assertLess(final_loss.item(), 1e-11)
        self.assertLess(stats["stage_epe_px"][-1], 1e-5)
        self.assertGreater(stats["stage_epe_px"][0], 1.)
        final_gradients = torch.autograd.grad(final_loss, (first, correct), allow_unused=True)
        self.assertIsNone(final_gradients[0])
        stage_loss, _ = prediction_objective((first, correct), source, target, size, supervise_stages=True)
        first_loss, _ = prediction_objective((first,), source, target, size)
        torch.testing.assert_close(stage_loss, (first_loss+final_loss.detach())/2)
        gradients = torch.autograd.grad(stage_loss, (first, correct))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(gradients[0].abs().sum().item(), 0.)
        wrong, _ = prediction_objective((-correct.detach(),), source, target, size)
        self.assertGreater(wrong.item(), first_loss.item())

    def test_deformed_patch_matches_translation_and_affine_in_physical_coordinates(self):
        torch.manual_seed(32)
        refinement = LocalRefinement()
        nodes = control_coordinates(torch.zeros(2, 4, 4), 448)
        yy, xx = torch.meshgrid(torch.arange(56)*8., torch.arange(56)*8., indexing="ij")
        pixels = torch.stack((xx, yy), dim=-1)
        projection = torch.randn(128, 3)

        def features(points):
            homogeneous = torch.cat((points/224-1, torch.ones_like(points[..., :1])), dim=-1)
            return (homogeneous @ projection.T).permute(2, 0, 1)[None]

        for affine in (torch.eye(2), torch.tensor([[.9, .15], [-.1, 1.05]])):
            with self.subTest(affine=affine.tolist()):
                shift = torch.tensor([8., 8.])
                residual = torch.tensor([8., -4.])
                source = features(pixels).requires_grad_()
                target = features((pixels-shift) @ torch.linalg.inv(affine).T).requires_grad_()
                coarse = (nodes @ affine.T+shift-nodes-residual).permute(2, 0, 1)[None].requires_grad_()
                original, seen = refinement.matching_volume, []

                def record(*args, **kwargs):
                    seen.append((kwargs["source_points"].detach(), kwargs["target_points"].detach()))
                    return original(*args, **kwargs)

                with patch.object(refinement, "matching_volume", side_effect=record):
                    context = refinement.deformed_patch_context(source, target, nodes, coarse)
                self.assertEqual(len(seen), 9)
                for source_points, target_points in seen:
                    expected = source_points @ affine.T+shift-residual
                    torch.testing.assert_close(target_points[:, 1:-1, 1:-1], expected[:, 1:-1, 1:-1],
                                               atol=5e-5, rtol=0)
                peak = refinement.offsets[context[:, :81, 1:-1, 1:-1].argmax(1)]
                torch.testing.assert_close(peak, residual.expand_as(peak), atol=0, rtol=0)
                torch.testing.assert_close(context[:, 81:, 1:-1, 1:-1],
                                           torch.ones_like(context[:, 81:, 1:-1, 1:-1]), atol=0, rtol=0)
                source_grad, target_grad, coarse_grad = torch.autograd.grad(
                    context[:, :81].square().mean(), (source, target, coarse), allow_unused=True)
                self.assertIsNone(coarse_grad)
                for gradient in (source_grad, target_grad):
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0)

    def test_deformed_patch_excludes_invalid_support_and_center_candidates(self):
        refinement = LocalRefinement()
        coarse = torch.zeros(1, 2, 4, 4)
        nodes = control_coordinates(coarse[0], 448)
        features = torch.ones(1, 128, 56, 56)
        sector = torch.ones(1, 1, 448, 448)
        context = refinement.deformed_patch_context(features, features, nodes, coarse, sector)
        center = int((refinement.offsets == 0).all(1).nonzero()[0])
        self.assertAlmostEqual(context[0, center, 0, 0].item(), 1., places=6)
        self.assertAlmostEqual(context[0, center+81, 0, 0].item(), 4/9, places=6)
        negative = (refinement.offsets < 0).any(1)
        self.assertFalse(context[0, :81, 0, 0][negative].count_nonzero())
        self.assertFalse(context[0, 81:, 0, 0][negative].count_nonzero())
        sector.zero_()
        self.assertFalse(refinement.deformed_patch_context(features, features, nodes, coarse, sector).count_nonzero())

    def test_deformed_patch_zero_start_two_steps_and_checkpoint_gradient(self):
        torch.manual_seed(33)
        model = _AdjacentProposal()
        model.adjacent_projection = None
        model.nodes = control_coordinates(torch.zeros(2, 4, 4), 448)
        model.patch_projection = torch.nn.Conv2d(162, 128, 1, bias=False)
        torch.nn.init.zeros_(model.patch_projection.weight)
        video, sector = _TemporalSamplingProposal.video(), torch.ones(448, 448)
        baseline = model.forward_sequence(video, sector)["grids"].detach()
        model.cfg["refinement_matching"] = "deformed_patch"
        original, seen = model.refinement.deformed_patch_context, []

        def record(source, target, nodes, coarse, sector):
            seen.append(coarse.detach().clone())
            return original(source, target, nodes, coarse, sector)

        with patch.object(model.refinement, "deformed_patch_context", side_effect=record):
            candidate = model.forward_sequence(video, sector)["grids"]
        self.assertEqual(len(seen), 4)
        self.assertGreater((seen[1]-seen[0]).abs().max().item(), 0)
        torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)
        self.assertFalse(candidate[0].count_nonzero())
        initial_gradient = torch.autograd.grad(candidate.square().mean(), model.patch_projection.weight)[0]
        self.assertTrue(torch.isfinite(initial_gradient).all())
        self.assertGreater(initial_gradient.abs().sum().item(), 0)
        with torch.no_grad():
            model.patch_projection.weight.normal_(std=.01)
        output = model.forward_sequence(video, sector)["grids"]
        self.assertGreater((output.detach()-baseline).abs().max().item(), 0)
        parameters = list(model.parameters())
        expected_grad = torch.autograd.grad(output.square().mean(), parameters)
        model.cfg["activation_checkpointing"] = True
        rematerialized = model.forward_sequence(video, sector)["grids"]
        torch.testing.assert_close(rematerialized, output, rtol=0, atol=0)
        for actual, expected in zip(torch.autograd.grad(rematerialized.square().mean(), parameters), expected_grad):
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_adjacent_matching_coordinates_validity_and_detached_centers(self):
        torch.manual_seed(20)
        model = _AdjacentProposal()
        source = torch.randn(128, 56, 56)
        features = torch.stack([source, source.roll((-1, 2), (-2, -1)),
                                source.roll((-2, 4), (-2, -1))]).requires_grad_()
        grids = torch.tensor([[0., 0.], [8., -8.], [32., -16.]])[:, :, None, None]
        grids = grids.expand(-1, -1, *model.nodes.shape[:2]).clone().requires_grad_()
        sector = torch.ones(1, 1, 448, 448)
        context = model.adjacent_matching_context(features, grids, 1, sector)
        self.assertEqual(context.shape, (1, 324, 5, 5))
        for start in (0, 162):
            peak = model.refinement.offsets[context[:, start:start+81].argmax(1)]
            torch.testing.assert_close(peak, peak.new_tensor([8., 0.]).expand_as(peak), rtol=0, atol=0)
            self.assertTrue(context[:, start+81:start+162].bool().all())
        coordinate_grad, feature_grad = torch.autograd.grad(context.square().mean(), (grids, features), allow_unused=True)
        self.assertIsNone(coordinate_grad)
        self.assertTrue(torch.isfinite(feature_grad).all())
        self.assertTrue((feature_grad.abs().flatten(1).sum(1) > 0).all())
        self.assertFalse(model.adjacent_matching_context(features, grids, 0, sector)[:, :162].count_nonzero())
        self.assertFalse(model.adjacent_matching_context(features, grids, 2, sector)[:, 162:].count_nonzero())
        outside = grids.detach().clone()
        outside[0, :, 0, 0] = -1000
        outside[1, :, -1, -1] = 1000
        invalid = model.adjacent_matching_context(features, outside, 1, sector)
        self.assertFalse(invalid[:, :162, 0, 0].count_nonzero())
        self.assertFalse(invalid[:, :, -1, -1].count_nonzero())
        sector.zero_()
        self.assertFalse(model.adjacent_matching_context(features, grids, 1, sector).count_nonzero())

    def test_adjacent_sequence_zero_start_synchronous_updates_and_checkpoint_gradient(self):
        torch.manual_seed(21)
        model = _AdjacentProposal()
        video = _TemporalSamplingProposal.video()
        sector = torch.ones(448, 448)
        baseline = model.forward_sequence(video, sector)["grids"].detach()
        model.cfg["refinement_context"] = "ed_adjacent"
        seen = []
        original = model.adjacent_matching_context

        def record(features, first_grids, frame, sector):
            seen.append((frame, first_grids.detach().clone()))
            return original(features, first_grids, frame, sector)

        with patch.object(model, "adjacent_matching_context", side_effect=record):
            candidate = model.forward_sequence(video, sector)["grids"]
        torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)
        self.assertEqual(candidate.shape, (3, 2, 5, 5))
        self.assertFalse(candidate[0].count_nonzero())
        self.assertEqual([frame for frame, _ in seen], [1, 2])
        torch.testing.assert_close(seen[0][1], seen[1][1], rtol=0, atol=0)
        initial_grad = torch.autograd.grad(candidate.square().mean(), model.adjacent_projection.weight)[0]
        self.assertTrue(torch.isfinite(initial_grad).all())
        self.assertGreater(initial_grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.adjacent_projection.weight.normal_(std=.01)
        output = model.forward_sequence(video, sector)["grids"]
        self.assertGreater((output.detach()-baseline).abs().max().item(), 0)
        parameters = list(model.parameters())
        expected_grad = torch.autograd.grad(output.square().mean(), parameters)
        model.cfg["activation_checkpointing"] = True
        rematerialized = model.forward_sequence(video, sector)["grids"]
        torch.testing.assert_close(rematerialized, output, rtol=0, atol=0)
        gradients = torch.autograd.grad(rematerialized.square().mean(), parameters)
        for actual, expected in zip(gradients, expected_grad):
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(gradients[-1].abs().sum().item(), 0)

    def test_fine_residual_preserves_initial_predictions_and_receives_gradient(self):
        torch.manual_seed(17)
        model = _LocalRefinementProposal()
        model.refinement_steps = 2
        with torch.no_grad():
            model.refinement.decoder[-1].weight.normal_(std=.005)
        model.fine_projection = torch.nn.Conv2d(64, 128, 1, bias=False)
        torch.nn.init.zeros_(model.fine_projection.weight)
        source, target = torch.randn(2, 1, 128, 56, 56)
        source_fine, target_fine = torch.randn(2, 1, 64, 112, 112)
        descriptors = torch.nn.functional.normalize(torch.randn(1, 1024, 4), dim=-1)
        sector = torch.ones(1, 1, 448, 448)
        baseline = model.decode((descriptors, source), (descriptors, target), sector)
        calls = []
        hook = model.refinement.register_forward_pre_hook(lambda _, args: calls.append(len(args)))
        candidate = model.decode((descriptors, source, model.fine_projection(source_fine)),
                                 (descriptors, target, model.fine_projection(target_fine)), sector)
        hook.remove()
        self.assertEqual(calls, [5, 7])
        torch.testing.assert_close(candidate, baseline, atol=0, rtol=0)
        gradient = torch.autograd.grad(candidate.square().mean(), model.fine_projection.weight)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_fine_matching_uses_stride4_physical_coordinates(self):
        torch.manual_seed(18)
        model = _LocalRefinementProposal()
        coarse = torch.zeros(1, 128, 56, 56)
        source = torch.randn(1, 128, 112, 112)
        target = source.roll((-1, 3), dims=(-2, -1))
        displacement = torch.zeros(1, 2, *model.nodes.shape[:2])
        correlation, valid, *_ = model.refinement.matching_volume(
            coarse, coarse, model.nodes, displacement, torch.ones(1, 1, 448, 448), source, target)
        predicted = model.refinement.offsets[correlation.argmax(1)]
        torch.testing.assert_close(predicted, predicted.new_tensor([12., -4.]).expand_as(predicted), atol=0, rtol=0)
        self.assertTrue(valid.all())

    def test_second_refinement_matches_at_updated_position(self):
        torch.manual_seed(12)
        model = _LocalRefinementProposal()

        class PeakDecoder(torch.nn.Module):
            def forward(self, value):
                offsets = model.refinement.offsets[value[:, :81].argmax(1)].permute(0, 3, 1, 2)
                return 16*torch.atanh((offsets/16).clamp(-.9999, .9999))

        model.refinement.decoder = PeakDecoder()
        model.refinement_steps = 2
        source = torch.randn(1, 128, 56, 56)
        target = source.roll((-1, 3), dims=(-2, -1))
        descriptors = torch.nn.functional.normalize(torch.randn(1, 1024, 4), dim=-1)
        centers = []
        hook = model.refinement.register_forward_pre_hook(lambda _, args: centers.append(args[3].detach().clone()))
        with patch.object(model.refinement, "matching_volume", wraps=model.refinement.matching_volume) as matching:
            output = model.decode((descriptors, source), (descriptors, target), torch.ones(1, 1, 448, 448))
            self.assertEqual(matching.call_count, 2)
        hook.remove()
        self.assertEqual(len(centers), 2)
        truth = output.new_tensor([24., -8.])[None, :, None, None].expand_as(output)
        torch.testing.assert_close(output, truth, atol=.002, rtol=0)
        torch.testing.assert_close(centers[1], truth, atol=.002, rtol=0)
        self.assertGreater((centers[1]-centers[0]).abs().mean().item(), 1)
        # 对照仍执行两次更新，但第二次读到的局部证据与第一次逐值一致。
        model.cfg["refinement_resampling"] = "initial"
        inputs = []
        hook = model.refinement.decoder.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))
        with patch.object(model.refinement, "matching_volume", wraps=model.refinement.matching_volume) as matching:
            stages = model.decode((descriptors, source), (descriptors, target),
                                  torch.ones(1, 1, 448, 448), return_stages=True)
            self.assertEqual(matching.call_count, 1)
        hook.remove()
        self.assertEqual(len(inputs), 2)
        torch.testing.assert_close(inputs[0][:, :418], inputs[1][:, :418], atol=0, rtol=0)
        self.assertGreater((inputs[0][:, 418:420]-inputs[1][:, 418:420]).abs().sum().item(), 0)
        torch.testing.assert_close(stages[1], truth, atol=.002, rtol=0)
        overshoot = truth+truth.new_tensor([16., -8.])[None, :, None, None]
        torch.testing.assert_close(stages[2], overshoot, atol=.004, rtol=0)

    def test_repeated_refinement_shares_parameters_and_preserves_gradients(self):
        torch.manual_seed(15)
        model = _LocalRefinementProposal()
        with torch.no_grad():
            model.refinement.decoder[-1].weight.normal_(std=.005)
        source = torch.randn(1, 128, 56, 56, requires_grad=True)
        target = torch.randn(1, 128, 56, 56, requires_grad=True)
        descriptors = torch.nn.functional.normalize(torch.randn(1, 1024, 4), dim=-1)
        names = set(model.state_dict())
        parameters = [*model.parameters(), source, target]
        for steps, resampling in ((1, "updated"), (2, "updated"), (2, "initial")):
            model.refinement_steps = steps
            model.cfg["refinement_resampling"] = resampling
            output = model.decode((descriptors, source), (descriptors, target), torch.ones(1, 1, 448, 448))
            gradients = torch.autograd.grad(output.square().mean(), parameters)
            stages = model.decode((descriptors, source), (descriptors, target),
                                  torch.ones(1, 1, 448, 448), return_stages=True)
            self.assertEqual(len(stages), steps+1)
            torch.testing.assert_close(stages[-1], output, atol=0, rtol=0)
            stage_gradients = torch.autograd.grad(stages[-1].square().mean(), parameters)
            for actual, expected in zip(stage_gradients, gradients):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(set(model.state_dict()), names)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            for gradient in (gradients[0], gradients[-2], gradients[-1]):
                self.assertGreater(gradient.abs().sum().item(), 0)

    def test_temporal_trajectory_sampling_aligns_translated_features(self):
        model = _TemporalSamplingProposal().eval()
        video = model.video()
        default = model.forward_sequence(video, return_components=True)
        model.cfg["temporal_sampling"] = "fixed"
        fixed = model.forward_sequence(video, return_components=True)
        torch.testing.assert_close(default["temporal_inputs"], fixed["temporal_inputs"], atol=0, rtol=0)
        model.cfg["temporal_sampling"] = "trajectory"
        aligned = model.forward_sequence(video, return_components=True)
        # 排除 roll 的接缝；沿已知位移取样应恢复相同 ED 材料点的特征。
        local = aligned["temporal_inputs"][:, :128, 2:-2, 2:-2]
        torch.testing.assert_close(local[1:], local[:1].expand_as(local[1:]), atol=2e-6, rtol=0)
        fixed_local = fixed["temporal_inputs"][:, :128, 2:-2, 2:-2]
        self.assertGreater((fixed_local[1:]-fixed_local[:1]).abs().mean().item(), .01)
        torch.testing.assert_close(aligned["temporal_inputs"][:, 128:], fixed["temporal_inputs"][:, 128:], atol=0, rtol=0)

    def test_temporal_sampling_detaches_coordinates_and_preserves_feature_gradient(self):
        model = _TemporalSamplingProposal()
        model.cfg["temporal_sampling"] = "trajectory"
        result = model.forward_sequence(model.video(), return_components=True)
        objective = result["temporal_inputs"][:, :128, 2:-2, 2:-2].square().mean()
        coordinate_gradient, feature_gradient = torch.autograd.grad(objective,
            (model.shifts, model.local_features), retain_graph=True, allow_unused=True)
        self.assertTrue(coordinate_gradient is None or coordinate_gradient.count_nonzero() == 0)
        self.assertTrue(torch.isfinite(feature_gradient).all())
        self.assertGreater(feature_gradient.abs().sum().item(), 0)
        # grids/447 是既有时序输入，其梯度路径应继续保留。
        direct_grid_gradient = torch.autograd.grad(result["temporal_inputs"][:, 128:130].sum(), model.shifts)[0]
        self.assertTrue(torch.isfinite(direct_grid_gradient).all())
        self.assertGreater(direct_grid_gradient[1:].abs().sum().item(), 0)

    def test_temporal_sampling_zero_residual_keeps_pairwise_initialization(self):
        model = _TemporalSamplingProposal()
        video = model.video()
        timestamps = torch.tensor([0., .03, .08])
        parameters = set(model.trainable_state())
        for sampling in ("fixed", "trajectory"):
            model.cfg["temporal_sampling"] = sampling
            result = model.forward_sequence(video, timestamps=timestamps, encode_chunk_size=2, return_components=True)
            self.assertEqual(result["grids"].shape, (len(video), 2, 29, 29))
            self.assertEqual(result["temporal_inputs"].shape, (len(video), 132, 29, 29))
            torch.testing.assert_close(result["grids"], result["pairwise_grids"], atol=0, rtol=0)
            self.assertFalse(result["temporal_residual"].count_nonzero())
            self.assertFalse(result["grids"][0].count_nonzero())
            self.assertEqual(set(model.trainable_state()), parameters)

    def test_temporal_gradient_probe_matches_normalized_pairwise_auxiliary(self):
        from types import SimpleNamespace
        from maskecho.diagnose_motion import temporal_gradient_probe
        rng = np.random.default_rng(8)
        masks = np.zeros((3, 1, 32, 32), bool)
        masks[:, :, 5:27, 10:17] = True
        masks[1:] = np.roll(masks[1:], 2, axis=-1)
        sample = dict(id="gradient", exam_id="exam", images=rng.integers(0, 256, (4, 1, 32, 32), dtype=np.uint8),
            masks=masks, mask_frame_indices=np.array([0, 1, 3]), sector_mask=np.ones((32, 32), bool))
        head = torch.nn.Conv2d(132, 2, 1)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        inputs = torch.as_tensor(rng.normal(size=(4, 132, 5, 5)), dtype=torch.float32)
        grid = torch.zeros(4, 2, 5, 5)
        components = dict(grids=grid, pairwise_grids=grid, temporal_inputs=inputs, temporal_residual=grid)
        cfg = dict(loss=dict(boundary=.01, bending=.001, outside=.01))
        ordinary = temporal_gradient_probe(SimpleNamespace(temporal=head), components, sample, cfg, torch.device("cpu"))
        auxiliary = temporal_gradient_probe(SimpleNamespace(temporal=head), components, sample,
            dict(cfg, pairwise_auxiliary_weight=1.), torch.device("cpu"))
        self.assertAlmostEqual(auxiliary["weighted_objective"], ordinary["weighted_objective"], places=6)
        self.assertAlmostEqual(auxiliary["direct_grid_gradient_l2"], ordinary["direct_grid_gradient_l2"], places=6)
        self.assertAlmostEqual(auxiliary["temporal_parameter_gradient_l2"], .5*ordinary["temporal_parameter_gradient_l2"], places=6)
        self.assertTrue(ordinary["finite"] and auxiliary["finite"])

    def test_temporal_interventions_restore_frame_order_and_query_identity(self):
        from maskecho.diagnose_motion import temporal_interventions
        class FramewiseHead(torch.nn.Module):
            def forward(self, values):
                return values[:, :2]
        inputs = torch.arange(6, dtype=torch.float32)[:, None, None, None].expand(-1, 132, 3, 3)
        pairwise = torch.randn(6, 2, 3, 3)
        pairwise[0] = 0
        residual = inputs[:, :2].clone()
        residual[0] = 0
        components = dict(grids=pairwise+residual, pairwise_grids=pairwise,
                          temporal_inputs=inputs, temporal_residual=residual)
        outputs = temporal_interventions(FramewiseHead(), components, "fixed-video")
        torch.testing.assert_close(outputs["p1_without_temporal"], pairwise)
        torch.testing.assert_close(outputs["p1_temporal_025"], pairwise+.25*residual)
        torch.testing.assert_close(outputs["p1_temporal_reversed"], outputs["p1"])
        torch.testing.assert_close(outputs["p1_temporal_shuffled"], outputs["p1"])
        self.assertTrue(all(value[0].count_nonzero() == 0 for value in outputs.values()))

    def test_geometry_architecture_reload_and_grayscale_normalization(self):
        images = torch.linspace(0, 1, 64*64).reshape(1, 1, 64, 64)
        sector = torch.ones_like(images, dtype=torch.bool)
        sector[:, :, :8] = False
        configs = [dict(channels=[8, 16, 32, 64, 128]),
                   dict(architecture="smp_unet_resnet34", encoder_checkpoint="does-not-exist.pth")]
        with tempfile.TemporaryDirectory() as directory:
            for cfg in configs:
                model = GeometryPredictor.from_config(cfg).eval()
                if cfg.get("architecture") == "smp_unet_resnet34":
                    seen = []
                    hook = model.network.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].detach()))
                with torch.no_grad():
                    expected = model(images)
                self.assertEqual(expected.shape, images.shape)
                if cfg.get("architecture") == "smp_unet_resnet34":
                    hook.remove()
                    normalized = (images.expand(-1, 3, -1, -1)-model.input_mean)/model.input_std
                    torch.testing.assert_close(seen[0], normalized, rtol=0, atol=0)
                path = Path(directory)/"geometry.pt"
                torch.save(dict(config=cfg, model=model.state_dict()), path)
                restored = GeometryPredictor.from_checkpoint(path)
                self.assertFalse(restored.training)
                self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
                with torch.no_grad():
                    torch.testing.assert_close(restored(images), expected, rtol=0, atol=0)
                prediction = restored.predict(images, sector)
                self.assertTrue(torch.equal(prediction["sector"], sector))
                self.assertEqual(prediction["probability"][~sector].count_nonzero(), 0)
                self.assertFalse(prediction["mask"][~sector].any())
        with self.assertRaises(ValueError):
            GeometryPredictor(architecture="unknown")

    def test_safeguard_backtracks_new_folds_and_rejects_increasing_residual(self):
        size = 32
        distance = torch.arange(size, dtype=torch.float64)[None].expand(size, -1)-23.5
        boundary = torch.tensor([[15.5, 10.], [15.5, 20.]], dtype=torch.float64)
        initial = torch.zeros(2, 5, 5, dtype=torch.float64)
        sector = torch.ones(size, size, dtype=torch.bool)
        delta = torch.zeros_like(initial)
        delta[0, :, 2] = 16
        status = dict(iterations=1, relative_residual=0., converged=True, status="converged")
        corrector = GeometryCorrector(gn_steps=1, step_safeguard=True, max_update_px=100)
        with patch("maskecho.correction.conjugate_gradient", return_value=(delta, status.copy())):
            result = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(result.steps[0]["step_scale"], .25)
        self.assertGreater(result.steps[0]["trials"][1]["new_fold_pixels"], 0)
        self.assertTrue((jacobian_determinant(result.corrected, size) > 0).all())
        wrong = torch.zeros_like(initial)
        wrong[0] = -1
        with patch("maskecho.correction.conjugate_gradient", return_value=(wrong, status.copy())):
            rejected = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(rejected.steps[0]["update_status"], "rejected")
        torch.testing.assert_close(rejected.corrected, initial)
        with self.assertRaises(ValueError):
            corrector(initial, boundary, distance)

    def test_safeguard_preserves_initial_grid_gradient(self):
        dtype = torch.float64
        size = 64
        distance = torch.arange(size, dtype=dtype)[None].expand(size, -1)-31.25
        boundary = torch.stack((torch.full((25,), 31.25, dtype=dtype), torch.linspace(9.3, 53.7, 25)), dim=1)
        base = torch.zeros(2, 9, 9, dtype=dtype)
        base[0], base[1] = 1.3, .7
        sector = torch.ones(size, size, dtype=torch.bool)
        corrector = GeometryCorrector(gn_steps=1, cg_steps=128, cg_rtol=1e-6, step_safeguard=True)
        initial = base.clone().requires_grad_(True)
        generator = torch.Generator().manual_seed(7)
        probe = torch.randn(base.shape, generator=generator, dtype=dtype)
        direction = torch.randn(base.shape, generator=generator, dtype=dtype)
        direction /= direction.norm()
        result = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(result.steps[0]["step_scale"], 1.)
        automatic = (torch.autograd.grad((result.corrected*probe).mean(), initial)[0]*direction).sum()
        epsilon = 1e-4
        plus = corrector(base+epsilon*direction, boundary, distance, sector=sector).corrected
        minus = corrector(base-epsilon*direction, boundary, distance, sector=sector).corrected
        finite = ((plus-minus)*probe).mean()/(2*epsilon)
        torch.testing.assert_close(automatic, finite, atol=2e-6, rtol=0)

    def test_cg_matches_dense_regularized_system(self):
        from maskecho.correction import bilinear_sample
        dtype = torch.float64
        y, x = torch.meshgrid(torch.arange(64, dtype=dtype), torch.arange(64, dtype=dtype), indexing="ij")
        sdf = ((x-31.2).square()+(y-32.1).square()).sqrt()-20.2
        a = torch.linspace(.07, 6.2, 70, dtype=dtype)
        points = torch.stack((31.2+20.2*a.cos(), 32.1+20.2*a.sin()), dim=1)
        base = torch.zeros(2, 9, 9, dtype=dtype)
        base[0], base[1] = 1.2, -.7
        def residual(c):
            return bilinear_sample(sdf[None], track_points(c, points, 64))[:, 0]
        jacobian = torch.autograd.functional.jacobian(residual, base).reshape(len(points), -1)
        identity = torch.eye(base.numel(), dtype=dtype).reshape(-1, *base.shape)
        differences = torch.cat(((identity[:, :, :, 1:]-identity[:, :, :, :-1]).flatten(1),
                                 (identity[:, :, 1:, :]-identity[:, :, :-1, :]).flatten(1)), dim=1).T
        system = jacobian.T@jacobian/len(points) + .1*(differences.T@differences)/len(differences)
        system += .01*torch.eye(base.numel(), dtype=dtype)/base.numel()
        exact = torch.linalg.solve(system, -jacobian.T@residual(base)/len(points)).reshape_as(base)
        result = GeometryCorrector(gn_steps=1, cg_steps=512, cg_rtol=1e-6, max_update_px=100)(base, points, sdf)
        relative = (result.corrected-base-exact).norm()/exact.norm()
        self.assertLess(relative.item(), 1e-4)
        self.assertTrue(result.steps[0]["converged"])

    def test_identity_and_affine_at_arbitrary_queries(self):
        grid = torch.zeros(2, 29, 29, dtype=torch.float64)
        points = torch.tensor([[0., 0.], [447., 447.], [29.2, 182.7], [229.3, 56.8]], dtype=torch.float64)
        torch.testing.assert_close(track_points(grid, points), points)
        nodes = control_coordinates(grid, 448)
        matrix = torch.tensor([[.8, .13], [-.03, 1.1]], dtype=torch.float64)
        shift = torch.tensor([7.4, -3.2], dtype=torch.float64)
        grid = (nodes @ matrix.T + shift - nodes).permute(2, 0, 1)
        torch.testing.assert_close(track_points(grid, points), points @ matrix.T + shift, atol=1e-12, rtol=1e-12)

    def test_zero_residual_and_tangential_motion_are_unchanged(self):
        size = 64
        _, x = torch.meshgrid(torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64), indexing="ij")
        distance = x-31.25
        boundary = torch.stack((torch.full((18,), 31.25, dtype=torch.float64), torch.linspace(8, 52, 18)), dim=1)
        grid = torch.zeros(2, 9, 9, dtype=torch.float64)
        grid[1] = 4.7
        result = GeometryCorrector()(grid, boundary, distance)
        torch.testing.assert_close(result.corrected, grid, atol=1e-12, rtol=0)
        self.assertTrue(all(s["status"] == "zero_rhs" for s in result.steps))

    def test_normal_error_and_initial_grid_gradient(self):
        size = 64
        _, x = torch.meshgrid(torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64), indexing="ij")
        distance = x-31.25
        boundary = torch.stack((torch.full((25,), 31.25, dtype=torch.float64), torch.linspace(9.3, 53.7, 25)), dim=1)
        base = torch.zeros(2, 9, 9, dtype=torch.float64)
        base[0] = 1.3
        base[1] = .7
        corrector = GeometryCorrector()
        initial = base.clone().requires_grad_(True)
        result = corrector(initial, boundary, distance)
        self.assertLess(result.residual_after.abs().mean().item(), .02)
        predicted = track_points(result.corrected, boundary, size)
        expected = boundary + boundary.new_tensor([0., .7])
        self.assertLess(torch.linalg.vector_norm(predicted-expected, dim=-1).mean().item(), .02)
        torch.testing.assert_close(result.corrected[1], base[1], atol=1e-12, rtol=0)
        generator = torch.Generator().manual_seed(7)
        probe = torch.randn(base.shape, generator=generator, dtype=base.dtype)
        direction = torch.randn(base.shape, generator=generator, dtype=base.dtype)
        direction /= torch.linalg.vector_norm(direction)
        value = (result.corrected*probe).mean()
        automatic = (torch.autograd.grad(value, initial)[0]*direction).sum().item()
        epsilon = 1e-5
        def objective(c):
            return (corrector(c, boundary, distance).corrected*probe).mean().item()
        finite = (objective(base+epsilon*direction)-objective(base-epsilon*direction))/(2*epsilon)
        self.assertAlmostEqual(automatic, finite, delta=2e-5)

    def test_invalid_boundary_and_outside_queries_are_not_used(self):
        distance = torch.arange(64, dtype=torch.float64)[None].expand(64, -1)-31
        boundary = torch.tensor([[31., 20.], [32., 40.], [-1., 5.]], dtype=torch.float64)
        grid = torch.zeros(2, 9, 9, dtype=torch.float64)
        result = GeometryCorrector()(grid, boundary, distance, torch.tensor([True, False, True]))
        self.assertEqual(result.valid_before.tolist(), [True, False, False])
        torch.testing.assert_close(result.corrected, grid)
        empty = GeometryCorrector()(grid, boundary, distance, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(empty.steps[0]["status"], "no_valid_boundary")

    def test_curved_distance_gradient_with_default_solver(self):
        dtype = torch.float64
        y, x = torch.meshgrid(torch.arange(80, dtype=dtype), torch.arange(80, dtype=dtype), indexing="ij")
        distance = ((x-39.3).square()+(y-40.4).square()).sqrt()-21.7
        angle = torch.linspace(.1, 6.1, 48, dtype=dtype)
        boundary = torch.stack((39.3+21.7*angle.cos(), 40.4+21.7*angle.sin()), dim=-1)
        generator = torch.Generator().manual_seed(20)
        base = torch.randn((2, 7, 7), dtype=dtype, generator=generator)*.2
        probe = torch.randn(base.shape, dtype=dtype, generator=generator)
        direction = torch.randn(base.shape, dtype=dtype, generator=generator)
        direction /= direction.norm()
        corrector = GeometryCorrector()
        initial = base.clone().requires_grad_(True)
        value = (corrector(initial, boundary, distance).corrected*probe).mean()
        automatic = (torch.autograd.grad(value, initial)[0]*direction).sum().item()
        # 步长需高于有限迭代求解的舍入噪声，同时远小于一个像素。
        for epsilon in (1e-3, 1e-4):
            plus = corrector(base+epsilon*direction, boundary, distance).corrected
            minus = corrector(base-epsilon*direction, boundary, distance).corrected
            finite = (((plus-minus)*probe).mean()/(2*epsilon)).item()
            self.assertAlmostEqual(automatic, finite, delta=1e-6)

    def test_subpixel_boundary_and_physical_units(self):
        mask = np.zeros((64, 64), bool)
        mask[12:50, 14:45] = True
        geo = mask_geometry(mask, np.ones_like(mask))
        self.assertEqual(len(geo["boundary"]), 512)
        self.assertTrue(np.any(geo["boundary"] % 1 != 0))
        shifted = np.roll(mask, 2, axis=1)
        one = boundary_metrics_mm(shifted, mask, np.eye(3))
        scale = np.diag([.25, .25, 1.])
        scaled = boundary_metrics_mm(shifted, mask, scale)
        self.assertAlmostEqual(scaled["assd_mm"], one["assd_mm"]*.25)
        self.assertIsNone(boundary_metrics_mm(np.zeros_like(mask), mask, scale)["assd_mm"])

    def test_sector_loss_and_exam_weighting(self):
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, 2:4, 2:4] = 1
        sector = torch.zeros_like(mask)
        sector[:, :, :6, :6] = 1
        logits = torch.randn_like(mask)
        a = segmentation_loss(logits, mask, sector)[0]
        b = segmentation_loss(logits + (1-sector)*100, mask, sector)[0]
        torch.testing.assert_close(a, b)
        rows = [dict(id="a", exam_id="X", dice=1.), dict(id="b", exam_id="X", dice=0.),
                dict(id="c", exam_id="Y", dice=0.)]
        self.assertEqual(aggregate(rows, "dice"), .25)

    def test_segmentation_reads_only_three_fixed_frames(self):
        sample = dict(id="v", exam_id="e", images=np.arange(6, dtype=np.uint8)[:, None, None, None],
            mask_frame_indices=np.array([0, 2, 5]), masks=np.ones((3, 1, 1, 1), bool),
            sector_mask=np.ones((1, 1), bool), raw_frame_indices=np.arange(6)+10,
            timestamps=np.arange(6)/10, pixel_to_mm=np.eye(3))
        with patch("maskecho.segmentation.ThreeMaskDataset", return_value=[sample]) as reader:
            ds = LabeledFrames("unused", "train")
        reader.assert_called_once_with("unused", "train")
        self.assertEqual([int(ds[i]["image"]) for i in range(len(ds))], [0, 2, 5])
        with self.assertRaises(ValueError):
            LabeledFrames("unused", "test")


if __name__ == "__main__":
    unittest.main()
