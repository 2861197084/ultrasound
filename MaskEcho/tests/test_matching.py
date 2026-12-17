"""局部特征、可靠性聚合、细化与时序取样。"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from maskecho.geometry.grid import (
    combine_directions,
    control_coordinates,
)
from maskecho.models.matching import MotionProposal
from maskecho.models.refinement import (
    LocalRefinement,
    ReliabilityAggregation,
)
from maskecho.models.temporal import BidirectionalTemporalHead, PatchCorrelationHead

torch.set_num_threads(2)


class _TemporalSamplingProposal(MotionProposal):
    """已知平移的可导特征与位移；不加载 DINO，仍走真实整序列和时序头路径。"""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.cfg = dict(activation_checkpointing=False)
        self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
        shifts = torch.tensor([[0.0, 0.0], [8.0, -8.0], [16.0, 8.0]])
        self.shifts = torch.nn.Parameter(shifts)
        y, x = torch.meshgrid(torch.arange(56), torch.arange(56), indexing="ij")
        source = (x + 2 * y)[None] / 55 + torch.arange(128)[:, None, None] / 128
        self.local_features = torch.nn.Parameter(
            torch.stack([source.roll((int(dy / 8), int(dx / 8)), dims=(-2, -1)) for dx, dy in shifts])
        )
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
        self.cfg = dict(correlation_temperature=0.07)
        self.refinement_steps = 1
        coordinates = torch.arange(8, 41, 8).float() * 8
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("nodes", torch.stack((xx, yy), dim=-1))

        class Projection(torch.nn.Module):
            def forward(self, value):
                return value.new_zeros(len(value), 128, 32, 32)

        class Coarse(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.displacement = torch.nn.Parameter(torch.tensor([8.0, 0.0]))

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
            self.refinement.decoder[-1].weight.normal_(std=0.005)

    def encode(self, images):
        indices = images[:, 0, 0, 0].long()
        return self.descriptors[indices], self.local_features[indices]


class MatchingTests(unittest.TestCase):
    def test_bidirectional_rebases_affine_motion_and_does_not_close_the_cycle(self):
        origin = control_coordinates(torch.empty(7, 7), 97).movedim(-1, 0)
        factors = torch.tensor([1.0, 0.95, 0.9])[:, None, None, None]
        direct = (factors - 1) * (origin - 48)
        reverse = (factors.flip(0) / factors[-1:] - 1) * (origin - 48)
        # 有意把正向位移减半。逆向位移变换到首帧后应仍为未缩小的正解。
        actual = combine_directions(0.5 * direct, reverse, 97)
        torch.testing.assert_close(actual, 0.75 * direct, atol=1e-5, rtol=0)
        self.assertFalse(actual[0].any())
        self.assertGreater(actual[-1].abs().max(), 0)
        missing = combine_directions(direct, reverse, 97, torch.zeros(97, 97))
        torch.testing.assert_close(missing, direct)

    def test_bidirectional_reuses_encodings_and_does_not_change_forward_motion(self):
        model = _TemporalSamplingProposal().eval()
        model.cfg.update(motion_fit=dict(mode="texture", anchor=0.001, temporal=0.25, spatial=0.08))
        video = model.video()
        times = torch.tensor([0.0, 0.1, 0.4])
        forward = model.forward_sequence(video, timestamps=times)
        model.cfg["motion_bidirectional"] = True
        with patch.object(model, "encode", wraps=model.encode) as encoder:
            result = model.forward_sequence(video, timestamps=times, return_components=True)
        self.assertEqual(encoder.call_count, len(video))
        torch.testing.assert_close(result["forward_grids"], forward["grids"], atol=0, rtol=0)
        self.assertFalse(result["grids"][0].any())
        self.assertTrue(result["grids"].isfinite().all())

    def test_texture_wall_support_is_predicted_from_first_image_alone(self):
        model = _TemporalSamplingProposal().eval()
        model.cfg.update(
            motion_fit=dict(mode="texture", anchor=0.0012, temporal=0.25, spatial=0.08),
            motion_wall_checkpoint="unit",
        )
        seen = []

        class Wall(torch.nn.Module):
            def predict(self, video, sector):
                seen.append(video)
                return dict(probability=sector.float())

        model.wall_model = Wall()
        video = model.video()
        outputs = model.forward_sequence(video, return_components=True)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], video[:1])
        self.assertFalse(outputs["grids"][0].any())
        self.assertTrue(torch.isfinite(outputs["grids"]).all())

    def test_frame_batch_shares_source_and_keeps_remainder_and_gradients(self):
        torch.manual_seed(41)
        model = _AdjacentProposal()
        model.cfg["activation_checkpointing"] = True
        video = _TemporalSamplingProposal.video()[[0, 1, 2, 1]]
        support = torch.ones(448, 448)
        support[:32] = 0
        parameters = [model.local_features, model.refinement.decoder[-1].weight]
        original = model.forward_sequence(video, support)["grids"]
        grads = torch.autograd.grad(original.square().mean(), parameters)
        model.cfg["train_frame_batch"] = 2
        batched = model.forward_sequence(video, support)["grids"]
        torch.testing.assert_close(batched, original, rtol=1e-5, atol=1e-5)
        for actual, expected in zip(torch.autograd.grad(batched.square().mean(), parameters), grads):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        model.eval()
        torch.testing.assert_close(model.forward_sequence(video, support)["grids"], original, atol=0, rtol=0)

    def test_patch_pyramid_remeasures_at_corrected_positions_and_shares_gradients(self):
        torch.manual_seed(12)
        head = PatchCorrelationHead(hidden_channels=8, pyramid=True)
        image = torch.rand(1, 448, 448)
        video = torch.stack([image, image.roll(12, dims=-1)])
        nodes = torch.tensor([[[200.0, 180.0]]])
        grids = torch.zeros(2, 2, 1, 1, requires_grad=True)
        scores = head.correlations(video, nodes, grids, None, scale=2)[1, :49, 0, 0]
        self.assertEqual(int(scores.argmax()), 3 * 7 + 6)
        # 固定输出每尺度四个像素，粗层先移 8 px，细层应在新中心右侧 4 px 看到峰。
        with torch.no_grad():
            head.output.bias[0] = 6 * torch.atanh(torch.tensor(4 / 6))
        residual, fine, centers = head.refine(video, nodes, grids, None, torch.zeros_like(grids))
        torch.testing.assert_close(centers[1, :, 0, 0], torch.tensor([8.0, 0.0]))
        self.assertFalse(centers[0].any())
        self.assertFalse(fine.requires_grad)
        self.assertEqual(int(fine[1, :49, 0, 0].argmax()), 3 * 7 + 5)
        self.assertEqual(float(fine[0, -6, 0, 0]), 0)
        torch.testing.assert_close(residual[1, :, 0, 0], torch.tensor([12.0, 0.0]))
        gradient = torch.autograd.grad(residual[1, 0].sum(), head.output.bias)[0]
        torch.testing.assert_close(gradient, torch.tensor([3 * (1 - (4 / 6) ** 2), 0.0]))

    def test_patch_smoothing_preserves_translation_and_respects_missing_support(self):
        delta = torch.full((2, 2, 3, 3), 3.0)
        support = torch.ones_like(delta[:, :1], dtype=torch.bool)
        support[0, :, 0, 0] = False
        support[1] = False
        delta[0, :, 0, 0] = -6
        smooth = PatchCorrelationHead.smooth_residual(delta, support)
        torch.testing.assert_close(smooth, delta * support)
        delta[0, :, 1, 1] = 6
        smooth = PatchCorrelationHead.smooth_residual(delta, support)
        self.assertTrue(3 < smooth[0, 0, 1, 1] < 6)
        self.assertFalse(smooth[1].any())
        self.assertFalse(smooth[0, :, 0, 0].any())

    def test_patch_pyramid_masks_coarse_filter_and_keeps_initial_identity(self):
        head = PatchCorrelationHead(hidden_channels=8, pyramid=True, smoothing=True)
        nodes = torch.tensor([[[70.0, 80.0], [150.0, 160.0]]])
        grids = torch.zeros(2, 2, 1, 2)
        video = torch.rand(2, 1, 448, 448)
        sector = torch.ones(448, 448)
        sector[81, 71] = 0
        coarse = head.correlations(video, nodes, grids, sector, scale=2)
        self.assertFalse(coarse[..., 0].any())
        self.assertTrue(coarse[..., 1].any())
        self.assertFalse(head.refine(video, nodes, grids, sector, grids)[0].any())
        with torch.no_grad():
            head.output.bias.fill_(100)
        delta, _, _ = head.refine(video, nodes, grids, sector, grids)
        self.assertTrue((delta.abs() <= 18).all())
        self.assertGreater(float(delta[1, 0, 0, 1].detach()), 6)
        self.assertFalse(head.refine(video.fill_(0.5), nodes, grids, sector, grids)[0].any())

    def test_patch_correlations_follow_known_motion_and_mask_missing_neighbors(self):
        torch.manual_seed(4)
        head = PatchCorrelationHead(hidden_channels=8)
        image = torch.rand(1, 448, 448)
        video = torch.stack([image.roll((-2 * i, 4 * i), dims=(-2, -1)) for i in range(6)])
        nodes = torch.tensor([[[100.0, 80.0], [200.0, 170.0]]])
        grids = torch.zeros(6, 2, 1, 2)
        costs = head.correlations(video, nodes, grids, None).reshape(6, 2, 3, 49, 2)
        scores, valid = costs[:, 0], costs[:, 1]
        self.assertFalse(valid[0, 1].any())
        self.assertFalse(valid[-1, 2].any())
        # 查上一帧到当前帧的 (+4, -2) 和下一帧到当前帧的 (-4, +2)。
        self.assertTrue((scores[1:, 1].argmax(1) == 2 * 7 + 5).all())
        self.assertTrue((scores[:-1, 2].argmax(1) == 4 * 7 + 1).all())
        grids[:] = torch.arange(6)[:, None, None, None] * torch.tensor([4, -2])[None, :, None, None]
        aligned = head.correlations(video, nodes, grids, None).reshape(6, 2, 3, 49, 2)
        torch.testing.assert_close(aligned[:, 0, 0, 24], torch.ones(6, 2))
        self.assertTrue((aligned[:, 0, 0].argmax(1) == 24).all())

    def test_patch_head_cannot_move_nodes_without_image_support(self):
        head = PatchCorrelationHead(hidden_channels=8)
        with torch.no_grad():
            head.output.bias.fill_(20)
        nodes = torch.tensor([[[0.0, 0.0], [90.0, 90.0], [200.0, 150.0]]])
        grids = torch.zeros(2, 2, 1, 3)
        video = torch.rand(2, 1, 448, 448)
        sector = torch.ones(448, 448)
        sector[90, 90] = 0
        delta = head(head.inputs(video, nodes, grids, sector, grids))
        self.assertFalse(delta[..., :2].any())
        self.assertTrue((delta[..., 2] > 0).all())
        self.assertTrue((delta.abs() <= 6).all())
        video.fill_(0.5)
        self.assertFalse(head(head.inputs(video, nodes, grids, sector, grids)).any())

    def test_patch_branch_starts_at_pairwise_prediction_and_learns_without_moving_query(self):
        model = _TemporalSamplingProposal()
        model.temporal = PatchCorrelationHead(hidden_channels=8)
        model.cfg["temporal_sampling"] = "trajectory"
        video = torch.rand(3, 1, 448, 448)
        video[:, 0, 0, 0] = torch.arange(3)
        outputs = model.forward_sequence(video, return_components=True)
        torch.testing.assert_close(outputs["grids"], outputs["pairwise_grids"], rtol=0, atol=0)
        self.assertFalse(outputs["temporal_inputs"].requires_grad)
        gradients = torch.autograd.grad(
            outputs["grids"].square().mean(), (model.shifts, model.temporal.output.weight)
        )
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        with torch.no_grad():
            model.temporal.output.bias.fill_(1)
        updated = model.forward_sequence(video, return_components=True)
        self.assertFalse(updated["grids"][0].any())
        self.assertGreater(updated["temporal_residual"][1:].abs().max().item(), 0)

    def test_aggregation_preserves_shared_initialization_and_learns_all_projections(self):
        torch.manual_seed(0)
        original = LocalRefinement("moments")
        torch.manual_seed(0)
        model = LocalRefinement("moments", "reliability_attention")
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.aggregation.parameters()), 16384)
        with torch.no_grad():
            original.decoder[-1].weight.normal_(std=0.01)
        model.load_state_dict(original.state_dict(), strict=False)
        y, x = torch.meshgrid(torch.tensor([128.0, 192.0]), torch.tensor([128.0, 192.0]), indexing="ij")
        nodes = torch.stack((x, y), dim=-1)
        source, target = torch.randn(1, 128, 56, 56), torch.randn(1, 128, 56, 56)
        coarse = torch.zeros(1, 2, 2, 2)
        torch.testing.assert_close(
            model(source, target, nodes, coarse)[0],
            original(source, target, nodes, coarse)[0],
            atol=0,
            rtol=0,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(source, target, nodes, coarse)[0]
            (prediction - torch.tensor([2.0, -1.0])[None, :, None, None]).square().mean().backward()
            optimizer.step()
        for name, parameter in model.aggregation.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.norm(), 0, name)
        model.aggregation.enabled = False
        original.load_state_dict(
            {k: v for k, v in model.state_dict().items() if not k.startswith("aggregation.")}
        )
        torch.testing.assert_close(
            model(source, target, nodes, coarse)[0],
            original(source, target, nodes, coarse)[0],
            atol=0,
            rtol=0,
        )

    def test_aggregation_masks_queries_keys_and_detaches_reliability(self):
        aggregation = ReliabilityAggregation()
        with torch.no_grad():
            aggregation.output.weight.normal_(std=0.1)
        source = torch.randn(2, 128, 2, 2, requires_grad=True)
        hidden = torch.randn_like(source, requires_grad=True)
        statistics = torch.rand(2, 7, 2, 2, requires_grad=True)
        valid = torch.zeros(2, 81, 2, 2, dtype=torch.bool)
        valid[0, :, 0] = True  # 第二样本全空；第一样本的第二行无效。
        nodes = torch.tensor([[[0.0, 0.0], [16.0, 0.0]], [[0.0, 16.0], [16.0, 16.0]]])
        residual = aggregation(source, hidden, statistics, valid, nodes)
        self.assertTrue(torch.isfinite(residual).all())
        self.assertEqual(residual[1].count_nonzero(), 0)
        self.assertEqual(residual[0, :, 1].count_nonzero(), 0)
        perturbed_source, perturbed_hidden = source.detach().clone(), hidden.detach().clone()
        perturbed_source[:, :, 1] += 100
        perturbed_hidden[:, :, 1] -= 100
        torch.testing.assert_close(
            aggregation(perturbed_source, perturbed_hidden, statistics, valid, nodes),
            residual,
            atol=0,
            rtol=0,
        )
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
        torch.testing.assert_close(
            statistics[0, :, 0, 0], torch.tensor([0.0, 0.0, 5 / 12, 0.0, 5 / 12, 1.0, 1.0]), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            statistics[0, :, 0, 1], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1 / 81]), atol=1e-6, rtol=0
        )
        self.assertEqual(statistics[..., 2].count_nonzero(), 0)
        statistics.square().sum().backward()
        self.assertTrue(torch.isfinite(correlation.grad).all())
        self.assertEqual(correlation.grad[..., 2].count_nonzero(), 0)

    def test_statistics_zero_projection_preserves_output_and_learns(self):
        original, conditioned = LocalRefinement(), LocalRefinement("moments")
        with torch.no_grad():
            original.decoder[-1].weight.normal_(std=0.01)
        conditioned.load_state_dict(original.state_dict(), strict=False)
        y, x = torch.meshgrid(torch.tensor([128.0, 256.0]), torch.tensor([128.0, 256.0]), indexing="ij")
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

    def test_deformed_patch_matches_translation_and_affine_in_physical_coordinates(self):
        torch.manual_seed(32)
        refinement = LocalRefinement()
        nodes = control_coordinates(torch.zeros(2, 4, 4), 448)
        yy, xx = torch.meshgrid(torch.arange(56) * 8.0, torch.arange(56) * 8.0, indexing="ij")
        pixels = torch.stack((xx, yy), dim=-1)
        projection = torch.randn(128, 3)

        def features(points):
            homogeneous = torch.cat((points / 224 - 1, torch.ones_like(points[..., :1])), dim=-1)
            return (homogeneous @ projection.T).permute(2, 0, 1)[None]

        for affine in (torch.eye(2), torch.tensor([[0.9, 0.15], [-0.1, 1.05]])):
            with self.subTest(affine=affine.tolist()):
                shift = torch.tensor([8.0, 8.0])
                residual = torch.tensor([8.0, -4.0])
                source = features(pixels).requires_grad_()
                target = features((pixels - shift) @ torch.linalg.inv(affine).T).requires_grad_()
                coarse = (nodes @ affine.T + shift - nodes - residual).permute(2, 0, 1)[None].requires_grad_()
                original, seen = refinement.matching_volume, []

                def record(*args, **kwargs):
                    seen.append((kwargs["source_points"].detach(), kwargs["target_points"].detach()))
                    return original(*args, **kwargs)

                with patch.object(refinement, "matching_volume", side_effect=record):
                    context = refinement.deformed_patch_context(source, target, nodes, coarse)
                self.assertEqual(len(seen), 9)
                for source_points, target_points in seen:
                    expected = source_points @ affine.T + shift - residual
                    torch.testing.assert_close(
                        target_points[:, 1:-1, 1:-1], expected[:, 1:-1, 1:-1], atol=5e-5, rtol=0
                    )
                peak = refinement.offsets[context[:, :81, 1:-1, 1:-1].argmax(1)]
                torch.testing.assert_close(peak, residual.expand_as(peak), atol=0, rtol=0)
                torch.testing.assert_close(
                    context[:, 81:, 1:-1, 1:-1], torch.ones_like(context[:, 81:, 1:-1, 1:-1]), atol=0, rtol=0
                )
                source_grad, target_grad, coarse_grad = torch.autograd.grad(
                    context[:, :81].square().mean(), (source, target, coarse), allow_unused=True
                )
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
        self.assertAlmostEqual(context[0, center, 0, 0].item(), 1.0, places=6)
        self.assertAlmostEqual(context[0, center + 81, 0, 0].item(), 4 / 9, places=6)
        negative = (refinement.offsets < 0).any(1)
        self.assertFalse(context[0, :81, 0, 0][negative].count_nonzero())
        self.assertFalse(context[0, 81:, 0, 0][negative].count_nonzero())
        sector.zero_()
        self.assertFalse(
            refinement.deformed_patch_context(features, features, nodes, coarse, sector).count_nonzero()
        )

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
        self.assertGreater((seen[1] - seen[0]).abs().max().item(), 0)
        torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)
        self.assertFalse(candidate[0].count_nonzero())
        initial_gradient = torch.autograd.grad(candidate.square().mean(), model.patch_projection.weight)[0]
        self.assertTrue(torch.isfinite(initial_gradient).all())
        self.assertGreater(initial_gradient.abs().sum().item(), 0)
        with torch.no_grad():
            model.patch_projection.weight.normal_(std=0.01)
        output = model.forward_sequence(video, sector)["grids"]
        self.assertGreater((output.detach() - baseline).abs().max().item(), 0)
        parameters = list(model.parameters())
        expected_grad = torch.autograd.grad(output.square().mean(), parameters)
        model.cfg["activation_checkpointing"] = True
        rematerialized = model.forward_sequence(video, sector)["grids"]
        torch.testing.assert_close(rematerialized, output, rtol=0, atol=0)
        for actual, expected in zip(
            torch.autograd.grad(rematerialized.square().mean(), parameters), expected_grad
        ):
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_adjacent_matching_coordinates_validity_and_detached_centers(self):
        torch.manual_seed(20)
        model = _AdjacentProposal()
        source = torch.randn(128, 56, 56)
        features = torch.stack(
            [source, source.roll((-1, 2), (-2, -1)), source.roll((-2, 4), (-2, -1))]
        ).requires_grad_()
        grids = torch.tensor([[0.0, 0.0], [8.0, -8.0], [32.0, -16.0]])[:, :, None, None]
        grids = grids.expand(-1, -1, *model.nodes.shape[:2]).clone().requires_grad_()
        sector = torch.ones(1, 1, 448, 448)
        context = model.adjacent_matching_context(features, grids, 1, sector)
        self.assertEqual(context.shape, (1, 324, 5, 5))
        for start in (0, 162):
            peak = model.refinement.offsets[context[:, start : start + 81].argmax(1)]
            torch.testing.assert_close(peak, peak.new_tensor([8.0, 0.0]).expand_as(peak), rtol=0, atol=0)
            self.assertTrue(context[:, start + 81 : start + 162].bool().all())
        coordinate_grad, feature_grad = torch.autograd.grad(
            context.square().mean(), (grids, features), allow_unused=True
        )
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
            model.adjacent_projection.weight.normal_(std=0.01)
        output = model.forward_sequence(video, sector)["grids"]
        self.assertGreater((output.detach() - baseline).abs().max().item(), 0)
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
            model.refinement.decoder[-1].weight.normal_(std=0.005)
        model.fine_projection = torch.nn.Conv2d(64, 128, 1, bias=False)
        torch.nn.init.zeros_(model.fine_projection.weight)
        source, target = torch.randn(2, 1, 128, 56, 56)
        source_fine, target_fine = torch.randn(2, 1, 64, 112, 112)
        descriptors = torch.nn.functional.normalize(torch.randn(1, 1024, 4), dim=-1)
        sector = torch.ones(1, 1, 448, 448)
        baseline = model.decode((descriptors, source), (descriptors, target), sector)
        calls = []
        hook = model.refinement.register_forward_pre_hook(lambda _, args: calls.append(len(args)))
        candidate = model.decode(
            (descriptors, source, model.fine_projection(source_fine)),
            (descriptors, target, model.fine_projection(target_fine)),
            sector,
        )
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
            coarse, coarse, model.nodes, displacement, torch.ones(1, 1, 448, 448), source, target
        )
        predicted = model.refinement.offsets[correlation.argmax(1)]
        torch.testing.assert_close(
            predicted, predicted.new_tensor([12.0, -4.0]).expand_as(predicted), atol=0, rtol=0
        )
        self.assertTrue(valid.all())

    def test_second_refinement_matches_at_updated_position(self):
        torch.manual_seed(12)
        model = _LocalRefinementProposal()

        class PeakDecoder(torch.nn.Module):
            def forward(self, value):
                offsets = model.refinement.offsets[value[:, :81].argmax(1)].permute(0, 3, 1, 2)
                return 16 * torch.atanh((offsets / 16).clamp(-0.9999, 0.9999))

        model.refinement.decoder = PeakDecoder()
        model.refinement_steps = 2
        source = torch.randn(1, 128, 56, 56)
        target = source.roll((-1, 3), dims=(-2, -1))
        descriptors = torch.nn.functional.normalize(torch.randn(1, 1024, 4), dim=-1)
        centers = []
        hook = model.refinement.register_forward_pre_hook(
            lambda _, args: centers.append(args[3].detach().clone())
        )
        with patch.object(
            model.refinement, "matching_volume", wraps=model.refinement.matching_volume
        ) as matching:
            output = model.decode((descriptors, source), (descriptors, target), torch.ones(1, 1, 448, 448))
            self.assertEqual(matching.call_count, 2)
        hook.remove()
        self.assertEqual(len(centers), 2)
        truth = output.new_tensor([24.0, -8.0])[None, :, None, None].expand_as(output)
        torch.testing.assert_close(output, truth, atol=0.002, rtol=0)
        torch.testing.assert_close(centers[1], truth, atol=0.002, rtol=0)
        self.assertGreater((centers[1] - centers[0]).abs().mean().item(), 1)
        # 对照仍执行两次更新，但第二次读到的局部证据与第一次逐值一致。
        model.cfg["refinement_resampling"] = "initial"
        inputs = []
        hook = model.refinement.decoder.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0].detach().clone())
        )
        with patch.object(
            model.refinement, "matching_volume", wraps=model.refinement.matching_volume
        ) as matching:
            stages = model.decode(
                (descriptors, source), (descriptors, target), torch.ones(1, 1, 448, 448), return_stages=True
            )
            self.assertEqual(matching.call_count, 1)
        hook.remove()
        self.assertEqual(len(inputs), 2)
        torch.testing.assert_close(inputs[0][:, :418], inputs[1][:, :418], atol=0, rtol=0)
        self.assertGreater((inputs[0][:, 418:420] - inputs[1][:, 418:420]).abs().sum().item(), 0)
        torch.testing.assert_close(stages[1], truth, atol=0.002, rtol=0)
        overshoot = truth + truth.new_tensor([16.0, -8.0])[None, :, None, None]
        torch.testing.assert_close(stages[2], overshoot, atol=0.004, rtol=0)

    def test_repeated_refinement_shares_parameters_and_preserves_gradients(self):
        torch.manual_seed(15)
        model = _LocalRefinementProposal()
        with torch.no_grad():
            model.refinement.decoder[-1].weight.normal_(std=0.005)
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
            stages = model.decode(
                (descriptors, source), (descriptors, target), torch.ones(1, 1, 448, 448), return_stages=True
            )
            self.assertEqual(len(stages), steps + 1)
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
        self.assertGreater((fixed_local[1:] - fixed_local[:1]).abs().mean().item(), 0.01)
        torch.testing.assert_close(
            aligned["temporal_inputs"][:, 128:], fixed["temporal_inputs"][:, 128:], atol=0, rtol=0
        )

    def test_temporal_sampling_detaches_coordinates_and_preserves_feature_gradient(self):
        model = _TemporalSamplingProposal()
        model.cfg["temporal_sampling"] = "trajectory"
        result = model.forward_sequence(model.video(), return_components=True)
        objective = result["temporal_inputs"][:, :128, 2:-2, 2:-2].square().mean()
        coordinate_gradient, feature_gradient = torch.autograd.grad(
            objective, (model.shifts, model.local_features), retain_graph=True, allow_unused=True
        )
        self.assertTrue(coordinate_gradient is None or coordinate_gradient.count_nonzero() == 0)
        self.assertTrue(torch.isfinite(feature_gradient).all())
        self.assertGreater(feature_gradient.abs().sum().item(), 0)
        # grids/447 是既有时序输入，其梯度路径应继续保留。
        direct_grid_gradient = torch.autograd.grad(result["temporal_inputs"][:, 128:130].sum(), model.shifts)[
            0
        ]
        self.assertTrue(torch.isfinite(direct_grid_gradient).all())
        self.assertGreater(direct_grid_gradient[1:].abs().sum().item(), 0)

    def test_temporal_sampling_zero_residual_keeps_pairwise_initialization(self):
        model = _TemporalSamplingProposal()
        video = model.video()
        timestamps = torch.tensor([0.0, 0.03, 0.08])
        parameters = set(model.trainable_state())
        for sampling in ("fixed", "trajectory"):
            model.cfg["temporal_sampling"] = sampling
            result = model.forward_sequence(
                video, timestamps=timestamps, encode_chunk_size=2, return_components=True
            )
            self.assertEqual(result["grids"].shape, (len(video), 2, 29, 29))
            self.assertEqual(result["temporal_inputs"].shape, (len(video), 132, 29, 29))
            torch.testing.assert_close(result["grids"], result["pairwise_grids"], atol=0, rtol=0)
            self.assertFalse(result["temporal_residual"].count_nonzero())
            self.assertFalse(result["grids"][0].count_nonzero())
            self.assertEqual(set(model.trainable_state()), parameters)

    def test_temporal_gradient_probe_matches_normalized_pairwise_auxiliary(self):
        from types import SimpleNamespace

        from maskecho.diagnostics.temporal import temporal_gradient_probe

        rng = np.random.default_rng(8)
        masks = np.zeros((3, 1, 32, 32), bool)
        masks[:, :, 5:27, 10:17] = True
        masks[1:] = np.roll(masks[1:], 2, axis=-1)
        sample = dict(
            id="gradient",
            exam_id="exam",
            images=rng.integers(0, 256, (4, 1, 32, 32), dtype=np.uint8),
            masks=masks,
            mask_frame_indices=np.array([0, 1, 3]),
            sector_mask=np.ones((32, 32), bool),
        )
        head = torch.nn.Conv2d(132, 2, 1)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        inputs = torch.as_tensor(rng.normal(size=(4, 132, 5, 5)), dtype=torch.float32)
        grid = torch.zeros(4, 2, 5, 5)
        components = dict(grids=grid, pairwise_grids=grid, temporal_inputs=inputs, temporal_residual=grid)
        cfg = dict(loss=dict(boundary=0.01, bending=0.001, outside=0.01))
        ordinary = temporal_gradient_probe(
            SimpleNamespace(temporal=head), components, sample, cfg, torch.device("cpu")
        )
        auxiliary = temporal_gradient_probe(
            SimpleNamespace(temporal=head),
            components,
            sample,
            dict(cfg, pairwise_auxiliary_weight=1.0),
            torch.device("cpu"),
        )
        self.assertAlmostEqual(auxiliary["weighted_objective"], ordinary["weighted_objective"], places=6)
        self.assertAlmostEqual(
            auxiliary["direct_grid_gradient_l2"], ordinary["direct_grid_gradient_l2"], places=6
        )
        self.assertAlmostEqual(
            auxiliary["temporal_parameter_gradient_l2"],
            0.5 * ordinary["temporal_parameter_gradient_l2"],
            places=6,
        )
        self.assertTrue(ordinary["finite"] and auxiliary["finite"])

    def test_temporal_interventions_restore_frame_order_and_query_identity(self):
        from maskecho.diagnostics.temporal import temporal_interventions

        class FramewiseHead(torch.nn.Module):
            def forward(self, values):
                return values[:, :2]

        inputs = torch.arange(6, dtype=torch.float32)[:, None, None, None].expand(-1, 132, 3, 3)
        pairwise = torch.randn(6, 2, 3, 3)
        pairwise[0] = 0
        residual = inputs[:, :2].clone()
        residual[0] = 0
        components = dict(
            grids=pairwise + residual,
            pairwise_grids=pairwise,
            temporal_inputs=inputs,
            temporal_residual=residual,
        )
        outputs = temporal_interventions(FramewiseHead(), components, "fixed-video")
        torch.testing.assert_close(outputs["p1_without_temporal"], pairwise)
        torch.testing.assert_close(outputs["p1_temporal_025"], pairwise + 0.25 * residual)
        torch.testing.assert_close(outputs["p1_temporal_reversed"], outputs["p1"])
        torch.testing.assert_close(outputs["p1_temporal_shuffled"], outputs["p1"])
        self.assertTrue(all(value[0].count_nonzero() == 0 for value in outputs.values()))


if __name__ == "__main__":
    unittest.main()
