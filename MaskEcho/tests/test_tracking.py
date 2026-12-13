"""追踪原型持续风险：特征中心、形变方向、三帧预算和自动边界规则。"""
import unittest
from unittest.mock import patch
import contextlib
import io
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from maskecho.motion import (BidirectionalTemporalHead, LocalRefinement, LoRAQKV, MaskEchoTracker,
                            MotionProposal, observation_tensors, sample_features)
from maskecho.correction import control_coordinates
from maskecho.trajectory import TrajectoryConstraints, TrajectoryCorrector, cardiac_phase_basis, mask_anchor_basis
from maskecho.motion_data import training_targets
from maskecho.motion_loss import MotionLoss, bending_energy
from maskecho.observations import wall_observation


class TrackingContractTests(unittest.TestCase):
    def test_phase_basis_solver_matches_dense_normal_equation(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=100))
        grids = torch.zeros(4, 2, 3, 3, dtype=torch.float64)
        times, phases = [0., .1, .3, .7], [0, 2, 3]
        basis = cardiac_phase_basis(times, phases, dtype=grids.dtype)
        solver = TrajectoryCorrector(gn_steps=1, lambda_d=.01, cg_rtol=1e-11, normalization="initial")
        grouped, _ = constraints._linearize(grids)
        blocks = [b for values in grouped.values() for b in values]
        coefficients = torch.eye(2*grids[0].numel(), dtype=grids.dtype).reshape(-1, 2, *grids.shape[1:])
        lifted = torch.stack([torch.einsum("tk,kchw->tchw", basis, c) for c in coefficients])
        jacobian = torch.stack([torch.cat([b.j(x).flatten() for b in blocks]) for x in lifted], 1)
        residual = torch.cat([(b.scale*b.residual).flatten() for b in blocks])
        lift_matrix = lifted.flatten(1).T
        damping = solver.lambda_d/grids[1:].numel()
        exact = torch.linalg.solve(jacobian.T@jacobian+damping*(lift_matrix.T@lift_matrix), -jacobian.T@residual)
        expected = (lift_matrix@exact).reshape_as(grids)
        expected *= min(1., solver.max_update_px/expected.norm(dim=1).max().item())
        result = solver(grids, constraints, mode="cardiac_basis", timestamps=times, phase_frame_indices=phases)
        self.assertTrue(result.steps[0]["accepted"])
        self.assertTrue(result.steps[0]["converged"])
        expected *= result.steps[0]["step_scale"]
        torch.testing.assert_close(result.corrected, expected, atol=1e-8, rtol=1e-7)
        self.assertEqual(result.corrected[0].count_nonzero(), 0)

    def test_phase_correction_propagation_and_interpolation_control(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=0))
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        times, phases = [0., .1, .4, 1.], [0, 2, 3]
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        basis = cardiac_phase_basis(times, phases, dtype=grids.dtype)
        torch.testing.assert_close(basis, grids.new_tensor([[0, 0], [.25, 0], [1, 0], [0, 1]]))
        shared = solver(grids, constraints, mode="cardiac_basis", timestamps=times, phase_frame_indices=phases)
        full = solver(grids, constraints, mode="joint")
        posthoc = solver(grids, constraints, mode="anchor_interpolation", timestamps=times, phase_frame_indices=phases)
        self.assertGreater(shared.corrected[1].norm().item(), 0)
        torch.testing.assert_close(shared.corrected[1], shared.corrected[2]*.25)
        self.assertEqual(full.corrected[1].count_nonzero(), 0)
        torch.testing.assert_close(posthoc.corrected, torch.einsum("tk,kchw->tchw", basis, full.corrected[phases[1:]]))
        self.assertEqual(posthoc.steps, [step for step in full.steps if step['frame'] in phases[1:]])
        _, normalizers = constraints._linearize(grids, False)
        _, after = constraints.loss(posthoc.corrected, False, normalizers)
        self.assertEqual(posthoc.after, {k: float(v) for k, v in after.items()})
        with self.assertRaisesRegex(ValueError, "phase indices"):
            solver(grids, constraints, mode="cardiac_basis")
        with self.assertRaisesRegex(ValueError, "full-cycle"):
            cardiac_phase_basis(times, [0, 1, 2])

    def test_mask_interpolation_uses_actual_labels_and_preserves_tail_motion(self):
        times, phases = [0., .1, .4, .7, 1.], [0, 2, 4]
        grids = torch.zeros(5, 2, 5, 5, dtype=torch.float64)
        grids[:, 0] = torch.arange(5, dtype=grids.dtype).square()[:, None, None]*.05
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        torch.testing.assert_close(mask_anchor_basis(times, phases, dtype=grids.dtype),
                                   cardiac_phase_basis(times, phases, dtype=grids.dtype), atol=0, rtol=0)
        for frames, expected in (([0, 1, 2], [[0, 0], [1, 0], [0, 1], [0, 1], [0, 1]]),
                                 ([0, 2, 3], [[0, 0], [.25, 0], [1, 0], [0, 1], [0, 1]])):
            with self.subTest(mask_frames=frames):
                constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1,
                    relative=0, temporal=0), frames=frames, length=5)
                basis = mask_anchor_basis(times, frames, dtype=grids.dtype)
                torch.testing.assert_close(basis, grids.new_tensor(expected), atol=0, rtol=0)
                anchors = solver(grids, constraints, mode="anchor_only")
                result = solver(grids, constraints, mode="anchor_interpolation", timestamps=times,
                                phase_frame_indices=phases)
                self.assertEqual(result.steps, anchors.steps)
                torch.testing.assert_close(result.corrected[frames], anchors.corrected[frames], atol=1e-14, rtol=0)
                self.assertGreater((result.corrected[frames[1]]-grids[frames[1]]).norm().item(), 0)
                self.assertEqual(result.corrected[0].count_nonzero(), 0)
                last = frames[-1]
                tail = result.corrected[last:]-grids[last:]
                torch.testing.assert_close(tail, tail[:1].expand_as(tail), atol=1e-14, rtol=0)
                torch.testing.assert_close(result.corrected[-1]-result.corrected[last], grids[-1]-grids[last],
                                           atol=1e-14, rtol=0)
                self.assertTrue(all(step["converged"] for step in result.steps))

    def test_anchor_only_preserves_unlabelled_motion_and_matches_anchor_solves(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=0))
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        grids[1, 0] = torch.arange(5, dtype=grids.dtype).square()[None]*.1
        grids[2, 0], grids[3, 0] = .3, -.2
        times, phases = [0., .1, .4, 1.], [0, 2, 3]
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        anchors = solver(grids, constraints, mode="anchor_only")
        independent = solver(grids, constraints, mode="independent")
        interpolated = solver(grids, constraints, mode="anchor_interpolation", timestamps=times, phase_frame_indices=phases)
        self.assertTrue(torch.equal(anchors.corrected[:2], grids[:2]))
        self.assertGreater((independent.corrected[1]-grids[1]).norm().item(), 0)
        self.assertGreater((interpolated.corrected[1]-grids[1]).norm().item(), 0)
        torch.testing.assert_close(anchors.corrected[phases], interpolated.corrected[phases], rtol=0, atol=1e-14)
        self.assertTrue(torch.equal(anchors.corrected[phases], independent.corrected[phases]))
        self.assertEqual(anchors.steps, interpolated.steps)
        self.assertEqual(anchors.steps, [s for s in independent.steps if s["frame"] in phases[1:]])
        self.assertTrue(all(s["converged"] for s in anchors.steps))
        _, normalizers = constraints._linearize(grids, False)
        _, after = constraints.loss(anchors.corrected, False, normalizers)
        self.assertEqual(anchors.after, {k: float(v) for k, v in after.items()})

    def test_five_masks_calibrate_every_anchor_and_interpolate_by_actual_timestamps(self):
        frames, phases = [0, 1, 3, 4, 6], [0, 3, 6]
        times = [0., .1, .2, .4, .5, .7, 1.]
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1,
            relative=0, temporal=0), frames=frames, length=7)
        grids = torch.zeros(7, 2, 5, 5, dtype=torch.float64)
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        anchors = solver(grids, constraints, mode="anchor_only")
        result = solver(grids, constraints, mode="anchor_interpolation", timestamps=times,
                        phase_frame_indices=phases)
        self.assertEqual({step["frame"] for step in result.steps}, set(frames[1:]))
        self.assertEqual(result.steps, anchors.steps)
        torch.testing.assert_close(result.corrected[frames], anchors.corrected[frames], atol=1e-14, rtol=0)
        self.assertEqual(result.corrected[0].count_nonzero(), 0)
        self.assertTrue(all(anchors.corrected[t].norm() > 0 for t in frames[1:]))
        torch.testing.assert_close(result.corrected[2], anchors.corrected[1]*(2/3)+anchors.corrected[3]/3)
        torch.testing.assert_close(result.corrected[5], anchors.corrected[4]*.6+anchors.corrected[6]*.4)
        self.assertFalse(result.corrected.requires_grad)

    def test_anchor_only_rejects_temporal_coupling_and_legacy_normalization(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=0))
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "initial normalization and zero temporal weight"):
            TrajectoryCorrector(normalization="legacy")(grids, constraints, mode="anchor_only")
        constraints.weights["temporal"] = 1
        with self.assertRaisesRegex(ValueError, "initial normalization and zero temporal weight"):
            TrajectoryCorrector(normalization="initial")(grids, constraints, mode="anchor_only", temporal_links=False)

    @staticmethod
    def trajectory_constraints(weights=None, frames=(0, 2, 3), length=4):
        size = 32
        x = torch.arange(size).float()[None].expand(size, -1)
        y = x.T
        edges = [13.5]+[17.5]*(len(frames)-1)
        masks = torch.stack([x < edge+.5 for edge in edges])[:, None]
        observations = [dict(distance=x-edge,
            boundary=torch.stack((torch.full((12,), 13.5), torch.linspace(5, 26, 12)), 1),
            valid=torch.ones(12, dtype=torch.bool), target_valid=torch.ones(size, size, dtype=torch.bool))
            for edge in edges]
        features = torch.stack((x/size, y/size, torch.ones_like(x)))[None].expand(length, -1, -1, -1)
        return TrajectoryConstraints.from_masks(masks, frames, torch.ones(size, size, dtype=torch.bool),
            features, feature_stride=1, observations=observations,
            weights=weights, region_points=32, temporal_points=32, near_groups=3, near_group_size=4)

    def test_full_sequence_identity_and_mask_free_inference(self):
        class SmallSequence(MotionProposal):
            def __init__(self):
                nn.Module.__init__(self)
                self.cfg = dict(sequence_mode=True, encode_chunk_size=2, activation_checkpointing=False)
                self.scale = nn.Parameter(torch.tensor(.2))
                self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
                self.temporal = BidirectionalTemporalHead()
                self.seen = []
            def encode(self, images):
                self.seen.extend(images.mean((1, 2, 3)).tolist())
                local = torch.nn.functional.avg_pool2d(images, 8).expand(-1, 128, -1, -1)*self.scale
                return images.mean((2, 3)), local
            def decode(self, source, target, sector=None):
                return target[1].mean((1, 2, 3))[:, None, None, None].expand(-1, 2, 29, 29)
        model = SmallSequence().eval()
        video = torch.arange(5, dtype=torch.uint8)[:, None, None, None].expand(-1, 1, 448, 448)*40
        queries = torch.tensor([[125.5, 230.], [80., 110.]])
        tracker = MaskEchoTracker(model)
        result = tracker(video, queries, torch.ones(448, 448, dtype=torch.bool), timestamps=torch.arange(5)*.02)
        self.assertEqual(result["points"].shape, (5, 2, 2))
        self.assertEqual(len(model.seen), 5)
        self.assertTrue(torch.equal(result["points"][0], queries))
        plain = result["initial_grids"].clone()
        model.temporal = None
        torch.testing.assert_close(tracker(video, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"], plain)
        model.temporal = BidirectionalTemporalHead()
        with torch.no_grad():
            model.temporal.output.weight.fill_(.01)
        first = tracker(video, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"]
        changed = video.clone()
        changed[-1] = 255
        second = tracker(changed, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"]
        self.assertGreater((first[1]-second[1]).abs().max().item(), 1e-7)
        self.assertFalse(second[0].count_nonzero())

    def test_joint_calibration_propagates_without_sequential_independent_leakage(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=100))
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        solver = TrajectoryCorrector(lambda_d=1e-6)
        joint = solver(grids, constraints)
        independent = solver(grids, constraints, mode="independent")
        self.assertGreater(joint.corrected[1, 0].mean().item(), .5)
        torch.testing.assert_close(independent.corrected[1], grids[1], atol=0, rtol=0)
        self.assertLess(joint.after["boundary"], joint.before["boundary"])
        self.assertFalse(joint.corrected.requires_grad)
        self.assertFalse(joint.corrected[0].count_nonzero())
        disconnected = solver(grids, constraints, temporal_links=False)
        separate = solver(grids, constraints, temporal_links=False, mode="independent")
        torch.testing.assert_close(disconnected.corrected, separate.corrected, atol=1e-5, rtol=1e-5)

    def test_disconnected_frames_have_independent_acceptance_decisions(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=100))
        # frame 2 的边界正好贴着有效域；向目标移动会失去观测。frame 3 没有此限制。
        constraints.boundary_points[:, 0] = 13.
        constraints.observations[1]["target_valid"][:, 14:] = False
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        solver = TrajectoryCorrector(lambda_d=1e-6)
        disconnected = solver(grids, constraints, temporal_links=False)
        separate = solver(grids, constraints, temporal_links=False, mode="independent")
        torch.testing.assert_close(disconnected.corrected, separate.corrected, atol=0, rtol=0)
        self.assertEqual(disconnected.steps, separate.steps)
        rejected = [step for step in disconnected.steps if step["frame"] == 2]
        self.assertFalse(rejected[0]["accepted"])
        self.assertIn("observation_loss", rejected[0]["rejection_reasons"])
        self.assertGreater(rejected[0]["last_trial"]["lost_observations"]["boundary"], 0)
        torch.testing.assert_close(disconnected.corrected[2], grids[2], atol=0, rtol=0)
        self.assertGreater(disconnected.corrected[3].abs().max().item(), 0)
        self.assertTrue(any(step["accepted"] for step in disconnected.steps if step["frame"] == 3))
        constraints.weights["temporal"] = 0.
        zero_weight = solver(grids, constraints, temporal_links=True)
        zero_weight_separate = solver(grids, constraints, temporal_links=True, mode="independent")
        torch.testing.assert_close(zero_weight.corrected, disconnected.corrected, atol=0, rtol=0)
        torch.testing.assert_close(zero_weight.corrected, zero_weight_separate.corrected, atol=0, rtol=0)
        self.assertEqual(zero_weight.steps, disconnected.steps)

    def test_initial_normalization_stays_fixed_when_observations_increase(self):
        for mode in ("independent", "joint", "block_diagonal"):
            with self.subTest(mode=mode):
                constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1,
                                                               relative=0, temporal=100))
                constraints.boundary_points[:, 0] = torch.linspace(13, 16, 12)
                for observation in constraints.observations[1:]:
                    observation["target_valid"][:, :15] = False
                grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64, requires_grad=True)
                _, initial_counts = constraints._linearize(grids)
                result = TrajectoryCorrector(lambda_d=1e-6, normalization="initial")(grids, constraints, mode=mode)
                _, final_counts = constraints._linearize(result.corrected)
                self.assertGreater(final_counts["boundary"], initial_counts["boundary"])
                self.assertTrue(all(step["normalization_counts"] == initial_counts for step in result.steps))
                _, expected_after = constraints.loss(result.corrected, normalizers=initial_counts)
                self.assertEqual(result.after, {key: float(value) for key, value in expected_after.items()})
                self.assertFalse(result.corrected.requires_grad)
                self.assertTrue(torch.isfinite(result.corrected).all())
                self.assertFalse(result.corrected[0].count_nonzero())
                (grids[1:]-result.corrected[1:]).square().mean().backward()
                self.assertTrue(torch.isfinite(grids.grad).all())
                self.assertGreater(grids.grad.abs().sum().item(), 0)
                if mode == "joint":
                    legacy = TrajectoryCorrector(lambda_d=1e-6)(grids, constraints)
                    explicit = TrajectoryCorrector(lambda_d=1e-6, normalization="legacy")(grids, constraints)
                    torch.testing.assert_close(legacy.corrected, explicit.corrected, atol=0, rtol=0)
                    self.assertEqual(legacy.steps, explicit.steps)
                    self.assertTrue(all(step["normalization_counts"] == step["active_observations"]
                                        for step in legacy.steps))

    def test_block_diagonal_matches_explicit_normal_matrix_blocks(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=100))
        grids = torch.zeros(4, 2, 3, 3, dtype=torch.float64)
        solver = TrajectoryCorrector(gn_steps=1, lambda_d=.01, cg_rtol=1e-11, normalization="initial")
        grouped, _ = constraints._linearize(grids)
        blocks = [block for values in grouped.values() for block in values]
        basis = torch.eye(grids[1:].numel(), dtype=grids.dtype).reshape(-1, *grids[1:].shape)
        jacobian = torch.stack([torch.cat([block.j(torch.cat((grids[:1], direction))).flatten()
                                          for block in blocks]) for direction in basis], 1)
        residual = torch.cat([(block.scale*block.residual).flatten() for block in blocks])
        damping = solver.lambda_d/grids[1:].numel()
        hessian = jacobian.T@jacobian+damping*torch.eye(len(basis), dtype=grids.dtype)
        rhs = -jacobian.T@residual
        width = grids[1].numel()
        self.assertGreater(hessian[:width, width:2*width].abs().max().item(), 1e-6)
        expected = torch.zeros_like(grids)
        for frame in range(1, len(grids)):
            segment = slice((frame-1)*width, frame*width)
            expected[frame] = torch.linalg.solve(hessian[segment, segment], rhs[segment]).reshape_as(grids[frame])
        cap = min(1., solver.max_update_px/expected.norm(dim=1).max().item())
        result = solver(grids, constraints, mode="block_diagonal")
        self.assertTrue(result.steps[0]["accepted"])
        expected *= cap*result.steps[0]["step_scale"]
        torch.testing.assert_close(result.corrected, expected, atol=1e-8, rtol=1e-7)
        # 未标注帧初始残差为零，本次 GN 不能读到已校准的邻帧。
        torch.testing.assert_close(result.corrected[1], grids[1], atol=0, rtol=0)
        step = result.steps[0]
        self.assertEqual([block["frame"] for block in step["block_cg"]], [1, 2, 3])
        self.assertEqual(step["iterations"], sum(block["iterations"] for block in step["block_cg"]))

    def test_block_diagonal_and_joint_agree_without_cross_frame_hessian(self):
        constraints = self.trajectory_constraints(dict(structure=.1, region=0, boundary=1, relative=0, temporal=100))
        constraints.features.fill_(1.)  # 时间项保留，但常值特征的跨帧 Hessian 为零。
        torch.manual_seed(18)
        grids = torch.randn(4, 2, 5, 5, dtype=torch.float64)*.03
        grids[0] = 0
        solver = TrajectoryCorrector(gn_steps=2, cg_rtol=1e-11, normalization="initial")
        joint = solver(grids, constraints)
        block = solver(grids, constraints, mode="block_diagonal")
        torch.testing.assert_close(block.corrected, joint.corrected, atol=1e-8, rtol=1e-8)
        self.assertEqual(len(joint.steps), len(block.steps))
        self.assertTrue(all("block_cg" in step for step in block.steps))
        self.assertEqual([step["accepted"] for step in block.steps], [step["accepted"] for step in joint.steps])
        for normalization in ("legacy", "initial"):
            for zero_weight in (False, True):
                constraints.weights["temporal"] = 0. if zero_weight else 100.
                solver = TrajectoryCorrector(gn_steps=1, normalization=normalization)
                results = [solver(grids, constraints, temporal_links=zero_weight, mode=mode)
                           for mode in ("independent", "joint", "block_diagonal")]
                for result in results[1:]:
                    torch.testing.assert_close(result.corrected, results[0].corrected, atol=0, rtol=0)
                    self.assertEqual(result.steps, results[0].steps)

    def test_trajectory_jacobians_direct_loss_and_detached_targets(self):
        constraints = self.trajectory_constraints()
        nodes = control_coordinates(torch.zeros(2, 5, 5, dtype=torch.float64), 32)
        matrix = nodes.new_tensor([[.85, .12], [-.06, 1.1]])
        affine = (nodes@matrix.T+nodes.new_tensor([2., -1.])-nodes).permute(2, 0, 1)
        affine_grids = torch.stack((torch.zeros_like(affine), affine, affine*1.1, affine*.7))
        self.assertLess(float(constraints.loss(affine_grids)[1]["structure"]), 1e-20)
        torch.manual_seed(1)
        grids = torch.randn(4, 2, 5, 5, dtype=torch.float64)*.08+.2
        grids[0] = 0
        direction = torch.randn_like(grids)
        direction[0] = 0
        blocks, _ = constraints._linearize(grids)
        plus, _ = constraints._linearize(grids+1e-6*direction)
        minus, _ = constraints._linearize(grids-1e-6*direction)
        for key, values in blocks.items():
            for block, a, b in zip(values, plus[key], minus[key]):
                probe = torch.randn_like(block.residual)
                torch.testing.assert_close((block.j(direction)*probe).sum(), (direction*block.jt(probe)).sum(),
                                           atol=1e-10, rtol=1e-10)
                finite = block.scale*(a.residual-b.residual)/(2e-6)
                torch.testing.assert_close(block.j(direction), finite, atol=1e-7, rtol=1e-5)
        grids.requires_grad_(True)
        loss, components = constraints.loss(grids)
        loss.backward()
        self.assertEqual(set(components), {"structure", "region", "boundary", "relative", "temporal"})
        self.assertTrue(torch.isfinite(grids.grad).all())
        self.assertGreater(grids.grad[1:].abs().sum().item(), 0)
        target = TrajectoryCorrector(gn_steps=1)(grids, constraints).corrected
        self.assertFalse(target.requires_grad)
        grids.grad = None
        (grids[1:]-target[1:]).square().mean().backward()
        self.assertTrue(torch.isfinite(grids.grad).all())
        self.assertGreater(grids.grad.abs().sum().item(), 0)

    def test_diagnostic_separates_output_gradient_from_correction_pullback(self):
        from maskecho.diagnose_motion import loss_gradient_paths
        initial = torch.linspace(.3, 1.2, 18).reshape(2, 3, 3).requires_grad_(True)
        def components(grid):
            return dict(image=grid.square().mean(), mask=2*(grid-.2).abs().mean(), boundary=grid.sum()*0)
        _, identity = loss_gradient_paths(initial, initial, components)
        for paths in identity.values():
            torch.testing.assert_close(paths["direct"], paths["output"], rtol=0, atol=0)
            torch.testing.assert_close(paths["direct"], paths["through"], rtol=0, atol=0)
        corrected = .25*initial+.5
        metrics, gradients = loss_gradient_paths(initial, corrected, components)
        for paths in gradients.values():
            torch.testing.assert_close(paths["through"], .25*paths["output"])
        self.assertAlmostEqual(metrics["components"]["total"]["comparisons"]["output_to_through"]["norm_ratio"], .25)
        self.assertTrue(metrics["components"]["boundary"]["paths"]["through"]["zero"])
        self.assertIsNone(metrics["components"]["boundary"]["comparisons"]["output_to_through"]["cosine"])
        self.assertFalse(torch.allclose(gradients["image"]["direct"], gradients["image"]["output"]))

    def test_step_budget_resume_inside_traversal_preserves_updates_and_selection(self):
        from maskecho import train_motion as training
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([.1, .2]))
            def trainable_state(self):
                return {"weight": self.weight.detach().clone()}
            def load_trainable_state(self, state):
                self.load_state_dict(state)
        samples = [dict(id=str(i), images=np.empty((8, 1)), mask_frame_indices=np.array([0, 3, 7])) for i in range(5)]
        cfg = dict(max_steps=66, warmup_steps=3, validation_steps=[33, 66], milestone_steps=[33, 66],
                   selection_modes=["proposal", "safeguarded"], seed=0, target_seed=0)
        trace = []
        def update(model, sample, observations, targets, cfg, device, optimizer, scheduler, *rest):
            trace.append((sample["id"], tuple(targets), optimizer.param_groups[0]["lr"]))
            optimizer.zero_grad()
            noise = torch.rand_like(model.weight)+random.random()+np.random.random()
            (model.weight-noise-float(sample["id"])/10).square().mean().backward()
            optimizer.step()
            scheduler.step()
        def evaluate(model, *args, **kwargs):
            output = kwargs.get("output_dir")
            if output is not None:
                output.mkdir(parents=True, exist_ok=True)
            score = float(model.weight.detach().square().mean())
            return dict(summary={m: dict(epe_mm=score) for m in cfg["selection_modes"]}, evaluation_seconds=0.)
        def run(path, resume=False, interrupt=False):
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            model = SmallModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                lambda step: training.learning_rate_multiplier(step, cfg["warmup_steps"], cfg["max_steps"]))
            original_save = training.atomic_checkpoint
            def save(destination, state):
                original_save(destination, state)
                if interrupt and destination.name == "last.pt" and state["global_step"] == 33:
                    raise InterruptedError("simulate interruption after atomic save, before log flush")
            with patch.object(training, "train_update", side_effect=update), \
                 patch.object(training, "evaluate", side_effect=evaluate), \
                 patch.object(training, "atomic_checkpoint", side_effect=save), contextlib.redirect_stdout(io.StringIO()):
                training.train_step_budget(model, samples, [], {s["id"]: [] for s in samples}, cfg,
                    torch.device("cpu"), optimizer, scheduler, None, None, np.random.default_rng(0),
                    dict(backbone_sha256="unused", geometry_sha256="unused"), path, resume)
        with tempfile.TemporaryDirectory(prefix="maskecho-step-test-") as temporary:
            continuous, resumed = Path(temporary)/"continuous", Path(temporary)/"resumed"
            continuous.mkdir()
            resumed.mkdir()
            run(continuous)
            expected_trace = trace.copy()
            trace.clear()
            with self.assertRaises(InterruptedError):
                run(resumed, interrupt=True)
            interrupted = torch.load(resumed/"last.pt", weights_only=False)
            self.assertEqual(interrupted["sampler"]["position"], 3)
            run(resumed, resume=True)
            self.assertEqual(trace, expected_trace)
            for step in (33, 66):
                a = torch.load(continuous/f"step_{step:06d}.pt", weights_only=False)
                b = torch.load(resumed/f"step_{step:06d}.pt", weights_only=False)
                torch.testing.assert_close(a["model"]["weight"], b["model"]["weight"], atol=0, rtol=0)
                self.assertEqual(a["sampler"], b["sampler"])
                self.assertEqual(a["scheduler"], b["scheduler"])
                self.assertEqual(a["best_by_budget"], b["best_by_budget"])
            self.assertEqual(len((resumed/"history.jsonl").read_text().splitlines()), 2)

    def test_selected_evaluation_modes_preserve_legacy_behavior(self):
        from maskecho.evaluate_motion import evaluate
        class ConstantMotion(nn.Module):
            last_matching_status = {}
            def encode(self, image):
                return image
            def decode(self, source, target, sector):
                return torch.zeros(1, 2, 29, 29)
        images = np.zeros((3, 1, 448, 448), dtype=np.uint8)
        masks = np.zeros_like(images, dtype=bool)
        masks[:, :, 100:120, 100:120] = True
        sector = np.ones((448, 448), dtype=bool)
        points = np.array([[103+j*4, 103+i*3] for i in range(5) for j in range(3)], dtype=np.float32)
        points = np.repeat(points[None], 3, axis=0)
        sample = dict(id="video", exam_id="exam", images=images, masks=masks, sector_mask=sector,
                      mask_frame_indices=np.array([0, 1, 2]), pixel_to_mm=np.eye(3))
        reference = dict(frame_indices=np.array([0, 1, 2]), points_px=points, points_mm=points,
                         in_sector=np.ones((3, 15), bool), wall_layer=np.repeat(np.arange(5), 3))
        geometry = dict(status="unavailable", distance=np.zeros((448, 448), np.float32),
                        boundary=np.zeros((1, 2), np.float32), valid=np.zeros(1, bool), target_valid=sector)
        args = (ConstantMotion(), [sample], {"video": reference}, {"video": [geometry]*3},
                dict(correction={}), torch.device("cpu"))
        def correction(grid, source, target, corrector, sector, device=None):
            self.assertTrue(corrector.step_safeguard)
            return grid+.5, dict(status="ok", steps=[])
        with patch("maskecho.evaluate_motion.apply_geometry", side_effect=correction) as called:
            result = evaluate(*args, modes=("proposal", "safeguarded"))
        self.assertEqual(called.call_count, 2)
        self.assertEqual(set(result["summary"]), {"proposal", "safeguarded"})
        self.assertEqual(result["summary"]["proposal"]["epe_mm"], 0.)
        self.assertAlmostEqual(result["summary"]["safeguarded"]["epe_mm"], np.sqrt(.5))
        self.assertIn("safeguarded_minus_proposal_mm", result["per_exam"]["exam"])
        direct = evaluate(*args, modes=("proposal",))
        self.assertEqual(set(direct["summary"]), {"proposal"})
        self.assertNotIn("solver_summary", direct)
        self.assertEqual(set(evaluate(*args, paired=True)["summary"]), {"identity", "proposal", "corrected"})
        with self.assertRaises(ValueError):
            evaluate(*args, modes=("safeguarded",))

    def test_local_matching_translation_zero_initialization_and_invalid_candidates(self):
        torch.manual_seed(12)
        layer = LocalRefinement()
        source = torch.randn(1, 128, 56, 56)
        target = source.roll((-1, 2), dims=(-2, -1))
        coords = torch.arange(8, 41, 8).float()*8
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        nodes = torch.stack((xx, yy), dim=-1)
        coarse = torch.zeros(1, 2, len(coords), len(coords), requires_grad=True)
        sector = torch.ones(1, 1, 448, 448)
        correlation, valid, *_ = layer.matching_volume(source, target, nodes, coarse, sector)
        peak_offsets = layer.offsets[correlation.argmax(1)]
        torch.testing.assert_close(peak_offsets, peak_offsets.new_tensor([16., -8.]).expand_as(peak_offsets))
        self.assertTrue(valid.all())
        refined, status = layer(source, target, nodes, coarse, sector)
        torch.testing.assert_close(refined, coarse, atol=0, rtol=0)
        (refined-1).square().mean().backward()
        self.assertGreater(layer.decoder[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(coarse.grad).all())
        with torch.no_grad():
            layer.decoder[-1].bias.fill_(1)
        shifted = coarse.detach()+1000
        unavailable, status = layer(source, target, nodes, shifted, sector)
        torch.testing.assert_close(unavailable, shifted, atol=0, rtol=0)
        self.assertEqual(status["local_unavailable_nodes"], nodes.numel()//2)

    def test_feature_centers_preserve_physical_coordinates(self):
        points = torch.tensor([[[42.3, 81.2], [260.7, 300.1]]])
        for stride, offset, size in ((14, 6.5, 32), (8, 0., 56)):
            centers = torch.arange(size)*stride+offset
            y, x = torch.meshgrid(centers, centers, indexing="ij")
            features = torch.stack((x, y))[None].float()
            sampled = sample_features(features, points, stride, offset)[0].permute(1, 2, 0)
            torch.testing.assert_close(sampled, points, atol=5e-5, rtol=0)

    def test_lora_preserves_k_and_freezes_pretrained_projection(self):
        base = nn.Linear(8, 24)
        layer = LoRAQKV(base, rank=2, alpha=4)
        value = torch.randn(2, 7, 8)
        torch.testing.assert_close(layer(value), base(value))
        with torch.no_grad():
            layer.q_b.weight.normal_()
            layer.v_b.weight.normal_()
        torch.testing.assert_close(layer(value)[..., 8:16], base(value)[..., 8:16])
        layer(value).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.q_a.weight.grad.abs().sum().item(), 0)

    def test_forward_mapping_samples_target_back_to_ed(self):
        torch.manual_seed(0)
        image = torch.rand(1, 1, 64, 64)
        mask = torch.zeros_like(image)
        mask[:, :, 22:42, 22:42] = 1
        shift = (3, -2)
        target = image.roll((shift[1], shift[0]), dims=(-2, -1))
        target_mask = mask.roll((shift[1], shift[0]), dims=(-2, -1))
        sector = torch.ones_like(image)
        roi = torch.zeros_like(image)
        roi[:, :, 16:48, 16:48] = 1
        empty = observation_tensors(wall_observation(np.zeros((64, 64), bool), np.ones((64, 64), bool)), "cpu")
        loss_fn = MotionLoss(dict(boundary=.01, bending=.001, outside=.01), size=64)
        grid = torch.zeros(2, 9, 9)
        grid[0], grid[1] = shift
        correct, _ = loss_fn(grid, image, target, mask, target_mask, sector, roi, torch.zeros_like(image), empty, empty)
        wrong_grid = (-grid).requires_grad_(True)
        wrong, _ = loss_fn(wrong_grid, image, target, mask, target_mask, sector, roi, torch.zeros_like(image), empty, empty)
        self.assertLess(correct.item(), .01)
        self.assertGreater(wrong.item(), correct.item()+.5)
        wrong.backward()
        self.assertTrue(torch.isfinite(wrong_grid.grad).all())
        self.assertEqual(bending_energy(grid).item(), 0.)

    def test_anchor_budget_and_unlabeled_image_coverage(self):
        sample = dict(id="fixed", images=np.empty((34, 1)), mask_frame_indices=np.array([0, 16, 33]))
        seen = set()
        for epoch in range(16):
            targets = training_targets(sample, epoch, 0)
            self.assertEqual(targets[:2], [16, 33])
            self.assertEqual(len(set(targets)), 4)
            self.assertNotIn(0, targets)
            self.assertEqual(targets, training_targets(sample, epoch, 0))
            seen.update(targets)
        self.assertEqual(seen, set(range(1, 34)))

    def test_predicted_wall_endcaps_and_island_are_excluded(self):
        y, x = np.mgrid[:128, :128]
        radius = np.hypot(x-64, y-64)
        angle = np.abs(np.arctan2(x-64, -(y-64)))
        mask = (radius >= 30) & (radius <= 43) & (angle < 2*np.pi/3)
        mask[110:114, 110:114] = True
        observation = wall_observation(mask, np.ones_like(mask), max_points=128)
        self.assertEqual(observation["status"], "ok")
        self.assertTrue(observation["mask"][111, 111])
        self.assertFalse(observation["component"][111, 111])
        distances = np.linalg.norm(observation["boundary"][:, None]-observation["endpoints"][None], axis=-1)
        self.assertTrue((distances[observation["valid"]] > observation["cap_radii"]).all())
        self.assertGreater(observation["valid_fraction"], 0.)
        self.assertLess(observation["valid_fraction"], 1.)
        ring = (radius >= 30) & (radius <= 43)
        unavailable = wall_observation(ring, np.ones_like(ring))
        self.assertEqual(unavailable["status"], "no_two_skeleton_endpoints")
        self.assertFalse(unavailable["valid"].any())


if __name__ == "__main__":
    unittest.main()
