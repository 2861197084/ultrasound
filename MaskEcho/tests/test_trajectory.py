"""轨迹约束、不同时间基与联合校正。"""

import unittest

import torch

from maskecho.geometry.constraints import TrajectoryConstraints
from maskecho.geometry.grid import control_coordinates, difference_laplacian
from maskecho.geometry.speckle import (
    _apply_metric,
    _curvature_operator,
    _local_motion,
    _patch_system,
    _preconditioner,
    _refit_scale,
    _stationary_residual,
    _wall_normal_metric,
    fit_motion,
    motion_fit_config,
)
from maskecho.geometry.trajectory import (
    TrajectoryCorrector,
    cardiac_phase_basis,
    mask_anchor_basis,
)


class MotionFitTests(unittest.TestCase):
    def test_wall_stage_separates_texture_support_and_local_weights(self):
        torch.manual_seed(39)
        times = torch.arange(6).float()
        video = torch.rand(6, 1, 64, 64)
        grids = torch.zeros(6, 2, 5, 5)
        wall = torch.zeros_like(video[:1])
        wall[..., 26:40] = 1
        fit = motion_fit_config("texture")
        raw = fit_motion(video, None, times, grids, **fit)
        guided = fit_motion(video, None, times, grids, wall_probability=wall, **fit)
        for stage, base, weights in (("texture", guided, None), ("local", raw, wall), (None, guided, wall)):
            result = fit_motion(
                video, None, times, grids, wall_probability=wall, local_fit="mean", wall_stage=stage, **fit
            )
            torch.testing.assert_close(result, _local_motion(base, weights, 1, "mean"))
        with self.assertRaisesRegex(ValueError, "Wall-stage"):
            fit_motion(video, None, times, grids, wall_probability=wall, wall_stage="local", **fit)

    def test_stationary_residual_separates_fixed_pattern_from_moving_texture(self):
        torch.manual_seed(11)
        texture = torch.rand(1, 1, 65, 65)
        video = torch.cat([texture.roll(2 * i, -1) for i in range(7)])
        fixed = (torch.arange(65) * (torch.pi / 7)).sin().expand_as(texture)
        shifts = torch.zeros(7, 2, 9, 9)
        shifts[:, 0] = (2 * torch.arange(7))[:, None, None]
        sector = torch.ones_like(texture)
        for pattern in (fixed, torch.zeros_like(fixed)):
            actual = _stationary_residual(video + pattern, sector, shifts)
            torch.testing.assert_close(actual[..., 16:-16], pattern[..., 16:-16], atol=2e-5, rtol=0)
        same = texture.expand_as(video)
        actual = _stationary_residual(same, sector, torch.zeros_like(shifts))
        torch.testing.assert_close(actual, torch.zeros_like(texture), atol=2e-5, rtol=0)

    def test_local_motion_smooths_noise_and_preserves_affine_wall_deformation(self):
        torch.manual_seed(44)
        wall = torch.rand(1, 1, 96, 96)
        x, y = control_coordinates(torch.empty(13, 13), 96).unbind(-1)
        affine = torch.stack((x + 2 * y - 97, y - 3 * x))[None] / 32
        noisy = affine + torch.randn_like(affine)
        for scale in (1, 2):
            actual = _local_motion(affine, wall, scale, "affine")
            torch.testing.assert_close(actual, affine, atol=5e-5, rtol=0)
            for method in ("mean", "affine"):
                smoothed = _local_motion(noisy, wall, scale, method)
                self.assertLess((smoothed - affine).square().mean(), (noisy - affine).square().mean())
                constant = torch.full_like(affine, 2.0)
                torch.testing.assert_close(_local_motion(constant, None, scale, method), constant)

    def test_motion_fit_settings_round_trip_with_local_regression(self):
        times = torch.arange(4).float()
        video = torch.zeros(4, 1, 64, 64)
        grids = times[:, None, None, None].expand(-1, 2, 5, 5)
        for method in ("mean", "affine"):
            cfg = motion_fit_config("texture", local_fit=method, refit_scale=True, velocity_curvature=0.01)
            self.assertEqual(cfg, motion_fit_config(**cfg))
            actual = fit_motion(video, None, times, grids, **cfg)
            torch.testing.assert_close(actual, grids, atol=1e-4, rtol=0)

    def test_refit_scale_matches_one_parameter_least_squares_after_last_update(self):
        torch.manual_seed(61)
        links = torch.eye(5)[:, 1:].diff(dim=0)
        current = torch.randn(4, 2 * 7 * 7)
        increment = 0.3 * torch.randn_like(current)
        gx, gy = torch.randn(2, 4, 7, 7)
        dx, dy = (links @ (current - increment - 1.14 * current)).view(4, 2, 7, 7).unbind(1)
        residual = dx * gx + dy * gy
        system = gx.square(), gx * gy, gy.square(), gx * residual, gy * residual
        actual = _refit_scale(current, increment, links, system)
        torch.testing.assert_close(actual, 1.14 * current)
        no_texture = tuple(torch.zeros_like(t) for t in system)
        torch.testing.assert_close(_refit_scale(current, increment, links, no_texture), current)

    def test_regional_scale_shares_time_not_opposite_wall_amplitudes(self):
        links = torch.eye(5)[:, 1:].diff(dim=0)
        t = torch.arange(1, 5).float().view(4, 1, 1, 1)
        current = t.expand(-1, 2, 7, 16).reshape(4, -1)
        change = torch.full((4, 7, 16), 0.12)
        change[:, :, 8:] *= -1
        residual = -0.25 - change
        ones, zeros = torch.ones_like(change), torch.zeros_like(change)
        system = (ones, zeros, zeros, residual, zeros)
        increment = 0.25 * current
        shared = _refit_scale(current, increment, links, system)
        torch.testing.assert_close(shared, current)
        local = _refit_scale(current, increment, links, system, regional=True).view(4, 2, 7, 16)
        torch.testing.assert_close(local[..., :4], 1.12 * current.view_as(local)[..., :4])
        torch.testing.assert_close(local[..., -4:], 0.88 * current.view_as(local)[..., -4:])
        no_texture = (zeros,) * 5
        unchanged = _refit_scale(current, increment, links, no_texture, regional=True)
        torch.testing.assert_close(unchanged, current)

    def test_wall_anchor_is_strong_across_a_straight_wall_and_isotropic_away(self):
        wall = torch.zeros(1, 1, 112, 112)
        wall[:, :, :, 48:65] = 1
        metric = _wall_normal_metric(wall, (15, 15))
        value = torch.ones(2, 2, 15, 15)
        anchored = _apply_metric(value.flatten(1), metric).reshape_as(value)
        torch.testing.assert_close(anchored[:, 0], value[:, 0])
        torch.testing.assert_close(anchored[:, :, :, 0], value[:, :, :, 0])
        self.assertLess(anchored[:, 1, :, 7].max(), 0.02)
        swap = _wall_normal_metric(wall.transpose(-2, -1), (15, 15))
        rotated = _apply_metric(value.flatten(1), swap).reshape_as(value)
        torch.testing.assert_close(anchored.flip(1).transpose(-1, -2), rotated)

    def test_directional_anchor_requires_prediction_and_preserves_stationary_motion(self):
        video = torch.zeros(4, 1, 64, 64)
        grids = torch.zeros(4, 2, 5, 5)
        times = torch.arange(4).float()
        cfg = motion_fit_config("texture")
        with self.assertRaisesRegex(ValueError, "Directional"):
            fit_motion(video, None, times, grids, wall_normal=True, **cfg)
        wall = torch.rand_like(video[:1])
        actual = fit_motion(video, None, times, grids, wall_probability=wall, wall_normal=True, **cfg)
        torch.testing.assert_close(actual, grids)

    def test_velocity_curvature_is_affine_invariant_and_matches_hessian_energy(self):
        torch.manual_seed(36)
        value = torch.randn(3, 8, 11, dtype=torch.float64, requires_grad=True)
        terms = value.diff(n=2, dim=-2).square().sum() + value.diff(n=2, dim=-1).square().sum()
        energy = terms / 2 + value.diff(dim=-1).diff(dim=-2).square().sum()
        reference = torch.autograd.grad(energy, value)[0]
        torch.testing.assert_close(_curvature_operator(value), reference, atol=1e-10, rtol=0)
        x, y = control_coordinates(value, (40, 72)).unbind(-1)
        torch.testing.assert_close(_curvature_operator(3 * x - 2 * y + 8), torch.zeros_like(x))

    def test_curvature_alone_preserves_constant_affine_velocity(self):
        times = torch.arange(5).float()
        video = torch.zeros(5, 1, 64, 64)
        x, y = control_coordinates(torch.empty(8, 8), 64).unbind(-1)
        velocity = torch.stack([x - 2 * y, x + y]) / 32
        grids = times[:, None, None, None] * velocity
        fit = motion_fit_config("texture", spatial=0, velocity_curvature=0.02)
        actual = fit_motion(video, None, times, grids, **fit)
        torch.testing.assert_close(actual, grids, atol=1e-4, rtol=0)

    def test_texture_support_changes_only_relative_patch_weights(self):
        warped = torch.zeros(2, 4, 5, 5)
        warped[:, (1, 3)] = 1
        warped[1, 0, :, :2] = -0.2
        warped[1, 0, :, 3:] = 0.2
        support = torch.full((1, 1, 5, 5), 0.1)
        original = _patch_system(warped, [1], 2, 1)
        uniform = _patch_system(warped, [1], 2, 1, support)
        torch.testing.assert_close(original, uniform)
        support[:, :, :, 3:] = 1
        weighted = _patch_system(warped, [1], 2, 1, support)
        self.assertAlmostEqual(float(original[3][0, 1, 1]), 0, places=6)
        self.assertGreater(weighted[3][0, 1, 1], 0.1)

    def test_motion_bending_inverse_matches_grid_operator(self):
        torch.manual_seed(35)
        t, h, w = 6, 7, 5
        temporal = torch.randn(t, t, dtype=torch.float64)
        temporal = temporal @ temporal.T + torch.eye(t, dtype=torch.float64) * 0.01
        value = torch.randn(t, 2 * h * w, dtype=torch.float64)
        curvature = difference_laplacian(difference_laplacian(value.view(-1, h, w)))
        rhs = temporal @ value + 0.01 * curvature.reshape_as(value)
        recovered = _preconditioner(temporal, 0.01, h, w)(rhs)
        torch.testing.assert_close(recovered, value, atol=1e-11, rtol=1e-11)

    def test_texture_follows_known_translation_without_end_closure(self):
        torch.manual_seed(22)
        frame = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 128, 128), 5, 1, 2)
        video = torch.cat([frame.roll((i, 2 * i), (-2, -1)) for i in range(10)])
        times = torch.arange(len(video)).float()
        truth = times[:, None, None, None] * torch.tensor([2.0, 1.0])[None, :, None, None]
        grids = (0.7 * truth).expand(-1, -1, 9, 9).contiguous()
        smooth = fit_motion(video, None, times, grids, **motion_fit_config("smooth"))
        aligned = fit_motion(video, None, times, grids, **motion_fit_config("texture"))
        torch.testing.assert_close(smooth, grids, atol=1e-4, rtol=0)
        self.assertEqual(aligned[0].count_nonzero(), 0)
        self.assertLess((aligned - truth)[:, :, 2:7, 2:7].norm(dim=1).mean(), 0.9)
        self.assertGreater(aligned[-1, 0, 4, 4], grids[-1, 0, 4, 4])

    def test_irregular_time_no_support_and_noisy_positions(self):
        times = torch.tensor([0.0, 0.04, 0.07, 0.12, 0.13])
        grids = (times * 45)[:, None, None, None].expand(-1, 2, 4, 4).clone()
        video = torch.rand(5, 1, 64, 64)
        sector = torch.zeros_like(video[:1], dtype=torch.bool)
        for mode in ("smooth", "texture"):
            actual = fit_motion(video, sector, times, grids, **motion_fit_config(mode))
            torch.testing.assert_close(actual, grids, atol=0.001, rtol=0)
        noisy = grids.clone()
        noisy[2] += 2
        smooth = fit_motion(video, sector, times, noisy, **motion_fit_config("smooth"))
        self.assertLess((grids - smooth).square().sum(), (noisy - grids).square().sum())
        self.assertEqual(smooth[0].count_nonzero(), 0)

    def test_reject_invalid_fit_parameters(self):
        self.assertIsNone(motion_fit_config(None))
        for mode, kwargs in (
            (None, dict(temporal=0.1)),
            ("smooth", dict(anchor=0)),
            ("texture", dict(temporal=float("nan"))),
            ("smooth", dict(spatial=-1)),
            ("texture", dict(velocity_curvature=-1)),
            (None, dict(velocity_curvature=0.1)),
            ("texture", dict(lags=[1, 1])),
            ("texture", dict(lags=[0, 3])),
            ("smooth", dict(lags=[1, 2])),
            ("smooth", dict(refit_scale=True)),
            ("texture", dict(refit_scale="after")),
            ("texture", dict(refit_scale="regional")),
            ("texture", dict(refit_scale="unknown", local_fit="mean")),
            ("texture", dict(local_fit="unsupported")),
            ("texture", dict(static_fraction=1.1)),
            ("texture", dict(static_compensated=True)),
            ("texture", dict(static_fraction=-0.1)),
            (None, dict(static_fraction=0.5)),
            ("smooth", dict(local_fit="mean")),
            ("texture", dict(passes=0)),
        ):
            with self.assertRaises(ValueError):
                motion_fit_config(mode, **kwargs)

    def test_no_texture_pairs_must_not_fall_back_to_smoothing(self):
        with self.assertRaisesRegex(ValueError, "No valid texture links"):
            fit_motion(
                torch.zeros(2, 1, 32, 32),
                None,
                torch.arange(2).float(),
                torch.zeros(2, 2, 3, 3),
                **motion_fit_config("texture", lags=[2, 4, 8]),
            )

    def test_zero_start_and_no_anchor_do_not_use_network_motion(self):
        torch.manual_seed(2)
        frame = torch.rand(1, 1, 64, 64)
        video = torch.cat([frame.roll(i, -1) for i in range(5)])
        times = torch.arange(len(video)).float()
        initial = torch.randn(5, 2, 5, 5)
        initial[0] = 0
        cfg = motion_fit_config("texture", anchor=0, zero_start=True)
        actual = fit_motion(video, None, times, initial, **cfg)
        reference = fit_motion(video, None, times, torch.zeros_like(initial), **cfg)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertGreater(actual[-1, 0, 2, 2], 2)

    def test_denser_motion_grid_preserves_translation_scale(self):
        video = torch.zeros(5, 1, 64, 64)
        times = torch.arange(len(video)).float()
        grids = times[:, None, None, None].expand(-1, 2, 5, 5)
        actual = fit_motion(video, None, times, grids, **motion_fit_config("texture", grid_scale=2))
        self.assertEqual(actual.shape, (5, 2, 9, 9))
        torch.testing.assert_close(actual[:, :, ::2, ::2], grids, atol=1e-4, rtol=0)


class TrajectoryTests(unittest.TestCase):
    def test_phase_basis_solver_matches_dense_normal_equation(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
        )
        grids = torch.zeros(4, 2, 3, 3, dtype=torch.float64)
        times, phases = [0.0, 0.1, 0.3, 0.7], [0, 2, 3]
        basis = cardiac_phase_basis(times, phases, dtype=grids.dtype)
        solver = TrajectoryCorrector(gn_steps=1, lambda_d=0.01, cg_rtol=1e-11, normalization="initial")
        grouped, _ = constraints._linearize(grids)
        blocks = [b for values in grouped.values() for b in values]
        coefficients = torch.eye(2 * grids[0].numel(), dtype=grids.dtype).reshape(-1, 2, *grids.shape[1:])
        lifted = torch.stack([torch.einsum("tk,kchw->tchw", basis, c) for c in coefficients])
        jacobian = torch.stack([torch.cat([b.j(x).flatten() for b in blocks]) for x in lifted], 1)
        residual = torch.cat([(b.scale * b.residual).flatten() for b in blocks])
        lift_matrix = lifted.flatten(1).T
        damping = solver.lambda_d / grids[1:].numel()
        exact = torch.linalg.solve(
            jacobian.T @ jacobian + damping * (lift_matrix.T @ lift_matrix), -jacobian.T @ residual
        )
        expected = (lift_matrix @ exact).reshape_as(grids)
        expected *= min(1.0, solver.max_update_px / expected.norm(dim=1).max().item())
        result = solver(
            grids, constraints, mode="cardiac_basis", timestamps=times, phase_frame_indices=phases
        )
        self.assertTrue(result.steps[0]["accepted"])
        self.assertTrue(result.steps[0]["converged"])
        expected *= result.steps[0]["step_scale"]
        torch.testing.assert_close(result.corrected, expected, atol=1e-8, rtol=1e-7)
        self.assertEqual(result.corrected[0].count_nonzero(), 0)

    def test_phase_correction_propagation_and_interpolation_control(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=0)
        )
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        times, phases = [0.0, 0.1, 0.4, 1.0], [0, 2, 3]
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        basis = cardiac_phase_basis(times, phases, dtype=grids.dtype)
        torch.testing.assert_close(basis, grids.new_tensor([[0, 0], [0.25, 0], [1, 0], [0, 1]]))
        shared = solver(
            grids, constraints, mode="cardiac_basis", timestamps=times, phase_frame_indices=phases
        )
        full = solver(grids, constraints, mode="joint")
        posthoc = solver(
            grids, constraints, mode="anchor_interpolation", timestamps=times, phase_frame_indices=phases
        )
        self.assertGreater(shared.corrected[1].norm().item(), 0)
        torch.testing.assert_close(shared.corrected[1], shared.corrected[2] * 0.25)
        self.assertEqual(full.corrected[1].count_nonzero(), 0)
        torch.testing.assert_close(
            posthoc.corrected, torch.einsum("tk,kchw->tchw", basis, full.corrected[phases[1:]])
        )
        self.assertEqual(posthoc.steps, [step for step in full.steps if step["frame"] in phases[1:]])
        _, normalizers = constraints._linearize(grids, False)
        _, after = constraints.loss(posthoc.corrected, False, normalizers)
        self.assertEqual(posthoc.after, {k: float(v) for k, v in after.items()})
        with self.assertRaisesRegex(ValueError, "phase indices"):
            solver(grids, constraints, mode="cardiac_basis")
        with self.assertRaisesRegex(ValueError, "full-cycle"):
            cardiac_phase_basis(times, [0, 1, 2])

    def test_mask_interpolation_uses_actual_labels_and_preserves_tail_motion(self):
        times, phases = [0.0, 0.1, 0.4, 0.7, 1.0], [0, 2, 4]
        grids = torch.zeros(5, 2, 5, 5, dtype=torch.float64)
        grids[:, 0] = torch.arange(5, dtype=grids.dtype).square()[:, None, None] * 0.05
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        torch.testing.assert_close(
            mask_anchor_basis(times, phases, dtype=grids.dtype),
            cardiac_phase_basis(times, phases, dtype=grids.dtype),
            atol=0,
            rtol=0,
        )
        for frames, expected in (
            ([0, 1, 2], [[0, 0], [1, 0], [0, 1], [0, 1], [0, 1]]),
            ([0, 2, 3], [[0, 0], [0.25, 0], [1, 0], [0, 1], [0, 1]]),
        ):
            with self.subTest(mask_frames=frames):
                constraints = self.trajectory_constraints(
                    dict(structure=0.1, region=0, boundary=1, relative=0, temporal=0), frames=frames, length=5
                )
                basis = mask_anchor_basis(times, frames, dtype=grids.dtype)
                torch.testing.assert_close(basis, grids.new_tensor(expected), atol=0, rtol=0)
                anchors = solver(grids, constraints, mode="anchor_only")
                result = solver(
                    grids,
                    constraints,
                    mode="anchor_interpolation",
                    timestamps=times,
                    phase_frame_indices=phases,
                )
                self.assertEqual(result.steps, anchors.steps)
                torch.testing.assert_close(
                    result.corrected[frames], anchors.corrected[frames], atol=1e-14, rtol=0
                )
                self.assertGreater((result.corrected[frames[1]] - grids[frames[1]]).norm().item(), 0)
                self.assertEqual(result.corrected[0].count_nonzero(), 0)
                last = frames[-1]
                tail = result.corrected[last:] - grids[last:]
                torch.testing.assert_close(tail, tail[:1].expand_as(tail), atol=1e-14, rtol=0)
                torch.testing.assert_close(
                    result.corrected[-1] - result.corrected[last], grids[-1] - grids[last], atol=1e-14, rtol=0
                )
                self.assertTrue(all(step["converged"] for step in result.steps))

    def test_anchor_only_preserves_unlabelled_motion_and_matches_anchor_solves(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=0)
        )
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        grids[1, 0] = torch.arange(5, dtype=grids.dtype).square()[None] * 0.1
        grids[2, 0], grids[3, 0] = 0.3, -0.2
        times, phases = [0.0, 0.1, 0.4, 1.0], [0, 2, 3]
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        anchors = solver(grids, constraints, mode="anchor_only")
        independent = solver(grids, constraints, mode="independent")
        interpolated = solver(
            grids, constraints, mode="anchor_interpolation", timestamps=times, phase_frame_indices=phases
        )
        self.assertTrue(torch.equal(anchors.corrected[:2], grids[:2]))
        self.assertGreater((independent.corrected[1] - grids[1]).norm().item(), 0)
        self.assertGreater((interpolated.corrected[1] - grids[1]).norm().item(), 0)
        torch.testing.assert_close(
            anchors.corrected[phases], interpolated.corrected[phases], rtol=0, atol=1e-14
        )
        self.assertTrue(torch.equal(anchors.corrected[phases], independent.corrected[phases]))
        self.assertEqual(anchors.steps, interpolated.steps)
        self.assertEqual(anchors.steps, [s for s in independent.steps if s["frame"] in phases[1:]])
        self.assertTrue(all(s["converged"] for s in anchors.steps))
        _, normalizers = constraints._linearize(grids, False)
        _, after = constraints.loss(anchors.corrected, False, normalizers)
        self.assertEqual(anchors.after, {k: float(v) for k, v in after.items()})

    def test_five_masks_calibrate_every_anchor_and_interpolate_by_actual_timestamps(self):
        frames, phases = [0, 1, 3, 4, 6], [0, 3, 6]
        times = [0.0, 0.1, 0.2, 0.4, 0.5, 0.7, 1.0]
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=0), frames=frames, length=7
        )
        grids = torch.zeros(7, 2, 5, 5, dtype=torch.float64)
        solver = TrajectoryCorrector(gn_steps=1, cg_rtol=1e-11, normalization="initial")
        anchors = solver(grids, constraints, mode="anchor_only")
        result = solver(
            grids, constraints, mode="anchor_interpolation", timestamps=times, phase_frame_indices=phases
        )
        self.assertEqual({step["frame"] for step in result.steps}, set(frames[1:]))
        self.assertEqual(result.steps, anchors.steps)
        torch.testing.assert_close(result.corrected[frames], anchors.corrected[frames], atol=1e-14, rtol=0)
        self.assertEqual(result.corrected[0].count_nonzero(), 0)
        self.assertTrue(all(anchors.corrected[t].norm() > 0 for t in frames[1:]))
        torch.testing.assert_close(
            result.corrected[2], anchors.corrected[1] * (2 / 3) + anchors.corrected[3] / 3
        )
        torch.testing.assert_close(
            result.corrected[5], anchors.corrected[4] * 0.6 + anchors.corrected[6] * 0.4
        )
        self.assertFalse(result.corrected.requires_grad)

    def test_anchor_only_rejects_temporal_coupling_and_legacy_normalization(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=0)
        )
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "initial normalization and zero temporal weight"):
            TrajectoryCorrector(normalization="legacy")(grids, constraints, mode="anchor_only")
        constraints.weights["temporal"] = 1
        with self.assertRaisesRegex(ValueError, "initial normalization and zero temporal weight"):
            TrajectoryCorrector(normalization="initial")(
                grids, constraints, mode="anchor_only", temporal_links=False
            )

    @staticmethod
    def trajectory_constraints(weights=None, frames=(0, 2, 3), length=4):
        size = 32
        x = torch.arange(size).float()[None].expand(size, -1)
        y = x.T
        edges = [13.5] + [17.5] * (len(frames) - 1)
        masks = torch.stack([x < edge + 0.5 for edge in edges])[:, None]
        observations = [
            dict(
                distance=x - edge,
                boundary=torch.stack((torch.full((12,), 13.5), torch.linspace(5, 26, 12)), 1),
                valid=torch.ones(12, dtype=torch.bool),
                target_valid=torch.ones(size, size, dtype=torch.bool),
            )
            for edge in edges
        ]
        features = torch.stack((x / size, y / size, torch.ones_like(x)))[None].expand(length, -1, -1, -1)
        return TrajectoryConstraints.from_masks(
            masks,
            frames,
            torch.ones(size, size, dtype=torch.bool),
            features,
            feature_stride=1,
            observations=observations,
            weights=weights,
            region_points=32,
            temporal_points=32,
            near_groups=3,
            near_group_size=4,
        )

    def test_joint_calibration_propagates_without_sequential_independent_leakage(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
        )
        grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64)
        solver = TrajectoryCorrector(lambda_d=1e-6)
        joint = solver(grids, constraints)
        independent = solver(grids, constraints, mode="independent")
        self.assertGreater(joint.corrected[1, 0].mean().item(), 0.5)
        torch.testing.assert_close(independent.corrected[1], grids[1], atol=0, rtol=0)
        self.assertLess(joint.after["boundary"], joint.before["boundary"])
        self.assertFalse(joint.corrected.requires_grad)
        self.assertFalse(joint.corrected[0].count_nonzero())
        disconnected = solver(grids, constraints, temporal_links=False)
        separate = solver(grids, constraints, temporal_links=False, mode="independent")
        torch.testing.assert_close(disconnected.corrected, separate.corrected, atol=1e-5, rtol=1e-5)

    def test_disconnected_frames_have_independent_acceptance_decisions(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
        )
        # frame 2 的边界正好贴着有效域；向目标移动会失去观测。frame 3 没有此限制。
        constraints.boundary_points[:, 0] = 13.0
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
        constraints.weights["temporal"] = 0.0
        zero_weight = solver(grids, constraints, temporal_links=True)
        zero_weight_separate = solver(grids, constraints, temporal_links=True, mode="independent")
        torch.testing.assert_close(zero_weight.corrected, disconnected.corrected, atol=0, rtol=0)
        torch.testing.assert_close(zero_weight.corrected, zero_weight_separate.corrected, atol=0, rtol=0)
        self.assertEqual(zero_weight.steps, disconnected.steps)

    def test_initial_normalization_stays_fixed_when_observations_increase(self):
        for mode in ("independent", "joint", "block_diagonal"):
            with self.subTest(mode=mode):
                constraints = self.trajectory_constraints(
                    dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
                )
                constraints.boundary_points[:, 0] = torch.linspace(13, 16, 12)
                for observation in constraints.observations[1:]:
                    observation["target_valid"][:, :15] = False
                grids = torch.zeros(4, 2, 5, 5, dtype=torch.float64, requires_grad=True)
                _, initial_counts = constraints._linearize(grids)
                result = TrajectoryCorrector(lambda_d=1e-6, normalization="initial")(
                    grids, constraints, mode=mode
                )
                _, final_counts = constraints._linearize(result.corrected)
                self.assertGreater(final_counts["boundary"], initial_counts["boundary"])
                self.assertTrue(all(step["normalization_counts"] == initial_counts for step in result.steps))
                _, expected_after = constraints.loss(result.corrected, normalizers=initial_counts)
                self.assertEqual(result.after, {key: float(value) for key, value in expected_after.items()})
                self.assertFalse(result.corrected.requires_grad)
                self.assertTrue(torch.isfinite(result.corrected).all())
                self.assertFalse(result.corrected[0].count_nonzero())
                (grids[1:] - result.corrected[1:]).square().mean().backward()
                self.assertTrue(torch.isfinite(grids.grad).all())
                self.assertGreater(grids.grad.abs().sum().item(), 0)
                if mode == "joint":
                    legacy = TrajectoryCorrector(lambda_d=1e-6)(grids, constraints)
                    explicit = TrajectoryCorrector(lambda_d=1e-6, normalization="legacy")(grids, constraints)
                    torch.testing.assert_close(legacy.corrected, explicit.corrected, atol=0, rtol=0)
                    self.assertEqual(legacy.steps, explicit.steps)
                    self.assertTrue(
                        all(
                            step["normalization_counts"] == step["active_observations"]
                            for step in legacy.steps
                        )
                    )

    def test_block_diagonal_matches_explicit_normal_matrix_blocks(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
        )
        grids = torch.zeros(4, 2, 3, 3, dtype=torch.float64)
        solver = TrajectoryCorrector(gn_steps=1, lambda_d=0.01, cg_rtol=1e-11, normalization="initial")
        grouped, _ = constraints._linearize(grids)
        blocks = [block for values in grouped.values() for block in values]
        basis = torch.eye(grids[1:].numel(), dtype=grids.dtype).reshape(-1, *grids[1:].shape)
        jacobian = torch.stack(
            [
                torch.cat([block.j(torch.cat((grids[:1], direction))).flatten() for block in blocks])
                for direction in basis
            ],
            1,
        )
        residual = torch.cat([(block.scale * block.residual).flatten() for block in blocks])
        damping = solver.lambda_d / grids[1:].numel()
        hessian = jacobian.T @ jacobian + damping * torch.eye(len(basis), dtype=grids.dtype)
        rhs = -jacobian.T @ residual
        width = grids[1].numel()
        self.assertGreater(hessian[:width, width : 2 * width].abs().max().item(), 1e-6)
        expected = torch.zeros_like(grids)
        for frame in range(1, len(grids)):
            segment = slice((frame - 1) * width, frame * width)
            expected[frame] = torch.linalg.solve(hessian[segment, segment], rhs[segment]).reshape_as(
                grids[frame]
            )
        cap = min(1.0, solver.max_update_px / expected.norm(dim=1).max().item())
        result = solver(grids, constraints, mode="block_diagonal")
        self.assertTrue(result.steps[0]["accepted"])
        expected *= cap * result.steps[0]["step_scale"]
        torch.testing.assert_close(result.corrected, expected, atol=1e-8, rtol=1e-7)
        # 未标注帧初始残差为零，本次 GN 不能读到已校准的邻帧。
        torch.testing.assert_close(result.corrected[1], grids[1], atol=0, rtol=0)
        step = result.steps[0]
        self.assertEqual([block["frame"] for block in step["block_cg"]], [1, 2, 3])
        self.assertEqual(step["iterations"], sum(block["iterations"] for block in step["block_cg"]))

    def test_block_diagonal_and_joint_agree_without_cross_frame_hessian(self):
        constraints = self.trajectory_constraints(
            dict(structure=0.1, region=0, boundary=1, relative=0, temporal=100)
        )
        constraints.features.fill_(1.0)  # 时间项保留，但常值特征的跨帧 Hessian 为零。
        torch.manual_seed(18)
        grids = torch.randn(4, 2, 5, 5, dtype=torch.float64) * 0.03
        grids[0] = 0
        solver = TrajectoryCorrector(gn_steps=2, cg_rtol=1e-11, normalization="initial")
        joint = solver(grids, constraints)
        block = solver(grids, constraints, mode="block_diagonal")
        torch.testing.assert_close(block.corrected, joint.corrected, atol=1e-8, rtol=1e-8)
        self.assertEqual(len(joint.steps), len(block.steps))
        self.assertTrue(all("block_cg" in step for step in block.steps))
        self.assertEqual(
            [step["accepted"] for step in block.steps], [step["accepted"] for step in joint.steps]
        )
        for normalization in ("legacy", "initial"):
            for zero_weight in (False, True):
                constraints.weights["temporal"] = 0.0 if zero_weight else 100.0
                solver = TrajectoryCorrector(gn_steps=1, normalization=normalization)
                results = [
                    solver(grids, constraints, temporal_links=zero_weight, mode=mode)
                    for mode in ("independent", "joint", "block_diagonal")
                ]
                for result in results[1:]:
                    torch.testing.assert_close(result.corrected, results[0].corrected, atol=0, rtol=0)
                    self.assertEqual(result.steps, results[0].steps)

    def test_trajectory_jacobians_direct_loss_and_detached_targets(self):
        constraints = self.trajectory_constraints()
        nodes = control_coordinates(torch.zeros(2, 5, 5, dtype=torch.float64), 32)
        matrix = nodes.new_tensor([[0.85, 0.12], [-0.06, 1.1]])
        affine = (nodes @ matrix.T + nodes.new_tensor([2.0, -1.0]) - nodes).permute(2, 0, 1)
        affine_grids = torch.stack((torch.zeros_like(affine), affine, affine * 1.1, affine * 0.7))
        self.assertLess(float(constraints.loss(affine_grids)[1]["structure"]), 1e-20)
        torch.manual_seed(1)
        grids = torch.randn(4, 2, 5, 5, dtype=torch.float64) * 0.08 + 0.2
        grids[0] = 0
        direction = torch.randn_like(grids)
        direction[0] = 0
        blocks, _ = constraints._linearize(grids)
        plus, _ = constraints._linearize(grids + 1e-6 * direction)
        minus, _ = constraints._linearize(grids - 1e-6 * direction)
        for key, values in blocks.items():
            for block, a, b in zip(values, plus[key], minus[key]):
                probe = torch.randn_like(block.residual)
                torch.testing.assert_close(
                    (block.j(direction) * probe).sum(),
                    (direction * block.jt(probe)).sum(),
                    atol=1e-10,
                    rtol=1e-10,
                )
                finite = block.scale * (a.residual - b.residual) / (2e-6)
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
        (grids[1:] - target[1:]).square().mean().backward()
        self.assertTrue(torch.isfinite(grids.grad).all())
        self.assertGreater(grids.grad.abs().sum().item(), 0)

    def test_diagnostic_separates_output_gradient_from_correction_pullback(self):
        from maskecho.diagnostics.mechanism import loss_gradient_paths

        initial = torch.linspace(0.3, 1.2, 18).reshape(2, 3, 3).requires_grad_(True)

        def components(grid):
            return dict(
                image=grid.square().mean(), mask=2 * (grid - 0.2).abs().mean(), boundary=grid.sum() * 0
            )

        _, identity = loss_gradient_paths(initial, initial, components)
        for paths in identity.values():
            torch.testing.assert_close(paths["direct"], paths["output"], rtol=0, atol=0)
            torch.testing.assert_close(paths["direct"], paths["through"], rtol=0, atol=0)
        corrected = 0.25 * initial + 0.5
        metrics, gradients = loss_gradient_paths(initial, corrected, components)
        for paths in gradients.values():
            torch.testing.assert_close(paths["through"], 0.25 * paths["output"])
        self.assertAlmostEqual(
            metrics["components"]["total"]["comparisons"]["output_to_through"]["norm_ratio"], 0.25
        )
        self.assertTrue(metrics["components"]["boundary"]["paths"]["through"]["zero"])
        self.assertIsNone(metrics["components"]["boundary"]["comparisons"]["output_to_through"]["cosine"])
        self.assertFalse(torch.allclose(gradients["image"]["direct"], gradients["image"]["output"]))


if __name__ == "__main__":
    unittest.main()
