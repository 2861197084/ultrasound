"""区域语义、时序约束及整周期梯度。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from maskecho.augmentation import correspondence
from maskecho.geometry.calibration import observation_tensors
from maskecho.geometry.grid import bilinear_sample, control_coordinates
from maskecho.geometry.observations import (
    matching_roi,
    sample_observations,
    wall_observation,
)
from maskecho.losses.motion import MotionLoss, temporal_deformation_loss, wall_arc_loss
from maskecho.models.fusion import FEATURES, fuse_motion
from maskecho.training import step as cycle_step
from maskecho.training.fusion import fit_coefficients, mask_equations
from maskecho.training.sampling import cycle_order, training_exam_subset
from maskecho.training.step import sequence_update


class CycleTrainingTests(unittest.TestCase):
    def test_mask_fusion_uses_only_regions_and_recovers_translation(self):
        mask = np.zeros((180, 180), bool)
        mask[35:145, 30:48] = mask[35:145, 121:139] = mask[30:48, 30:139] = True
        moved = np.roll(mask, (-6, 4), axis=(0, 1))
        sample = dict(masks=np.stack((mask, moved))[:, None], sector_mask=np.ones_like(mask))
        network = torch.zeros(2, 2, 7, 7)
        network[1] = torch.tensor([4.0, -6.0])[:, None, None]
        texture = torch.zeros(2, 2, 13, 13)
        texture[1] = network[1, :, :1, :1] * 0.8
        equations = mask_equations(texture, network, sample)
        self.assertEqual(len(equations), 2)
        solution = fit_coefficients(equations, ridge=0.05)
        prediction = fuse_motion(texture, network, solution["coefficients"])
        self.assertFalse(prediction[0].any())
        self.assertLess(solution["objective"][-1], solution["objective"][0])
        self.assertLess((prediction[1] - network[1, :, :1, :1]).abs().max(), 0.5)
        self.assertEqual(len(solution["coefficients"]), len(FEATURES))
        only = fit_coefficients(equations, ridge=0.05, texture_only=True)
        self.assertEqual(only["coefficients"][4:], [0.0] * 4)
        self.assertEqual(only["fitted_features"], list(FEATURES[:4]))
        self.assertLess(only["objective"][-1], only["objective"][0])
        with self.assertRaises(ValueError):
            fit_coefficients(equations, ridge=0)
        with self.assertRaises(ValueError):
            fuse_motion(texture, network, solution["coefficients"][:-1])

    def test_mask_arc_follows_translation_and_constrains_only_the_tangent(self):
        mask = np.zeros((180, 180), bool)
        mask[35:145, 30:48] = mask[35:145, 121:139] = True
        mask[30:48, 30:139] = True
        moved = np.roll(mask, (-6, 4), axis=(0, 1))
        sample = dict(masks=np.stack((mask, moved))[:, None], sector_mask=np.ones_like(mask))
        observations = sample_observations(sample, include_arc=True)
        arcs = torch.from_numpy(np.stack([obs["wall_arc"] for obs in observations]))
        self.assertLess(arcs[0, 0, 0], arcs[0, -1, 0])
        shift = torch.tensor([4.0, -6.0])
        torch.testing.assert_close(arcs[1] - arcs[0], shift.expand_as(arcs[0]), atol=2e-5, rtol=0)
        grids = torch.zeros(2, 2, 5, 5)
        grids[1] = shift[:, None, None]
        self.assertLess(wall_arc_loss(grids, arcs, 180), 1e-8)
        grids.zero_().requires_grad_()
        wall_arc_loss(grids, arcs, 180).backward()
        self.assertFalse(grids.grad[0].any())
        self.assertGreater(grids.grad[1].norm(), 0)
        straight = torch.tensor([[[20.0, 40.0], [60.0, 40.0], [100.0, 40.0]]]).repeat(2, 1, 1)
        straight[1, :, 1] += 10
        self.assertEqual(wall_arc_loss(grids, straight, 180).item(), 0)
        with self.assertRaises(ValueError):
            sample_observations(dict(sample, mask_semantics="lv_cavity"), include_arc=True)

    def test_nested_exam_subsets_preserve_whole_exams_and_full_update_budget(self):
        rows = [dict(split="train", fold=i % 3, exam_id=f"e{i}", id=i) for i in range(12)]
        rows.append(dict(rows[1], id=12))
        small, medium, full = [training_exam_subset(rows, n, 17) for n in (3, 6, 12)]
        self.assertEqual(full, rows)
        self.assertEqual({r["fold"] for r in small}, {0, 1, 2})
        self.assertTrue(all(r in medium for r in small))
        for subset in (small, medium, full):
            self.assertEqual(rows[1] in subset, rows[-1] in subset)
            order = cycle_order(len(subset), len(rows), np.random.default_rng(12))
            self.assertEqual(len(order), len(rows))
            self.assertEqual(sorted(order[: len(subset)]), list(range(len(subset))))
            self.assertLessEqual(np.ptp(np.bincount(order)), 1)
        self.assertEqual(order, np.random.default_rng(12).permutation(len(rows)).tolist())
        for invalid in (rows + [dict(rows[0], split="test")], rows + [dict(rows[0], fold=1)]):
            with self.assertRaisesRegex(ValueError, "one fold"):
                training_exam_subset(invalid, 3, 17)
        with self.assertRaisesRegex(ValueError, "training exams"):
            training_exam_subset(rows, 13, 17)

    def test_contour_labels_do_not_create_area_supervision(self):
        size = 32
        objective = MotionLoss(dict(boundary=0.01, bending=0.001, outside=0.01), size=size)
        image = torch.rand(1, 1, size, size)
        source = torch.zeros_like(image)
        source[..., 6:27, 10] = 1
        target = source.roll(3, dims=-1)
        sector = torch.ones_like(image)
        grid = torch.zeros(2, 5, 5, requires_grad=True)
        arguments = (
            grid,
            image,
            image.roll(3, dims=-1),
            source,
            target,
            sector,
            sector,
            torch.zeros_like(image),
            {"status": "unlabeled"},
            {"status": "unlabeled"},
        )
        total, components = objective(
            *arguments, return_components=True, mask_semantics="lv_endocardial_contour"
        )
        self.assertEqual(float(components["mask"]), 0.0)
        self.assertGreater(float(objective(*arguments, return_components=True)[1]["mask"]), 0.0)
        total.backward()
        self.assertTrue(torch.isfinite(grid.grad).all())

    def test_cavity_observations_do_not_use_wall_skeleton_or_cap_boundary(self):
        masks = np.zeros((2, 1, 64, 64), bool)
        masks[:, :, 15:50, 20:44] = True
        sector = np.ones((64, 64), bool)
        sample = dict(
            mask_semantics="lv_cavity",
            masks=masks,
            sector_mask=sector,
            boundary_valid_masks=np.zeros((2, 64, 64), bool),
        )
        sample["boundary_valid_masks"][:, 21:] = True
        with patch(
            "maskecho.geometry.observations.skeletonize",
            side_effect=AssertionError("Cavity must not be skeletonized"),
        ):
            observations = sample_observations(sample)
        for observation in observations:
            self.assertEqual(observation["status"], "ok")
            valid_boundary = observation["boundary"][observation["valid"]]
            self.assertTrue((valid_boundary[:, 1] >= 21).all())
            self.assertFalse(observation["target_valid"][15, 32])
            self.assertTrue(observation["target_valid"][49, 32])
        sample["boundary_valid_masks"][:] = False
        self.assertTrue(
            all(obs["status"] == "no_valid_material_boundary" for obs in sample_observations(sample))
        )
        legacy = dict(masks=masks, sector_mask=sector)
        original = wall_observation(masks[0, 0], sector)
        for key, value in sample_observations(legacy)[0].items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, original[key])
            else:
                self.assertEqual(value, original[key])
        expected = (distance_transform_edt(~masks[0, 0]) <= 16) & sector
        np.testing.assert_array_equal(matching_roi(legacy, 0), expected)
        with self.assertRaisesRegex(ValueError, "exterior matching ROI"):
            matching_roi(sample, 0)
        sample["matching_rois"] = np.stack([expected & ~mask for mask in masks])
        np.testing.assert_array_equal(matching_roi(sample, 0), expected & ~masks[0, 0])

    def test_texture_objectives_share_explicit_cavity_exterior_roi(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(2, 2, 5, 5))
                self.local = torch.nn.Conv2d(1, 8, 3, stride=8, padding=1)

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=torch.cat((self.fields[:1] * 0, self.fields[1:])))

        size = 128
        masks = np.zeros((2, 1, size, size), bool)
        masks[:, :, 40:88, 40:88] = True
        rois = np.stack([(distance_transform_edt(~mask) <= 16) & ~mask for mask in masks[:, 0]])[:, None]
        sample = dict(
            id="cavity",
            images=np.random.default_rng(1).integers(0, 256, (2, 1, size, size), dtype=np.uint8),
            sector_mask=np.ones((size, size), bool),
            masks=masks,
            mask_frame_indices=np.array([0, 1]),
            timestamps=np.array([0.0, 0.2]),
            mask_semantics="lv_cavity",
            matching_rois=rois,
            boundary_valid_masks=np.zeros((2, size, size), bool),
        )
        cfg = dict(
            variant="P0",
            encode_chunk_size=1,
            gradient_clip=100.0,
            seed=0,
            loss=dict(boundary=0.01, bending=0.001, outside=0.01),
            synthetic_correspondence_weight=0.08,
            synthetic_correspondence=dict(correspondence.SYNTHETIC_CORRESPONDENCE),
        )
        model, loss = Proposal(), MotionLoss(cfg["loss"], size=size)
        with (
            patch.object(loss, "forward", wraps=loss.forward) as objective,
            patch(
                "maskecho.losses.correspondence.synthetic_pair", wraps=correspondence.synthetic_pair
            ) as synthetic,
        ):
            result = sequence_update(
                model,
                sample,
                cfg,
                torch.optim.SGD(model.parameters(), lr=0.0),
                loss,
                torch.device("cpu"),
                update_index=1,
            )
        np.testing.assert_array_equal(objective.call_args.args[6].numpy()[0, 0], rois[0, 0])
        np.testing.assert_array_equal(synthetic.call_args.args[2].numpy()[0, 0], rois[0, 0])
        self.assertGreater(result["loss"]["synthetic_correspondence"], 0.0)
        self.assertEqual(result["loss"]["boundary"], 0.0)
        self.assertGreater(model.local.weight.grad.abs().sum().item(), 0.0)

    def test_full_sequence_training_reaches_network(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(4, 2, 5, 5))

            def forward_sequence(self, video, sector, times, **kwargs):
                self.frames_seen = len(video)
                return dict(grids=torch.cat((self.fields[:1] * 0, self.fields[1:])))

        size = 32
        rng = np.random.default_rng(0)
        images = rng.integers(0, 256, (4, 1, size, size), dtype=np.uint8)
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 5:25, 5:12] = True
        masks[1:] = np.roll(masks[1:], 2, axis=-1)
        sample = dict(
            id="contract",
            images=images,
            sector_mask=np.ones((size, size), bool),
            masks=masks,
            mask_frame_indices=np.array([0, 2, 3]),
            timestamps=np.array([0.0, 0.03, 0.08, 0.1]),
        )
        cfg = dict(
            variant="P0",
            encode_chunk_size=1,
            gradient_clip=100.0,
            loss=dict(boundary=0.01, bending=0.001, outside=0.01),
        )
        model = Proposal()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        result = sequence_update(
            model,
            sample,
            cfg,
            optimizer,
            MotionLoss(cfg["loss"], size=size),
            torch.device("cpu"),
            [wall_observation(m[0], sample["sector_mask"]) for m in masks],
        )
        self.assertEqual(model.frames_seen, 4)
        self.assertEqual(result["frames"], 4)
        self.assertTrue(np.isfinite(result["loss"]["total"]))
        self.assertTrue(torch.isfinite(model.fields.grad).all())
        self.assertEqual(model.fields.grad[0].count_nonzero(), 0)
        self.assertGreater(model.fields.grad[1].abs().sum(), 0)  # 未标注图像参与运动训练。
        self.assertGreater(model.fields.grad[2:].abs().sum(), 0)

    def test_temporal_strain_preserves_rigid_motion_and_uses_actual_time(self):
        times = torch.tensor([8.0, 8.05, 8.17, 8.3, 8.5], dtype=torch.float64)
        phase = (times - times[0]) / (times[-1] - times[0])
        nodes = control_coordinates(torch.zeros(2, 5, 5, dtype=torch.float64), (33, 33))
        angle = phase.square() * 0.7
        rotation = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), dim=-1).reshape(
            -1, 2, 2
        )
        rigid = torch.einsum("tij,hwj->thwi", rotation, nodes) + phase[
            :, None, None, None
        ].square() * nodes.new_tensor([3.0, -2.0])
        support = torch.ones(33, 33, dtype=torch.bool)
        grid = (rigid - nodes).permute(0, 3, 1, 2)
        strain, stats = temporal_deformation_loss(grid, times, support)
        coordinates, _ = temporal_deformation_loss(grid, times, support, "coordinates")
        self.assertLess(float(strain), 1e-22)
        self.assertGreater(float(coordinates), 0.01)
        self.assertEqual(stats["edges"], 72)
        self.assertEqual(stats["nodes"], 25)
        for exponent, expected in ((1, 0.0), (2, 4 * 0.15**2)):
            # 各向同性拉伸使所有方向的应变相等，非均匀采样下仍有精确的解析加速度。
            grid = (0.15 * phase[:, None, None, None] ** exponent * nodes).permute(0, 3, 1, 2)
            loss, _ = temporal_deformation_loss(grid, times, support)
            rescaled, _ = temporal_deformation_loss(grid, times * 10 + 30, support)
            self.assertAlmostEqual(float(loss), expected, places=11)
            torch.testing.assert_close(loss, rescaled, rtol=1e-10, atol=1e-22)
        # 两端在心肌内而中间穿过心腔的边必须排除。
        support[15:18, :] = False
        _, restricted = temporal_deformation_loss(grid, times, support)
        self.assertLess(restricted["edges"], stats["edges"])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            temporal_deformation_loss(grid, times.flip(0), support)

    def test_temporal_deformation_reaches_shared_network_gradient(self):
        class SharedProposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.field = torch.nn.Parameter(torch.linspace(-0.2, 0.3, 50).reshape(2, 5, 5))

            def forward_sequence(self, video, sector, times, **kwargs):
                phase = ((times - times[0]) / (times[-1] - times[0])).float()
                return dict(grids=self.field[None] * phase[:, None, None, None].square())

        size, length = 32, 4
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 5:27, 5:19] = True
        sample = dict(
            id="temporal",
            images=np.random.default_rng(3).integers(0, 256, (length, 1, size, size), dtype=np.uint8),
            sector_mask=np.ones((size, size), bool),
            masks=masks,
            mask_frame_indices=np.array([0, 2, 3]),
            timestamps=np.array([0.0, 0.03, 0.08, 0.1]),
        )
        cfg = dict(
            variant="P0",
            encode_chunk_size=1,
            gradient_clip=100.0,
            loss=dict(boundary=0.01, bending=0.001, outside=0.01),
        )
        observations = [wall_observation(m[0], sample["sector_mask"]) for m in masks]
        loss_fn = MotionLoss(cfg["loss"], size=size)
        results = {}
        for mode in (None, "off", "strain", "coordinates"):
            model = SharedProposal()
            configuration = dict(cfg)
            if mode is not None:
                configuration.update(
                    temporal_deformation_mode="strain" if mode == "off" else mode,
                    temporal_deformation_weight=0.0 if mode == "off" else 0.3,
                )
            result = sequence_update(
                model,
                sample,
                configuration,
                torch.optim.SGD(model.parameters(), lr=0.0),
                loss_fn,
                torch.device("cpu"),
                observations,
            )
            results[mode] = (model.field.grad, result)
        torch.testing.assert_close(results[None][0], results["off"][0], rtol=0, atol=0)
        self.assertEqual(results[None][1], results["off"][1])
        for mode in ("strain", "coordinates"):
            direct = SharedProposal()
            grids = direct.forward_sequence(None, None, torch.as_tensor(sample["timestamps"]))["grids"]
            auxiliary, _ = temporal_deformation_loss(
                grids, sample["timestamps"], torch.as_tensor(masks[0, 0]), mode
            )
            (0.3 * auxiliary).backward()
            self.assertGreater(float(direct.field.grad.abs().sum()), 0)
            torch.testing.assert_close(
                results[mode][0], results[None][0] + direct.field.grad, rtol=2e-5, atol=2e-6
            )
            self.assertAlmostEqual(
                results[mode][1]["loss"]["total"] - results[None][1]["loss"]["total"],
                float(0.3 * auxiliary.detach()),
                places=6,
            )
            self.assertEqual(results[mode][1]["temporal_deformation"]["mode"], mode)

    def test_endpoint_weight_matches_direct_shared_parameter_objective(self):
        class SharedProposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.field = torch.nn.Parameter(torch.full((2, 5, 5), 0.17))

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=self.field[None] * torch.arange(len(video))[:, None, None, None])

        size, length = 32, 7
        images = np.random.default_rng(2).integers(0, 256, (length, 1, size, size), dtype=np.uint8)
        masks = np.zeros((5, 1, size, size), bool)
        masks[:, :, 7:24, 8:17] = True
        for i in range(1, 5):
            masks[i] = np.roll(masks[i], i, axis=-1)
        sample = dict(
            id="weighted",
            images=images,
            sector_mask=np.ones((size, size), bool),
            masks=masks,
            mask_frame_indices=np.array([0, 1, 3, 4, 6]),
            timestamps=np.arange(length) / 30.0,
        )
        cfg = dict(
            variant="P0",
            encode_chunk_size=1,
            gradient_clip=100.0,
            loss=dict(boundary=0.01, bending=0.001, outside=0.01),
        )
        observations = [wall_observation(m[0], sample["sector_mask"]) for m in masks]
        loss_fn = MotionLoss(cfg["loss"], size=size)
        # 直接保留全部帧计算图，独立构造I、原锚点E及中点M，检查流式反传后的共享参数梯度。
        direct = SharedProposal()
        tensors = torch.as_tensor(images).float() / 255
        sector = torch.as_tensor(sample["sector_mask"])[None, None]
        roi = torch.as_tensor(distance_transform_edt(~masks[0, 0]) <= 16)[None, None].float()
        distance = torch.zeros((1, 1, size, size))
        geometry = {
            int(t): observation_tensors(obs, "cpu")
            for t, obs in zip(sample["mask_frame_indices"], observations)
        }
        targets = {
            int(t): torch.as_tensor(mask).float()[None]
            for t, mask in zip(sample["mask_frame_indices"], masks)
        }
        grids = direct.forward_sequence(images, sector, sample["timestamps"])["grids"]
        image_losses, endpoint_losses, midpoint_losses = [], [], []
        for t in range(1, length):
            _, parts = loss_fn(
                grids[t],
                tensors[:1],
                tensors[t : t + 1],
                targets[0],
                targets.get(t),
                sector,
                roi,
                distance,
                geometry[0],
                geometry.get(t, {"status": "unlabeled"}),
                return_components=True,
            )
            image_losses.append(parts["image"] + parts["bending"] + parts["outside"])
            if t in (3, 6):
                endpoint_losses.append(parts["mask"] / 2 + parts["boundary"])
            elif t in (1, 4):
                midpoint_losses.append(parts["mask"] / 2 + parts["boundary"])
        objective = (
            torch.stack(image_losses).mean()
            + 0.75 * torch.stack(endpoint_losses).mean()
            + 0.25 * torch.stack(midpoint_losses).mean()
        )
        objective.backward()
        results = {}
        for alpha in (None, 0.5, 0.75):
            model = SharedProposal()
            configuration = dict(cfg) if alpha is None else dict(cfg, endpoint_geometry_weight=alpha)
            result = sequence_update(
                model,
                sample,
                configuration,
                torch.optim.SGD(model.parameters(), lr=0.0),
                loss_fn,
                torch.device("cpu"),
                observations,
            )
            results[alpha] = (model.field.grad, result["loss"])
        torch.testing.assert_close(results[None][0], results[0.5][0], rtol=0, atol=0)
        self.assertEqual(results[None][1], results[0.5][1])
        torch.testing.assert_close(results[0.75][0], direct.field.grad, rtol=2e-5, atol=2e-6)
        self.assertAlmostEqual(results[0.75][1]["total"], float(objective.detach()), places=5)
        for name in ("image", "bending", "outside"):
            self.assertEqual(results[0.75][1][name], results[None][1][name])


class DistillationScopeTests(unittest.TestCase):
    def setUp(self):
        size = 96
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 40:56, 40:56] = True
        self.sample = dict(
            id="scope",
            images=np.zeros((4, 1, size, size), np.uint8),
            masks=masks,
            mask_frame_indices=np.array([0, 2, 3]),
            sector_mask=np.ones((size, size), bool),
            timestamps=np.array([0.0, 0.03, 0.06, 0.1]),
        )
        self.observations = [wall_observation(m[0], self.sample["sector_mask"]) for m in masks]
        self.cfg = dict(
            variant="P4",
            encode_chunk_size=1,
            gradient_clip=1000.0,
            trajectory_correction={},
            distillation_weight=1.0,
            correction_device="cpu",
        )
        self.teacher = torch.cat((torch.zeros(1, 2, 7, 7), torch.ones(3, 2, 7, 7))).requires_grad_()
        nodes = control_coordinates(torch.zeros(2, 7, 7), (size, size)).reshape(-1, 2)
        roi = torch.as_tensor(distance_transform_edt(~masks[0, 0]) <= 16).float()[None]
        self.support = (bilinear_sample(roi, nodes)[:, 0] > 0.999).reshape(7, 7)
        self.assertGreater(self.support.sum(), 0)
        self.assertLess(self.support.sum(), self.support.numel())

    def run_update(self, scope=None, weight=1.0):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(4, 2, 7, 7))

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=torch.cat((self.fields[:1] * 0, self.fields[1:])), local_features=video)

        class ZeroImageLoss(torch.nn.Module):
            def forward(self, grid, *args, **kwargs):
                zero = grid.sum() * 0
                return zero, {name: zero for name in ("image", "mask", "boundary", "bending", "outside")}

        cfg = dict(self.cfg, distillation_weight=weight)
        if scope is not None:
            cfg["distillation_scope"] = scope
        model = Proposal()
        with (
            patch.object(cycle_step, "constraint_inputs", return_value=None),
            patch.object(cycle_step, "TrajectoryCorrector") as corrector,
        ):
            corrector.return_value.return_value = SimpleNamespace(
                corrected=self.teacher, before={}, after={}, steps=[]
            )
            result = sequence_update(
                model,
                self.sample,
                cfg,
                torch.optim.SGD(model.parameters(), lr=0.0),
                ZeroImageLoss(),
                torch.device("cpu"),
                self.observations,
            )
        self.assertIsNone(self.teacher.grad)
        self.assertEqual(model.fields.grad[0].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(model.fields.grad).all())
        return model.fields.grad, result

    def test_default_scope_keeps_all_sector_nodes_and_detaches_teacher(self):
        gradient, result = self.run_update()
        explicit, explicit_result = self.run_update("sector")
        torch.testing.assert_close(gradient, explicit, atol=0, rtol=0)
        self.assertEqual(result["loss"], explicit_result["loss"])
        torch.testing.assert_close(gradient[1:], torch.full_like(gradient[1:], -2 / gradient[1:].numel()))

    def test_roi_keeps_sector_denominator_and_independent_weight(self):
        full, _ = self.run_update()
        roi, result = self.run_update("myocardial_neighborhood")
        reduced, _ = self.run_update("myocardial_neighborhood", 0.1)
        torch.testing.assert_close(roi[1:, :, self.support], full[1:, :, self.support], atol=0, rtol=0)
        self.assertEqual(roi[..., ~self.support].count_nonzero(), 0)
        torch.testing.assert_close(reduced, roi * 0.1, atol=1e-10, rtol=1e-6)
        self.assertAlmostEqual(result["loss"]["distillation"], float(self.support.float().mean()), places=7)


if __name__ == "__main__":
    unittest.main()
