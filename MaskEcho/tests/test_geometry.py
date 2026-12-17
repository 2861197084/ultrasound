"""几何预测、边界、校准求解器与可导性。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from maskecho.evaluation.segmentation import aggregate, boundary_metrics_mm
from maskecho.geometry.boundaries import mask_geometry
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import (
    control_coordinates,
    jacobian_determinant,
    track_points,
)
from maskecho.losses.segmentation import segmentation_loss
from maskecho.models.segmentation import GeometryPredictor
from maskecho.training.segmentation import LabeledFrames


class GeometryTests(unittest.TestCase):
    def test_geometry_architecture_reload_and_grayscale_normalization(self):
        images = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 64, 64)
        sector = torch.ones_like(images, dtype=torch.bool)
        sector[:, :, :8] = False
        configs = [
            dict(channels=[8, 16, 32, 64, 128]),
            dict(architecture="smp_unet_resnet34", encoder_checkpoint="does-not-exist.pth"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for cfg in configs:
                model = GeometryPredictor.from_config(cfg).eval()
                if cfg.get("architecture") == "smp_unet_resnet34":
                    seen = []
                    hook = model.network.register_forward_pre_hook(
                        lambda _, inputs: seen.append(inputs[0].detach())
                    )
                with torch.no_grad():
                    expected = model(images)
                self.assertEqual(expected.shape, images.shape)
                if cfg.get("architecture") == "smp_unet_resnet34":
                    hook.remove()
                    normalized = (images.expand(-1, 3, -1, -1) - model.input_mean) / model.input_std
                    torch.testing.assert_close(seen[0], normalized, rtol=0, atol=0)
                path = Path(directory) / "geometry.pt"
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
        distance = torch.arange(size, dtype=torch.float64)[None].expand(size, -1) - 23.5
        boundary = torch.tensor([[15.5, 10.0], [15.5, 20.0]], dtype=torch.float64)
        initial = torch.zeros(2, 5, 5, dtype=torch.float64)
        sector = torch.ones(size, size, dtype=torch.bool)
        delta = torch.zeros_like(initial)
        delta[0, :, 2] = 16
        status = dict(iterations=1, relative_residual=0.0, converged=True, status="converged")
        corrector = GeometryCorrector(gn_steps=1, step_safeguard=True, max_update_px=100)
        with patch("maskecho.geometry.correction.conjugate_gradient", return_value=(delta, status.copy())):
            result = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(result.steps[0]["step_scale"], 0.25)
        self.assertGreater(result.steps[0]["trials"][1]["new_fold_pixels"], 0)
        self.assertTrue((jacobian_determinant(result.corrected, size) > 0).all())
        wrong = torch.zeros_like(initial)
        wrong[0] = -1
        with patch("maskecho.geometry.correction.conjugate_gradient", return_value=(wrong, status.copy())):
            rejected = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(rejected.steps[0]["update_status"], "rejected")
        torch.testing.assert_close(rejected.corrected, initial)
        with self.assertRaises(ValueError):
            corrector(initial, boundary, distance)

    def test_safeguard_preserves_initial_grid_gradient(self):
        dtype = torch.float64
        size = 64
        distance = torch.arange(size, dtype=dtype)[None].expand(size, -1) - 31.25
        boundary = torch.stack((torch.full((25,), 31.25, dtype=dtype), torch.linspace(9.3, 53.7, 25)), dim=1)
        base = torch.zeros(2, 9, 9, dtype=dtype)
        base[0], base[1] = 1.3, 0.7
        sector = torch.ones(size, size, dtype=torch.bool)
        corrector = GeometryCorrector(gn_steps=1, cg_steps=128, cg_rtol=1e-6, step_safeguard=True)
        initial = base.clone().requires_grad_(True)
        generator = torch.Generator().manual_seed(7)
        probe = torch.randn(base.shape, generator=generator, dtype=dtype)
        direction = torch.randn(base.shape, generator=generator, dtype=dtype)
        direction /= direction.norm()
        result = corrector(initial, boundary, distance, sector=sector)
        self.assertEqual(result.steps[0]["step_scale"], 1.0)
        automatic = (torch.autograd.grad((result.corrected * probe).mean(), initial)[0] * direction).sum()
        epsilon = 1e-4
        plus = corrector(base + epsilon * direction, boundary, distance, sector=sector).corrected
        minus = corrector(base - epsilon * direction, boundary, distance, sector=sector).corrected
        finite = ((plus - minus) * probe).mean() / (2 * epsilon)
        torch.testing.assert_close(automatic, finite, atol=2e-6, rtol=0)

    def test_cg_matches_dense_regularized_system(self):
        from maskecho.geometry.grid import bilinear_sample

        dtype = torch.float64
        y, x = torch.meshgrid(torch.arange(64, dtype=dtype), torch.arange(64, dtype=dtype), indexing="ij")
        sdf = ((x - 31.2).square() + (y - 32.1).square()).sqrt() - 20.2
        a = torch.linspace(0.07, 6.2, 70, dtype=dtype)
        points = torch.stack((31.2 + 20.2 * a.cos(), 32.1 + 20.2 * a.sin()), dim=1)
        base = torch.zeros(2, 9, 9, dtype=dtype)
        base[0], base[1] = 1.2, -0.7

        def residual(c):
            return bilinear_sample(sdf[None], track_points(c, points, 64))[:, 0]

        jacobian = torch.autograd.functional.jacobian(residual, base).reshape(len(points), -1)
        identity = torch.eye(base.numel(), dtype=dtype).reshape(-1, *base.shape)
        differences = torch.cat(
            (
                (identity[:, :, :, 1:] - identity[:, :, :, :-1]).flatten(1),
                (identity[:, :, 1:, :] - identity[:, :, :-1, :]).flatten(1),
            ),
            dim=1,
        ).T
        system = jacobian.T @ jacobian / len(points) + 0.1 * (differences.T @ differences) / len(differences)
        system += 0.01 * torch.eye(base.numel(), dtype=dtype) / base.numel()
        exact = torch.linalg.solve(system, -jacobian.T @ residual(base) / len(points)).reshape_as(base)
        result = GeometryCorrector(gn_steps=1, cg_steps=512, cg_rtol=1e-6, max_update_px=100)(
            base, points, sdf
        )
        relative = (result.corrected - base - exact).norm() / exact.norm()
        self.assertLess(relative.item(), 1e-4)
        self.assertTrue(result.steps[0]["converged"])

    def test_identity_and_affine_at_arbitrary_queries(self):
        grid = torch.zeros(2, 29, 29, dtype=torch.float64)
        points = torch.tensor([[0.0, 0.0], [447.0, 447.0], [29.2, 182.7], [229.3, 56.8]], dtype=torch.float64)
        torch.testing.assert_close(track_points(grid, points), points)
        nodes = control_coordinates(grid, 448)
        matrix = torch.tensor([[0.8, 0.13], [-0.03, 1.1]], dtype=torch.float64)
        shift = torch.tensor([7.4, -3.2], dtype=torch.float64)
        grid = (nodes @ matrix.T + shift - nodes).permute(2, 0, 1)
        torch.testing.assert_close(
            track_points(grid, points), points @ matrix.T + shift, atol=1e-12, rtol=1e-12
        )

    def test_zero_residual_and_tangential_motion_are_unchanged(self):
        size = 64
        _, x = torch.meshgrid(
            torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64), indexing="ij"
        )
        distance = x - 31.25
        boundary = torch.stack(
            (torch.full((18,), 31.25, dtype=torch.float64), torch.linspace(8, 52, 18)), dim=1
        )
        grid = torch.zeros(2, 9, 9, dtype=torch.float64)
        grid[1] = 4.7
        result = GeometryCorrector()(grid, boundary, distance)
        torch.testing.assert_close(result.corrected, grid, atol=1e-12, rtol=0)
        self.assertTrue(all(s["status"] == "zero_rhs" for s in result.steps))

    def test_normal_error_and_initial_grid_gradient(self):
        size = 64
        _, x = torch.meshgrid(
            torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64), indexing="ij"
        )
        distance = x - 31.25
        boundary = torch.stack(
            (torch.full((25,), 31.25, dtype=torch.float64), torch.linspace(9.3, 53.7, 25)), dim=1
        )
        base = torch.zeros(2, 9, 9, dtype=torch.float64)
        base[0] = 1.3
        base[1] = 0.7
        corrector = GeometryCorrector()
        initial = base.clone().requires_grad_(True)
        result = corrector(initial, boundary, distance)
        self.assertLess(result.residual_after.abs().mean().item(), 0.02)
        predicted = track_points(result.corrected, boundary, size)
        expected = boundary + boundary.new_tensor([0.0, 0.7])
        self.assertLess(torch.linalg.vector_norm(predicted - expected, dim=-1).mean().item(), 0.02)
        torch.testing.assert_close(result.corrected[1], base[1], atol=1e-12, rtol=0)
        generator = torch.Generator().manual_seed(7)
        probe = torch.randn(base.shape, generator=generator, dtype=base.dtype)
        direction = torch.randn(base.shape, generator=generator, dtype=base.dtype)
        direction /= torch.linalg.vector_norm(direction)
        value = (result.corrected * probe).mean()
        automatic = (torch.autograd.grad(value, initial)[0] * direction).sum().item()
        epsilon = 1e-5

        def objective(c):
            return (corrector(c, boundary, distance).corrected * probe).mean().item()

        finite = (objective(base + epsilon * direction) - objective(base - epsilon * direction)) / (
            2 * epsilon
        )
        self.assertAlmostEqual(automatic, finite, delta=2e-5)

    def test_invalid_boundary_and_outside_queries_are_not_used(self):
        distance = torch.arange(64, dtype=torch.float64)[None].expand(64, -1) - 31
        boundary = torch.tensor([[31.0, 20.0], [32.0, 40.0], [-1.0, 5.0]], dtype=torch.float64)
        grid = torch.zeros(2, 9, 9, dtype=torch.float64)
        result = GeometryCorrector()(grid, boundary, distance, torch.tensor([True, False, True]))
        self.assertEqual(result.valid_before.tolist(), [True, False, False])
        torch.testing.assert_close(result.corrected, grid)
        empty = GeometryCorrector()(grid, boundary, distance, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(empty.steps[0]["status"], "no_valid_boundary")

    def test_curved_distance_gradient_with_default_solver(self):
        dtype = torch.float64
        y, x = torch.meshgrid(torch.arange(80, dtype=dtype), torch.arange(80, dtype=dtype), indexing="ij")
        distance = ((x - 39.3).square() + (y - 40.4).square()).sqrt() - 21.7
        angle = torch.linspace(0.1, 6.1, 48, dtype=dtype)
        boundary = torch.stack((39.3 + 21.7 * angle.cos(), 40.4 + 21.7 * angle.sin()), dim=-1)
        generator = torch.Generator().manual_seed(20)
        base = torch.randn((2, 7, 7), dtype=dtype, generator=generator) * 0.2
        probe = torch.randn(base.shape, dtype=dtype, generator=generator)
        direction = torch.randn(base.shape, dtype=dtype, generator=generator)
        direction /= direction.norm()
        corrector = GeometryCorrector()
        initial = base.clone().requires_grad_(True)
        value = (corrector(initial, boundary, distance).corrected * probe).mean()
        automatic = (torch.autograd.grad(value, initial)[0] * direction).sum().item()
        # 步长需高于有限迭代求解的舍入噪声，同时远小于一个像素。
        for epsilon in (1e-3, 1e-4):
            plus = corrector(base + epsilon * direction, boundary, distance).corrected
            minus = corrector(base - epsilon * direction, boundary, distance).corrected
            finite = (((plus - minus) * probe).mean() / (2 * epsilon)).item()
            self.assertAlmostEqual(automatic, finite, delta=1e-6)

    def test_subpixel_boundary_and_physical_units(self):
        mask = np.zeros((64, 64), bool)
        mask[12:50, 14:45] = True
        geo = mask_geometry(mask, np.ones_like(mask))
        self.assertEqual(len(geo["boundary"]), 512)
        self.assertTrue(np.any(geo["boundary"] % 1 != 0))
        shifted = np.roll(mask, 2, axis=1)
        one = boundary_metrics_mm(shifted, mask, np.eye(3))
        scale = np.diag([0.25, 0.25, 1.0])
        scaled = boundary_metrics_mm(shifted, mask, scale)
        self.assertAlmostEqual(scaled["assd_mm"], one["assd_mm"] * 0.25)
        self.assertIsNone(boundary_metrics_mm(np.zeros_like(mask), mask, scale)["assd_mm"])

    def test_sector_loss_and_exam_weighting(self):
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, 2:4, 2:4] = 1
        sector = torch.zeros_like(mask)
        sector[:, :, :6, :6] = 1
        logits = torch.randn_like(mask)
        a = segmentation_loss(logits, mask, sector)[0]
        b = segmentation_loss(logits + (1 - sector) * 100, mask, sector)[0]
        torch.testing.assert_close(a, b)
        rows = [
            dict(id="a", exam_id="X", dice=1.0),
            dict(id="b", exam_id="X", dice=0.0),
            dict(id="c", exam_id="Y", dice=0.0),
        ]
        self.assertEqual(aggregate(rows, "dice"), 0.25)

    def test_segmentation_reads_only_the_fixed_annotated_frames(self):
        sample = dict(
            id="v",
            exam_id="e",
            images=np.arange(6, dtype=np.uint8)[:, None, None, None],
            mask_frame_indices=np.array([0, 2, 5]),
            masks=np.ones((3, 1, 1, 1), bool),
            sector_mask=np.ones((1, 1), bool),
            raw_frame_indices=np.arange(6) + 10,
            timestamps=np.arange(6) / 10,
            pixel_to_mm=np.eye(3),
        )
        for indices in ([0, 2, 5], [0, 1, 2, 4, 5]):
            sample["masks"] = np.ones((len(indices), 1, 1, 1), bool)
            sample["mask_frame_indices"] = np.asarray(indices)
            with patch("maskecho.training.segmentation.SparseMaskDataset", return_value=[sample]) as reader:
                ds = LabeledFrames("unused", "train")
            reader.assert_called_once_with("unused", "train")
            self.assertEqual([int(ds[i]["image"]) for i in range(len(ds))], indices)
        with self.assertRaises(ValueError):
            LabeledFrames("unused", "test")


if __name__ == "__main__":
    unittest.main()
