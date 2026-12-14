"""无标注推理、模型投影与帧对原型恢复。"""

import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from maskecho.data.geometry_cache import training_targets
from maskecho.geometry.calibration import observation_tensors
from maskecho.geometry.grid import control_coordinates
from maskecho.geometry.observations import wall_observation
from maskecho.losses.motion import MotionLoss, bending_energy
from maskecho.models.backbone import LoRAQKV
from maskecho.models.matching import MotionProposal
from maskecho.models.refinement import LocalRefinement, sample_features
from maskecho.models.temporal import BidirectionalTemporalHead
from maskecho.models.tracker import MaskEchoTracker
from maskecho.training.optimization import learning_rate_multiplier


class TrackingTests(unittest.TestCase):
    def test_full_sequence_identity_and_mask_free_inference(self):
        class SmallSequence(MotionProposal):
            def __init__(self):
                nn.Module.__init__(self)
                self.cfg = dict(sequence_mode=True, encode_chunk_size=2, activation_checkpointing=False)
                self.scale = nn.Parameter(torch.tensor(0.2))
                self.register_buffer("nodes", control_coordinates(torch.zeros(2, 29, 29), 448))
                self.temporal = BidirectionalTemporalHead()
                self.seen = []

            def encode(self, images):
                self.seen.extend(images.mean((1, 2, 3)).tolist())
                local = torch.nn.functional.avg_pool2d(images, 8).expand(-1, 128, -1, -1) * self.scale
                return images.mean((2, 3)), local

            def decode(self, source, target, sector=None):
                return target[1].mean((1, 2, 3))[:, None, None, None].expand(-1, 2, 29, 29)

        model = SmallSequence().eval()
        video = torch.arange(5, dtype=torch.uint8)[:, None, None, None].expand(-1, 1, 448, 448) * 40
        queries = torch.tensor([[125.5, 230.0], [80.0, 110.0]])
        tracker = MaskEchoTracker(model)
        result = tracker(
            video, queries, torch.ones(448, 448, dtype=torch.bool), timestamps=torch.arange(5) * 0.02
        )
        self.assertEqual(result["points"].shape, (5, 2, 2))
        self.assertEqual(len(model.seen), 5)
        self.assertTrue(torch.equal(result["points"][0], queries))
        plain = result["initial_grids"].clone()
        model.temporal = None
        torch.testing.assert_close(
            tracker(video, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"], plain
        )
        model.temporal = BidirectionalTemporalHead()
        with torch.no_grad():
            model.temporal.output.weight.fill_(0.01)
        first = tracker(video, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"]
        changed = video.clone()
        changed[-1] = 255
        second = tracker(changed, queries, torch.ones(448, 448, dtype=torch.bool))["initial_grids"]
        self.assertGreater((first[1] - second[1]).abs().max().item(), 1e-7)
        self.assertFalse(second[0].count_nonzero())

    def test_step_budget_resume_inside_traversal_preserves_updates_and_selection(self):
        from maskecho.training import pairwise_steps as training

        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([0.1, 0.2]))

            def trainable_state(self):
                return {"weight": self.weight.detach().clone()}

            def load_trainable_state(self, state):
                self.load_state_dict(state)

        samples = [
            dict(id=str(i), images=np.empty((8, 1)), mask_frame_indices=np.array([0, 3, 7])) for i in range(5)
        ]
        cfg = dict(
            max_steps=66,
            warmup_steps=3,
            validation_steps=[33, 66],
            milestone_steps=[33, 66],
            selection_modes=["proposal", "safeguarded"],
            seed=0,
            target_seed=0,
        )
        trace = []

        def update(model, sample, observations, targets, cfg, device, optimizer, scheduler, *rest):
            trace.append((sample["id"], tuple(targets), optimizer.param_groups[0]["lr"]))
            optimizer.zero_grad()
            noise = torch.rand_like(model.weight) + random.random() + np.random.random()
            (model.weight - noise - float(sample["id"]) / 10).square().mean().backward()
            optimizer.step()
            scheduler.step()

        def evaluate(model, *args, **kwargs):
            output = kwargs.get("output_dir")
            if output is not None:
                output.mkdir(parents=True, exist_ok=True)
            score = float(model.weight.detach().square().mean())
            return dict(
                summary={m: dict(epe_mm=score) for m in cfg["selection_modes"]}, evaluation_seconds=0.0
            )

        def run(path, resume=False, interrupt=False):
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            model = SmallModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda step: learning_rate_multiplier(step, cfg["warmup_steps"], cfg["max_steps"]),
            )
            original_save = training.atomic_checkpoint

            def save(destination, state):
                original_save(destination, state)
                if interrupt and destination.name == "last.pt" and state["global_step"] == 33:
                    raise InterruptedError("simulate interruption after atomic save, before log flush")

            with (
                patch.object(training, "train_update", side_effect=update),
                patch.object(training, "evaluate", side_effect=evaluate),
                patch.object(training, "atomic_checkpoint", side_effect=save),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                training.train_step_budget(
                    model,
                    samples,
                    [],
                    {s["id"]: [] for s in samples},
                    cfg,
                    torch.device("cpu"),
                    optimizer,
                    scheduler,
                    None,
                    None,
                    np.random.default_rng(0),
                    dict(backbone_sha256="unused", geometry_sha256="unused"),
                    path,
                    resume,
                )

        with tempfile.TemporaryDirectory(prefix="maskecho-step-test-") as temporary:
            continuous, resumed = Path(temporary) / "continuous", Path(temporary) / "resumed"
            continuous.mkdir()
            resumed.mkdir()
            run(continuous)
            expected_trace = trace.copy()
            trace.clear()
            with self.assertRaises(InterruptedError):
                run(resumed, interrupt=True)
            interrupted = torch.load(resumed / "last.pt", weights_only=False)
            self.assertEqual(interrupted["sampler"]["position"], 3)
            run(resumed, resume=True)
            self.assertEqual(trace, expected_trace)
            for step in (33, 66):
                a = torch.load(continuous / f"step_{step:06d}.pt", weights_only=False)
                b = torch.load(resumed / f"step_{step:06d}.pt", weights_only=False)
                torch.testing.assert_close(a["model"]["weight"], b["model"]["weight"], atol=0, rtol=0)
                self.assertEqual(a["sampler"], b["sampler"])
                self.assertEqual(a["scheduler"], b["scheduler"])
                self.assertEqual(a["best_by_budget"], b["best_by_budget"])
            self.assertEqual(len((resumed / "history.jsonl").read_text().splitlines()), 2)

    def test_selected_evaluation_modes_preserve_legacy_behavior(self):
        from maskecho.evaluation.pairwise import evaluate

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
        points = np.array([[103 + j * 4, 103 + i * 3] for i in range(5) for j in range(3)], dtype=np.float32)
        points = np.repeat(points[None], 3, axis=0)
        sample = dict(
            id="video",
            exam_id="exam",
            images=images,
            masks=masks,
            sector_mask=sector,
            mask_frame_indices=np.array([0, 1, 2]),
            pixel_to_mm=np.eye(3),
        )
        reference = dict(
            frame_indices=np.array([0, 1, 2]),
            points_px=points,
            points_mm=points,
            in_sector=np.ones((3, 15), bool),
            wall_layer=np.repeat(np.arange(5), 3),
        )
        geometry = dict(
            status="unavailable",
            distance=np.zeros((448, 448), np.float32),
            boundary=np.zeros((1, 2), np.float32),
            valid=np.zeros(1, bool),
            target_valid=sector,
        )
        args = (
            ConstantMotion(),
            [sample],
            {"video": reference},
            {"video": [geometry] * 3},
            dict(correction={}),
            torch.device("cpu"),
        )

        def correction(grid, source, target, corrector, sector, device=None):
            self.assertTrue(corrector.step_safeguard)
            return grid + 0.5, dict(status="ok", steps=[])

        with patch("maskecho.evaluation.pairwise.apply_geometry", side_effect=correction) as called:
            result = evaluate(*args, modes=("proposal", "safeguarded"))
        self.assertEqual(called.call_count, 2)
        self.assertEqual(set(result["summary"]), {"proposal", "safeguarded"})
        self.assertEqual(result["summary"]["proposal"]["epe_mm"], 0.0)
        self.assertAlmostEqual(result["summary"]["safeguarded"]["epe_mm"], np.sqrt(0.5))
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
        coords = torch.arange(8, 41, 8).float() * 8
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        nodes = torch.stack((xx, yy), dim=-1)
        coarse = torch.zeros(1, 2, len(coords), len(coords), requires_grad=True)
        sector = torch.ones(1, 1, 448, 448)
        correlation, valid, *_ = layer.matching_volume(source, target, nodes, coarse, sector)
        peak_offsets = layer.offsets[correlation.argmax(1)]
        torch.testing.assert_close(
            peak_offsets, peak_offsets.new_tensor([16.0, -8.0]).expand_as(peak_offsets)
        )
        self.assertTrue(valid.all())
        refined, status = layer(source, target, nodes, coarse, sector)
        torch.testing.assert_close(refined, coarse, atol=0, rtol=0)
        (refined - 1).square().mean().backward()
        self.assertGreater(layer.decoder[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(coarse.grad).all())
        with torch.no_grad():
            layer.decoder[-1].bias.fill_(1)
        shifted = coarse.detach() + 1000
        unavailable, status = layer(source, target, nodes, shifted, sector)
        torch.testing.assert_close(unavailable, shifted, atol=0, rtol=0)
        self.assertEqual(status["local_unavailable_nodes"], nodes.numel() // 2)

    def test_feature_centers_preserve_physical_coordinates(self):
        points = torch.tensor([[[42.3, 81.2], [260.7, 300.1]]])
        for stride, offset, size in ((14, 6.5, 32), (8, 0.0, 56)):
            centers = torch.arange(size) * stride + offset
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
        empty = observation_tensors(
            wall_observation(np.zeros((64, 64), bool), np.ones((64, 64), bool)), "cpu"
        )
        loss_fn = MotionLoss(dict(boundary=0.01, bending=0.001, outside=0.01), size=64)
        grid = torch.zeros(2, 9, 9)
        grid[0], grid[1] = shift
        correct, _ = loss_fn(
            grid, image, target, mask, target_mask, sector, roi, torch.zeros_like(image), empty, empty
        )
        wrong_grid = (-grid).requires_grad_(True)
        wrong, _ = loss_fn(
            wrong_grid, image, target, mask, target_mask, sector, roi, torch.zeros_like(image), empty, empty
        )
        self.assertLess(correct.item(), 0.01)
        self.assertGreater(wrong.item(), correct.item() + 0.5)
        wrong.backward()
        self.assertTrue(torch.isfinite(wrong_grid.grad).all())
        self.assertEqual(bending_energy(grid).item(), 0.0)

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
        radius = np.hypot(x - 64, y - 64)
        angle = np.abs(np.arctan2(x - 64, -(y - 64)))
        mask = (radius >= 30) & (radius <= 43) & (angle < 2 * np.pi / 3)
        mask[110:114, 110:114] = True
        observation = wall_observation(mask, np.ones_like(mask), max_points=128)
        self.assertEqual(observation["status"], "ok")
        self.assertTrue(observation["mask"][111, 111])
        self.assertFalse(observation["component"][111, 111])
        distances = np.linalg.norm(observation["boundary"][:, None] - observation["endpoints"][None], axis=-1)
        self.assertTrue((distances[observation["valid"]] > observation["cap_radii"]).all())
        self.assertGreater(observation["valid_fraction"], 0.0)
        self.assertLess(observation["valid_fraction"], 1.0)
        ring = (radius >= 30) & (radius <= 43)
        unavailable = wall_observation(ring, np.ones_like(ring))
        self.assertEqual(unavailable["status"], "no_two_skeleton_endpoints")
        self.assertFalse(unavailable["valid"].any())


if __name__ == "__main__":
    unittest.main()
