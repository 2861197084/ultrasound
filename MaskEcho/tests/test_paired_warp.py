"""双向扰动的方向、训练边界、配对一致性及续训复现。"""

import copy
import unittest

import numpy as np
import torch

from maskecho.augmentation.paired_warp import (
    MODES,
    PAIRED_WARP,
    integrate_pair,
    paired_example,
    wall_axes,
    warp_targets,
)
from maskecho.evaluation.statistics import aggregate_videos, paired_intervals
from maskecho.geometry.observations import sample_observations
from maskecho.losses.motion import MotionLoss, image_coordinates
from maskecho.losses.paired_warp import paired_objective
from maskecho.training.settings import configure_paired_warp
from maskecho.training.step import sequence_update


class TinyMotion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.1))

    def encode(self, images):
        return images

    def decode(self, ed, target, sector):
        return ed.new_zeros((1, 2, 5, 5))

    def forward_sequence(self, images, sector, times=None, **kwargs):
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, (5, 5))
        dx = self.gain * (pooled[:1] - pooled) * 100
        return {"grids": torch.cat((dx, torch.zeros_like(dx)), 1)}


class PairedWarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        size = 128
        masks = np.zeros((5, 1, size, size), bool)
        masks[:, :, 54:74, 4:124] = True
        images = np.broadcast_to(np.arange(size, dtype=np.uint8) * 2, (6, 1, size, size)).copy()
        cls.sample = dict(
            id="strip",
            images=images,
            sector_mask=np.ones((size, size), bool),
            masks=masks,
            mask_frame_indices=np.array([0, 1, 2, 4, 5]),
            timestamps=np.arange(6) * 0.04,
        )
        cls.observations = sample_observations(cls.sample)
        cls.images = torch.tensor(images).float() / 255
        cls.sector = torch.tensor(cls.sample["sector_mask"])[None, None]
        cls.teacher = TinyMotion().eval().requires_grad_(False)

    def example(self, mode, step=4711):
        return paired_example(
            self.teacher, self.images, self.sector, self.sample, self.observations, PAIRED_WARP, 0, step, mode
        )

    def test_opposite_edges_reinforce_tangent_and_identity_resampling(self):
        mask = self.sample["masks"][0, 0]
        for wall, axis in ((mask, 0), (mask.T, 1)):
            vectors, coherence = wall_axes(wall)
            self.assertGreater(abs(vectors[64, 64, axis]), 0.99)
            self.assertGreater(coherence[64, 64], 0.99)
        coordinates = image_coordinates(128, "cpu")
        fields = integrate_pair(torch.zeros(1, 2, 128, 128), coordinates, 5)
        targets = warp_targets(self.images[:1], fields[0], coordinates)
        torch.testing.assert_close(targets, self.images[:2], atol=0, rtol=0)

    def test_controls_share_queries_and_signed_pixel_motion(self):
        before = torch.get_rng_state()
        examples = [self.example(mode) for mode in MODES]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(len({item[3]["query_sha256"] for item in examples}), 1)
        self.assertEqual(len({item[3]["frame"] for item in examples}), 1)
        self.assertIn(examples[0][3]["frame"], (1, 2, 4, 5))
        self.assertGreater(examples[0][3]["max_mask_change"], 0.1)
        exterior = ~torch.tensor(self.sample["masks"][0, 0])
        for targets, points, delta, stats in examples[1:]:
            self.assertTrue(torch.equal(targets[:, 0, exterior], self.images[:2, 0, exterior]))
            self.assertLess(stats["max_mask_change"], 1e-4)
            self.assertGreater(stats["min_jacobian"], 0)
            self.assertLessEqual(stats["max_roundtrip_px"], PAIRED_WARP["max_roundtrip_px"])
            self.assertGreaterEqual(stats["shift_px"], 0.95 * stats["amplitude_px"])
            self.assertTrue(torch.equal(points, examples[0][1]))
        targets, points, delta, stats = examples[-1]
        x, y = points.long().T
        # 灰度沿 x 正方向线性增加，内容右移后在固定位置的强度应下降。
        difference = (targets[1, 0, y, x] - targets[0, 0, y, x]) * 255 / 2
        torch.testing.assert_close(difference, delta[:, 0], atol=0.01, rtol=0)
        self.assertLess(float(delta[:, 1].abs().mean()), 0.03)
        self.assertGreater(stats["along_fraction"], 0.99)
        self.assertFalse(targets.requires_grad or delta.requires_grad)
        self.assertNotEqual(stats["augmentation_seed"], self.example("tangent", 4712)[3]["augmentation_seed"])

    def test_difference_loss_ignores_common_motion_and_reaches_both_branches(self):
        points = torch.tensor([[14.0, 16.0], [25.0, 32.0]])
        delta = torch.tensor([[4.0, 0.0], [4.0, 0.0]])
        grids = torch.full((2, 2, 3, 3), 8.0)
        grids[0, 0] += 2
        grids[1, 0] -= 2
        self.assertEqual(float(paired_objective(grids, points, delta, 64)[0]), 0.0)
        wrong = grids.flip(0).requires_grad_()
        loss, stats = paired_objective(wrong, points, delta, 64)
        self.assertAlmostEqual(stats["difference_error_px"], 8.0)
        loss.backward()
        self.assertGreater(float(wrong.grad[0].abs().sum()), 0.0)
        torch.testing.assert_close(wrong.grad[0], -wrong.grad[1])

    def test_invalid_configuration_and_missing_geometry_fail_explicitly(self):
        cfg = dict(
            variant="P0",
            temporal_head="none",
            warm_start_checkpoint="common",
            paired_warp="tangent",
            paired_warp_weight=0.1,
        )
        for change in (
            dict(paired_warp="none"),
            dict(paired_warp="typo"),
            dict(paired_warp_weight=0.0),
            dict(paired_warp_weight=float("nan")),
            dict(synthetic_correspondence_weight=0.1),
            dict(warm_start_checkpoint=None),
            dict(temporal_head="bidirectional_gru"),
        ):
            with self.assertRaises(ValueError):
                configure_paired_warp(dict(cfg, **change))
        with self.assertRaisesRegex(ValueError, "frozen"):
            paired_example(
                TinyMotion(),
                self.images,
                self.sector,
                self.sample,
                self.observations,
                PAIRED_WARP,
                0,
                1,
                "tangent",
            )
        with self.assertRaisesRegex(ValueError, "No usable"):
            paired_example(
                self.teacher,
                self.images,
                self.sector,
                self.sample,
                [self.observations[0]] + [dict(status="empty")] * 4,
                PAIRED_WARP,
                0,
                1,
                "tangent",
            )

    def test_resume_replays_queries_gradients_and_weight_update(self):
        cfg = dict(
            variant="P0",
            temporal_head="none",
            warm_start_checkpoint="common",
            encode_chunk_size=1,
            seed=0,
            gradient_clip=100.0,
            paired_warp="tangent",
            paired_warp_weight=0.1,
        )
        configure_paired_warp(cfg)
        objective = MotionLoss(dict(boundary=0.01, bending=0.001, outside=0.01), size=128)
        model = TinyMotion()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)

        def update(step, config):
            return sequence_update(
                model,
                self.sample,
                config,
                opt,
                objective,
                torch.device("cpu"),
                self.observations,
                update_index=step,
                teacher=self.teacher,
            )

        init = copy.deepcopy(model.state_dict())
        sequence_update(
            model,
            self.sample,
            cfg,
            None,
            objective,
            torch.device("cpu"),
            self.observations,
            update_index=4711,
            teacher=self.teacher,
            backward_only=True,
        )
        self.assertEqual(model.state_dict(), init)
        update(4711, cfg)
        weights, optimizer = copy.deepcopy((model.state_dict(), opt.state_dict()))
        reference = update(4712, cfg)
        saved_gain = model.gain.item()
        self.assertNotEqual(saved_gain, weights["gain"].item())
        self.assertIsNone(self.teacher.gain.grad)
        model.load_state_dict(weights)
        opt.load_state_dict(optimizer)
        self.assertEqual(update(4712, cfg), reference)
        self.assertEqual(saved_gain, model.gain.item())
        basic = {k: v for k, v in cfg.items() if not k.startswith("paired_warp")}
        disabled = dict(basic, paired_warp="none", paired_warp_weight=0.0)
        configure_paired_warp(disabled)
        weights, optimizer = copy.deepcopy((model.state_dict(), opt.state_dict()))
        first = update(4713, basic)
        saved_gain = model.gain.item()
        model.load_state_dict(weights)
        opt.load_state_dict(optimizer)
        self.assertEqual(update(4713, disabled), first)
        self.assertEqual(saved_gain, model.gain.item())
        self.assertNotIn("paired_warp", first)

    def test_directional_pairs_check_support_and_weight_exams_equally(self):
        def result(shifts):
            rows = [
                dict(
                    id=str(i),
                    exam_id=str(i // 2),
                    reference_frames=[0, 1],
                    mask_frame_indices=[0],
                    strata={"full/midwall": dict(epe_mm=1.0)},
                    directional={"unlabeled/interior": dict(tangential_mae_mm=x)},
                    directional_support={"unlabeled/interior": dict(identity=str(i), positions=5)},
                )
                for i, x in enumerate(shifts)
            ]
            return aggregate_videos(rows)

        left, right = result([5.0, 5.0, 5.0]), result([4.0, 2.0, 1.0])
        contrast = paired_intervals(left, right)["directional"]
        self.assertEqual(contrast["exams"], 2)
        self.assertEqual(contrast["strata"]["unlabeled/interior"]["tangential_mae_mm"]["difference"], -3.0)
        right["videos"][1]["directional_support"]["unlabeled/interior"]["identity"] = "different"
        with self.assertRaisesRegex(ValueError, "directional_support"):
            paired_intervals(left, right)
