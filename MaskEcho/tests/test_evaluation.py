"""物理指标、检查等权、方向分解与共同参考位置。"""

import copy
import unittest

import numpy as np
import torch

from maskecho.evaluation.cycle import cycle_metrics, patch_stage_metrics
from maskecho.evaluation.external import evaluate_external
from maskecho.evaluation.metrics import (
    deformation_metrics,
    directional_metrics,
    error_metrics,
)
from maskecho.evaluation.region import contour_queries, rasterize, region_metrics
from maskecho.evaluation.statistics import (
    aggregate_videos,
    factorial_interaction,
    paired_intervals,
)
from maskecho.geometry.grid import track_points, track_sequence


class ExternalRegionTests(unittest.TestCase):
    def test_hmc_multiple_rings_and_empty_prediction_penalty(self):
        mask = np.zeros((224, 224), bool)
        mask[30:150, 20:95] = True
        mask[74:110, 40:60] = False
        mask[165:175, 180:192] = True
        points, lengths = contour_queries(mask)
        np.testing.assert_array_equal(lengths, [128, 16, 16])
        restored = rasterize(points, lengths, mask.shape)
        self.assertFalse(restored[80, 51])
        self.assertTrue(restored[171, 185])
        self.assertGreater(region_metrics(restored, mask)[0], 0.99)
        self.assertEqual(region_metrics(mask, mask), (1.0, 0.0))
        empty = rasterize(points + 300, lengths, mask.shape)
        self.assertEqual(region_metrics(empty, mask)[0], 0.0)
        self.assertAlmostEqual(region_metrics(empty, mask)[1], 223 * np.sqrt(2))

    def test_sequence_projection_is_independent_of_other_queries_and_frame_count(self):
        grids = torch.randn(9, 2, 29, 29)
        grids[0].zero_()
        points = torch.rand(135, 2) * 447
        result = track_sequence(grids, points[2::5])
        original = torch.stack([track_points(grid, points) for grid in grids])[:, 2::5]
        torch.testing.assert_close(result, original, atol=0, rtol=0)
        torch.testing.assert_close(result[0], points[2::5], atol=0, rtol=0)


class CycleMetricTests(unittest.TestCase):
    def test_patch_stage_errors_use_only_visible_midwall_and_strict_axis_thresholds(self):
        # 中层第一点有效三次，另一点起点无效，不应进入位移四分位数或任何分母。
        px = np.zeros((4, 3, 2))
        px[:, :, 0] = np.array([0, 6, 12, 13])[:, None] * np.array([10, 1, 10])
        valid = np.ones((4, 3), bool)
        valid[0, 2] = False
        reference = dict(
            points_px=px,
            points_mm=px / 2,
            frame_indices=np.array([0, 1, 3, 4]),
            wall_layer=np.array([1, 2, 2]),
            in_sector=valid,
        )
        sample = dict(
            id="sample",
            exam_id="exam",
            images=np.zeros((5, 1, 32, 32), np.uint8),
            pixel_to_mm=np.diag([0.5, 0.5, 1.0]),
        )
        pairwise = torch.zeros(5, 2, 3, 3)
        coarse = pairwise.clone()
        coarse[1:, 0] = 8
        final = pairwise.clone()
        final[:, 0] = torch.tensor([0, 6, 20, 12, 13])[:, None, None]
        metrics = patch_stage_metrics(dict(pairwise=pairwise, coarse=coarse, final=final), reference, sample)
        strata = metrics["strata"]
        self.assertEqual(strata["pairwise/full"]["positions"], 3)
        self.assertAlmostEqual(strata["pairwise/full"]["outside_6px"], 2 / 3)
        self.assertAlmostEqual(strata["pairwise/full"]["outside_12px"], 1 / 3)
        self.assertEqual(strata["pairwise/displacement_q4"]["epe_mm"], 6.5)
        self.assertEqual(strata["coarse/displacement_q4"]["outside_6px"], 0)
        self.assertEqual(strata["final/full"]["epe_mm"], 0)

    def test_directional_errors_use_open_contour_neighbors_and_energy(self):
        contour = np.array([(x, y) for y in range(5) for x in range(3)], np.float64)
        reference = np.stack([contour + [t * 0.1, 0.0] for t in range(3)])
        prediction = reference + [3.0, 4.0]
        valid = np.ones((3, 15), bool)
        valid[0] = False
        valid[1, 1] = False
        values, support = directional_metrics(
            prediction, reference, valid, np.repeat(np.arange(5), 3), {"full/all": valid}
        )
        value = values["full/all"]
        self.assertEqual(support["full/all"]["positions"], 27)
        self.assertEqual(value["tangential_mae_mm"], 3.0)
        self.assertEqual(value["normal_mae_mm"], 4.0)
        self.assertAlmostEqual(value["tangential_squared_fraction"], 9 / 25)
        self.assertAlmostEqual(value["tangential_rmse_mm"] ** 2 + value["normal_rmse_mm"] ** 2, 25.0)

    def test_physical_norm_thresholds_and_temporal_median(self):
        reference = np.zeros((3, 2, 2))
        prediction = np.array([[[0, 0], [0, 0]], [[3, 4], [0, 2]], [[3, 4], [0, 2]]], dtype=float)
        valid = np.ones((3, 2), dtype=bool)
        valid[0] = False
        result = error_metrics(prediction, reference, valid, 256.0)
        self.assertEqual(result["epe_mm"], 3.5)
        self.assertEqual(result["l1_mte"], 4.5)
        self.assertEqual(result["l2_mte"], 3.5)
        self.assertEqual(result["l1_mean_error"], 4.5)
        self.assertEqual(result["l2_mean_error"], 3.5)
        self.assertEqual([result[f"l1_delta_{t}"] for t in (1, 2, 4)], [0.0, 0.0, 0.5])
        self.assertEqual([result[f"l2_delta_{t}"] for t in (1, 2, 4, 8, 16)], [0.0, 0.0, 0.5, 1.0, 1.0])
        # 非线性单位转换和错误的全局median可被此例区分。
        prediction[:, 0, 0] = [1, 100, 101]
        prediction[:, 1, 0] = [2, 3, 200]
        prediction[..., 1] = 0
        result = error_metrics(prediction, reference, np.ones((3, 2), bool), 128.0)
        self.assertEqual(result["l1_mte"], 103.0)
        self.assertAlmostEqual(result["l1_mean_error"], 407 / 3)
        valid[1, 0] = False
        prediction[1, 0] = np.nan
        self.assertIsNotNone(error_metrics(prediction, reference, valid, 256.0))
        prediction[2, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            error_metrics(prediction, reference, valid, 256.0)

    def test_exam_weight_and_paired_identity(self):
        rows = [
            dict(
                id=str(i),
                exam_id=exam,
                reference_frames=[0, 1, 2],
                mask_frame_indices=[0, 1, 2],
                strata={"full/midwall": {"epe_mm": value, "positions": 10}},
            )
            for i, (exam, value) in enumerate((("a", 1.0), ("a", 3.0), ("b", 8.0)))
        ]
        left = aggregate_videos(rows)
        self.assertEqual(left["summary"]["full/midwall"]["epe_mm"], 5.0)
        absolute = aggregate_videos(rows, bootstrap_replicates=5000)
        self.assertEqual(absolute["ci95"]["full/midwall"]["epe_mm"], [2.0, 8.0])
        self.assertEqual(absolute["bootstrap"]["available_exams"]["full/midwall"], 2)
        missing_rows = copy.deepcopy(rows)
        for row in missing_rows[:2]:
            row["strata"]["full/midwall"] = None
        observed = aggregate_videos(missing_rows, bootstrap_replicates=5000)
        self.assertEqual(observed["ci95"]["full/midwall"]["epe_mm"], [8.0, 8.0])
        self.assertEqual(observed["bootstrap"]["available_exams"]["full/midwall"], 1)
        right_rows = copy.deepcopy(rows)
        for row in right_rows:
            row["strata"]["full/midwall"]["epe_mm"] -= 0.5
        right = aggregate_videos(right_rows)
        interval = paired_intervals(left, right)["strata"]["full/midwall"]["epe_mm"]
        self.assertEqual(interval["difference"], -0.5)
        self.assertEqual(interval["ci95"], [-0.5, -0.5])
        right["videos"][0]["reference_frames"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            paired_intervals(left, right)

    def test_complete_cycle_and_external_q4_use_valid_midwall_displacement(self):
        length = 5
        points = np.zeros((length, 5, 2), dtype=np.float64)
        points[..., 0] = np.arange(length)[:, None] * np.array([100.0, 10.0, 1.0, 10.0, 100.0])
        valid = np.ones((length, 5), bool)
        valid[4, 2] = False
        layers = np.arange(5)
        reference = dict(
            frame_indices=np.arange(length),
            points_mm=points,
            in_sector=valid,
            wall_layer=layers,
            phase_frame_indices=np.array([0, 2, 4]),
        )
        sample = dict(
            id="q4",
            exam_id="exam",
            images=np.zeros((length, 1, 9, 9), np.uint8),
            pixel_to_mm=np.eye(3),
            mask_frame_indices=np.array([0, 2, 4]),
            timestamps=np.arange(length, dtype=float),
        )
        prediction = np.zeros_like(points)
        result = cycle_metrics(prediction, reference, sample, complete_metrics=True)
        self.assertEqual(len(result["strata"]), 17)
        self.assertEqual(result["q4_displacement_threshold_mm"], 2.5)
        q4 = result["strata"]["displacement_q4/midwall"]
        self.assertEqual(q4["positions"], 1)
        self.assertEqual(q4["epe_mm"], 3.0)

        class Dataset(list):
            name = "Synthetic CAMUS"
            variant = "clean"

        class IdentityTracker:
            def __call__(self, video, query, sector, **kwargs):
                if len(query) != 1:
                    raise AssertionError("Expected only the midwall point")
                return dict(
                    points=query[None].expand(len(video), -1, -1),
                    initial_grids=query.new_zeros(len(video), 2, 2, 2),
                )

        external = dict(
            sample,
            sector_mask=np.ones((9, 9), bool),
            points_px=points.copy(),
            points_mm=points,
            in_sector=valid,
            wall_layer=layers,
            es_index=2,
            timestamps=np.arange(length, dtype=float),
            preprocessing={},
        )
        scored = evaluate_external(
            IdentityTracker(), Dataset([external]), torch.device("cpu"), progress="off", complete_metrics=True
        )
        self.assertEqual(scored["proposal"]["videos"][0]["strata"]["displacement_q4/midwall"], q4)
        self.assertEqual(scored["proposal"]["ci95"]["displacement_q4/midwall"]["epe_mm"], [3.0, 3.0])
        # 位移落在相同阈值上的有效位置全部进入Q4，查询帧及无效参考保持排除。
        reference["points_mm"][1:, 2, 0] = 1.0
        tied = cycle_metrics(prediction, reference, sample, complete_metrics=True)
        self.assertEqual(tied["strata"]["displacement_q4/midwall"]["positions"], 3)

    def test_material_strain_and_motion_metrics_preserve_amplitude_and_adjacency(self):
        times = np.array([8.0, 8.05, 8.17, 8.3, 8.5])
        phase = (times - times[0]) / (times[-1] - times[0])
        layers = np.repeat(np.arange(5), 4)
        initial = np.stack((np.tile(np.arange(4), 5), layers), axis=-1).astype(float)
        reference = initial[None] * (1 + 0.15 * phase[:, None, None] ** 2)
        predicted = initial[None] * (1 + 0.075 * phase[:, None, None] ** 2)
        valid = np.ones(reference.shape[:2], bool)
        metrics, support = deformation_metrics(predicted, reference, valid, layers, times)
        for name in ("longitudinal/midwall", "radial/all"):
            self.assertAlmostEqual(metrics[name]["reference_acceleration_rms"], 0.3, places=10)
            self.assertAlmostEqual(metrics[name]["predicted_acceleration_rms"], 0.15, places=10)
            self.assertAlmostEqual(metrics[name]["acceleration_error_rms"], 0.15, places=10)
            self.assertAlmostEqual(metrics[name]["strain_mae_pp"], 7.5 * np.mean(phase[1:] ** 2), places=10)
        self.assertAlmostEqual(metrics["radial/all"]["peak_strain_error_pp"], -7.5)
        self.assertAlmostEqual(metrics["motion/midwall"]["motion_gain"], 0.5)
        self.assertAlmostEqual(metrics["motion/midwall"]["amplitude_ratio"], 0.5)
        self.assertAlmostEqual(metrics["motion/midwall"]["transverse_error_mm"], 0.0)
        self.assertLess(metrics["motion/midwall"]["along_motion_error_mm"], 0.0)
        self.assertEqual(support["longitudinal/midwall"]["edges"], 3)
        self.assertEqual(support["radial/all"]["edges"], 16)
        # 应变度量不受每帧刚体旋转、平移或时间原点和量纲改变的影响。
        angle = phase**2
        rotation = np.stack((np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)), axis=-1).reshape(
            -1, 2, 2
        )
        rigid = np.einsum("tij,tnj->tni", rotation, reference) + phase[:, None, None] ** 2 * np.array(
            [3.0, -2.0]
        )
        rigid_metrics, _ = deformation_metrics(rigid, reference, valid, layers, times * 10 + 30)
        self.assertLess(rigid_metrics["longitudinal/midwall"]["strain_mae_pp"], 1e-12)
        self.assertLess(rigid_metrics["longitudinal/midwall"]["acceleration_error_rms"], 1e-11)
        # 中层第二个节点在一个时刻无效：只剩原第三→第四边，不能把第一→第三连起来。
        valid[2, 9] = False
        restricted, restricted_support = deformation_metrics(predicted, reference, valid, layers, times)
        self.assertEqual(restricted_support["longitudinal/midwall"]["edges"], 1)
        rows = [
            dict(
                id="a",
                exam_id="exam",
                reference_frames=list(range(5)),
                mask_frame_indices=[0, 2, 4],
                strata={"full/midwall": {"epe_mm": 1.0}},
                deformation=restricted,
                deformation_support=restricted_support,
            )
        ]
        aggregated = aggregate_videos(rows, bootstrap_replicates=100)
        self.assertEqual(aggregated["deformation"]["summary"], restricted)
        np.testing.assert_allclose(
            aggregated["deformation"]["ci95"]["motion/midwall"]["motion_gain"], [0.5, 0.5], atol=1e-14
        )
        other = copy.deepcopy(aggregated["deformation"])
        other["videos"][0]["deformation_support"]["longitudinal/midwall"]["edges"] += 1
        with self.assertRaisesRegex(ValueError, "deformation_support"):
            paired_intervals(aggregated["deformation"], other)
        valid[:, layers == 2] = False
        # Q4本身要求有效中层参考；不把缺失参考当成零误差。
        with self.assertRaisesRegex(ValueError, "valid middle-wall"):
            deformation_metrics(predicted, reference, valid, layers, times)

    @staticmethod
    def label_position_result(masks, common=(3, 5), change_reference=None):
        length = 7
        points = np.zeros((length, 3, 2), dtype=np.float64)
        points[..., 0] = np.arange(length)[:, None] + np.array([1, 2, 3])
        reference = dict(
            frame_indices=np.arange(length),
            points_mm=points,
            in_sector=np.ones((length, 3), bool),
            wall_layer=np.array([0, 2, 4]),
            phase_frame_indices=np.array([0, 2, 6]),
        )
        prediction = np.broadcast_to(points[:1], points.shape).copy()
        sample = dict(
            id="video",
            exam_id="exam",
            images=np.zeros((length, 1, 9, 9), np.uint8),
            pixel_to_mm=np.eye(3),
            mask_frame_indices=np.array(masks),
            raw_frame_indices=np.arange(10, 10 + length),
            timestamps=np.arange(length) / 30.0,
        )
        if change_reference is not None:
            change_reference(reference, sample)
        return aggregate_videos(
            [cycle_metrics(prediction, reference, sample, common_unlabeled_frame_indices=common)]
        )

    def test_common_unlabeled_is_independent_of_label_positions(self):
        left = self.label_position_result([0, 2, 6])
        right = self.label_position_result([0, 1, 2])
        self.assertNotEqual(left["summary"]["unlabeled/midwall"], right["summary"]["unlabeled/midwall"])
        self.assertEqual(
            left["summary"]["common_unlabeled/midwall"], right["summary"]["common_unlabeled/midwall"]
        )
        self.assertEqual(left["videos"][0]["evaluation_identity"], right["videos"][0]["evaluation_identity"])
        with self.assertRaisesRegex(ValueError, "label positions"):
            paired_intervals(left, right)
        compared = paired_intervals(left, right, label_position_comparison=True)
        self.assertNotIn("unlabeled/midwall", compared["strata"])
        self.assertIn("unlabeled/midwall", compared["skipped_strata"])
        for metrics in compared["strata"].values():
            for interval in metrics.values():
                self.assertEqual(interval["difference"], 0.0)
                self.assertEqual(interval["ci95"], [0.0, 0.0])

    def test_label_position_comparison_checks_budget_and_reference_identity(self):
        left = self.label_position_result([0, 2, 6])
        wrong_budget = self.label_position_result([0, 1, 2, 6])
        different_common = self.label_position_result([0, 1, 2], common=(3,))
        different_reference = self.label_position_result(
            [0, 1, 2],
            change_reference=lambda reference, sample: reference["points_mm"].__setitem__((3, 1, 0), 10.0),
        )
        different_validity = self.label_position_result(
            [0, 1, 2],
            change_reference=lambda reference, sample: reference["in_sector"].__setitem__((3, 1), False),
        )
        different_grid = self.label_position_result(
            [0, 1, 2],
            change_reference=lambda reference, sample: sample["pixel_to_mm"].__setitem__((0, 2), 1.0),
        )
        different_phase = self.label_position_result(
            [0, 1, 2],
            change_reference=lambda reference, sample: reference["phase_frame_indices"].__setitem__(1, 3),
        )
        for name, right in (
            ("budget", wrong_budget),
            ("common", different_common),
            ("reference", different_reference),
            ("validity", different_validity),
            ("grid", different_grid),
            ("phase", different_phase),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                paired_intervals(left, right, label_position_comparison=True)
        with self.assertRaisesRegex(ValueError, "without labels"):
            self.label_position_result([0, 2, 6], common=(2, 3))

    def test_default_cycle_metrics_keep_original_strata(self):
        result = self.label_position_result([0, 2, 6], common=None)
        self.assertEqual(len(result["summary"]), 16)
        self.assertNotIn("common_unlabeled_frame_indices", result["videos"][0])
        self.assertEqual(
            paired_intervals(result, result)["strata"]["full/midwall"]["epe_mm"]["difference"], 0.0
        )
        with self.assertRaisesRegex(ValueError, "common_unlabeled_frame_indices"):
            paired_intervals(result, result, label_position_comparison=True)

    def test_three_to_five_comparison_preserves_common_unlabeled_and_original_anchors(self):
        three = self.label_position_result([0, 2, 6])
        five = self.label_position_result([0, 1, 2, 4, 6])
        compared = paired_intervals(three, five, label_budget_comparison=True)
        self.assertTrue(compared["label_budget_comparison"])
        self.assertNotIn("unlabeled/midwall", compared["strata"])
        self.assertEqual(
            compared["strata"]["common_unlabeled/midwall"]["epe_mm"], dict(difference=0.0, ci95=[0.0, 0.0])
        )
        with self.assertRaises(ValueError):
            paired_intervals(three, five, label_position_comparison=True)
        changed_anchor = self.label_position_result([0, 1, 4], common=(3, 5))
        with self.assertRaisesRegex(ValueError, "retain all three"):
            paired_intervals(
                changed_anchor,
                self.label_position_result([0, 1, 2, 3, 6], common=(5,)),
                label_budget_comparison=True,
            )

    def test_factorial_interaction_bootstraps_within_exam_contrasts(self):
        def condition(values):
            return aggregate_videos(
                [
                    dict(
                        id=exam,
                        exam_id=exam,
                        reference_frames=[0, 1, 2],
                        mask_frame_indices=[0, 1, 2],
                        strata={"full/midwall": dict(epe_mm=value, positions=2)},
                    )
                    for exam, value in zip(("a", "b"), values)
                ]
            )

        # 两个mask效应随检查一起变化，交互项恒为−2；分别计算CI再相减会错误地扩大区间。
        conditions = [condition(v) for v in ((10.0, 20.0), (9.0, 10.0), (8.0, 15.0), (5.0, 3.0))]
        result = factorial_interaction(*conditions)
        self.assertEqual(result["strata"]["full/midwall"]["epe_mm"], dict(difference=-2.0, ci95=[-2.0, -2.0]))
        conditions[-1]["videos"][0]["mask_frame_indices"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            factorial_interaction(*conditions)


if __name__ == "__main__":
    unittest.main()
