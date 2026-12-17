"""覆盖监督泄漏、时间中点和物理几何这些会改变实验含义的风险。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from maskecho.data.datasets import SparseMaskDataset, ThreeMaskDataset
from maskecho.data.echoxflow import contour_paths, export_phase_indices, is_consensus_a4c
from maskecho.data.phases import (
    InvalidSample,
    align_times,
    select_cycle_phases,
    select_phases,
)
from maskecho.data.simulations import SyntheticCAMUSDataset, _cartesian_sample
from maskecho.geometry.coordinates import (
    m_to_pixels,
    m_to_raw,
    make_grid,
    pixels_to_m,
    raw_to_m,
    scan_convert,
    wall_mask,
)
from maskecho.utils.experiment import ROOT


def contours(radii):
    angles = np.linspace(-np.pi / 2, np.pi / 2, 31)
    wall = np.stack(
        (np.sin(angles[:, None]) * np.linspace(20, 30, 5), -np.cos(angles[:, None]) * np.linspace(20, 30, 5)),
        axis=-1,
    )
    return np.stack([wall.reshape(-1, 2) * r + [50, 60] for r in radii])


class DataContractTests(unittest.TestCase):
    def test_view_requires_two_matching_predictions(self):
        row = dict(skip_reason="", echoprime_top1="A4C", echofine_top1="a4ch-lv")
        self.assertTrue(is_consensus_a4c(row))
        self.assertFalse(is_consensus_a4c(dict(row, echoprime_top1="A2C")))
        self.assertFalse(is_consensus_a4c(dict(row, echofine_top1="a3ch-lv")))
        self.assertFalse(is_consensus_a4c(dict(row, skip_reason="invalid")))

    def test_panel_mapping_follows_annotation_instead_of_sequence_number(self):
        frame = {
            "arrays/recording_id": "video",
            "arrays/recording_zarr_path": "movie.zarr",
            "arrays/array_path": "data/2d_brightness_mode",
        }
        times = {"arrays/array_path": "timestamps/2d_brightness_mode"}
        annotation = dict(
            kind="aps_contour",
            target=dict(semantic_id="seq03"),
            target_data=dict(
                recording_id="video",
                recording_zarr_path="movie.zarr",
                array_path=frame["arrays/array_path"],
                timestamps_array_path=times["arrays/array_path"],
            ),
            links=dict(point_correspondence="same_sample_index"),
            value=dict(zarr_path="annotations/seq03_contour"),
            time=dict(zarr_path="timestamps/seq03_contour"),
        )
        manifest = dict(annotation_document_id="doc", annotations=[annotation])
        self.assertEqual(
            contour_paths(manifest, "doc", "seq03", frame, times),
            ("annotations/seq03_contour", "timestamps/seq03_contour"),
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            contour_paths(manifest, "doc", "seq01", frame, times)
        with self.assertRaisesRegex(ValueError, "different frame"):
            contour_paths(manifest, "doc", "seq03", frame, {"arrays/array_path": "wrong"})

    def test_phase_metadata_is_separate_from_mask_positions_and_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = dict(
                images=np.zeros((4, 1, 448, 448), np.uint8),
                timestamps=np.arange(4, dtype=float),
                masks=np.ones((3, 1, 448, 448), bool),
                mask_frame_indices=np.array([0, 1, 2]),
                raw_frame_indices=np.arange(7, 11),
                sector_mask=np.ones((448, 448), bool),
                pixel_to_mm=np.eye(3),
                mm_to_pixel=np.eye(3),
                raw_shape=np.array([65, 33]),
                sector_depth_m=np.array([0.0, 0.1]),
                sector_angles_rad=np.array([-0.5, 0.5]),
            )
            np.savez_compressed(root / "sample.npz", **values)
            record = dict(
                id="sample",
                exam_id="exam",
                split="train",
                training_file="sample.npz",
                num_frames=4,
                video_sha256="frozen",
            )
            (root / "manifest.json").write_text(json.dumps(dict(schema=2, records=[record])))
            (root / "audit.json").write_text(
                json.dumps(
                    dict(
                        records=[
                            dict(
                                record, phase=dict(cycle_video_indices=[7, 9, 10], cavity_area_m2=[99.0] * 4)
                            )
                        ]
                    )
                )
            )
            path = export_phase_indices(root)
            self.assertEqual(export_phase_indices(root), path)
            self.assertEqual(
                json.loads(path.read_text())["records"], [dict(id="sample", phase_frame_indices=[0, 2, 3])]
            )
            (root / "audit.json").unlink()
            sample = ThreeMaskDataset(root, include_phase_indices=True)[0]
            np.testing.assert_array_equal(sample["phase_frame_indices"], [0, 2, 3])
            np.testing.assert_array_equal(sample["mask_frame_indices"], [0, 1, 2])
            self.assertNotIn("cavity_area_m2", sample)
            self.assertNotIn("phase_frame_indices", ThreeMaskDataset(root)[0])
            self.assertFalse((root / "evaluation").exists())
            (root / "manifest.json").write_text((root / "manifest.json").read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "frozen manifest"):
                ThreeMaskDataset(root, include_phase_indices=True)

    def setUp(self):
        self.cfg = json.loads((ROOT / "configs/data/echoxflow_a4c_systole.json").read_text())

    def test_physical_coordinates_and_scan_conversion(self):
        grid = make_grid(
            dict(depth_start_m=0, depth_end_m=0.1, tilt_rad=0, width_rad=np.pi / 3, grid_size=[65, 33]),
            448,
            (65, 33),
        )
        np.testing.assert_allclose(m_to_raw([[0, 0.05]], grid), [[16, 32]], atol=1e-10)
        physical = np.array([[-0.01, 0.04], [0.02, 0.07]])
        np.testing.assert_allclose(pixels_to_m(m_to_pixels(physical, grid), grid), physical, atol=1e-12)
        np.testing.assert_allclose(raw_to_m(m_to_raw(physical, grid), grid), physical, atol=1e-12)
        beam = np.broadcast_to(np.arange(33, dtype=np.uint8) * 6, (65, 33))
        images, sector = scan_convert(beam[None], grid)
        x, y = np.rint(m_to_pixels([[0.01, 0.06]], grid)[0]).astype(int)
        px, py = pixels_to_m([x, y], grid)
        expected = (np.arctan2(px, py) + np.pi / 6) / (np.pi / 3) * 32 * 6
        self.assertLessEqual(abs(float(images[0, y, x]) - expected), 0.51)
        self.assertTrue((images[0, ~sector] == 0).all())

    def test_wall_rasterization_does_not_bridge_base_or_fill_cavity(self):
        mask = wall_mask(contours([1])[0], 100, np.ones((100, 100), bool))
        self.assertTrue(mask[35, 50])
        self.assertTrue(mask[60, 25])
        self.assertFalse(mask[50, 50])
        self.assertFalse(mask[60, 50])

    def test_time_midpoint_ties_and_distinct_frames(self):
        points = contours(np.sqrt([10, 9, 8, 5, 2, 1, 1.1]))
        times = np.arange(7, dtype=float) / 10
        ci, vi, _ = align_times(times, times, self.cfg)
        phase = select_phases(points, times, times, ci, vi, [0, 0.6], self.cfg)
        self.assertEqual(phase["video_indices"], [0, 2, 5])
        irregular = np.array([0, 0.05, 0.12, 0.28, 0.5, 0.7, 0.9])
        phase = select_phases(points, irregular, irregular, ci, vi, [0, 0.9], self.cfg)
        self.assertEqual(phase["video_indices"], [0, 3, 5])
        phase = select_phases(
            points, irregular, irregular, np.array([0, 2, 5]), np.array([0, 2, 5]), [0, 0.9], self.cfg
        )
        self.assertEqual(phase["video_indices"], [0, 2, 5])
        with self.assertRaisesRegex(InvalidSample, "no_distinct"):
            select_phases(points, times, times, np.array([0, 5]), np.array([0, 5]), [0, 0.6], self.cfg)
        # 轮廓采样更密时，ES 不是全局最近的那条轮廓，但仍在容差内，必须保留。
        dense = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.21, 0.3])
        video = np.array([0.0, 0.1, 0.2, 0.3])
        ci, vi, _ = align_times(dense, video, self.cfg)
        self.assertNotIn(5, ci)
        phase = select_phases(points, dense, video, ci, vi, [0.0, 0.3], self.cfg)
        self.assertEqual(phase["video_indices"], [0, 1, 2])
        self.assertEqual(phase["contour_indices"][-1], 5)

    def test_timestamp_alignment_rejects_nonmonotonic_and_resolves_collisions(self):
        ci, vi, info = align_times(np.array([0.0, 0.01, 0.1, 0.2]), np.array([0.0, 0.1, 0.2]), self.cfg)
        self.assertEqual(ci.tolist(), [0, 2, 3])
        self.assertEqual(vi.tolist(), [0, 1, 2])
        self.assertEqual(info["duplicate_matches"], 1)
        with self.assertRaises(InvalidSample):
            align_times(np.array([0.0, 0.2, 0.1]), np.array([0.0, 0.1, 0.2]), self.cfg)

    def test_full_cycle_requires_independent_evidence_for_terminal_ED2(self):
        cfg = json.loads((ROOT / "configs/data/echoxflow_a4c_cycle3.json").read_text())
        points = contours(np.sqrt([10, 9, 6, 2, 3, 6, 9, 10]))
        times = np.arange(8, dtype=float) / 10
        ci, vi, _ = align_times(times, times, cfg)
        phase = select_cycle_phases(points, times, times, ci, vi, [0.0, 0.7], cfg)
        self.assertEqual(phase["cycle_video_indices"], [0, 3, 7])
        self.assertEqual(phase["video_indices"], [0, 3, 7])
        self.assertFalse(phase["ED2_right_descent_observed"])
        self.assertTrue(phase["contour_covers_next_QRS"])
        # 相同末端面积峰：未覆盖下次 QRS 时不把视频末帧自动认作 ED₂。
        with self.assertRaisesRegex(InvalidSample, "cycle_phase_evidence") as caught:
            select_cycle_phases(points, times, times, ci, vi, [0.0, 0.8], cfg)
        self.assertIn(
            "unbracketed_ED2_without_next_QRS_coverage", caught.exception.evidence["exclusion_reasons"]
        )

    def test_mask_position_ablations_preserve_full_cycle_images(self):
        cfg = json.loads((ROOT / "configs/data/echoxflow_a4c_cycle3.json").read_text())
        points = contours(np.sqrt([10, 9, 6, 2, 3, 6, 10, 9, 8]))
        times = np.arange(9, dtype=float) / 10
        ci, vi, _ = align_times(times, times, cfg)
        selected = []
        for policy in ("ED_ES_ED2", "ED_systolemid_ES", "ED_ES_diastolemid"):
            phase = select_cycle_phases(
                points, times, times, ci, vi, [0.0, 0.6], dict(cfg, mask_selection=policy)
            )
            self.assertEqual(phase["cycle_video_indices"], [0, 3, 6])
            self.assertTrue(phase["ED2_right_descent_observed"])
            self.assertEqual(len(phase["contour_indices"]), 3)
            selected.append(phase["video_indices"])
        self.assertEqual(selected, [[0, 3, 6], [0, 1, 3], [0, 3, 4]])
        five = select_cycle_phases(
            points,
            times,
            times,
            ci,
            vi,
            [0.0, 0.6],
            dict(cfg, mask_selection="ED_systolemid_ES_diastolemid_ED2", mask_count=5),
        )
        self.assertEqual(five["cycle_video_indices"], [0, 3, 6])
        self.assertEqual(five["video_indices"], [0, 1, 3, 4, 6])
        self.assertEqual(five["video_indices"][::2], selected[0])
        self.assertEqual(len(five["mask_labels"]), 5)
        # 缺少任一时相中点时明确失败，不减少标注或重复端点。
        with self.assertRaisesRegex(InvalidSample, "no_distinct_alignable_cycle_midpoint"):
            select_cycle_phases(
                points,
                times,
                times,
                np.array([0, 3, 4, 6]),
                np.array([0, 3, 4, 6]),
                [0.0, 0.6],
                dict(cfg, mask_selection="ED_systolemid_ES_diastolemid_ED2", mask_count=5),
            )

    def test_five_mask_budget_is_explicit_and_needs_no_trajectory_reference(self):
        with tempfile.TemporaryDirectory(prefix="maskecho-five-mask-") as directory:
            root = Path(directory)
            values = dict(
                images=np.zeros((7, 1, 448, 448), np.uint8),
                timestamps=np.arange(7, dtype=float),
                masks=np.ones((5, 1, 448, 448), bool),
                mask_frame_indices=np.array([0, 1, 3, 4, 6]),
                raw_frame_indices=np.arange(7),
                sector_mask=np.ones((448, 448), bool),
                pixel_to_mm=np.eye(3),
                mm_to_pixel=np.eye(3),
                raw_shape=np.array([65, 33]),
                sector_depth_m=np.array([0.0, 0.1]),
                sector_angles_rad=np.array([-0.5, 0.5]),
            )
            np.savez_compressed(root / "sample.npz", **values)
            manifest = dict(
                schema=2,
                records=[dict(id="sample", exam_id="exam", split="train", training_file="sample.npz")],
                provenance=dict(config=dict(mask_count=5, mask_selection="ED_systolemid_ES_diastolemid_ED2")),
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            sample = SparseMaskDataset(root)[0]
            np.testing.assert_array_equal(sample["mask_frame_indices"], values["mask_frame_indices"])
            self.assertEqual(sample["masks"].shape[0], 5)
            self.assertFalse((root / "evaluation").exists())
            with self.assertRaisesRegex(ValueError, "exactly three"):
                ThreeMaskDataset(root)
            manifest["provenance"]["config"]["mask_count"] = 3
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly 3"):
                SparseMaskDataset(root)[0]

    def test_training_needs_no_reference_and_returns_fixed_three_masks(self):
        with tempfile.TemporaryDirectory(prefix="maskecho-test-") as temporary:
            root = Path(temporary)
            values = dict(
                images=np.zeros((4, 1, 448, 448), np.uint8),
                timestamps=np.arange(4, dtype=float),
                masks=np.ones((3, 1, 448, 448), bool),
                mask_frame_indices=np.array([0, 1, 3]),
                raw_frame_indices=np.arange(7, 11),
                sector_mask=np.ones((448, 448), bool),
                pixel_to_mm=np.eye(3),
                mm_to_pixel=np.eye(3),
                raw_shape=np.array([65, 33]),
                sector_depth_m=np.array([0.0, 0.1]),
                sector_angles_rad=np.array([-0.5, 0.5]),
            )
            np.savez_compressed(root / "sample.npz", **values)
            (root / "manifest.json").write_text(
                json.dumps(
                    dict(
                        schema=1,
                        records=[
                            dict(id="sample", exam_id="exam", split="train", training_file="sample.npz")
                        ],
                    )
                )
            )
            dataset = ThreeMaskDataset(root)
            first, second = dataset[0], dataset[0]
            self.assertEqual(first["query_frame_index"], 0)
            np.testing.assert_array_equal(first["mask_frame_indices"], second["mask_frame_indices"])
            self.assertFalse((root / "evaluation").exists())
            # Schema 2 保留完整周期；取帧消融的最后一张 mask 可早于视频终点。
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["schema"] = 2
            (root / "manifest.json").write_text(json.dumps(manifest))
            values["mask_frame_indices"] = np.array([0, 1, 2])
            np.savez_compressed(root / "sample.npz", **values)
            self.assertEqual(len(ThreeMaskDataset(root)[0]["images"]), 4)
            manifest["provenance"] = dict(config=dict(mask_selection="ED_systolemid_ES"))
            manifest["records"].append(
                dict(
                    id="validation", exam_id="exam_validation", split="validation", training_file="sample.npz"
                )
            )
            (root / "manifest.json").write_text(json.dumps(manifest))
            cropped = ThreeMaskDataset(root, image_range="ed_es")[0]
            for key in ("images", "timestamps", "raw_frame_indices"):
                np.testing.assert_array_equal(cropped[key], values[key][:3])
            for key in values.keys() - {"images", "timestamps", "raw_frame_indices"}:
                np.testing.assert_array_equal(cropped[key], values[key])
            self.assertEqual(len(ThreeMaskDataset(root, "validation")[0]["images"]), 4)
            with self.assertRaisesRegex(ValueError, "training split"):
                ThreeMaskDataset(root, "validation", image_range="ed_es")
            self.assertFalse((root / "evaluation").exists())
            for policy in ("ED_ES_ED2", "ED_ES_diastolemid"):
                manifest["provenance"]["config"]["mask_selection"] = policy
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "ED_systolemid_ES"):
                    ThreeMaskDataset(root, image_range="ed_es")
            np.savez_compressed(root / "sample.npz", **values, reference_trajectories=np.zeros((4, 1, 2)))
            with self.assertRaisesRegex(ValueError, "forbidden"):
                dataset[0]


class SyntheticCAMUSDataTests(unittest.TestCase):
    @staticmethod
    def make_source(root):
        frames = np.empty((5, 7, 3), dtype=float)
        frames[:] = [0.2, 0.4, 0.6]
        frames[2, 3, 1] = np.nan
        frames[0, 0, 0] = -1e-20
        mesh = np.zeros((180, 3, 3), dtype=float)
        mesh[:, 0] = np.linspace(-0.002, 0.002, 180)[:, None]
        mesh[:, 2] = np.linspace(0.001, 0.003, 180)[:, None]
        mesh[179, 0, 2] = 0.0035
        bmode = dict(
            imgs=frames,
            meshes=mesh,
            id_ED=1,
            id_ES=2,
            grid=dict(x=np.linspace(-0.003, 0.003, 7), z=np.linspace(0, 0.004, 5)),
        )
        entries = []
        for suffix in ("", "_with_artifacts"):
            path = root / f"patient001{suffix}.mat"
            savemat(path, dict(bmode=bmode))
            entries.append(
                dict(
                    name=path.name,
                    bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        (root / "manifest.json").write_text(json.dumps(dict(complete=True, files=entries)))

    def test_external_cartesian_geometry_and_spatial_nan_fill(self):
        with tempfile.TemporaryDirectory(prefix="maskecho-synthetic-") as temporary:
            root = Path(temporary)
            self.make_source(root)
            clean = SyntheticCAMUSDataset(root, image_size=7)
            sample = clean[0]
            self.assertEqual(sample["images"].shape, (3, 1, 7, 7))
            self.assertEqual(sample["images"].dtype, np.uint8)
            self.assertEqual(sample["images"][1, 0, 3, 3], 102)
            self.assertFalse(sample["sector_mask"][[0, -1]].any())
            self.assertTrue(sample["sector_mask"][1:-1].all())
            self.assertFalse(sample["images"][:, 0, [0, -1]].any())
            reconstructed = (
                sample["points_px"] @ sample["pixel_to_mm"][:2, :2].T + sample["pixel_to_mm"][:2, 2]
            )
            np.testing.assert_allclose(reconstructed, sample["points_mm"], atol=3e-7)
            np.testing.assert_array_equal(sample["wall_layer"], np.repeat(np.arange(5), 36))
            self.assertTrue(sample["in_sector"][0].all())
            self.assertFalse(sample["in_sector"][2, 179])
            self.assertEqual(sample["es_index"], 1)
            np.testing.assert_array_equal(sample["timestamps"], [0, 0.5, 1])
            metadata = sample["preprocessing"]
            self.assertEqual(metadata["nonfinite_pixel_count"], 1)
            self.assertEqual(metadata["nonfinite_pixels"], [dict(frame_index=1, row_column=[[2, 3]])])
            self.assertEqual(metadata["rounding_clipped_pixel_count"], 1)
            self.assertIsNone(metadata["fps"])
            self.assertIsNone(metadata["ed2_index"])
            self.assertNotIn("masks", sample)
            artifact = SyntheticCAMUSDataset(root, variant="artifact", image_size=7)[0]
            self.assertEqual(artifact["exam_id"], sample["exam_id"])
            np.testing.assert_array_equal(artifact["points_mm"], sample["points_mm"])
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["manifest.json", "patient001.mat", "patient001_with_artifacts.mat"],
            )

    def test_external_source_checksum_is_enforced(self):
        with tempfile.TemporaryDirectory(prefix="maskecho-synthetic-") as temporary:
            root = Path(temporary)
            self.make_source(root)
            dataset = SyntheticCAMUSDataset(root, image_size=7)
            with (root / "patient001.mat").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                dataset[0]

    def test_vendor_simulation_preserves_missing_outer_points_without_masking_the_midwall(self):
        frames = np.full((5, 7, 3), 127, dtype=np.uint8)
        mesh = np.zeros((180, 3, 3))
        mesh[:, 0, :] = 0.004
        mesh[:, 2, :] = 0.001
        mesh[1, :, 1] = np.nan
        x, z = np.arange(7) / 1000, np.arange(5) / 1000

        def sample():
            return _cartesian_sample(
                frames,
                mesh,
                x,
                z,
                7,
                video_id="vendor/lcx",
                group="lcx",
                es=None,
                source=dict(source_file="sim.zip", motion="lcx"),
            )

        result = sample()
        self.assertFalse(result["in_sector"][1, 1])
        self.assertTrue(result["in_sector"][:, 72:108].all())
        self.assertIsNone(result["es_index"])
        self.assertEqual(result["preprocessing"]["missing_reference_positions"], 1)
        np.testing.assert_allclose(result["points_mm"][0, 72], [4, 1])
        np.testing.assert_allclose(result["points_px"][0, 72], [4, 2])
        self.assertEqual(result["images"][1, 0, 2, 4], 127)
        mesh[72, :, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            sample()


if __name__ == "__main__":
    unittest.main()
