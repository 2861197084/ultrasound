"""多源缓存复用、稀疏标注采样与轮廓语义。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from maskecho.data.multisource import manifest
from maskecho.data.multisource.cache import annotated_selection
from maskecho.data.multisource.dataset import ANNOTATED_SCHEMA, ENDPOINT_SCHEMA, MultisourceMaskDataset
from maskecho.geometry.observations import contour_matching_roi, contour_observation


class MultisourceDataTests(unittest.TestCase):
    def test_source_filter_preserves_manifest_order_and_rejects_invalid_whitelists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = ["camus", "echonet_dynamic", "segrwma", "synthetic_camus", "camus"]
            records = [
                dict(id=f"sample_{i}", dataset_id=source, split="train", mask_semantics="lv_cavity")
                for i, source in enumerate(sources)
            ]
            manifest = dict(schema="multisource_sparse_masks_v2", records=records)
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(MultisourceMaskDataset(root).records, records)
            selected = MultisourceMaskDataset(root, sources=["synthetic_camus", "camus", "segrwma"])
            self.assertEqual(selected.records, [records[i] for i in (0, 2, 3, 4)])
            self.assertEqual(selected.manifest, manifest)
            for invalid, message in (
                ([], "nonempty"),
                (["camus", "camus"], "duplicates"),
                (["camus", "unknown"], "Unknown"),
            ):
                with self.subTest(sources=invalid), self.assertRaisesRegex(ValueError, message):
                    MultisourceMaskDataset(root, sources=invalid)

    def test_annotations_take_priority_and_remain_real_frames(self):
        available = np.array([2, 3, 17, 24, 37])
        indices, positions = annotated_selection(available)
        self.assertEqual(len(indices), 16)
        np.testing.assert_array_equal(indices[positions], available)
        self.assertEqual(positions[0], 0)
        self.assertEqual(positions[-1], len(indices) - 1)
        dense = np.arange(5, 70, 2)
        indices, positions = annotated_selection(dense)
        self.assertEqual(len(indices), 16)
        self.assertTrue(np.isin(indices, dense).all())
        np.testing.assert_array_equal(positions, np.arange(16))

    def test_reader_accepts_interior_annotations_and_rejects_trajectory_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = np.zeros((448, 448), bool)
            mask[150:300, 150:300] = True
            values = dict(
                images=np.full((5, 1, 448, 448), 100, np.uint8),
                masks=np.broadcast_to(mask, (3, 1, 448, 448)),
                mask_frame_indices=np.array([0, 2, 4]),
                timestamps=np.arange(5, dtype=float),
                raw_frame_indices=np.arange(10, 15),
                sector_mask=np.ones((448, 448), bool),
                boundary_valid_masks=np.zeros((3, 448, 448), bool),
            )
            np.savez_compressed(root / "sample.npz", **values)
            record = dict(
                id="sample",
                exam_id="sample",
                dataset_id="cardiacudc",
                split="train",
                mask_semantics="lv_cavity",
                training_file="sample.npz",
                sampling_group="sample",
            )
            (root / "manifest.json").write_text(
                json.dumps(dict(schema="multisource_sparse_masks_v2", records=[record]))
            )
            dataset = MultisourceMaskDataset(root)
            sample = dataset[0]
            self.assertEqual(sample["masks"].shape[0], 3)
            self.assertFalse((sample["matching_rois"] & sample["masks"]).any())
            np.savez_compressed(root / "sample.npz", **values, mesh_trajectories=np.zeros((5, 180, 2)))
            with self.assertRaisesRegex(ValueError, "forbidden"):
                dataset[0]

    def test_open_contour_never_supervises_base_closure_or_cavity_texture(self):
        from PIL import Image, ImageDraw

        angles = np.linspace(0, np.pi, 100)
        path = np.stack((32 + 16 * np.cos(angles), 42 - 24 * np.sin(angles)), axis=1)
        canvas = Image.new("1", (64, 64))
        ImageDraw.Draw(canvas).line([tuple(p) for p in path], fill=1, width=3)
        mask, sector = np.asarray(canvas, bool), np.ones((64, 64), bool)
        observation = contour_observation(mask, sector)
        self.assertEqual(observation["status"], "ok")
        self.assertGreater(observation["distance"][42, 32], 10)
        self.assertTrue(observation["valid"].any())
        roi = contour_matching_roi(mask, sector)
        self.assertFalse(roi[30, 32])
        self.assertFalse(roi[46, 32])
        self.assertTrue(roi[12, 32])
        self.assertFalse((roi & mask).any())


class ManifestTests(unittest.TestCase):
    def test_sampling_policy_controls_reader_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp)
            base, extended = root / "endpoint", root / "annotated"
            args = SimpleNamespace(
                sampling="endpoints", source="camus", output=base, reuse_root=None, raw=root, workers=1
            )
            sample = dict(id="case", mask_sector_coverage=[1, 1], masks=2, sampling_group="case")
            with patch.object(manifest, "camus_endpoints", return_value=([sample], {})) as endpoints:
                manifest.prepare_source(args)
                endpoints.assert_called_once_with(root, base, 1)
                with self.assertRaisesRegex(ValueError, "already prepared"):
                    manifest.prepare_source(args)
            endpoint = manifest.load_manifest(base)
            self.assertEqual(endpoint["schema"], ENDPOINT_SCHEMA)

            args.sampling = "annotated"
            with self.assertRaisesRegex(ValueError, "reuse-root"):
                manifest.prepare_source(args)
            args.reuse_root = base
            with self.assertRaisesRegex(ValueError, "separate"):
                manifest.prepare_source(args)
            args.output = extended
            with patch.object(manifest, "camus_annotated", return_value=([sample], {})) as annotated:
                manifest.prepare_source(args)
                annotated.assert_called_once_with(args, endpoint)
            self.assertEqual(manifest.load_manifest(extended)["schema"], ANNOTATED_SCHEMA)
            self.assertEqual(manifest.load_manifest(base), endpoint)
            endpoint["records"].clear()
            (base / "manifest.json").write_text(json.dumps(endpoint))
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                manifest.prepare_source(args)

    def test_failed_coverage_never_deletes_reused_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            output = Path(tmp) / "annotated"
            output.mkdir()
            for path in (output / "written.npz", output.parent / "reused.npz"):
                path.write_bytes(b"sample")
            written = dict(id="bad", training_file="written.npz", mask_sector_coverage=[1, 0.8])
            reused = dict(
                written, id="reused", training_file="../reused.npz", cache_reused_from="../manifest.json"
            )
            data = dict(policy=manifest.ANNOTATED_POLICY, records=[], sources={})
            manifest.register_samples(output, data, "camus", [written, reused], {}, annotated=True)
            self.assertFalse((output / "written.npz").exists())
            self.assertTrue((output.parent / "reused.npz").exists())
            self.assertEqual(data["records"], [])
            self.assertEqual(len(data["sources"]["camus"]["insufficient_image_support"]), 2)
            del reused["cache_reused_from"]
            with self.assertRaisesRegex(ValueError, "outside"):
                manifest.register_samples(output, data, "camus", [reused], {}, annotated=True)
            self.assertTrue((output.parent / "reused.npz").exists())
