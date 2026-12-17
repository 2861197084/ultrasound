"""预训练来源和独立评测集的隔离约束。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from maskecho.data.hmcqu import _deduplicate
from maskecho.data.multisource import camus, manifest
from maskecho.data.multisource.dataset import CamusMaskDataset
from maskecho.geometry.observations import contour_matching_roi, contour_observation
from maskecho.utils.experiment import sha256


class MultisourceDataTests(unittest.TestCase):
    def test_official_holdouts_and_synthetic_parents_are_removed_before_reading_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "camus"
            raw.mkdir()
            split = {"training": "p1 p2 p3", "validation": "p4", "testing": "p5"}
            catalog = raw / "source_catalog.json"
            catalog.write_text(
                json.dumps(
                    {
                        "patients": [
                            dict(name=f"p{i}", info=f"Age: {17 if i == 3 else 38}") for i in range(1, 6)
                        ]
                    }
                )
            )
            hashes = {}
            for name, ids in split.items():
                path = raw / f"subgroup_{name}.txt"
                path.write_text(ids)
                hashes[name] = sha256(path)
            synthetic = root / "synthetic_camus/manifest.json"
            synthetic.parent.mkdir()
            synthetic.write_text(
                json.dumps({"files": [{"name": "s1.mat"}, {"name": "s1_with_artifacts.mat"}]})
            )
            mapping = dict(
                camus_catalog_sha256=sha256(catalog),
                split_sha256=hashes,
                synthetic_manifest_sha256=sha256(synthetic),
                synthetic_to_camus={"s1": "p2"},
            )
            holdout = root / "holdout.json"
            holdout.write_text(json.dumps(mapping))
            with patch.object(camus, "HOLDOUT", holdout):
                selected, excluded, _ = camus.camus_cohort(raw)
                self.assertEqual(set(selected), {"p1"})
                self.assertEqual(len(excluded), 4)
                holdout.write_text(json.dumps(dict(mapping, synthetic_to_camus={})))
                with self.assertRaisesRegex(ValueError, "both variants"):
                    camus.camus_cohort(raw)
                (raw / "subgroup_training.txt").write_text("p1 p5")
                with self.assertRaisesRegex(ValueError, "official split"):
                    camus.camus_cohort(raw)

    def test_rejects_other_sources_stale_inputs_and_relabelled_subjects(self):
        for other in ([], ["camus", "camus"], ["echonet_dynamic"], ["hmcqu"], ["synthetic_camus"]):
            with self.assertRaisesRegex(ValueError, "CAMUS training"):
                CamusMaskDataset(".", sources=other)
        row = dict(
            id="camus_p1",
            source_patient="p1",
            dataset_id="camus",
            original_split="train",
            split="train",
            mask_semantics="myocardium",
            masks=2,
            phase_order=["ED", "ES"],
            training_file="training/camus/camus_p1.npz",
            mask_sector_coverage=[0.95, 1.0],
        )
        meta = dict(
            source_isolation_sha256=sha256(camus.HOLDOUT),
            raw_root=".",
            excluded=[],
            insufficient_image_support=[],
        )
        data = dict(
            schema=manifest.SCHEMA, policy=manifest.ENDPOINT_POLICY, records=[row], sources={"camus": meta}
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(manifest, "camus_cohort", return_value=({"p1": {}}, [], {})),
        ):
            root = Path(tmp)
            manifest.save_manifest(root, data)
            self.assertEqual(manifest.load_manifest(root), data)
            for change in (
                dict(original_split="test"),
                dict(source_patient="p2"),
                dict(mask_sector_coverage=[0.91, 1]),
                dict(training_file="../camus_p1.npz"),
                dict(dataset_id="hmcqu"),
            ):
                with self.assertRaises(ValueError):
                    manifest.validate_cohort(root, dict(data, records=[dict(row, **change)]))
            data["records"].clear()
            (root / "manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                manifest.load_manifest(root)

    def test_external_duplicates_must_agree_on_the_common_interval(self):
        source = SimpleNamespace(
            getinfo=lambda path: SimpleNamespace(file_size=4, CRC=1), read=lambda path: b"same"
        )
        short, long = [
            dict(id=name, video_file=name, first=1, stop=end) for name, end in (("a", 3), ("b", 5))
        ]

        def masks(_, row):
            return np.ones(row["stop"] - row["first"], dtype=bool)

        with patch("maskecho.data.hmcqu._read_masks", side_effect=masks):
            self.assertEqual(_deduplicate(source, [short, long]), [dict(long, duplicate_ids=["a"])])
        with patch("maskecho.data.hmcqu._read_masks", side_effect=[np.ones(4), np.zeros(2)]):
            with self.assertRaisesRegex(ValueError, "conflicting"):
                _deduplicate(source, [short, long])

    def test_reader_accepts_only_endpoints_and_rejects_trajectory_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = np.zeros((448, 448), bool)
            mask[150:300, 150:300] = True
            values = dict(
                images=np.full((5, 1, 448, 448), 100, np.uint8),
                masks=np.broadcast_to(mask, (2, 1, 448, 448)),
                mask_frame_indices=np.array([0, 4]),
                timestamps=np.arange(5, dtype=float),
                raw_frame_indices=np.arange(10, 15),
                sector_mask=np.ones((448, 448), bool),
                boundary_valid_masks=np.zeros((2, 448, 448), bool),
            )
            np.savez_compressed(root / "sample.npz", **values)
            record = dict(
                id="sample",
                exam_id="sample",
                dataset_id="camus",
                split="train",
                mask_semantics="myocardium",
                training_file="sample.npz",
            )
            with patch("maskecho.data.multisource.dataset.load_manifest", return_value={"records": [record]}):
                dataset = CamusMaskDataset(root)
            sample = dataset[0]
            self.assertEqual(sample["masks"].shape[0], 2)
            self.assertTrue((sample["matching_rois"] & sample["masks"]).any())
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
