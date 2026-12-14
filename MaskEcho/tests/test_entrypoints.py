"""用临时文件检查入口参数、配置优先级和复现边界，不读真实影像。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from maskecho import prepare, train
from maskecho.data.echoxflow import _verify_cache
from maskecho.training.settings import configure_cycle, configure_pretraining
from maskecho.utils import experiment
from maskecho.utils.config import load_training_config


class TrainingConfigTests(unittest.TestCase):
    def test_default_cycle_uses_the_prepared_data_and_keeps_overrides(self):
        data = prepare.build_parser().parse_args(["echoxflow"])
        protocol = json.loads((experiment.ROOT / data.config).read_text())
        parser = train.build_parser()
        args = parser.parse_args(["cycle", "--seed", "12", "--epochs", "9"])
        cfg = configure_cycle(train.motion_config(args), args)
        self.assertEqual(cfg["data_root"], protocol["output_dir"])
        self.assertEqual(protocol["mask_count"], 5)
        self.assertEqual((cfg["seed"], cfg["epochs"], cfg["refinement_steps"]), (12, 9, 3))
        self.assertEqual(cfg["run_dir"], "runs/cycle5/p0_seed12")
        self.assertNotIn("model_config", cfg)
        self.assertNotIn("pretraining", cfg)

        args = parser.parse_args(["cycle", "--run-dir", "runs/custom", "--data-root", "data/frozen"])
        cfg = configure_cycle(train.motion_config(args), args)
        self.assertEqual((cfg["run_dir"], cfg["data_root"]), ("runs/custom", "data/frozen"))

    def test_pretraining_settings_do_not_leak_into_finetuning(self):
        parser = train.build_parser()
        shared = ["--config", "configs/training/multisource_reliability.json", "--seed", "3"]
        before = parser.parse_args(["pretrain", *shared])
        after = parser.parse_args(["cycle", *shared, "--learning-rate-schedule", "cosine"])
        pretrain = configure_pretraining(train.motion_config(before), before)
        cycle = configure_cycle(train.motion_config(after), after)
        self.assertEqual(pretrain["selection_mode"], "validation_best")
        self.assertEqual(cycle["data_root"], pretrain["validation_data_root"])
        self.assertNotEqual(pretrain["data_root"], cycle["data_root"])
        self.assertTrue(pretrain["run_dir"].endswith("seed3/pretrain"))
        self.assertTrue(cycle["run_dir"].endswith("seed3/finetune"))
        self.assertNotIn("validation_schedule", cycle)
        self.assertNotIn("max_steps", cycle)
        with self.assertRaisesRegex(ValueError, "pretraining configuration"):
            train.motion_config(parser.parse_args(["pretrain", "--config", "configs/training/cycle5.json"]))

    def test_model_reference_is_relative_and_neither_nested_nor_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "stage.json"
            model = Path(tmp) / "model.json"
            config.write_text(json.dumps(dict(model_config="model.json", seed=1)))
            model.write_text(json.dumps(dict(grid_size=29)))
            self.assertEqual(load_training_config(config), dict(seed=1, grid_size=29))
            for invalid in (dict(seed=1), dict(model_config="stage.json")):
                model.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_training_config(config)


class FrozenInputTests(unittest.TestCase):
    def test_cache_requires_both_training_files_and_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = dict(id="case", training_file="train.npz")
            (root / "manifest.json").write_text(
                json.dumps(dict(fingerprint="abc", schema=1, records=[record]))
            )
            (root / "train.npz").write_bytes(b"training")
            with self.assertRaisesRegex(ValueError, "case.npz"):
                _verify_cache(root, "abc")
            (root / "evaluation").mkdir()
            (root / "evaluation/case.npz").write_bytes(b"reference")
            _verify_cache(root, "abc")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                _verify_cache(root, "other")
            (root / "train.npz").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "train.npz"):
                _verify_cache(root, "abc")

    def test_source_snapshot_roundtrip_and_drift_detection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "ROOT", Path(tmp)):
            root = Path(tmp)
            run = root / "run"
            nested = "maskecho/data/multisource/camus.py"
            for name in ("requirements-train.txt", "requirements-data.txt", nested):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("original")
            files = experiment.source_files()
            self.assertIn(nested, files)
            info = dict(source_sha256={name: experiment.sha256(root / name) for name in files})
            experiment.save_run(run, info)
            experiment.verify_snapshot(run, info, require_current=True)
            (root / nested).write_text("changed")
            experiment.verify_snapshot(run, info)
            with self.assertRaisesRegex(ValueError, "training source snapshot"):
                experiment.verify_snapshot(run, info, require_current=True)
            (run / "source" / nested).write_text("changed")
            with self.assertRaisesRegex(ValueError, "Frozen source hash"):
                experiment.verify_snapshot(run, info)
            for invalid in ("../outside.py", str(root / nested)):
                for action in (experiment.save_run, experiment.verify_snapshot):
                    with self.assertRaisesRegex(ValueError, "Invalid source path"):
                        action(run, dict(source_sha256={invalid: "invalid"}))
