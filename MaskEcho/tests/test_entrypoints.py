"""用临时文件检查入口参数、配置优先级和复现边界，不读真实影像。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from maskecho import prepare, train
from maskecho.data import datasets
from maskecho.data.echoxflow import _verify_cache
from maskecho.evaluate import attach_wall_model, build_parser
from maskecho.models.fusion import FEATURES, load_fusion
from maskecho.training.settings import configure_cycle, configure_pretraining
from maskecho.utils import experiment
from maskecho.utils.config import load_training_config, parse_motion_fit


class TrainingConfigTests(unittest.TestCase):
    def test_progress_options_for_segmentation_and_pairs(self):
        flags = ["--progress", "log", "--progress-interval", "5"]
        training = train.build_parser()
        for args in (
            training.parse_args(["segmentation", *flags]),
            training.parse_args(["pairs", "--config", "config.json", *flags]),
            build_parser().parse_args(["pairs", "--checkpoint", "x", "--output-dir", "out", *flags]),
        ):
            self.assertEqual((args.progress, args.progress_interval), ("log", 5.0))

    def test_motion_scale_default_and_post_fit_scopes(self):
        parser = build_parser()
        base = "cycle --checkpoint x --output-dir out --motion-fit texture".split()
        self.assertNotIn("refit_scale", parse_motion_fit(parser.parse_args(base)))
        for option, expected in (
            ([], True),
            (["before"], True),
            (["after"], "after"),
            (["regional"], "regional"),
        ):
            args = base + ["--motion-refit-scale", *option, "--motion-local-fit", "mean"]
            self.assertEqual(parse_motion_fit(parser.parse_args(args))["refit_scale"], expected)

    def test_wall_model_must_match_masks_and_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wall").mkdir()
            weights = root / "wall/best.pt"
            weights.write_bytes(b"weights")
            selection = dict(summary=dict(checkpoint_sha256=experiment.sha256(weights)))
            experiment.write_json(weights.parent / "validation.json", selection)
            parent = dict(
                manifest_sha256="manifest",
                train_records=[dict(id="a", training_file="train.npz")],
                validation_records=[dict(id="b", training_file="val.npz")],
                training_file_sha256={"a": "train", "b": "val"},
            )
            wall = dict(
                manifest_sha256="manifest",
                masks_per_video=5,
                supervision=dict(train=[dict(id="a")] * 5, validation=[dict(id="b")] * 5),
                data_sha256={"train.npz": "train", "val.npz": "val"},
            )
            experiment.write_json(root / "run.json", parent)
            experiment.write_json(weights.parent / "run.json", wall)
            with patch("maskecho.evaluate.GeometryPredictor.from_checkpoint") as load:
                motion = type("Motion", (), {"cfg": {}})()
                attach_wall_model(motion, root / "best.pt", weights, "cpu")
                load.assert_called_once_with(weights, "cpu")
                self.assertEqual(motion.cfg["motion_wall_sha256"], experiment.sha256(weights))
                wall["data_sha256"]["train.npz"] = "different"
                experiment.write_json(weights.parent / "run.json", wall)
                with self.assertRaisesRegex(ValueError, "cohorts differ"):
                    attach_wall_model(motion, root / "best.pt", weights, "cpu")

    def test_fusion_model_tied_to_checkpoint_and_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "parent.pt"
            parent.write_bytes(b"network")
            solution = Path(directory) / "fusion.json"
            weights = dict(
                features=FEATURES,
                coefficients=[0.0] * len(FEATURES),
                checkpoint_sha256=experiment.sha256(parent),
                motion_fit=dict(mode="texture", anchor=0.00012, bending=0.005, passes=2),
            )
            experiment.write_json(solution, weights)
            config = load_fusion(solution, parent)
            self.assertEqual(config["motion_fit"]["passes"], 2)
            self.assertEqual(config["motion_fit"]["bending"], 0.005)
            parent.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "different network"):
                load_fusion(solution, parent)

    def test_patch_controls_match_in_pretraining_and_cycle_and_are_independent(self):
        parser = train.build_parser()
        patch = ["--variant", "P1", "--temporal-head", "patch_correlation"]
        for stage, configure in (("cycle", configure_cycle), ("pretrain", configure_pretraining)):
            common = [stage, "--config", "configs/training/cycle5.json"]
            for flags in (
                [],
                ["--patch-pyramid"],
                ["--patch-smoothing"],
                ["--patch-pyramid", "--patch-smoothing"],
            ):
                args = parser.parse_args([*common, *patch, *flags])
                cfg = configure(train.motion_config(args), args)
                self.assertEqual(cfg["temporal_sampling"], "trajectory")
                self.assertEqual(cfg.get("patch_pyramid", False), "--patch-pyramid" in flags)
                self.assertEqual(cfg.get("patch_smoothing", False), "--patch-smoothing" in flags)
            args = parser.parse_args([*common, "--patch-pyramid"])
            with self.assertRaisesRegex(ValueError, "patch_correlation"):
                configure(train.motion_config(args), args)

    def test_patch_correlation_uses_moving_centers_only(self):
        parser = train.build_parser()
        command = ["cycle", "--variant", "P1", "--temporal-head", "patch_correlation"]
        args = parser.parse_args(command)
        cfg = configure_cycle(train.motion_config(args), args)
        self.assertEqual(cfg["temporal_sampling"], "trajectory")
        self.assertEqual(cfg["temporal_head"], "patch_correlation")
        self.assertEqual(cfg["epochs"], 30)
        args = parser.parse_args([*command, "--temporal-sampling", "fixed"])
        with self.assertRaisesRegex(ValueError, "trajectory"):
            configure_cycle(train.motion_config(args), args)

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
        self.assertNotIn("image_pretraining", cfg)
        self.assertNotIn("model_config", cfg)
        self.assertNotIn("pretraining", cfg)

        args = parser.parse_args(["cycle", "--run-dir", "runs/custom", "--data-root", "data/frozen"])
        cfg = configure_cycle(train.motion_config(args), args)
        self.assertEqual((cfg["run_dir"], cfg["data_root"]), ("runs/custom", "data/frozen"))

    def test_image_pretraining_keeps_fixed_budget_and_rejects_ambiguous_conditions(self):
        parser = train.build_parser()
        base = ["pretrain", "--config", "configs/training/cycle5.json"]
        for source in ("echonet", "echoxflow"):
            for limit in ([], ["--image-videos", "161"]):
                args = parser.parse_args([*base, "--image-source", source, *limit])
                cfg = configure_pretraining(train.motion_config(args), args)
                self.assertEqual(cfg["max_steps"], 7465)
                self.assertEqual(cfg["sources"], [source])
                self.assertEqual(cfg["selection_mode"], "last")
                self.assertEqual(cfg["heldout_data_root"], "data/echoxflow/cycle5")
                self.assertEqual(cfg["image_videos"], 161 if limit else None)
                self.assertNotIn("loss", cfg)
                self.assertNotIn("synthetic_correspondence", cfg)
                self.assertNotIn("camus", str(cfg))
        args = parser.parse_args([*base, "--image-videos", "161"])
        with self.assertRaisesRegex(ValueError, "image-source"):
            train.motion_config(args)
        args = parser.parse_args([*base, "--image-source", "echonet"])
        for override in (
            dict(image_videos=0),
            dict(image_videos=7466),
            dict(synthetic_correspondence_weight=1),
        ):
            with self.assertRaisesRegex(ValueError, "Image pretraining"):
                configure_pretraining(dict(train.motion_config(args), **override), args)

    def test_pretraining_settings_do_not_leak_into_finetuning(self):
        parser = train.build_parser()
        shared = ["--config", "configs/training/cycle5.json", "--seed", "3"]
        before = parser.parse_args(["pretrain", *shared])
        after = parser.parse_args(["cycle", *shared, "--learning-rate-schedule", "cosine"])
        pretrain = configure_pretraining(train.motion_config(before), before)
        cycle = configure_cycle(train.motion_config(after), after)
        self.assertEqual(pretrain["selection_mode"], "last")
        self.assertEqual(pretrain["sources"], ["camus"])
        self.assertNotIn("validation_data_root", pretrain)
        self.assertEqual(cycle["data_root"], pretrain["heldout_data_root"])
        self.assertNotEqual(pretrain["data_root"], cycle["data_root"])
        self.assertTrue(pretrain["run_dir"].endswith("camus_seed3"))
        self.assertTrue(cycle["run_dir"].endswith("p0_seed3"))
        self.assertNotIn("validation_schedule", cycle)
        self.assertNotIn("max_steps", cycle)
        with self.assertRaisesRegex(ValueError, "pretraining configuration"):
            train.motion_config(parser.parse_args(["pretrain", "--config", "configs/training/cycle3.json"]))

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
    def test_direct_cache_read_rejects_an_old_list_or_a_changed_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = root / "protocol.json"
            protocol.write_text("{}")
            source = dict(
                config=dict(data_revision="release"),
                protocol_sha256=experiment.sha256(protocol),
                split_ids_sha256={
                    "train": hashlib.sha256(json.dumps([]).encode()).hexdigest(),
                    "test": hashlib.sha256(json.dumps(["clip"]).encode()).hexdigest(),
                },
            )
            manifest = dict(
                provenance=source,
                fingerprint=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                records=[dict(id="clip", split="test")],
            )
            with patch.object(datasets, "PROTOCOL", protocol):
                (root / "manifest.json").write_text(json.dumps(manifest))
                self.assertEqual(datasets.load_echo_manifest(root), manifest)
                del source["config"]["data_revision"]
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "provenance"):
                    datasets.load_echo_manifest(root)
                source["config"]["data_revision"] = "release"
                manifest["records"].append(dict(id="extra", split="unknown"))
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Unknown EchoXFlow split"):
                    datasets.load_echo_manifest(root)
                manifest["records"].pop()
                manifest["records"][0]["split"] = "train"
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "split"):
                    datasets.load_echo_manifest(root)
                protocol.write_text('{"version":"changed"}')
                with self.assertRaisesRegex(ValueError, "comparison protocol"):
                    datasets.load_echo_manifest(root)

    def test_cache_requires_both_training_files_and_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = dict(
                id="case",
                training_file="train.npz",
                exam_id="exam",
                fold=3,
                split="validation",
                video_sha256="video",
            )
            fixed = dict(
                **record,
                source="annotations",
                video="raw",
                link_id="link",
                contour_path="contour",
                contour_timestamps_path="ct",
                video_timestamps_path="vt",
                frame_path="frames",
                source_attrs_sha256="source_attrs",
                video_attrs_sha256="video_attrs",
            )
            protocol = dict(records=[fixed])
            (root / "audit.json").write_text(json.dumps(protocol))
            (root / "manifest.json").write_text(
                json.dumps(dict(fingerprint="abc", schema=1, records=[record]))
            )
            (root / "train.npz").write_bytes(b"training")
            with self.assertRaisesRegex(ValueError, "case.npz"):
                _verify_cache(root, "abc", protocol)
            (root / "evaluation").mkdir()
            (root / "evaluation/case.npz").write_bytes(b"reference")
            _verify_cache(root, "abc", protocol)
            with self.assertRaisesRegex(ValueError, "source or split"):
                _verify_cache(root, "abc", dict(records=[dict(fixed, fold=4)]))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                _verify_cache(root, "other", protocol)
            (root / "train.npz").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "train.npz"):
                _verify_cache(root, "abc", protocol)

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
