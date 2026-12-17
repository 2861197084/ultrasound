"""多源采样、验证调度与中断后精确恢复。"""

import copy
import hashlib
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from maskecho import train
from maskecho.data.datasets import PROTOCOL
from maskecho.data.multisource.appearance import AppearanceDataset
from maskecho.training import pretraining
from maskecho.training.initialization import (
    initialize_pretrained_sequence,
)
from maskecho.training.optimization import ValidationSchedule
from maskecho.training.sampling import (
    SourceQuotaSampler,
    next_pretraining_index,
    source_sampling,
)
from maskecho.training.settings import configure_cycle
from maskecho.utils.config import load_training_config
from maskecho.utils.experiment import sha256
from maskecho.utils.progress import Progress


class _ImageProposal(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.zeros(1, 2, 3, 3))

    def forward_sequence(self, video, sector, encode_chunk_size):
        return dict(grids=torch.cat([self.shift * 0] + [self.shift] * (len(video) - 1)))

    def trainable_state(self):
        return self.state_dict()

    def load_trainable_state(self, state):
        self.load_state_dict(state)


def _unlabeled_target(target):
    rng = np.random.default_rng(40)
    (target / "training").mkdir(parents=True)
    rows = []
    for i, split in enumerate(("train", "train", "validation", "test")):
        row = dict(
            id=f"v{i}",
            exam_id=f"e{i}",
            fold=(0, 1, 3, 4)[i],
            video_sha256=f"s{i}",
            split=split,
            training_file=f"training/v{i}.npz",
            num_frames=2,
        )
        rows.append(row)
        # 文件里故意没有区域、点坐标或生理标签。
        np.savez(
            target / row["training_file"],
            images=rng.integers(0, 256, (2, 1, 448, 448), dtype=np.uint8),
            raw_frame_indices=np.arange(2),
        )
    splits = {
        s: hashlib.sha256(json.dumps([r["id"] for r in rows if r["split"] == s]).encode()).hexdigest()
        for s in ("train", "validation", "test")
    }
    source = dict(
        protocol_sha256=sha256(PROTOCOL),
        config=dict(data_revision="fixture"),
        split_ids_sha256=splits,
    )
    fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    (target / "manifest.json").write_text(
        json.dumps(dict(schema=2, records=rows, provenance=source, fingerprint=fingerprint))
    )
    return fingerprint


class ImagePretrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root / "target"
        self.fingerprint = _unlabeled_target(self.target)

    def test_subsets_use_the_same_frames_and_reject_heldout_copies(self):
        def dataset(count):
            return AppearanceDataset(
                self.target, self.target, source="echoxflow", count=count, seed=0, workers=1
            )

        small, full = dataset(1), dataset(2)
        self.assertEqual(set(small[0]), {"id", "image", "sector_mask", "frame"})
        self.assertEqual(small.records, full.records[:1])
        np.testing.assert_array_equal(small[0]["image"], full[0]["image"])
        (self.target / "training/v2.npz").write_bytes((self.target / "training/v0.npz").read_bytes())
        with self.assertRaisesRegex(ValueError, "matches EchoXFlow held-out"):
            dataset(2)

    def test_fixed_budget_and_compatible_transfer(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        parser = train.build_parser()
        patch_args = ["--variant", "P1", "--temporal-head", "patch_correlation", "--patch-pyramid"]
        args = parser.parse_args(
            [
                "pretrain",
                "--config",
                "configs/training/cycle5.json",
                "--image-source",
                "echoxflow",
                "--device",
                "cpu",
                "--progress",
                "off",
                *patch_args,
            ]
        )
        cfg = dict(
            train.motion_config(args),
            data_root="target",
            heldout_data_root="target",
            backbone_weights="public.pth",
            backbone_repo="backbone",
            run_dir="run",
            max_steps=3,
            warmup_steps=1,
            cpu_threads=2,
        )
        root, run, fingerprint = self.root, self.root / "run", self.fingerprint
        (root / "public.pth").write_bytes(b"public")
        with (
            patch.object(pretraining, "ROOT", root),
            patch.object(pretraining, "MotionProposal", _ImageProposal),
            patch.object(
                pretraining,
                "provenance",
                side_effect=lambda cfg, files: dict(config=cfg, source_sha256={}),
            ),
            patch.object(pretraining, "evaluate_sequence", side_effect=AssertionError("No validation")),
            redirect_stdout(io.StringIO()),
        ):
            pretraining.run_pretraining(cfg, args)
        info = json.loads((run / "run.json").read_text())
        chosen = json.loads((run / "selection.json").read_text())
        self.assertEqual({r["id"] for r in info["train_records"]}, {"v0", "v1"})
        self.assertTrue(info["image_audit"]["passed"])
        self.assertEqual(chosen["annotation_exposures"], 0)
        self.assertEqual((chosen["real_image_exposures"], chosen["generated_image_exposures"]), (3, 12))
        self.assertEqual(chosen["unique_video_records"], 2)
        cycle = parser.parse_args(["cycle", *patch_args])
        fine = configure_cycle(train.motion_config(cycle), cycle)
        info.update(config=fine, data_fingerprint=fingerprint)
        model = _ImageProposal(fine)
        path = run / "final.pt"
        initialized = initialize_pretrained_sequence(model, path, info)
        self.assertEqual(initialized["updates"], 3)
        self.assertGreater(float(model.shift.detach().norm()), 0)
        with self.assertRaisesRegex(ValueError, "target cohort"):
            initialize_pretrained_sequence(model, path, dict(info, data_fingerprint="another_split"))
        for change in (dict(patch_pyramid=False), dict(patch_smoothing=True)):
            with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                initialize_pretrained_sequence(model, path, dict(info, config=dict(fine, **change)))
        with self.assertRaisesRegex(ValueError, "completed stage and checkpoint"):
            initialize_pretrained_sequence(model, run / "last.pt", info)


class PretrainingTests(unittest.TestCase):
    def test_quota_sampler_covers_sources_rotates_variants_and_resumes(self):
        records = [dict(id=f"real_{i}", dataset_id="real", sampling_group=f"r{i}") for i in range(9)]
        records += [
            dict(id=f"s{i}_{variant}", dataset_id="synthetic_camus", sampling_group=f"s{i}", variant=variant)
            for i in range(4)
            for variant in ("clean", "artifact")
        ]
        rng = np.random.default_rng(0)
        sampler = SourceQuotaSampler(records, 100, rng)
        self.assertEqual(sampler.quotas, {"real": 60, "synthetic_camus": 40})
        prefix = [sampler.next() for _ in range(37)]
        saved, rng_state = sampler.state_dict(), copy.deepcopy(rng.bit_generator.state)
        suffix = [sampler.next() for _ in range(63)]
        restored_rng = np.random.default_rng(0)
        restored = SourceQuotaSampler(records, 100, restored_rng)
        restored.load_state_dict(saved)
        restored_rng.bit_generator.state = rng_state
        self.assertEqual(suffix, [restored.next() for _ in range(63)])
        samples = prefix + suffix
        self.assertEqual({records[i]["id"] for _, i in samples}, {r["id"] for r in records})
        for source, count in (("real", 9), ("synthetic_camus", 4)):
            sequence = [records[i] for s, i in samples if s == source]
            for start in range(0, len(sequence), count):
                block = sequence[start : start + count]
                self.assertEqual(len({r["sampling_group"] for r in block}), len(block))
        variants = [
            records[i]["variant"]
            for s, i in samples
            if s == "synthetic_camus" and records[i]["sampling_group"] == "s0"
        ]
        self.assertEqual(variants, ["clean", "artifact"] * 5)
        self.assertEqual(sampler.coverage(), restored.coverage())
        self.assertTrue(restored.coverage()["complete"])

    def test_full_coverage_counts_both_synthetic_variants(self):
        records = [
            dict(id=variant, dataset_id="synthetic_camus", sampling_group="case", variant=variant)
            for variant in ("clean", "artifact")
        ]
        sampler = SourceQuotaSampler(records, 4, np.random.default_rng(0))
        sampler.next()
        self.assertEqual(sampler.coverage()["unique_groups"], 1)
        self.assertEqual(sampler.coverage()["unique_records"], 1)
        self.assertFalse(sampler.coverage()["complete"])
        sampler.next()
        self.assertTrue(sampler.coverage()["complete"])
        self.assertEqual(sampler.coverage()["first_full_coverage_step"], 2)

    def test_validation_schedule_warmup_plateau_and_resumption(self):
        settings = dict(
            factor=0.5,
            reduce_patience=4,
            min_delta_mm=0.001,
            min_lrs=[1e-6, 3e-6],
            min_epochs=10,
            stop_patience=10,
        )

        def make():
            parameters = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
            optimizer = torch.optim.AdamW(
                [dict(params=[parameters[0]], lr=1e-4), dict(params=[parameters[1]], lr=3e-4)]
            )
            return optimizer, ValidationSchedule(optimizer, 2, settings)

        optimizer, schedule = make()
        np.testing.assert_allclose([g["lr"] for g in optimizer.param_groups], [5e-5, 1.5e-4])
        schedule.step()
        schedule.step()
        schedule.validate(1.0, 0)
        for epoch in (1, 2):
            self.assertFalse(schedule.validate(1.01, epoch)["learning_rate_reduced"])
        other_optimizer, other = make()
        other_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        other.load_state_dict(copy.deepcopy(schedule.state_dict()))
        for epoch in range(3, 11):
            score = 0.9995 if epoch == 3 else 1.01
            expected = schedule.validate(score, epoch)
            self.assertEqual(expected, other.validate(score, epoch))
            self.assertEqual(expected["learning_rate_reduced"], epoch in (4, 8))
            self.assertEqual(expected["stop"], epoch == 10)
        reset = schedule.validate(0.998, 11)
        self.assertTrue(reset["meaningful_improvement"])
        self.assertFalse(reset["stop"])

    def test_multisource_sampling_uses_frozen_counts_and_replays_rng(self):
        records = [
            dict(dataset_id=source) for source, count in (("c", 9), ("a", 1), ("b", 4)) for _ in range(count)
        ]
        sources, groups, probabilities = source_sampling(records)
        self.assertEqual(sources, ["a", "b", "c"])
        np.testing.assert_allclose(probabilities, [1 / 6, 2 / 6, 3 / 6], atol=0, rtol=1e-15)
        rng = np.random.default_rng(0)
        for _ in range(37):
            next_pretraining_index(sources, groups, probabilities, rng)
        state = copy.deepcopy(rng.bit_generator.state)
        expected = [next_pretraining_index(sources, groups, probabilities, rng) for _ in range(100)]
        restored = np.random.default_rng(999)
        restored.bit_generator.state = state
        actual = [next_pretraining_index(sources, groups, probabilities, restored) for _ in range(100)]
        self.assertEqual(actual, expected)
        for source, index in actual:
            self.assertEqual(records[index]["dataset_id"], source)

    def test_progress_early_stop_completes_with_actual_budget(self):
        for mode in ("bar", "log"):
            stream = io.StringIO()
            with patch("sys.stderr", stream):
                with Progress(100, "Pretrain", mode=mode) as display:
                    display.update(20)
                    display.complete("validation_plateau")
            self.assertIn("completed 20/100", stream.getvalue())
            self.assertIn("stop_reason=validation_plateau", stream.getvalue())
            self.assertNotIn("interrupted", stream.getvalue())
        stream = io.StringIO()
        with patch("sys.stderr", stream), self.assertRaisesRegex(RuntimeError, "failed"):
            with Progress(100, "Pretrain", mode="bar") as display:
                display.update(20)
                raise RuntimeError("failed")
        self.assertIn("interrupted 20/100", stream.getvalue())

    def test_pretraining_validation_selection_and_resume_preserve_updates(self):
        self._check_pretraining_resume(require_full_coverage=False, legacy_checkpoint=True)

    def test_pretraining_full_coverage_gates_selection_and_resumes_without_best(self):
        self._check_pretraining_resume(require_full_coverage=True)

    def test_pretraining_covered_best_before_minimum_survives_resume(self):
        for interrupt_step in (3, 6):
            with self.subTest(interrupt_step=interrupt_step):
                self._check_pretraining_resume(
                    require_full_coverage=True,
                    selection_min_steps=0,
                    minimum=6,
                    interrupt_step=interrupt_step,
                )

    def test_pretraining_100_step_selection_preserves_500_step_schedule_and_resume(self):
        for interrupt_step in (701, 1601):
            with self.subTest(interrupt_step=interrupt_step):
                self._check_pretraining_resume(
                    require_full_coverage=True,
                    selection_min_steps=0,
                    minimum=1500,
                    interrupt_step=interrupt_step,
                    split_cadence=True,
                )

    def _check_pretraining_resume(
        self,
        require_full_coverage,
        *,
        selection_min_steps=None,
        minimum=2,
        interrupt_step=3,
        split_cadence=False,
        legacy_checkpoint=False,
    ):
        class Proposal(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.backbone = torch.nn.Linear(1, 1)
                self.head = torch.nn.Linear(1, 1)

            def trainable_state(self):
                return self.state_dict()

            def load_trainable_state(self, state):
                self.load_state_dict(state)

        class TrainData:
            def __init__(self, root, split, sources):
                self.manifest = json.loads((root / "manifest.json").read_text())
                self.records = [r for r in self.manifest["records"] if r["dataset_id"] in sources]

            def __len__(self):
                return len(self.records)

            def __getitem__(self, index):
                return dict(id=self.records[index]["id"], mask_frame_indices=[0, 1])

        class ValidationData:
            schema = 2

            def __init__(self, root, split):
                self.records = json.loads((root / "manifest.json").read_text())["records"]

            def __len__(self):
                return len(self.records)

        interrupted = False

        def update(model, sample, cfg, optimizer, loss, device, observations, *, update_index):
            if interrupted and update_index == interrupt_step:
                raise RuntimeError("intentional interruption")
            optimizer.zero_grad(set_to_none=True)
            value = torch.rand(1, 1) + np.random.random() + random.random()
            objective = model.head(model.backbone(value)).square().sum()
            objective.backward()
            optimizer.step()
            return dict(loss=dict(total=float(objective.detach())), frames=2)

        def evaluate(model, dataset, cfg, device, **kwargs):
            step = int(kwargs["progress_desc"].split()[-1])
            if split_cadence:
                score = (
                    2.0
                    if step == 0
                    else 0.75
                    if step == 200
                    else 1.0 + 0.01 * (step // 500 - 1)
                    if step % 500 == 0
                    else 0.8
                )
            else:
                score = [2.0, 1.0, 0.9995, 1.01, 1.02, 1.03, 1.04][step]
            return dict(proposal=dict(summary={"full/midwall": dict(epe_mm=score)}))

        cfg = load_training_config("configs/training/cycle5.json")
        cfg.update(cfg.pop("pretraining"))
        cfg.update(
            max_steps=6,
            min_steps=minimum,
            validation_interval_steps=1,
            warmup_steps=0,
            checkpoint_interval=1,
            cpu_threads=1,
            data_root="data",
            heldout_data_root="target",
            validation_data_root="target",
            backbone_repo="backbone",
            backbone_weights="public.pth",
            require_full_coverage=require_full_coverage,
        )
        cfg.update(
            sources=["a", "b", "c"],
            selection_mode="validation_best",
            learning_rate_schedule="validation_plateau",
            validation_schedule=dict(
                min_epochs=minimum,
                stop_patience=3,
                reduce_patience=2,
                min_delta_mm=0.001,
                factor=0.5,
                min_lrs=[1e-6, 3e-6],
            ),
        )
        if selection_min_steps is not None:
            cfg["selection_min_steps"] = selection_min_steps
        if split_cadence:
            cfg.update(
                max_steps=2500,
                validation_interval_steps=100,
                scheduling_interval_steps=500,
                warmup_steps=157,
                checkpoint_interval=100,
            )
            cfg["validation_schedule"]["min_epochs"] = 3
        args = SimpleNamespace(
            variant=None,
            temporal_head=None,
            warm_start=None,
            pretrained_checkpoint=None,
            device="cpu",
            gpu_memory_fraction=None,
            progress="off",
            progress_interval=30.0,
            resume=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subdirectory in ("data", "target/evaluation", "backbone"):
                (root / subdirectory).mkdir(parents=True)
            (root / "public.pth").write_bytes(b"public")
            (root / "target/validation.npz").write_bytes(b"images")
            (root / "target/evaluation/validation.npz").write_bytes(b"reference")
            (root / "target/manifest.json").write_text(
                json.dumps(
                    dict(
                        fingerprint="target",
                        records=[dict(id="validation", split="validation", training_file="validation.npz")],
                    )
                )
            )
            sources = (
                ["a", "b", "c", "excluded_1", "excluded_2"] if selection_min_steps is None else cfg["sources"]
            )
            records = []
            for source in sources:
                path = root / "data" / f"{source}.npz"
                path.write_bytes(source.encode())
                records.append(
                    dict(id=source, dataset_id=source, training_file=path.name, sha256=sha256(path))
                )
            manifest = dict(
                schema="test",
                sources=sources,
                records=records,
                fingerprint="source",
                image_audit=dict(
                    passed=True,
                    cache_records_checked=len(records),
                    echoxflow_heldout_records=1,
                    matches=[],
                    echoxflow_manifest_fingerprint="target",
                ),
            )
            (root / "data/manifest.json").write_text(json.dumps(manifest))
            with (
                patch.object(pretraining, "ROOT", root),
                patch.object(pretraining, "MotionProposal", Proposal),
                patch.object(
                    pretraining,
                    "provenance",
                    side_effect=lambda cfg, files: dict(
                        config=cfg,
                        source_sha256={
                            "maskecho/__init__.py": sha256(
                                Path(__file__).resolve().parents[1] / "maskecho/__init__.py"
                            )
                        },
                    ),
                ),
                patch.object(pretraining, "CamusMaskDataset", TrainData),
                patch.object(pretraining, "SparseMaskDataset", ValidationData),
                patch.object(pretraining, "sample_observations", return_value=[]),
                patch.object(pretraining, "sequence_update", side_effect=update),
                patch.object(pretraining, "evaluate_sequence", side_effect=evaluate),
                redirect_stdout(io.StringIO()),
            ):
                if selection_min_steps is not None:
                    for declared in (sources[:-1], sources + ["unknown"]):
                        (root / "data/manifest.json").write_text(json.dumps(dict(manifest, sources=declared)))
                        with self.assertRaisesRegex(
                            ValueError, "source declarations and selected training sources"
                        ):
                            pretraining.run_pretraining(dict(cfg, run_dir="invalid"), args)
                    (root / "data/manifest.json").write_text(json.dumps(manifest))
                pretraining.run_pretraining(dict(cfg, run_dir="continuous"), args)
                if split_cadence:
                    pretraining.run_pretraining(
                        dict(cfg, run_dir="coarse", validation_interval_steps=500), args
                    )
                interrupted = True
                with self.assertRaisesRegex(RuntimeError, "intentional interruption"):
                    pretraining.run_pretraining(dict(cfg, run_dir="resumed"), args)
                if require_full_coverage and interrupt_step <= 5:
                    pending = torch.load(root / "resumed/last.pt", weights_only=False)
                    self.assertIsNone(pending["selected_checkpoint"])
                    self.assertIsNone(pending["progress"]["best_step"])
                    self.assertFalse((root / "resumed/best.pt").exists())
                if selection_min_steps is not None and interrupt_step == 6:
                    pending = torch.load(root / "resumed/last.pt", weights_only=False)
                    self.assertEqual(pending["selected_checkpoint"]["global_step"], 5)
                    self.assertLess(pending["progress"]["global_step"], minimum)
                    self.assertTrue(pending["progress"]["selection_eligible"])
                    self.assertFalse(pending["progress"]["stopped_early"])
                if legacy_checkpoint:
                    pending = torch.load(root / "resumed/last.pt", weights_only=False)
                    pending["progress"].pop("scheduling_checks")
                    torch.save(pending, root / "resumed/last.pt")
                interrupted, args.resume = False, True
                # 模拟best.pt已写入而last.pt尚未提交，恢复应以last.pt中的选模快照为准。
                (root / "resumed/best.pt").write_bytes(b"incomplete later selection")
                # 恢复时改用逐行进度，选模、采样和参数仍应与关闭进度的连续训练相同。
                args.progress = "log"
                with redirect_stderr(io.StringIO()) as progress:
                    pretraining.run_pretraining(dict(cfg, run_dir="resumed"), args)
                self.assertIn("Pretrain completed", progress.getvalue())
                self.assertIn("avg20=", progress.getvalue())
            expected = torch.load(root / "continuous/last.pt", weights_only=False)
            actual = torch.load(root / "resumed/last.pt", weights_only=False)
            for key in (
                "global_step",
                "best_step",
                "best_epe_mm",
                "source_draws",
                "order_sha256",
                "validation_checks",
                "scheduling_checks",
                "selection_eligible",
                "stopped_early",
            ):
                self.assertEqual(expected["progress"][key], actual["progress"][key])
            expected_updates = 2000 if split_cadence else max(5 if require_full_coverage else 4, minimum)
            expected_best = 200 if split_cadence else 5 if require_full_coverage else 2
            self.assertEqual(actual["progress"]["global_step"], expected_updates)
            self.assertEqual(actual["progress"]["best_step"], expected_best)
            self.assertEqual(expected["scheduler"], actual["scheduler"])
            self.assertEqual(expected["sampling_state"], actual["sampling_state"])
            self.assertEqual(expected["sample_rng"], actual["sample_rng"])
            torch.testing.assert_close(expected["torch_rng"], actual["torch_rng"], atol=0, rtol=0)
            for name, value in expected["model"].items():
                torch.testing.assert_close(value, actual["model"][name], atol=0, rtol=0)
            selected = torch.load(root / "resumed/best.pt", weights_only=False)
            for name, value in expected["selected_checkpoint"]["model"].items():
                torch.testing.assert_close(value, selected["model"][name], atol=0, rtol=0)
            selection = json.loads((root / "resumed/selection.json").read_text())
            self.assertEqual(selection["stop_reason"], "validation_plateau")
            self.assertEqual(selection["selected_exposure"]["updates"], expected_best)
            self.assertEqual(selection["updates"], expected_updates)
            if require_full_coverage:
                for step in [0] if split_cadence else range(5):
                    validation = json.loads((root / f"resumed/validation/step_{step:06d}.json").read_text())
                    self.assertFalse(validation["selection_eligible"])
                self.assertEqual(selection["selected_data_coverage"], selected["data_coverage"])
                self.assertTrue(selected["data_coverage"]["complete"])
                if not split_cadence:
                    self.assertEqual(selected["data_coverage"]["first_full_coverage_step"], 5)
                self.assertEqual(selected["data_coverage"]["unique_records"], 3)
            if split_cadence:
                coarse = torch.load(root / "coarse/last.pt", weights_only=False)
                self.assertEqual(actual["progress"]["validation_checks"], 20)
                self.assertEqual(actual["progress"]["scheduling_checks"], 4)
                self.assertEqual(coarse["progress"]["validation_checks"], 4)
                self.assertEqual(actual["global_step"], coarse["global_step"])
                self.assertEqual(actual["scheduler"], coarse["scheduler"])
                self.assertEqual(actual["sampling_state"], coarse["sampling_state"])
                for name, value in actual["model"].items():
                    torch.testing.assert_close(value, coarse["model"][name], atol=0, rtol=0)
                scheduled = [row["global_step"] for row in actual["history"] if row.get("scheduling_check")]
                self.assertEqual(scheduled, [500, 1000, 1500, 2000])
                for row, reference in zip(actual["history"], coarse["history"]):
                    self.assertEqual(row["learning_rates"], reference["learning_rates"])
                    if "validation_epe_mm" in row and not row["scheduling_check"]:
                        self.assertIsNone(row["convergence"])
                reductions = [
                    row["global_step"]
                    for row in actual["history"]
                    if row.get("convergence") and row["convergence"]["learning_rate_reduced"]
                ]
                self.assertEqual(reductions, [1500])
                self.assertEqual(
                    actual["history"][1499]["learning_rates"],
                    [cfg["lora_learning_rate"], cfg["head_learning_rate"]],
                )
                self.assertEqual(
                    actual["history"][1500]["learning_rates"],
                    [0.5 * cfg["lora_learning_rate"], 0.5 * cfg["head_learning_rate"]],
                )
                self.assertEqual(actual["history"][1999]["convergence"]["stagnant_epochs"], 3)
                info = json.loads((root / "resumed/run.json").read_text())
                info.update(config=cfg, data_fingerprint="target")
                initialized = initialize_pretrained_sequence(Proposal(cfg), root / "resumed/best.pt", info)
                self.assertEqual((initialized["updates"], initialized["completed_updates"]), (200, 2000))


if __name__ == "__main__":
    unittest.main()
