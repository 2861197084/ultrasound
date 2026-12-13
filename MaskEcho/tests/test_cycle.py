"""新整周期协议：物理指标、检查聚合与流式网格梯度。"""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from maskecho import correspondence, pretrain_motion, train_sequence
from maskecho.correction import bilinear_sample, control_coordinates
from maskecho.cycle_metrics import (aggregate_videos, cycle_metrics, deformation_metrics, directional_metrics, error_metrics,
                                   factorial_interaction, paired_intervals)
from maskecho.evaluate_motion import evaluate_external
from maskecho.experiment import sha256
from maskecho.motion_loss import MotionLoss, temporal_deformation_loss
from maskecho.motion import observation_tensors
from maskecho.observations import matching_roi, sample_observations, wall_observation
from maskecho.pretrain_motion import SourceQuotaSampler, next_pretraining_index, source_sampling
from maskecho.progress import Progress
from maskecho.train_sequence import (ValidationSchedule, initialize_pretrained_sequence,
                                     initialize_sequence_from_checkpoint, sequence_update)


class CycleContracts(unittest.TestCase):
    def test_directional_errors_use_open_contour_neighbors_and_energy(self):
        contour = np.array([(x, y) for y in range(5) for x in range(3)], np.float64)
        reference = np.stack([contour+[t*.1, 0.] for t in range(3)])
        prediction = reference+[3., 4.]
        valid = np.ones((3, 15), bool)
        valid[0] = False
        valid[1, 1] = False
        values, support = directional_metrics(prediction, reference, valid, np.repeat(np.arange(5), 3),
                                              {"full/all": valid})
        value = values["full/all"]
        self.assertEqual(support["full/all"]["positions"], 27)
        self.assertEqual(value["tangential_mae_mm"], 3.)
        self.assertEqual(value["normal_mae_mm"], 4.)
        self.assertAlmostEqual(value["tangential_squared_fraction"], 9/25)
        self.assertAlmostEqual(value["tangential_rmse_mm"]**2+value["normal_rmse_mm"]**2, 25.)

    def test_quota_sampler_covers_sources_rotates_variants_and_resumes(self):
        records = [dict(id=f"real_{i}", dataset_id="real", sampling_group=f"r{i}") for i in range(9)]
        records += [dict(id=f"s{i}_{variant}", dataset_id="synthetic_camus", sampling_group=f"s{i}", variant=variant)
                    for i in range(4) for variant in ("clean", "artifact")]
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
        samples = prefix+suffix
        self.assertEqual({records[i]["id"] for _, i in samples}, {r["id"] for r in records})
        for source, count in (("real", 9), ("synthetic_camus", 4)):
            sequence = [records[i] for s, i in samples if s == source]
            for start in range(0, len(sequence), count):
                block = sequence[start:start+count]
                self.assertEqual(len({r["sampling_group"] for r in block}), len(block))
        variants = [records[i]["variant"] for s, i in samples
                    if s == "synthetic_camus" and records[i]["sampling_group"] == "s0"]
        self.assertEqual(variants, ["clean", "artifact"]*5)
        self.assertEqual(sampler.coverage(), restored.coverage())
        self.assertTrue(restored.coverage()["complete"])

    def test_full_coverage_counts_both_synthetic_variants(self):
        records = [dict(id=variant, dataset_id="synthetic_camus", sampling_group="case", variant=variant)
                   for variant in ("clean", "artifact")]
        sampler = SourceQuotaSampler(records, 4, np.random.default_rng(0))
        sampler.next()
        self.assertEqual(sampler.coverage()["unique_groups"], 1)
        self.assertEqual(sampler.coverage()["unique_records"], 1)
        self.assertFalse(sampler.coverage()["complete"])
        sampler.next()
        self.assertTrue(sampler.coverage()["complete"])
        self.assertEqual(sampler.coverage()["first_full_coverage_step"], 2)

    def test_validation_schedule_warmup_plateau_and_resumption(self):
        settings = dict(factor=.5, reduce_patience=4, min_delta_mm=.001,
                        min_lrs=[1e-6, 3e-6], min_epochs=10, stop_patience=10)
        def make():
            parameters = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
            optimizer = torch.optim.AdamW([dict(params=[parameters[0]], lr=1e-4),
                                           dict(params=[parameters[1]], lr=3e-4)])
            return optimizer, ValidationSchedule(optimizer, 2, settings)
        optimizer, schedule = make()
        np.testing.assert_allclose([g["lr"] for g in optimizer.param_groups], [5e-5, 1.5e-4])
        schedule.step(); schedule.step()
        schedule.validate(1., 0)
        for epoch in (1, 2):
            self.assertFalse(schedule.validate(1.01, epoch)["learning_rate_reduced"])
        other_optimizer, other = make()
        other_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        other.load_state_dict(copy.deepcopy(schedule.state_dict()))
        for epoch in range(3, 11):
            score = .9995 if epoch == 3 else 1.01
            expected = schedule.validate(score, epoch)
            self.assertEqual(expected, other.validate(score, epoch))
            self.assertEqual(expected["learning_rate_reduced"], epoch in (4, 8))
            self.assertEqual(expected["stop"], epoch == 10)
        reset = schedule.validate(.998, 11)
        self.assertTrue(reset["meaningful_improvement"])
        self.assertFalse(reset["stop"])

    def test_contour_labels_do_not_create_area_supervision(self):
        size = 32
        objective = MotionLoss(dict(boundary=.01, bending=.001, outside=.01), size=size)
        image = torch.rand(1, 1, size, size)
        source = torch.zeros_like(image); source[..., 6:27, 10] = 1
        target = source.roll(3, dims=-1)
        sector = torch.ones_like(image)
        grid = torch.zeros(2, 5, 5, requires_grad=True)
        arguments = (grid, image, image.roll(3, dims=-1), source, target, sector,
                     sector, torch.zeros_like(image), {"status": "unlabeled"}, {"status": "unlabeled"})
        total, components = objective(*arguments, return_components=True, mask_semantics="lv_endocardial_contour")
        self.assertEqual(float(components["mask"]), 0.)
        self.assertGreater(float(objective(*arguments, return_components=True)[1]["mask"]), 0.)
        total.backward()
        self.assertTrue(torch.isfinite(grid.grad).all())

    def test_multisource_sampling_uses_frozen_counts_and_replays_rng(self):
        records = [dict(dataset_id=source) for source, count in (("c", 9), ("a", 1), ("b", 4))
                   for _ in range(count)]
        sources, groups, probabilities = source_sampling(records)
        self.assertEqual(sources, ["a", "b", "c"])
        np.testing.assert_allclose(probabilities, [1/6, 2/6, 3/6], atol=0, rtol=1e-15)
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

    def test_cavity_observations_do_not_use_wall_skeleton_or_cap_boundary(self):
        masks = np.zeros((2, 1, 64, 64), bool)
        masks[:, :, 15:50, 20:44] = True
        sector = np.ones((64, 64), bool)
        sample = dict(mask_semantics="lv_cavity", masks=masks, sector_mask=sector,
                      boundary_valid_masks=np.zeros((2, 64, 64), bool))
        sample["boundary_valid_masks"][:, 21:] = True
        with patch("maskecho.observations.skeletonize", side_effect=AssertionError("Cavity must not be skeletonized")):
            observations = sample_observations(sample)
        for observation in observations:
            self.assertEqual(observation["status"], "ok")
            valid_boundary = observation["boundary"][observation["valid"]]
            self.assertTrue((valid_boundary[:, 1] >= 21).all())
            self.assertFalse(observation["target_valid"][15, 32])
            self.assertTrue(observation["target_valid"][49, 32])
        sample["boundary_valid_masks"][:] = False
        self.assertTrue(all(obs["status"] == "no_valid_material_boundary" for obs in sample_observations(sample)))
        legacy = dict(masks=masks, sector_mask=sector)
        original = wall_observation(masks[0, 0], sector)
        for key, value in sample_observations(legacy)[0].items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, original[key])
            else:
                self.assertEqual(value, original[key])
        expected = (distance_transform_edt(~masks[0, 0]) <= 16) & sector
        np.testing.assert_array_equal(matching_roi(legacy, 0), expected)
        with self.assertRaisesRegex(ValueError, "exterior matching ROI"):
            matching_roi(sample, 0)
        sample["matching_rois"] = np.stack([expected & ~mask for mask in masks])
        np.testing.assert_array_equal(matching_roi(sample, 0), expected & ~masks[0, 0])

    def test_cross_dataset_initialization_checks_model_and_keeps_new_rng(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pair = torch.nn.Linear(2, 2)

            def load_trainable_state(self, state):
                self.load_state_dict(state)

        cfg = dict(sequence_mode=True, image_size=448, grid_size=29, lora_rank=8, lora_alpha=16,
                   refinement_steps=3, refinement_statistics="moments", motion_head="local_refine", seed=0)
        pretraining = dict(cfg, training_stage="multisource_pretraining", max_steps=20000)
        previous = dict(config=pretraining, data_fingerprint="external_masks",
                        backbone_sha256="public", backbone_source_sha256={"backbone.py": "same"})
        info = dict(previous, config=cfg, data_fingerprint="echoxflow_five_masks")
        source, target = Proposal(), Proposal()
        saved = dict(config=pretraining, model=source.state_dict(), global_step=20000, backbone_sha256="public",
                     data_fingerprint="external_masks")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"final.pt"
            (path.parent/"run.json").write_text(json.dumps(previous))
            torch.save(saved, path)
            before = torch.get_rng_state().clone()
            initialized = initialize_pretrained_sequence(target, path, info)
            torch.testing.assert_close(torch.get_rng_state(), before, atol=0, rtol=0)
            for name, value in source.state_dict().items():
                torch.testing.assert_close(target.state_dict()[name], value, atol=0, rtol=0)
            self.assertEqual(initialized["sample_order"], "reset")
            self.assertEqual(initialized["optimizer"], "reset")
            changed = copy.deepcopy(info)
            changed["config"]["refinement_steps"] = 2
            with self.assertRaisesRegex(ValueError, "refinement_steps"):
                initialize_pretrained_sequence(target, path, changed)
            changed = copy.deepcopy(info)
            changed["config"]["refinement_statistics"] = "none"
            with self.assertRaisesRegex(ValueError, "refinement_statistics"):
                initialize_pretrained_sequence(target, path, changed)
            changed = dict(info, backbone_sha256="other")
            with self.assertRaisesRegex(ValueError, "backbone_sha256"):
                initialize_pretrained_sequence(target, path, changed)
            saved["global_step"] = 19900
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "completed fixed update budget"):
                initialize_pretrained_sequence(target, path, info)

            pretraining.update(selection_mode="validation_best", min_steps=5000)
            previous["validation"] = dict(data_fingerprint=info["data_fingerprint"])
            saved.update(global_step=4000, best_epe_mm=1.5)
            path = path.with_name("best.pt")
            (path.parent/"run.json").write_text(json.dumps(previous))
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "completed pretraining selection record"):
                initialize_pretrained_sequence(target, path, info)
            selection = dict(completed=True, selection="validation_best", checkpoint="best.pt",
                checkpoint_sha256=sha256(path), updates=9000, best_step=4000, best_epe_mm=1.5,
                stop_reason="validation_plateau", validation_file="validation.json")
            (path.parent/"validation.json").write_text(json.dumps(
                dict(proposal=dict(summary={"full/midwall": dict(epe_mm=1.5)}))))
            selection_path = path.parent/"selection.json"
            selection_path.write_text(json.dumps(selection))
            initialized = initialize_pretrained_sequence(target, path, info)
            self.assertEqual((initialized["updates"], initialized["completed_updates"]), (4000, 9000))
            self.assertEqual(initialized["selection"], "validation_best")
            for changes in (dict(completed=False), dict(checkpoint_sha256="wrong"), dict(best_step=4500),
                            dict(updates=4999), dict(stop_reason="maximum_steps")):
                selection_path.write_text(json.dumps(dict(selection, **changes)))
                with self.assertRaisesRegex(ValueError, "completed stage and checkpoint"):
                    initialize_pretrained_sequence(target, path, info)

            cfg.update(refinement_aggregation="reliability_attention", aggregation_dim=32,
                       aggregation_sigma_px=64., aggregation_eps=.001)
            pretraining.update(cfg, require_full_coverage=True, min_steps=5000, selection_min_steps=0)
            previous["train_records"] = [dict(id="real", dataset_id="camus"),
                dict(id="clean", dataset_id="synthetic_camus", sampling_group="case"),
                dict(id="artifact", dataset_id="synthetic_camus", sampling_group="case")]
            coverage = dict(eligible_records=3, eligible_groups=2, unique_records=3, unique_groups=2,
                            complete=True, first_full_coverage_step=3900)
            saved["data_coverage"] = coverage
            torch.save(saved, path)
            (path.parent/"run.json").write_text(json.dumps(previous))
            validation = dict(proposal=dict(summary={"full/midwall": dict(epe_mm=1.5)}),
                              selection_eligible=True, data_coverage=coverage)
            (path.parent/"validation.json").write_text(json.dumps(validation))
            selection.update(checkpoint_sha256=sha256(path), selected_data_coverage=coverage)
            selection_path.write_text(json.dumps(selection))
            initialized = initialize_pretrained_sequence(target, path, info)
            self.assertEqual((initialized["updates"], initialized["completed_updates"]), (4000, 9000))
            for selection_minimum in (None, 4500):
                if selection_minimum is None:
                    pretraining.pop("selection_min_steps")
                else:
                    pretraining["selection_min_steps"] = selection_minimum
                torch.save(saved, path)
                (path.parent/"run.json").write_text(json.dumps(previous))
                selection_path.write_text(json.dumps(dict(selection, checkpoint_sha256=sha256(path))))
                with self.assertRaisesRegex(ValueError, "completed stage and checkpoint"):
                    initialize_pretrained_sequence(target, path, info)
            pretraining["selection_min_steps"] = 0
            torch.save(saved, path)
            (path.parent/"run.json").write_text(json.dumps(previous))
            selection.update(checkpoint_sha256=sha256(path))
            selection_path.write_text(json.dumps(selection))
            changed = copy.deepcopy(info)
            changed["config"]["aggregation_sigma_px"] = 32.
            with self.assertRaisesRegex(ValueError, "aggregation_sigma_px"):
                initialize_pretrained_sequence(target, path, changed)
            for bad in (dict(coverage, complete=False), dict(coverage, unique_records=2),
                        dict(coverage, first_full_coverage_step=4500)):
                saved["data_coverage"] = bad
                torch.save(saved, path)
                selection_path.write_text(json.dumps(dict(selection, checkpoint_sha256=sha256(path),
                                                         selected_data_coverage=bad)))
                with self.assertRaisesRegex(ValueError, "full record and variant coverage"):
                    initialize_pretrained_sequence(target, path, info)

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
                self._check_pretraining_resume(require_full_coverage=True, selection_min_steps=0,
                                              minimum=6, interrupt_step=interrupt_step)

    def test_pretraining_100_step_selection_preserves_500_step_schedule_and_resume(self):
        for interrupt_step in (701, 1601):
            with self.subTest(interrupt_step=interrupt_step):
                self._check_pretraining_resume(require_full_coverage=True, selection_min_steps=0,
                    minimum=1500, interrupt_step=interrupt_step, split_cadence=True)

    def _check_pretraining_resume(self, require_full_coverage, *, selection_min_steps=None,
                                 minimum=2, interrupt_step=3, split_cadence=False, legacy_checkpoint=False):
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
                self.records = [r for r in json.loads((root/"manifest.json").read_text())["records"]
                                if r["dataset_id"] in sources]

            def __len__(self):
                return len(self.records)

            def __getitem__(self, index):
                return dict(id=self.records[index]["id"], mask_frame_indices=[0, 1])

        class ValidationData:
            schema = 2

            def __init__(self, root, split):
                self.records = json.loads((root/"manifest.json").read_text())["records"]

            def __len__(self):
                return len(self.records)

        interrupted = False

        def update(model, sample, cfg, optimizer, loss, device, observations, *, update_index):
            if interrupted and update_index == interrupt_step:
                raise RuntimeError("intentional interruption")
            optimizer.zero_grad(set_to_none=True)
            value = torch.rand(1, 1)+np.random.random()+pretrain_motion.random.random()
            objective = model.head(model.backbone(value)).square().sum()
            objective.backward()
            optimizer.step()
            return dict(loss=dict(total=float(objective.detach())), frames=2)

        def evaluate(model, dataset, cfg, device, **kwargs):
            step = int(kwargs["progress_desc"].split()[-1])
            if split_cadence:
                score = (2. if step == 0 else .75 if step == 200 else
                         1.+.01*(step//500-1) if step % 500 == 0 else .8)
            else:
                score = [2., 1., .9995, 1.01, 1.02, 1.03, 1.04][step]
            return dict(proposal=dict(summary={"full/midwall": dict(epe_mm=score)}))

        cfg = json.loads((Path(__file__).parents[1]/"configs/motion_multidata_three_sources.json").read_text())
        cfg.update(cfg.pop("pretraining"))
        cfg.update(max_steps=6, min_steps=minimum, validation_interval_steps=1, warmup_steps=0,
                   checkpoint_interval=1, cpu_threads=1, data_root="data", heldout_data_root="target",
                   validation_data_root="target", backbone_repo="backbone", backbone_weights="public.pth",
                   require_full_coverage=require_full_coverage)
        cfg["validation_schedule"].update(min_epochs=minimum, stop_patience=3, reduce_patience=2)
        if selection_min_steps is not None:
            cfg.update(selection_min_steps=selection_min_steps, sources=["camus", "hmcqu", "synthetic_camus"])
        if split_cadence:
            cfg.update(max_steps=2500, validation_interval_steps=100, scheduling_interval_steps=500,
                       warmup_steps=157, checkpoint_interval=100)
            cfg["validation_schedule"]["min_epochs"] = 3
        args = SimpleNamespace(variant=None, temporal_head=None, warm_start=None, pretrained_checkpoint=None,
                               device="cpu", gpu_memory_fraction=None, progress="off", progress_interval=30., resume=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subdirectory in ("data", "target/evaluation", "backbone"):
                (root/subdirectory).mkdir(parents=True)
            (root/"public.pth").write_bytes(b"public")
            (root/"target/validation.npz").write_bytes(b"images")
            (root/"target/evaluation/validation.npz").write_bytes(b"reference")
            (root/"target/manifest.json").write_text(json.dumps(dict(fingerprint="target",
                records=[dict(id="validation", split="validation", training_file="validation.npz")])))
            sources = (["camus", "segrwma", "synthetic_camus", "echonet_dynamic", "cardiacudc"]
                       if selection_min_steps is None else cfg["sources"])
            records = []
            for source in sources:
                path = root/"data"/f"{source}.npz"
                path.write_bytes(source.encode())
                records.append(dict(id=source, dataset_id=source, training_file=path.name, sha256=sha256(path)))
            manifest = dict(schema="multisource_sparse_masks_v2",
                sources=sources, records=records, fingerprint="source", image_audit=dict(passed=True,
                cache_records_checked=len(records), echoxflow_heldout_records=1, matches=[],
                echoxflow_manifest_fingerprint="target"))
            (root/"data/manifest.json").write_text(json.dumps(manifest))
            with patch.object(pretrain_motion, "ROOT", root), \
                    patch.object(pretrain_motion, "MotionProposal", Proposal), \
                    patch.object(pretrain_motion, "provenance", side_effect=lambda cfg, files: dict(config=cfg, source_sha256={})), \
                    patch("maskecho.pretraining_data.MultisourceMaskDataset", TrainData), \
                    patch("maskecho.dataset.SparseMaskDataset", ValidationData), \
                    patch.object(pretrain_motion, "sample_observations", return_value=[]), \
                    patch.object(pretrain_motion, "sequence_update", side_effect=update), \
                    patch("maskecho.evaluate_motion.evaluate_sequence", side_effect=evaluate), redirect_stdout(io.StringIO()):
                if selection_min_steps is not None:
                    for declared in (sources[:-1], sources+["unknown"]):
                        (root/"data/manifest.json").write_text(json.dumps(dict(manifest, sources=declared)))
                        with self.assertRaisesRegex(ValueError, "source declarations and selected training sources"):
                            pretrain_motion.run_pretraining(dict(cfg, run_dir="invalid"), args)
                    (root/"data/manifest.json").write_text(json.dumps(manifest))
                pretrain_motion.run_pretraining(dict(cfg, run_dir="continuous"), args)
                if split_cadence:
                    pretrain_motion.run_pretraining(dict(cfg, run_dir="coarse", validation_interval_steps=500), args)
                interrupted = True
                with self.assertRaisesRegex(RuntimeError, "intentional interruption"):
                    pretrain_motion.run_pretraining(dict(cfg, run_dir="resumed"), args)
                if require_full_coverage and interrupt_step <= 5:
                    pending = torch.load(root/"resumed/last.pt", weights_only=False)
                    self.assertIsNone(pending["selected_checkpoint"])
                    self.assertIsNone(pending["progress"]["best_step"])
                    self.assertFalse((root/"resumed/best.pt").exists())
                if selection_min_steps is not None and interrupt_step == 6:
                    pending = torch.load(root/"resumed/last.pt", weights_only=False)
                    self.assertEqual(pending["selected_checkpoint"]["global_step"], 5)
                    self.assertLess(pending["progress"]["global_step"], minimum)
                    self.assertTrue(pending["progress"]["selection_eligible"])
                    self.assertFalse(pending["progress"]["stopped_early"])
                if legacy_checkpoint:
                    pending = torch.load(root/"resumed/last.pt", weights_only=False)
                    pending["progress"].pop("scheduling_checks")
                    torch.save(pending, root/"resumed/last.pt")
                interrupted, args.resume = False, True
                # 模拟best.pt已写入而last.pt尚未提交，恢复应以last.pt中的选模快照为准。
                (root/"resumed/best.pt").write_bytes(b"incomplete later selection")
                pretrain_motion.run_pretraining(dict(cfg, run_dir="resumed"), args)
            expected = torch.load(root/"continuous/last.pt", weights_only=False)
            actual = torch.load(root/"resumed/last.pt", weights_only=False)
            for key in ("global_step", "best_step", "best_epe_mm", "source_draws", "order_sha256", "validation_checks",
                        "scheduling_checks", "selection_eligible", "stopped_early"):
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
            selected = torch.load(root/"resumed/best.pt", weights_only=False)
            for name, value in expected["selected_checkpoint"]["model"].items():
                torch.testing.assert_close(value, selected["model"][name], atol=0, rtol=0)
            selection = json.loads((root/"resumed/selection.json").read_text())
            self.assertEqual(selection["stop_reason"], "validation_plateau")
            self.assertEqual(selection["selected_exposure"]["updates"], expected_best)
            self.assertEqual(selection["updates"], expected_updates)
            if require_full_coverage:
                for step in ([0] if split_cadence else range(5)):
                    validation = json.loads((root/f"resumed/validation/step_{step:06d}.json").read_text())
                    self.assertFalse(validation["selection_eligible"])
                self.assertEqual(selection["selected_data_coverage"], selected["data_coverage"])
                self.assertTrue(selected["data_coverage"]["complete"])
                if not split_cadence:
                    self.assertEqual(selected["data_coverage"]["first_full_coverage_step"], 5)
                self.assertEqual(selected["data_coverage"]["unique_records"], 3)
            if split_cadence:
                coarse = torch.load(root/"coarse/last.pt", weights_only=False)
                self.assertEqual(actual["progress"]["validation_checks"], 20)
                self.assertEqual(actual["progress"]["scheduling_checks"], 4)
                self.assertEqual(coarse["progress"]["validation_checks"], 4)
                self.assertEqual(actual["global_step"], coarse["global_step"])
                self.assertEqual(actual["scheduler"], coarse["scheduler"])
                self.assertEqual(actual["sampling_state"], coarse["sampling_state"])
                for name, value in actual["model"].items():
                    torch.testing.assert_close(value, coarse["model"][name], atol=0, rtol=0)
                scheduled = [row["global_step"] for row in actual["history"]
                             if row.get("scheduling_check")]
                self.assertEqual(scheduled, [500, 1000, 1500, 2000])
                for row, reference in zip(actual["history"], coarse["history"]):
                    self.assertEqual(row["learning_rates"], reference["learning_rates"])
                    if "validation_epe_mm" in row and not row["scheduling_check"]:
                        self.assertIsNone(row["convergence"])
                reductions = [row["global_step"] for row in actual["history"]
                              if row.get("convergence") and row["convergence"]["learning_rate_reduced"]]
                self.assertEqual(reductions, [1500])
                self.assertEqual(actual["history"][1499]["learning_rates"],
                                 [cfg["lora_learning_rate"], cfg["head_learning_rate"]])
                self.assertEqual(actual["history"][1500]["learning_rates"],
                                 [.5*cfg["lora_learning_rate"], .5*cfg["head_learning_rate"]])
                self.assertEqual(actual["history"][1999]["convergence"]["stagnant_epochs"], 3)
                info = json.loads((root/"resumed/run.json").read_text())
                info.update(config=cfg, data_fingerprint="target")
                initialized = initialize_pretrained_sequence(Proposal(cfg), root/"resumed/best.pt", info)
                self.assertEqual((initialized["updates"], initialized["completed_updates"]), (200, 2000))

    def test_texture_objectives_share_explicit_cavity_exterior_roi(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(2, 2, 5, 5))
                self.local = torch.nn.Conv2d(1, 8, 3, stride=8, padding=1)

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=torch.cat((self.fields[:1]*0, self.fields[1:])))

        size = 128
        masks = np.zeros((2, 1, size, size), bool)
        masks[:, :, 40:88, 40:88] = True
        rois = np.stack([(distance_transform_edt(~mask) <= 16) & ~mask for mask in masks[:, 0]])[:, None]
        sample = dict(id="cavity", images=np.random.default_rng(1).integers(0, 256, (2, 1, size, size), dtype=np.uint8),
            sector_mask=np.ones((size, size), bool), masks=masks, mask_frame_indices=np.array([0, 1]),
            timestamps=np.array([0., .2]), mask_semantics="lv_cavity", matching_rois=rois,
            boundary_valid_masks=np.zeros((2, size, size), bool))
        cfg = dict(variant="P0", encode_chunk_size=1, gradient_clip=100., seed=0,
            loss=dict(boundary=.01, bending=.001, outside=.01), synthetic_correspondence_weight=.08,
            synthetic_correspondence=dict(correspondence.SYNTHETIC_CORRESPONDENCE))
        model, loss = Proposal(), MotionLoss(cfg["loss"], size=size)
        with patch.object(loss, "forward", wraps=loss.forward) as objective, \
                patch.object(correspondence, "synthetic_pair", wraps=correspondence.synthetic_pair) as synthetic:
            result = sequence_update(model, sample, cfg, torch.optim.SGD(model.parameters(), lr=0.), loss,
                                     torch.device("cpu"), update_index=1)
        np.testing.assert_array_equal(objective.call_args.args[6].numpy()[0, 0], rois[0, 0])
        np.testing.assert_array_equal(synthetic.call_args.args[2].numpy()[0, 0], rois[0, 0])
        self.assertGreater(result["loss"]["synthetic_correspondence"], 0.)
        self.assertEqual(result["loss"]["boundary"], 0.)
        self.assertGreater(model.local.weight.grad.abs().sum().item(), 0.)

    def test_warm_start_preserves_shared_weights_budget_and_next_sample_order(self):
        class Proposal(torch.nn.Module):
            def __init__(self, temporal=False, fine=False, adjacent=False):
                super().__init__()
                self.pair = torch.nn.Linear(2, 2)
                self.temporal = torch.nn.Linear(2, 2) if temporal else None
                if temporal:
                    torch.nn.init.zeros_(self.temporal.weight)
                    torch.nn.init.zeros_(self.temporal.bias)
                self.fine_projection = torch.nn.Linear(2, 2, bias=False) if fine else None
                if fine:
                    torch.nn.init.zeros_(self.fine_projection.weight)
                self.adjacent_projection = torch.nn.Linear(2, 2, bias=False) if adjacent else None
                if adjacent:
                    torch.nn.init.zeros_(self.adjacent_projection.weight)

        source = Proposal()
        cfg = dict(variant="P0", temporal_head="none")
        info = dict(config=cfg, data_fingerprint="same_three_masks", training_file_sha256={"a": "mask_set_a"},
                    backbone_sha256="public_backbone", backbone_source_sha256={"backbone.py": "same_code"},
                    train_records=[dict(id="a"), dict(id="b")])
        rng = np.random.default_rng(0)
        for _ in range(30):
            order = rng.permutation(2).tolist()
        saved = dict(model=source.state_dict(), config=cfg, epoch=30, backbone_sha256="public_backbone",
                     progress=dict(epoch=30, global_step=60, position=2, order=order,
                                   image_exposures=300, training_seconds=12.),
                     sample_rng=copy.deepcopy(rng.bit_generator.state))
        expected_next = rng.permutation(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"last.pt"
            (path.parent/"run.json").write_text(json.dumps(info), encoding="utf-8")
            torch.save(saved, path)
            for temporal, fine, adjacent in ((False, False, False), (True, False, False), (False, True, False),
                                             (True, True, False), (False, False, True)):
                with self.subTest(temporal=temporal, fine=fine, adjacent=adjacent):
                    target = Proposal(temporal, fine, adjacent)
                    initialized, sample_rng = initialize_sequence_from_checkpoint(target, path, info)
                    for name, value in source.state_dict().items():
                        torch.testing.assert_close(target.state_dict()[name], value, rtol=0, atol=0)
                    expected_parameters = []
                    if temporal:
                        self.assertTrue(all(p.count_nonzero() == 0 for p in target.temporal.parameters()))
                        expected_parameters += ["temporal.bias", "temporal.weight"]
                    if fine:
                        self.assertFalse(target.fine_projection.weight.count_nonzero())
                        expected_parameters.append("fine_projection.weight")
                    if adjacent:
                        self.assertFalse(target.adjacent_projection.weight.count_nonzero())
                        expected_parameters.append("adjacent_projection.weight")
                    self.assertEqual(initialized["new_parameters"], sorted(expected_parameters))
                    continued = np.random.default_rng(99)
                    continued.bit_generator.state = sample_rng
                    np.testing.assert_array_equal(continued.permutation(2), expected_next)
                    self.assertEqual(initialized["parent_epochs"], 30)
                    self.assertEqual(initialized["parent_updates"], 60)
                    self.assertEqual(initialized["parent_image_exposures"], 300)
                    self.assertEqual(initialized["optimizer"], "reset")

            changed_masks = copy.deepcopy(info)
            changed_masks["training_file_sha256"]["a"] = "different_mask_set"
            with self.assertRaisesRegex(ValueError, "training_file_sha256"):
                initialize_sequence_from_checkpoint(Proposal(), path, changed_masks)
            changed_image_access = copy.deepcopy(info)
            changed_image_access["config"]["training_image_range"] = "ed_es"
            with self.assertRaisesRegex(ValueError, "training_image_range"):
                initialize_sequence_from_checkpoint(Proposal(), path, changed_image_access)
            incompatible = Proposal()
            incompatible.extra = torch.nn.Parameter(torch.ones(1))
            with self.assertRaisesRegex(ValueError, "parameter mismatch"):
                initialize_sequence_from_checkpoint(incompatible, path, info)
            nonzero_fine = Proposal(fine=True)
            torch.nn.init.ones_(nonzero_fine.fine_projection.weight)
            with self.assertRaisesRegex(ValueError, "zero initialized"):
                initialize_sequence_from_checkpoint(nonzero_fine, path, info)
            nonzero_adjacent = Proposal(adjacent=True)
            torch.nn.init.ones_(nonzero_adjacent.adjacent_projection.weight)
            with self.assertRaisesRegex(ValueError, "zero initialized"):
                initialize_sequence_from_checkpoint(nonzero_adjacent, path, info)
            saved["progress"]["position"] = 1
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "complete training epoch"):
                initialize_sequence_from_checkpoint(Proposal(), path, info)

    def test_physical_norm_thresholds_and_temporal_median(self):
        reference = np.zeros((3, 2, 2))
        prediction = np.array([[[0, 0], [0, 0]], [[3, 4], [0, 2]], [[3, 4], [0, 2]]], dtype=float)
        valid = np.ones((3, 2), dtype=bool)
        valid[0] = False
        result = error_metrics(prediction, reference, valid, 256.)
        self.assertEqual(result["epe_mm"], 3.5)
        self.assertEqual(result["l1_mte"], 4.5)
        self.assertEqual(result["l2_mte"], 3.5)
        self.assertEqual(result["l1_mean_error"], 4.5)
        self.assertEqual(result["l2_mean_error"], 3.5)
        self.assertEqual([result[f"l1_delta_{t}"] for t in (1, 2, 4)], [0., 0., .5])
        self.assertEqual([result[f"l2_delta_{t}"] for t in (1, 2, 4, 8, 16)], [0., 0., .5, 1., 1.])
        # 非线性单位转换和错误的全局median可被此例区分。
        prediction[:, 0, 0] = [1, 100, 101]
        prediction[:, 1, 0] = [2, 3, 200]
        prediction[..., 1] = 0
        result = error_metrics(prediction, reference, np.ones((3, 2), bool), 128.)
        self.assertEqual(result["l1_mte"], 103.)
        self.assertAlmostEqual(result["l1_mean_error"], 407/3)
        valid[1, 0] = False
        prediction[1, 0] = np.nan
        self.assertIsNotNone(error_metrics(prediction, reference, valid, 256.))
        prediction[2, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            error_metrics(prediction, reference, valid, 256.)

    def test_exam_weight_and_paired_identity(self):
        rows = [dict(id=str(i), exam_id=exam, reference_frames=[0, 1, 2], mask_frame_indices=[0, 1, 2],
                     strata={"full/midwall": {"epe_mm": value, "positions": 10}})
                for i, (exam, value) in enumerate((("a", 1.), ("a", 3.), ("b", 8.)))]
        left = aggregate_videos(rows)
        self.assertEqual(left["summary"]["full/midwall"]["epe_mm"], 5.)
        absolute = aggregate_videos(rows, bootstrap_replicates=5000)
        self.assertEqual(absolute["ci95"]["full/midwall"]["epe_mm"], [2., 8.])
        self.assertEqual(absolute["bootstrap"]["available_exams"]["full/midwall"], 2)
        missing_rows = copy.deepcopy(rows)
        for row in missing_rows[:2]:
            row["strata"]["full/midwall"] = None
        observed = aggregate_videos(missing_rows, bootstrap_replicates=5000)
        self.assertEqual(observed["ci95"]["full/midwall"]["epe_mm"], [8., 8.])
        self.assertEqual(observed["bootstrap"]["available_exams"]["full/midwall"], 1)
        right_rows = copy.deepcopy(rows)
        for row in right_rows:
            row["strata"]["full/midwall"]["epe_mm"] -= .5
        right = aggregate_videos(right_rows)
        interval = paired_intervals(left, right)["strata"]["full/midwall"]["epe_mm"]
        self.assertEqual(interval["difference"], -.5)
        self.assertEqual(interval["ci95"], [-.5, -.5])
        right["videos"][0]["reference_frames"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            paired_intervals(left, right)

    def test_complete_cycle_and_external_q4_use_valid_midwall_displacement(self):
        length = 5
        points = np.zeros((length, 5, 2), dtype=np.float64)
        points[..., 0] = np.arange(length)[:, None]*np.array([100., 10., 1., 10., 100.])
        valid = np.ones((length, 5), bool)
        valid[4, 2] = False
        layers = np.arange(5)
        reference = dict(frame_indices=np.arange(length), points_mm=points, in_sector=valid,
                         wall_layer=layers, phase_frame_indices=np.array([0, 2, 4]))
        sample = dict(id="q4", exam_id="exam", images=np.zeros((length, 1, 9, 9), np.uint8),
                      pixel_to_mm=np.eye(3), mask_frame_indices=np.array([0, 2, 4]),
                      timestamps=np.arange(length, dtype=float))
        prediction = np.zeros_like(points)
        result = cycle_metrics(prediction, reference, sample, complete_metrics=True)
        self.assertEqual(len(result["strata"]), 17)
        self.assertEqual(result["q4_displacement_threshold_mm"], 2.5)
        q4 = result["strata"]["displacement_q4/midwall"]
        self.assertEqual(q4["positions"], 1)
        self.assertEqual(q4["epe_mm"], 3.)

        class Dataset(list):
            variant = "clean"

        class IdentityTracker:
            def __call__(self, video, query, sector, **kwargs):
                return dict(points=query[None].expand(len(video), -1, -1))

        external = dict(sample, sector_mask=np.ones((9, 9), bool), points_px=points.copy(),
                        points_mm=points, in_sector=valid, wall_layer=layers, es_index=2,
                        timestamps=np.arange(length, dtype=float), preprocessing={})
        scored = evaluate_external(IdentityTracker(), Dataset([external]), torch.device("cpu"),
                                   progress="off", complete_metrics=True)
        self.assertEqual(scored["proposal"]["videos"][0]["strata"]["displacement_q4/midwall"], q4)
        self.assertEqual(scored["proposal"]["ci95"]["displacement_q4/midwall"]["epe_mm"], [3., 3.])
        # 位移落在相同阈值上的有效位置全部进入Q4，查询帧及无效参考保持排除。
        reference["points_mm"][1:, 2, 0] = 1.
        tied = cycle_metrics(prediction, reference, sample, complete_metrics=True)
        self.assertEqual(tied["strata"]["displacement_q4/midwall"]["positions"], 3)

    def test_material_strain_and_motion_metrics_preserve_amplitude_and_adjacency(self):
        times = np.array([8., 8.05, 8.17, 8.3, 8.5])
        phase = (times-times[0])/(times[-1]-times[0])
        layers = np.repeat(np.arange(5), 4)
        initial = np.stack((np.tile(np.arange(4), 5), layers), axis=-1).astype(float)
        reference = initial[None]*(1+.15*phase[:, None, None]**2)
        predicted = initial[None]*(1+.075*phase[:, None, None]**2)
        valid = np.ones(reference.shape[:2], bool)
        metrics, support = deformation_metrics(predicted, reference, valid, layers, times)
        for name in ("longitudinal/midwall", "radial/all"):
            self.assertAlmostEqual(metrics[name]["reference_acceleration_rms"], .3, places=10)
            self.assertAlmostEqual(metrics[name]["predicted_acceleration_rms"], .15, places=10)
            self.assertAlmostEqual(metrics[name]["acceleration_error_rms"], .15, places=10)
            self.assertAlmostEqual(metrics[name]["strain_mae_pp"], 7.5*np.mean(phase[1:]**2), places=10)
        self.assertAlmostEqual(metrics["radial/all"]["peak_strain_error_pp"], -7.5)
        self.assertAlmostEqual(metrics["motion/midwall"]["motion_gain"], .5)
        self.assertAlmostEqual(metrics["motion/midwall"]["amplitude_ratio"], .5)
        self.assertAlmostEqual(metrics["motion/midwall"]["transverse_error_mm"], 0.)
        self.assertLess(metrics["motion/midwall"]["along_motion_error_mm"], 0.)
        self.assertEqual(support["longitudinal/midwall"]["edges"], 3)
        self.assertEqual(support["radial/all"]["edges"], 16)
        # 应变度量不受每帧刚体旋转、平移或时间原点和量纲改变的影响。
        angle = phase**2
        rotation = np.stack((np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)), axis=-1).reshape(-1, 2, 2)
        rigid = np.einsum("tij,tnj->tni", rotation, reference)+phase[:, None, None]**2*np.array([3., -2.])
        rigid_metrics, _ = deformation_metrics(rigid, reference, valid, layers, times*10+30)
        self.assertLess(rigid_metrics["longitudinal/midwall"]["strain_mae_pp"], 1e-12)
        self.assertLess(rigid_metrics["longitudinal/midwall"]["acceleration_error_rms"], 1e-11)
        # 中层第二个节点在一个时刻无效：只剩原第三→第四边，不能把第一→第三连起来。
        valid[2, 9] = False
        restricted, restricted_support = deformation_metrics(predicted, reference, valid, layers, times)
        self.assertEqual(restricted_support["longitudinal/midwall"]["edges"], 1)
        rows = [dict(id="a", exam_id="exam", reference_frames=list(range(5)), mask_frame_indices=[0, 2, 4],
                     strata={"full/midwall": {"epe_mm": 1.}}, deformation=restricted,
                     deformation_support=restricted_support)]
        aggregated = aggregate_videos(rows, bootstrap_replicates=100)
        self.assertEqual(aggregated["deformation"]["summary"], restricted)
        np.testing.assert_allclose(aggregated["deformation"]["ci95"]["motion/midwall"]["motion_gain"], [.5, .5], atol=1e-14)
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
        reference = dict(frame_indices=np.arange(length), points_mm=points,
            in_sector=np.ones((length, 3), bool), wall_layer=np.array([0, 2, 4]),
            phase_frame_indices=np.array([0, 2, 6]))
        prediction = np.broadcast_to(points[:1], points.shape).copy()
        sample = dict(id="video", exam_id="exam", images=np.zeros((length, 1, 9, 9), np.uint8),
            pixel_to_mm=np.eye(3), mask_frame_indices=np.array(masks),
            raw_frame_indices=np.arange(10, 10 + length), timestamps=np.arange(length)/30.)
        if change_reference is not None:
            change_reference(reference, sample)
        return aggregate_videos([cycle_metrics(prediction, reference, sample,
            common_unlabeled_frame_indices=common)])

    def test_common_unlabeled_is_independent_of_label_positions(self):
        left = self.label_position_result([0, 2, 6])
        right = self.label_position_result([0, 1, 2])
        self.assertNotEqual(left["summary"]["unlabeled/midwall"], right["summary"]["unlabeled/midwall"])
        self.assertEqual(left["summary"]["common_unlabeled/midwall"], right["summary"]["common_unlabeled/midwall"])
        self.assertEqual(left["videos"][0]["evaluation_identity"], right["videos"][0]["evaluation_identity"])
        with self.assertRaisesRegex(ValueError, "label positions"):
            paired_intervals(left, right)
        compared = paired_intervals(left, right, label_position_comparison=True)
        self.assertNotIn("unlabeled/midwall", compared["strata"])
        self.assertIn("unlabeled/midwall", compared["skipped_strata"])
        for metrics in compared["strata"].values():
            for interval in metrics.values():
                self.assertEqual(interval["difference"], 0.)
                self.assertEqual(interval["ci95"], [0., 0.])

    def test_label_position_comparison_checks_budget_and_reference_identity(self):
        left = self.label_position_result([0, 2, 6])
        wrong_budget = self.label_position_result([0, 1, 2, 6])
        different_common = self.label_position_result([0, 1, 2], common=(3,))
        different_reference = self.label_position_result([0, 1, 2],
            change_reference=lambda reference, sample: reference["points_mm"].__setitem__((3, 1, 0), 10.))
        different_validity = self.label_position_result([0, 1, 2],
            change_reference=lambda reference, sample: reference["in_sector"].__setitem__((3, 1), False))
        different_grid = self.label_position_result([0, 1, 2],
            change_reference=lambda reference, sample: sample["pixel_to_mm"].__setitem__((0, 2), 1.))
        different_phase = self.label_position_result([0, 1, 2],
            change_reference=lambda reference, sample: reference["phase_frame_indices"].__setitem__(1, 3))
        for name, right in (("budget", wrong_budget), ("common", different_common),
                            ("reference", different_reference), ("validity", different_validity),
                            ("grid", different_grid), ("phase", different_phase)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                paired_intervals(left, right, label_position_comparison=True)
        with self.assertRaisesRegex(ValueError, "without labels"):
            self.label_position_result([0, 2, 6], common=(2, 3))

    def test_default_cycle_metrics_keep_original_strata(self):
        result = self.label_position_result([0, 2, 6], common=None)
        self.assertEqual(len(result["summary"]), 16)
        self.assertNotIn("common_unlabeled_frame_indices", result["videos"][0])
        self.assertEqual(paired_intervals(result, result)["strata"]["full/midwall"]["epe_mm"]["difference"], 0.)
        with self.assertRaisesRegex(ValueError, "common_unlabeled_frame_indices"):
            paired_intervals(result, result, label_position_comparison=True)

    def test_three_to_five_comparison_preserves_common_unlabeled_and_original_anchors(self):
        three = self.label_position_result([0, 2, 6])
        five = self.label_position_result([0, 1, 2, 4, 6])
        compared = paired_intervals(three, five, label_budget_comparison=True)
        self.assertTrue(compared["label_budget_comparison"])
        self.assertNotIn("unlabeled/midwall", compared["strata"])
        self.assertEqual(compared["strata"]["common_unlabeled/midwall"]["epe_mm"],
                         dict(difference=0., ci95=[0., 0.]))
        with self.assertRaises(ValueError):
            paired_intervals(three, five, label_position_comparison=True)
        changed_anchor = self.label_position_result([0, 1, 4], common=(3, 5))
        with self.assertRaisesRegex(ValueError, "retain all three"):
            paired_intervals(changed_anchor, self.label_position_result([0, 1, 2, 3, 6], common=(5,)),
                             label_budget_comparison=True)

    def test_factorial_interaction_bootstraps_within_exam_contrasts(self):
        def condition(values):
            return aggregate_videos([dict(id=exam, exam_id=exam, reference_frames=[0, 1, 2],
                mask_frame_indices=[0, 1, 2], strata={"full/midwall": dict(epe_mm=value, positions=2)})
                for exam, value in zip(("a", "b"), values)])
        # 两个mask效应随检查一起变化，交互项恒为−2；分别计算CI再相减会错误地扩大区间。
        conditions = [condition(v) for v in ((10., 20.), (9., 10.), (8., 15.), (5., 3.))]
        result = factorial_interaction(*conditions)
        self.assertEqual(result["strata"]["full/midwall"]["epe_mm"], dict(difference=-2., ci95=[-2., -2.]))
        conditions[-1]["videos"][0]["mask_frame_indices"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            factorial_interaction(*conditions)

    def test_full_sequence_training_reaches_network(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(4, 2, 5, 5))

            def forward_sequence(self, video, sector, times, **kwargs):
                self.frames_seen = len(video)
                return dict(grids=torch.cat((self.fields[:1]*0, self.fields[1:])))

        size = 32
        rng = np.random.default_rng(0)
        images = rng.integers(0, 256, (4, 1, size, size), dtype=np.uint8)
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 5:25, 5:12] = True
        masks[1:] = np.roll(masks[1:], 2, axis=-1)
        sample = dict(id="contract", images=images, sector_mask=np.ones((size, size), bool),
                      masks=masks, mask_frame_indices=np.array([0, 2, 3]), timestamps=np.array([0., .03, .08, .1]))
        cfg = dict(variant="P0", encode_chunk_size=1, gradient_clip=100.,
                   loss=dict(boundary=.01, bending=.001, outside=.01))
        model = Proposal()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        result = sequence_update(model, sample, cfg, optimizer, MotionLoss(cfg["loss"], size=size), torch.device("cpu"),
                                 [wall_observation(m[0], sample["sector_mask"]) for m in masks])
        self.assertEqual(model.frames_seen, 4)
        self.assertEqual(result["frames"], 4)
        self.assertTrue(np.isfinite(result["loss"]["total"]))
        self.assertTrue(torch.isfinite(model.fields.grad).all())
        self.assertEqual(model.fields.grad[0].count_nonzero(), 0)
        self.assertGreater(model.fields.grad[1].abs().sum(), 0)  # 未标注图像参与运动训练。
        self.assertGreater(model.fields.grad[2:].abs().sum(), 0)

    def test_temporal_strain_preserves_rigid_motion_and_uses_actual_time(self):
        times = torch.tensor([8., 8.05, 8.17, 8.3, 8.5], dtype=torch.float64)
        phase = (times-times[0])/(times[-1]-times[0])
        nodes = control_coordinates(torch.zeros(2, 5, 5, dtype=torch.float64), (33, 33))
        angle = phase.square()*.7
        rotation = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), dim=-1).reshape(-1, 2, 2)
        rigid = torch.einsum("tij,hwj->thwi", rotation, nodes)+phase[:, None, None, None].square()*nodes.new_tensor([3., -2.])
        support = torch.ones(33, 33, dtype=torch.bool)
        grid = (rigid-nodes).permute(0, 3, 1, 2)
        strain, stats = temporal_deformation_loss(grid, times, support)
        coordinates, _ = temporal_deformation_loss(grid, times, support, "coordinates")
        self.assertLess(float(strain), 1e-22)
        self.assertGreater(float(coordinates), .01)
        self.assertEqual(stats["edges"], 72)
        self.assertEqual(stats["nodes"], 25)
        for exponent, expected in ((1, 0.), (2, 4*.15**2)):
            # 各向同性拉伸使所有方向的应变相等，非均匀采样下仍有精确的解析加速度。
            grid = (.15*phase[:, None, None, None]**exponent*nodes).permute(0, 3, 1, 2)
            loss, _ = temporal_deformation_loss(grid, times, support)
            rescaled, _ = temporal_deformation_loss(grid, times*10+30, support)
            self.assertAlmostEqual(float(loss), expected, places=11)
            torch.testing.assert_close(loss, rescaled, rtol=1e-10, atol=1e-22)
        # 两端在心肌内而中间穿过心腔的边必须排除。
        support[15:18, :] = False
        _, restricted = temporal_deformation_loss(grid, times, support)
        self.assertLess(restricted["edges"], stats["edges"])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            temporal_deformation_loss(grid, times.flip(0), support)

    def test_temporal_deformation_reaches_shared_network_gradient(self):
        class SharedProposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.field = torch.nn.Parameter(torch.linspace(-.2, .3, 50).reshape(2, 5, 5))

            def forward_sequence(self, video, sector, times, **kwargs):
                phase = ((times-times[0])/(times[-1]-times[0])).float()
                return dict(grids=self.field[None]*phase[:, None, None, None].square())

        size, length = 32, 4
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 5:27, 5:19] = True
        sample = dict(id="temporal", images=np.random.default_rng(3).integers(0, 256,
            (length, 1, size, size), dtype=np.uint8), sector_mask=np.ones((size, size), bool), masks=masks,
            mask_frame_indices=np.array([0, 2, 3]), timestamps=np.array([0., .03, .08, .1]))
        cfg = dict(variant="P0", encode_chunk_size=1, gradient_clip=100.,
                   loss=dict(boundary=.01, bending=.001, outside=.01))
        observations = [wall_observation(m[0], sample["sector_mask"]) for m in masks]
        loss_fn = MotionLoss(cfg["loss"], size=size)
        results = {}
        for mode in (None, "off", "strain", "coordinates"):
            model = SharedProposal()
            configuration = dict(cfg)
            if mode is not None:
                configuration.update(temporal_deformation_mode="strain" if mode == "off" else mode,
                                     temporal_deformation_weight=0. if mode == "off" else .3)
            result = sequence_update(model, sample, configuration, torch.optim.SGD(model.parameters(), lr=0.),
                                     loss_fn, torch.device("cpu"), observations)
            results[mode] = (model.field.grad, result)
        torch.testing.assert_close(results[None][0], results["off"][0], rtol=0, atol=0)
        self.assertEqual(results[None][1], results["off"][1])
        for mode in ("strain", "coordinates"):
            direct = SharedProposal()
            grids = direct.forward_sequence(None, None, torch.as_tensor(sample["timestamps"]))["grids"]
            auxiliary, _ = temporal_deformation_loss(grids, sample["timestamps"], torch.as_tensor(masks[0, 0]), mode)
            (.3*auxiliary).backward()
            self.assertGreater(float(direct.field.grad.abs().sum()), 0)
            torch.testing.assert_close(results[mode][0], results[None][0]+direct.field.grad, rtol=2e-5, atol=2e-6)
            self.assertAlmostEqual(results[mode][1]["loss"]["total"]-results[None][1]["loss"]["total"],
                                   float(.3*auxiliary.detach()), places=6)
            self.assertEqual(results[mode][1]["temporal_deformation"]["mode"], mode)

    def test_endpoint_weight_matches_direct_shared_parameter_objective(self):
        class SharedProposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.field = torch.nn.Parameter(torch.full((2, 5, 5), .17))

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=self.field[None]*torch.arange(len(video))[:, None, None, None])

        size, length = 32, 7
        images = np.random.default_rng(2).integers(0, 256, (length, 1, size, size), dtype=np.uint8)
        masks = np.zeros((5, 1, size, size), bool)
        masks[:, :, 7:24, 8:17] = True
        for i in range(1, 5):
            masks[i] = np.roll(masks[i], i, axis=-1)
        sample = dict(id="weighted", images=images, sector_mask=np.ones((size, size), bool), masks=masks,
                      mask_frame_indices=np.array([0, 1, 3, 4, 6]), timestamps=np.arange(length)/30.)
        cfg = dict(variant="P0", encode_chunk_size=1, gradient_clip=100.,
                   loss=dict(boundary=.01, bending=.001, outside=.01))
        observations = [wall_observation(m[0], sample["sector_mask"]) for m in masks]
        loss_fn = MotionLoss(cfg["loss"], size=size)
        # 直接保留全部帧计算图，独立构造I、原锚点E及中点M，检查流式反传后的共享参数梯度。
        direct = SharedProposal()
        tensors = torch.as_tensor(images).float()/255
        sector = torch.as_tensor(sample["sector_mask"])[None, None]
        roi = torch.as_tensor(distance_transform_edt(~masks[0, 0]) <= 16)[None, None].float()
        distance = torch.zeros((1, 1, size, size))
        geometry = {int(t): observation_tensors(obs, "cpu")
                    for t, obs in zip(sample["mask_frame_indices"], observations)}
        targets = {int(t): torch.as_tensor(mask).float()[None]
                   for t, mask in zip(sample["mask_frame_indices"], masks)}
        grids = direct.forward_sequence(images, sector, sample["timestamps"])["grids"]
        image_losses, endpoint_losses, midpoint_losses = [], [], []
        for t in range(1, length):
            _, parts = loss_fn(grids[t], tensors[:1], tensors[t:t+1], targets[0], targets.get(t),
                sector, roi, distance, geometry[0], geometry.get(t, {"status": "unlabeled"}), return_components=True)
            image_losses.append(parts["image"]+parts["bending"]+parts["outside"])
            if t in (3, 6):
                endpoint_losses.append(parts["mask"]/2+parts["boundary"])
            elif t in (1, 4):
                midpoint_losses.append(parts["mask"]/2+parts["boundary"])
        objective = (torch.stack(image_losses).mean()+.75*torch.stack(endpoint_losses).mean()
                     +.25*torch.stack(midpoint_losses).mean())
        objective.backward()
        results = {}
        for alpha in (None, .5, .75):
            model = SharedProposal()
            configuration = dict(cfg) if alpha is None else dict(cfg, endpoint_geometry_weight=alpha)
            result = sequence_update(model, sample, configuration, torch.optim.SGD(model.parameters(), lr=0.),
                                     loss_fn, torch.device("cpu"), observations)
            results[alpha] = (model.field.grad, result["loss"])
        torch.testing.assert_close(results[None][0], results[.5][0], rtol=0, atol=0)
        self.assertEqual(results[None][1], results[.5][1])
        torch.testing.assert_close(results[.75][0], direct.field.grad, rtol=2e-5, atol=2e-6)
        self.assertAlmostEqual(results[.75][1]["total"], float(objective.detach()), places=5)
        for name in ("image", "bending", "outside"):
            self.assertEqual(results[.75][1][name], results[None][1][name])


class DistillationScopeTests(unittest.TestCase):
    def setUp(self):
        size = 96
        masks = np.zeros((3, 1, size, size), bool)
        masks[:, :, 40:56, 40:56] = True
        self.sample = dict(id="scope", images=np.zeros((4, 1, size, size), np.uint8),
            masks=masks, mask_frame_indices=np.array([0, 2, 3]),
            sector_mask=np.ones((size, size), bool), timestamps=np.array([0., .03, .06, .1]))
        self.observations = [wall_observation(m[0], self.sample["sector_mask"]) for m in masks]
        self.cfg = dict(variant="P4", encode_chunk_size=1, gradient_clip=1000.,
            trajectory_correction={}, distillation_weight=1., correction_device="cpu")
        self.teacher = torch.cat((torch.zeros(1, 2, 7, 7), torch.ones(3, 2, 7, 7))).requires_grad_()
        nodes = control_coordinates(torch.zeros(2, 7, 7), (size, size)).reshape(-1, 2)
        roi = torch.as_tensor(distance_transform_edt(~masks[0, 0]) <= 16).float()[None]
        self.support = (bilinear_sample(roi, nodes)[:, 0] > .999).reshape(7, 7)
        self.assertGreater(self.support.sum(), 0)
        self.assertLess(self.support.sum(), self.support.numel())

    def run_update(self, scope=None, weight=1.):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fields = torch.nn.Parameter(torch.zeros(4, 2, 7, 7))

            def forward_sequence(self, video, sector, times, **kwargs):
                return dict(grids=torch.cat((self.fields[:1]*0, self.fields[1:])), local_features=video)

        class ZeroImageLoss(torch.nn.Module):
            def forward(self, grid, *args, **kwargs):
                zero = grid.sum()*0
                return zero, {name: zero for name in ("image", "mask", "boundary", "bending", "outside")}

        cfg = dict(self.cfg, distillation_weight=weight)
        if scope is not None:
            cfg["distillation_scope"] = scope
        model = Proposal()
        with patch.object(train_sequence, "constraint_inputs", return_value=None), \
                patch.object(train_sequence, "TrajectoryCorrector") as corrector:
            corrector.return_value.return_value = SimpleNamespace(corrected=self.teacher, before={}, after={}, steps=[])
            result = sequence_update(model, self.sample, cfg,
                torch.optim.SGD(model.parameters(), lr=0.), ZeroImageLoss(), torch.device("cpu"), self.observations)
        self.assertIsNone(self.teacher.grad)
        self.assertEqual(model.fields.grad[0].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(model.fields.grad).all())
        return model.fields.grad, result

    def test_default_scope_keeps_all_sector_nodes_and_detaches_teacher(self):
        gradient, result = self.run_update()
        explicit, explicit_result = self.run_update("sector")
        torch.testing.assert_close(gradient, explicit, atol=0, rtol=0)
        self.assertEqual(result["loss"], explicit_result["loss"])
        torch.testing.assert_close(gradient[1:], torch.full_like(gradient[1:], -2/gradient[1:].numel()))

    def test_roi_keeps_sector_denominator_and_independent_weight(self):
        full, _ = self.run_update()
        roi, result = self.run_update("myocardial_neighborhood")
        reduced, _ = self.run_update("myocardial_neighborhood", .1)
        torch.testing.assert_close(roi[1:, :, self.support], full[1:, :, self.support], atol=0, rtol=0)
        self.assertEqual(roi[..., ~self.support].count_nonzero(), 0)
        torch.testing.assert_close(reduced, roi*.1, atol=1e-10, rtol=1e-6)
        self.assertAlmostEqual(result["loss"]["distillation"], float(self.support.float().mean()), places=7)


if __name__ == "__main__":
    unittest.main()
