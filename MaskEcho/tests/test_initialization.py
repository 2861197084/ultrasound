"""跨数据初始化与同队列续训的兼容条件。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from maskecho.training.initialization import (
    initialize_pretrained_sequence,
    initialize_sequence_from_checkpoint,
)
from maskecho.utils.experiment import sha256


class InitializationTests(unittest.TestCase):
    def test_cross_dataset_initialization_checks_model_and_keeps_new_rng(self):
        class Proposal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pair = torch.nn.Linear(2, 2)

            def load_trainable_state(self, state):
                self.load_state_dict(state)

        cfg = dict(
            sequence_mode=True,
            image_size=448,
            grid_size=29,
            lora_rank=8,
            lora_alpha=16,
            refinement_steps=3,
            refinement_statistics="moments",
            motion_head="local_refine",
            seed=0,
        )
        pretraining = dict(cfg, training_stage="multisource_pretraining", max_steps=20000)
        previous = dict(
            config=pretraining,
            data_fingerprint="external_masks",
            audited_target_fingerprint="echoxflow_five_masks",
            backbone_sha256="public",
            backbone_source_sha256={"backbone.py": "same"},
        )
        info = dict(previous, config=cfg, data_fingerprint="echoxflow_five_masks")
        source, target = Proposal(), Proposal()
        saved = dict(
            config=pretraining,
            audited_target_fingerprint="echoxflow_five_masks",
            model=source.state_dict(),
            global_step=20000,
            backbone_sha256="public",
            data_fingerprint="external_masks",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "final.pt"
            (path.parent / "run.json").write_text(json.dumps(previous))
            torch.save(saved, path)
            selection_path = path.parent / "selection.json"
            with self.assertRaisesRegex(ValueError, "selection record"):
                initialize_pretrained_sequence(target, path, info)
            selection_path.write_text(
                json.dumps(
                    dict(
                        completed=True,
                        selection="last",
                        checkpoint=path.name,
                        checkpoint_sha256=sha256(path),
                        updates=20000,
                    )
                )
            )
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
            selection_path.unlink()
            previous["validation"] = dict(data_fingerprint=info["data_fingerprint"])
            saved.update(global_step=4000, best_epe_mm=1.5)
            path = path.with_name("best.pt")
            (path.parent / "run.json").write_text(json.dumps(previous))
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "completed pretraining selection record"):
                initialize_pretrained_sequence(target, path, info)
            selection = dict(
                completed=True,
                selection="validation_best",
                checkpoint="best.pt",
                checkpoint_sha256=sha256(path),
                updates=9000,
                best_step=4000,
                best_epe_mm=1.5,
                stop_reason="validation_plateau",
                validation_file="validation.json",
            )
            (path.parent / "validation.json").write_text(
                json.dumps(dict(proposal=dict(summary={"full/midwall": dict(epe_mm=1.5)})))
            )
            selection_path = path.parent / "selection.json"
            selection_path.write_text(json.dumps(selection))
            initialized = initialize_pretrained_sequence(target, path, info)
            self.assertEqual((initialized["updates"], initialized["completed_updates"]), (4000, 9000))
            self.assertEqual(initialized["selection"], "validation_best")
            for changes in (
                dict(completed=False),
                dict(checkpoint_sha256="wrong"),
                dict(best_step=4500),
                dict(updates=4999),
                dict(stop_reason="maximum_steps"),
            ):
                selection_path.write_text(json.dumps(dict(selection, **changes)))
                with self.assertRaisesRegex(ValueError, "completed stage and checkpoint"):
                    initialize_pretrained_sequence(target, path, info)

            cfg.update(
                refinement_aggregation="reliability_attention",
                aggregation_dim=32,
                aggregation_sigma_px=64.0,
                aggregation_eps=0.001,
            )
            pretraining.update(cfg, require_full_coverage=True, min_steps=5000, selection_min_steps=0)
            previous["train_records"] = [
                dict(id="real", dataset_id="camus"),
                dict(id="clean", dataset_id="synthetic_camus", sampling_group="case"),
                dict(id="artifact", dataset_id="synthetic_camus", sampling_group="case"),
            ]
            coverage = dict(
                eligible_records=3,
                eligible_groups=2,
                unique_records=3,
                unique_groups=2,
                complete=True,
                first_full_coverage_step=3900,
            )
            saved["data_coverage"] = coverage
            torch.save(saved, path)
            (path.parent / "run.json").write_text(json.dumps(previous))
            validation = dict(
                proposal=dict(summary={"full/midwall": dict(epe_mm=1.5)}),
                selection_eligible=True,
                data_coverage=coverage,
            )
            (path.parent / "validation.json").write_text(json.dumps(validation))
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
                (path.parent / "run.json").write_text(json.dumps(previous))
                selection_path.write_text(json.dumps(dict(selection, checkpoint_sha256=sha256(path))))
                with self.assertRaisesRegex(ValueError, "completed stage and checkpoint"):
                    initialize_pretrained_sequence(target, path, info)
            pretraining["selection_min_steps"] = 0
            torch.save(saved, path)
            (path.parent / "run.json").write_text(json.dumps(previous))
            selection.update(checkpoint_sha256=sha256(path))
            selection_path.write_text(json.dumps(selection))
            changed = copy.deepcopy(info)
            changed["config"]["aggregation_sigma_px"] = 32.0
            with self.assertRaisesRegex(ValueError, "aggregation_sigma_px"):
                initialize_pretrained_sequence(target, path, changed)
            for bad in (
                dict(coverage, complete=False),
                dict(coverage, unique_records=2),
                dict(coverage, first_full_coverage_step=4500),
            ):
                saved["data_coverage"] = bad
                torch.save(saved, path)
                selection_path.write_text(
                    json.dumps(dict(selection, checkpoint_sha256=sha256(path), selected_data_coverage=bad))
                )
                with self.assertRaisesRegex(ValueError, "full record and variant coverage"):
                    initialize_pretrained_sequence(target, path, info)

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
        info = dict(
            config=cfg,
            data_fingerprint="same_three_masks",
            training_file_sha256={"a": "mask_set_a"},
            backbone_sha256="public_backbone",
            backbone_source_sha256={"backbone.py": "same_code"},
            train_records=[dict(id="a"), dict(id="b")],
        )
        rng = np.random.default_rng(0)
        for _ in range(30):
            order = rng.permutation(2).tolist()
        saved = dict(
            model=source.state_dict(),
            config=cfg,
            epoch=30,
            backbone_sha256="public_backbone",
            progress=dict(
                epoch=30, global_step=60, position=2, order=order, image_exposures=300, training_seconds=12.0
            ),
            sample_rng=copy.deepcopy(rng.bit_generator.state),
        )
        expected_next = rng.permutation(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            (path.parent / "run.json").write_text(json.dumps(info), encoding="utf-8")
            torch.save(saved, path)
            for temporal, fine, adjacent in (
                (False, False, False),
                (True, False, False),
                (False, True, False),
                (True, True, False),
                (False, False, True),
            ):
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


if __name__ == "__main__":
    unittest.main()
