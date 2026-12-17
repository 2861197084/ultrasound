import importlib
import json
import os

import numpy as np
import pytest
import torch
import zarr

import m2p_lab
from m2p_lab import echoxflow, runtime
from m2p_lab.echoxflow import (EchoXFlowPairs, align_timestamps, physical_to_pixels,
                                pixels_to_physical, square_geometry, inside_sector)
from m2p_lab.evaluation import echo_point_metrics, reference_queries, compare_echoxflow, aggregate_echo_records


def test_midwall_is_inferred_separately_and_outputs_restore_point_order():
    from m2p_lab.evaluation import track_wall_layers

    calls = []

    class Model:
        config = {"eval_chunk_size": 1}

        def track(self, video, queries, **kwargs):
            calls.append(queries[:, 1].tolist())
            return queries[None, :, 1:].expand(3, -1, -1), queries[None, :, 1].expand(3, -1)

    queries = torch.zeros((6, 3))
    queries[:, 1] = torch.arange(6)
    tracks, scores = track_wall_layers(Model(), None, queries, [1, 2, 4, 2, 0, 3])
    assert calls == [[1, 3], [0, 2, 4, 5]]
    assert torch.equal(tracks, queries[None, :, 1:].expand(3, -1, -1))
    assert torch.equal(scores, tracks[:, :, 0])
    with pytest.raises(ValueError, match="middle-wall"):
        track_wall_layers(Model(), None, queries, [1] * 6)


def test_validation_evaluation_never_opens_test_cache(tmp_path, monkeypatch):
    from m2p_lab import evaluation
    monkeypatch.setattr(runtime, "RUN", tmp_path)
    monkeypatch.setattr(evaluation, "evaluation_fingerprint", lambda model, raw: {})
    monkeypatch.setattr(evaluation, "guard_disk", lambda cfg: None)
    arrays = dict(frames=np.zeros((7, 3, 3), np.uint8),
                  reference_points_m=np.full((7, 1, 2), .02, np.float32),
                  reference_valid=np.ones((7, 1), bool), timestamps=np.arange(7))
    opened = []

    def open_group(path, mode):
        opened.append(path)
        assert path == str(tmp_path / "validation.zarr")
        return arrays

    monkeypatch.setattr(zarr, "open_group", open_group)

    class Model:
        config = dict(eval_size=3, cycle_protocol="common_cycle")

        def track(self, video, queries, **kwargs):
            return queries[None, :, 1:].expand(7, -1, -1).clone(), torch.ones((7, 1))

    common = dict(exam_id="exam", view="4ch", grid=dict(origin_m=[0., 0.], side_m=.256),
                  wall_layers=[2], es_index=3, mask_frame_indices=list(range(7)),
                  comparison_frame_indices=[0, 1, 3, 4, 6], first_video_frame=0, frames=7)
    manifest = dict(fingerprint="data", reference_kind="software", records=[
        dict(**common, id=split, split=split, cache=split + ".zarr") for split in ("test", "validation")])
    result = evaluation.evaluate_echoxflow(Model(), manifest, "best", split="validation")
    assert result["split"] == "validation"
    assert [row["id"] for row in result["sequences"]] == ["validation"]
    assert len(opened) == 1
    assert (tmp_path / "evaluation/validation/best/summary.json").is_file()
    assert not (tmp_path / "evaluation/best").exists()


def test_alignment_deduplicates_nearest_and_never_extrapolates():
    ci, fi, details = align_timestamps([.02, .08, .10, .32], [0., .1, .2])
    assert ci == [0, 2] and fi == [0, 1]
    assert details["outside_tolerance"] == details["duplicate_matches"] == 1
    with pytest.raises(ValueError, match="strictly increasing"):
        align_timestamps([0., 0.], [0., .1])


def test_physical_square_roundtrip_and_sector_visibility():
    grid = square_geometry(dict(depth_start_m=0., depth_end_m=.1, tilt_rad=0., width_rad=np.pi / 3))
    assert grid["side_m"] == pytest.approx(.1)
    assert grid["origin_m"] == pytest.approx([-.05, 0.])
    points = np.array([[0., .05], [.02, .07], [-.02, .07], [.09, .02]])
    xy = physical_to_pixels(points, grid, 448)
    assert xy[0] == pytest.approx([223.5, 223.5])
    assert np.allclose(pixels_to_physical(xy, grid, 448), points, atol=1e-9)
    assert inside_sector(points, grid).tolist() == [True, True, True, False]


def test_mask_pair_dataset_requires_no_reference_trajectories(tmp_path):
    cfg = runtime.load_config(runtime.ROOT / "configs/m2p_echoxflow_cycle_all_masks.json")
    group = zarr.open_group(str(tmp_path / "video.zarr"), mode="w")
    images = np.zeros((2, 448, 448), np.uint8)
    images[:, 50:380, 60:370] = 150
    masks = images > 0
    group.create_dataset("frames", data=images, chunks=(1, 448, 448))
    group.create_dataset("masks", data=masks, chunks=(1, 448, 448))
    records = [dict(id="a4c", cache="video.zarr", train_indices=[0, 1], mask_frame_indices=[0, 1])]
    dataset = EchoXFlowPairs(records, cfg, validation=True, run_dir=tmp_path)
    a, b = dataset[0], dataset[0]
    assert set(a) == {"image0", "image1", "mask0", "mask1", "distance0", "distance1", "queries", "record_id", "pair_frame_indices"}
    assert sorted(a["pair_frame_indices"]) == [0, 1]
    assert a["queries"].shape == (12, 12, 2)
    assert all(torch.equal(a[key], b[key]) for key in a if torch.is_tensor(a[key]))
    xy = a["queries"].long()
    assert a["mask0"][xy[..., 1], xy[..., 0]].all()
    assert torch.equal(a["image0"][0], a["image0"][1])


def test_echo_metrics_known_mm_displacement_ignore_query_and_invalid_reference():
    grid = dict(origin_m=[0., 0.], side_m=.256)
    reference = np.full((3, 2, 2), .02, dtype=np.float64)
    prediction = physical_to_pixels(reference, grid, 257)
    prediction[..., 0] += 1.5  # 1 pixel = 1 mm on this physical square.
    prediction[0] += 1000  # Query frames never contribute.
    valid = np.ones((3, 2), bool)
    valid[2, 1] = False
    prediction[2, 1] += 1000
    result = echo_point_metrics(prediction, reference, valid, [0, 0], grid, 257)
    assert result["epe_mm"] == pytest.approx(1.5)
    assert result["pck_1"] == 0 and result["pck_2"] == 100
    assert result["evaluated_positions"] == 3
    prediction[1, 0] = [-100, -100]
    assert echo_point_metrics(prediction, reference, valid, [0, 0], grid, 257)["epe_mm"] > 50
    valid = np.array([[1, 0], [1, 1], [1, 1]], bool)
    queries, ids = reference_queries(reference, valid, grid, 257)
    assert queries[:, 0].tolist() == [0, 1] and ids.tolist() == [0, 1]


@pytest.mark.parametrize("index", [0, 1])
def test_gpu_is_selected_from_configuration_without_import_side_effects(monkeypatch, index):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "prior-device")
    importlib.reload(m2p_lab)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "prior-device"
    calls = []
    def query(args, **kwargs):
        calls.append(args)
        return f"GPU-selected-{index}, 00000000:0{index + 1}:00.0\n"
    monkeypatch.setattr(runtime.subprocess, "check_output", query)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    result = runtime.select_gpu({"gpu": index})
    assert f"--id={index}" in calls[0]
    assert result["physical_device"] == index
    assert os.environ["CUDA_VISIBLE_DEVICES"] == f"GPU-selected-{index}"
    assert runtime.scientific_config({"gpu": 0, "seed": 1}) == runtime.scientific_config({"gpu": 1, "seed": 1})


def test_cache_identity_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "RUN", tmp_path)
    monkeypatch.setattr(echoxflow, "index_candidates", lambda cfg: (tmp_path, [], [], {"version": 1}))
    (tmp_path / "echoxflow_manifest.json").write_text(json.dumps({"fingerprint": "different"}))
    with pytest.raises(RuntimeError, match="cache/configuration mismatch"):
        echoxflow.prepare_echoxflow(dict(eval_size=448, train_size=336, groups=12, points_per_group=12))


def test_comparison_weights_exams_equally_and_bootstraps_paired_changes():
    keys = ("epe_mm", "pck_average", "pck_1", "pck_2", "pck_4", "pck_8", "pck_16")
    rows = [dict(id=str(i), exam_id=exam, evaluated_positions=10, possible_positions=12, query_points=2,
                 **dict.fromkeys(keys, value)) for i, (exam, value) in enumerate([("a", 2.), ("a", 4.), ("b", 9.)])]
    before = aggregate_echo_records(rows)
    after_rows = [dict(row, **{key: row[key] + 1 for key in keys}) for row in rows]
    after = aggregate_echo_records(after_rows)
    assert before["metrics"]["epe_mm"] == 6.0
    def package(aggregate, sequences):
        return dict(summary={k: v for k, v in aggregate.items() if k != "exams"}, exams=aggregate["exams"],
                    sequences=sequences, data_fingerprint="same", reference_kind="test")
    result = compare_echoxflow(package(before, rows), package(after, after_rows), dict(seed=1, bootstrap_samples=200))
    assert result["paired_changes"]["epe_mm"]["ci95"] == [1., 1.]


def test_cycle_metrics_use_physical_units_both_norms_and_temporal_median():
    from m2p_lab.evaluation import cycle_point_metrics
    ref = np.zeros((3,2,2),np.float64)
    pred = ref.copy()
    pred[0] = 99
    pred[1:,0] = [.003,.004]
    pred[1:,1] = [0,.002]
    result = cycle_point_metrics(pred,ref,np.ones((3,2),bool),[2,2],1,[0,1,2],.256)
    assert result["epe_mm"] == pytest.approx(3.5)
    assert result["l1_mte"] == pytest.approx(4.5)
    assert result["l2_mte"] == pytest.approx(3.5)
    assert result["l1_delta_2"] == result["l2_delta_2"] == 0
    assert result["l1_delta_4"] == result["l2_delta_4"] == .5
    assert result["l2_delta_8"] == result["l2_delta_16"] == 1
    pred = np.zeros((4,2,2));ref = pred.copy()
    pred[1:,0,0] = [.001,.002,1.]
    pred[1:,1,0] = [.004,.005,.006]
    result = cycle_point_metrics(pred,ref,np.ones((4,2),bool),[2,2],1,[0,1,3],.256)
    assert result["l2_mte"] == pytest.approx(3.5)
    assert result["epe_mm"] > 100  # valid off-image predictions remain in error


def test_cycle_reader_rejects_incomplete_or_misaligned_masks(tmp_path):
    cfg = runtime.load_config(runtime.ROOT / "configs/m2p_echoxflow_cycle_all_masks.json")
    record = dict(id="clip", cache="video.zarr", train_indices=[0, 1, 2, 3], mask_frame_indices=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="all_available"):
        EchoXFlowPairs([record], {**cfg, "cycle_mask_policy": "subset"})
    with pytest.raises(ValueError, match="every distinct"):
        EchoXFlowPairs([{**record, "train_indices": [0, 2, 3]}], cfg)
    group = zarr.open_group(str(tmp_path / "video.zarr"), mode="w")
    group.create_dataset("frames", data=np.zeros((4, 8, 8), np.uint8))
    group.create_dataset("masks", data=np.zeros((3, 8, 8), np.uint8))
    with pytest.raises(ValueError, match="Cached masks"):
        EchoXFlowPairs([record], cfg, run_dir=tmp_path)[0]


def test_all_mask_pairs_and_five_evaluation_positions_are_independent(tmp_path, monkeypatch):
    cfg = runtime.load_config(runtime.ROOT / "configs/m2p_echoxflow_cycle_all_masks.json")
    group = zarr.open_group(str(tmp_path / "video.zarr"), mode="w")
    group.create_dataset("frames", data=np.broadcast_to(np.arange(7, dtype=np.uint8)[:, None, None], (7, 8, 8)))
    masks = np.zeros((7, 8, 8), np.uint8)
    for i in range(7):
        masks[i, i, 0] = 1
    group.create_dataset("masks", data=masks)
    seen = set()
    def inspect(a, b, ma, mb, *args, **kwargs):
        ia, ib = a.getpixel((0, 0))[0], b.getpixel((0, 0))[0]
        assert ia != ib and ma[ia, 0] and mb[ib, 0]
        seen.update((ia, ib))
        return {}
    monkeypatch.setattr(echoxflow, "prepare_pair", inspect)
    record = dict(id="all", cache="video.zarr", train_indices=list(range(7)),
                  mask_frame_indices=list(range(7)), comparison_frame_indices=[0, 1, 3, 4, 6])
    dataset = EchoXFlowPairs([record], cfg, run_dir=tmp_path)
    for index in range(40):
        assert np.array_equal(dataset[index]["pair_frame_indices"], dataset[index]["pair_frame_indices"])
    assert seen == set(range(7))  # No reference arrays exist in this training cache.
    phase = dict(video_indices=[0, 3, 6], contour_indices=[0, 3, 6])
    assert echoxflow.cycle_comparison_frames(range(7), range(7), phase, np.arange(7) * .1) == [0, 1, 3, 4, 6]


def test_common_five_position_metrics_and_displacement_quartile():
    from m2p_lab.evaluation import cycle_point_metrics
    ref = np.zeros((7, 5, 2))
    ref[:, :, 0] = np.arange(7)[:, None] * .001
    pred = ref.copy()
    pred[:, :, 1] += .001
    pred[5, :, 1], pred[6, :, 1] = .003, .005
    result = cycle_point_metrics(pred, ref, np.ones((7, 5), bool), np.arange(5), 3,
                                [0, 1, 3, 4, 6], .1, include_displacement=True)
    assert result["strata"]["unlabelled/internal"]["evaluated_positions"] == 6
    assert result["strata"]["unlabelled/internal"]["epe_mm"] == pytest.approx(2)
    assert result["strata"]["displacement_q4/midwall"]["epe_mm"] == pytest.approx(4)
    assert result["displacement_thresholds_mm"] == pytest.approx([2.25, 3.5, 4.75])
