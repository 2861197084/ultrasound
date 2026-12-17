import numpy as np
import pytest

from m2p_lab import evaluate_external as external


def test_hmc_duplicates_must_match_on_longest_interval(monkeypatch):
    masks = np.arange(4)
    shorter = masks[1:3].copy()
    monkeypatch.setattr(external, "hmc_masks", lambda _, row: shorter if row["id"] == "a" else masks)
    rows = [dict(id=name, video_sha256="same", mask_file="ref",
                 reference_frame_1based=first, end_of_cycle_1based=last)
            for name, first, last in (("c", 2, 5), ("b", 2, 5), ("a", 3, 4))]
    assert external.hmc_records(None, rows) == [dict(rows[1], duplicate_ids=["c", "a"])]
    shorter[0] += 1
    with pytest.raises(ValueError, match="disagree"):
        external.hmc_records(None, rows)


def test_hmc_contours_keep_multiple_components_holes_and_image_border():
    pytest.importorskip("skimage")
    mask = np.zeros((224, 224), bool)
    mask[:80, :100] = True
    mask[10:30, 10:30] = False
    mask[100:110, 100:110] = True
    xy, lengths = external.hmc_queries(mask)
    assert lengths.tolist() == [128, 16, 16]
    assert xy.min() == -.5
    rebuilt = external.fill_rings(xy, lengths)
    assert rebuilt[2, 2] and not rebuilt[15, 15] and rebuilt[105, 105]
    assert np.count_nonzero(mask ^ rebuilt) < 30
    tracks = np.broadcast_to(xy, (3, *xy.shape)).copy()
    tracks[0] += 1000
    tracks[2] -= 1000
    scores, per_frame = external.score_regions(tracks, lengths, np.stack([mask, rebuilt, mask]))
    assert scores["empty_frames"] == 1 and scores["dice"] == pytest.approx(.5)
    assert scores["assd_px"] == pytest.approx(223 * np.sqrt(2) / 2)
    assert per_frame[0].tolist() == [1., 0., 0.]


def test_hmc_assd_weights_two_directions_equally():
    predicted = np.zeros((224, 224), bool)
    predicted[0, 0] = True
    reference = predicted.copy()
    reference[3, 4] = True
    dice, assd, empty = external.region_scores(predicted, reference)
    assert dice == pytest.approx(2 / 3)
    assert assd == pytest.approx(1.25)
    assert not empty


def test_physical_square_preserves_endpoints_bilinear_sampling_and_zero_padding():
    images = np.array([[10, 20, 30], [30, 40, 50]], dtype=np.uint8)
    frames, origin, spacing, low, high = external.physical_square(
        np.stack((images, images + 5), -1), np.array([1., 3., 5.]), np.array([2., 4.]), 5)
    np.testing.assert_array_equal(origin, [1., 1.])
    np.testing.assert_array_equal(low, [1., 2.])
    np.testing.assert_array_equal(high, [5., 4.])
    assert spacing == 1.
    np.testing.assert_array_equal(frames[:, [0, -1]], 0)
    np.testing.assert_array_equal(frames[0, 1:4:2, ::2], images)
    np.testing.assert_array_equal(frames[1, 2], [25, 30, 35, 40, 45])


def test_alessandrini_scores_exclude_query_and_use_only_reference_validity():
    reference = np.zeros((3, 3, 2))
    predictions = np.full_like(reference, 500.)
    predictions[1, 0] = [0., 2.]
    predictions[1, 1] = [3., 0.]
    predictions[2, 1] = [-40., 0.]
    valid = np.array([[True, True, False], [True, True, True], [False, True, True]])
    result = external.alessandrini_scores(predictions, reference, valid)
    assert result["evaluated_positions"] == 3
    assert result["epe_mm"] == pytest.approx(15.)
    assert result["sdr_2_mm"] == pytest.approx(1 / 3)
    assert result["sdr_3_mm"] == result["sdr_4_mm"] == pytest.approx(2 / 3)


def test_alessandrini_keep_missing_xyz_as_invalid_without_dropping_other_targets():
    points = np.ones((180, 3, 4))
    points[1:3, :, 1] = np.nan
    points[72, 0, 3] = 999.
    reference, valid = external.alessandrini_reference(points, 4, [0., 0.], [10., 10.])
    assert reference.shape == (4, 180, 2) and valid[0].all()
    assert np.isnan(reference[1, 1:3]).all()
    assert not valid[1, 1:3].any() and valid[:, 72:108].sum() == 143
    points[1, 0, 1] = 1.
    with pytest.raises(ValueError, match="Partially missing"):
        external.alessandrini_reference(points, 4, [0., 0.], [10., 10.])
