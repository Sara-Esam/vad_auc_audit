from pathlib import Path

import numpy as np
import pytest

from vad_eval.alignment import GTAlignmentError, check_video_gt, gt_lengths, split_flat_gt
from vad_eval.features import load_probe_features
from vad_eval.io import (
    canonical_id,
    flat_gt_from_array,
    load_model_arrays,
    parse_annotation_entries,
)

UCF = Path(__file__).parent / "data" / "UCF_Annotation.txt"

# Counts that are not multiples of 16, so raw and whole-snippet lengths differ.
SMALL = """\
Abuse/Abuse001_x264.mp4 111 Abuse 40 80 -1 -1
Normal/Normal_Videos_001_x264.mp4 95 Normal -1 -1 -1 -1
Arson/Arson001_x264.mp4 175 Arson 20 60 100 150
Normal/Normal_Videos_002_x264.mp4 47 Normal -1 -1 -1 -1
"""


def labels(entry, length):
    y = np.zeros(length)
    for start, end in entry.intervals:
        y[start : end + 1] = 1
    return y


def flat_gt(ann, floor=True):
    entries = parse_annotation_entries(ann)
    return np.concatenate(
        [labels(e, e.count // 16 * 16 if floor else e.count) for e in entries]
    )


@pytest.fixture
def small(tmp_path):
    ann = tmp_path / "ann.txt"
    ann.write_text(SMALL)
    feats = tmp_path / "feats"
    feats.mkdir()
    for e in parse_annotation_entries(ann):
        np.save(feats / f"{e.id}_x264.npy", np.random.rand(e.count // 16, 4))
    return ann, feats


def test_ucf_totals_match_the_two_storage_conventions():
    counts = [e.count for e in parse_annotation_entries(UCF)]
    assert sum(counts) == 1_111_808
    assert sum(gt_lengths(counts, 1_109_824)) == 1_109_824
    assert gt_lengths(counts, 1_111_808) == counts
    with pytest.raises(GTAlignmentError, match="1109823 frames"):
        gt_lengths(counts, 1_109_823)


@pytest.mark.parametrize("floor", [True, False])
def test_every_ucf_video_gets_its_own_labels(floor):
    gt = flat_gt(UCF, floor)
    out = flat_gt_from_array(gt, UCF)
    entries = parse_annotation_entries(UCF)
    assert len(out) == 290
    for e in entries:
        np.testing.assert_array_equal(out[e.id], labels(e, len(out[e.id])))
    check_video_gt(out, entries)


def test_raw_pointer_over_snippet_gt_is_rejected():
    """The original bug: advance by the raw count through whole-snippet GT."""
    gt = flat_gt(UCF)
    entries = parse_annotation_entries(UCF)
    starts = np.cumsum([0] + [e.count for e in entries])
    drifted = {e.id: gt[s : s + e.count] for e, s in zip(entries, starts)}
    normals = [e for e in entries if e.is_normal and drifted[e.id].any()]
    assert len(normals) == 37
    with pytest.raises(GTAlignmentError, match="37 normal videos have anomalous frames"):
        check_video_gt(drifted, entries)


@pytest.mark.parametrize("floor", [True, False])
def test_probe_loader_aligns_both_conventions(small, floor):
    ann, feats = small
    _, gts = load_probe_features(feats, flat_gt(ann, floor), ann)
    for e in parse_annotation_entries(ann):
        np.testing.assert_array_equal(gts[e.id], labels(e, len(gts[e.id])))


@pytest.mark.parametrize("content", [None, b"not a numpy file"])
def test_missing_or_unreadable_feature_does_not_shift_later_videos(small, content):
    ann, feats = small
    path = feats / "Abuse001_x264.npy"
    path.unlink()
    if content is not None:
        path.write_bytes(content)
    loaded, gts = load_probe_features(feats, flat_gt(ann), ann)
    assert "Abuse001" not in loaded
    assert not gts["Normal_Videos_001"].any()
    entry = parse_annotation_entries(ann)[2]
    np.testing.assert_array_equal(gts["Arson001"], labels(entry, 160))


def test_probe_loader_rejects_wrong_total(small):
    ann, feats = small
    with pytest.raises(GTAlignmentError, match="sum to"):
        load_probe_features(feats, flat_gt(ann)[:-16], ann)


def test_probe_loader_rejects_annotations_without_counts(small):
    ann, feats = small
    ann.write_text("Abuse001_x264.mp4\n")
    with pytest.raises(GTAlignmentError, match="no frame count"):
        load_probe_features(feats, np.zeros(96), ann)


def test_interval_disagreement_is_rejected(small):
    ann, _ = small
    entries = parse_annotation_entries(ann)
    good = {e.id: labels(e, e.count) for e in entries}
    check_video_gt(good, entries)
    check_video_gt({**good, "Abuse001": np.roll(good["Abuse001"], 5)}, entries)
    for bad in (np.roll(good["Abuse001"], 30), np.zeros(111)):
        with pytest.raises(GTAlignmentError, match="annotated intervals: Abuse001"):
            check_video_gt({**good, "Abuse001": bad}, entries)
    # the second interval of a video must be labelled too
    first_only = good["Arson001"].copy()
    first_only[90:] = 0
    with pytest.raises(GTAlignmentError, match="annotated intervals: Arson001"):
        check_video_gt({**good, "Arson001": first_only}, entries)


def test_wrong_video_length_is_rejected(small):
    entries = parse_annotation_entries(small[0])
    with pytest.raises(GTAlignmentError, match="wrong length"):
        check_video_gt({"Normal_Videos_001": np.zeros(40)}, entries)


def test_score_mode_checks_nested_gt(small, tmp_path):
    ann, _ = small
    good = {e.id: labels(e, e.count) for e in parse_annotation_entries(ann)}
    pred, gt = tmp_path / "m_pre_dict.npy", tmp_path / "m_gt_dict.npy"
    np.save(pred, {"all": {k: np.random.rand(v.size) for k, v in good.items()}})
    np.save(gt, {"all": good})
    assert set(load_model_arrays(pred, annotation_path=ann)[1]) == set(good)
    np.save(gt, {"all": {**good, "Normal_Videos_001": np.ones(95)}})
    with pytest.raises(GTAlignmentError, match="normal videos"):
        load_model_arrays(pred, annotation_path=ann)


@pytest.mark.parametrize(
    "name", ["Abuse028", "Abuse028_x264", "Abuse028_x264.mp4", "Abuse028_x264.npy"]
)
def test_canonical_id_strips_extension_before_codec_suffix(name):
    assert canonical_id(name) == "Abuse028"


def test_split_keeps_order():
    a, b = split_flat_gt(np.arange(48), [20, 40])
    assert (a[0], a.size, b[0], b.size) == (0, 16, 16, 32)
