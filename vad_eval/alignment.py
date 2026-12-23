"""Slice concatenated frame-level GT per video, and check that it lines up.

A flat GT array has no video boundaries, so they have to be recovered from the
frame counts in the annotation file. Arrays built for snippet features hold only
whole snippets, ``(count // 16) * 16`` frames per video. Advancing through such an
array by the raw count shifts every later video a little further, which moves
anomalous frames into normal videos without raising an error.
"""

from __future__ import annotations

import numpy as np

SNIPPET = 16


class GTAlignmentError(ValueError):
    """Ground truth does not line up with the videos it is meant to label."""


def _describe(items, limit=5):
    more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def gt_lengths(counts, total, snippet=SNIPPET):
    """
    Frames each video occupies in a flat GT array of ``total`` elements.

    Videos are stored either cut to whole snippets or at their raw frame count.
    Any other total is an error, because the boundaries would be a guess.
    """
    counts = [int(c) for c in counts]
    floored = [(c // snippet) * snippet for c in counts]
    if sum(floored) == total:
        return floored
    if sum(counts) == total:
        return counts
    raise GTAlignmentError(
        f"GT has {total} frames, but the annotated videos sum to {sum(floored)} "
        f"(whole {snippet}-frame snippets) or {sum(counts)} (raw frame counts)"
    )


def split_flat_gt(gt, counts, snippet=SNIPPET):
    """Cut a flat GT array into one slice per entry of ``counts``, in order."""
    gt = np.asarray(gt, dtype=float).ravel()
    ends = np.cumsum(gt_lengths(counts, gt.size, snippet))
    return np.split(gt, ends[:-1])


def check_video_gt(gts, entries, snippet=SNIPPET, tolerance=SNIPPET):
    """
    Raise GTAlignmentError if per-video GT contradicts the annotation file.

    gts       : {video id: frame-level labels}
    entries   : parsed annotation entries (see ``io.parse_annotation_entries``)
    snippet   : a video may lack up to one snippet of its annotated frame count
    tolerance : frames by which an interval edge may differ, for rounding and
                0- versus 1-based frame numbers

    Annotated videos absent from ``gts`` are ignored. The interval check applies
    only to entries that carry intervals.
    """
    lengths, normals, intervals = [], [], []
    for e in entries:
        if e.id not in gts:
            continue
        y = np.asarray(gts[e.id]).ravel() > 0
        if abs(y.size - e.count) >= snippet:
            lengths.append(f"{e.id} ({y.size} labels, {e.count} frames)")
            continue
        if e.is_normal:
            if y.any():
                normals.append(f"{e.id} ({int(y.sum())} frames)")
            continue
        if not e.intervals:
            continue
        allowed = np.zeros(y.size, dtype=bool)
        required = np.zeros(y.size, dtype=bool)
        for start, end in e.intervals:
            allowed[max(start - tolerance, 0) : end + tolerance + 1] = True
            required[start + tolerance : max(end - tolerance + 1, 0)] = True
        visible = any(start + tolerance < y.size for start, _ in e.intervals)
        if (y & ~allowed).any() or (required & ~y).any() or (visible and not y.any()):
            intervals.append(e.id)

    problems = []
    if lengths:
        problems.append(f"{len(lengths)} videos have the wrong length: {_describe(lengths)}")
    if normals:
        problems.append(f"{len(normals)} normal videos have anomalous frames: {_describe(normals)}")
    if intervals:
        problems.append(
            f"{len(intervals)} videos disagree with their annotated intervals: {_describe(intervals)}"
        )
    if problems:
        raise GTAlignmentError("GT is misaligned: " + "; ".join(problems))
