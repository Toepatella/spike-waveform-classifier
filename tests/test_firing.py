"""Tests of the LvR and artifact-window code on spike trains with known answers."""

import numpy as np
import pytest

from firing import inside_windows, lvr, split_at_windows, window_seconds

LVR_R_MS = 5.0  # the refractoriness constant R as the README states it
FS = 30000.0


def lvr_term_by_term(spikes, fs):
    """LvR of one unbroken spike train, computed one interval pair at a time, separately from
    firing.lvr."""
    intervals = []
    for i in range(1, len(spikes)):
        intervals.append((spikes[i] - spikes[i - 1]) * 1000 / fs)
    total = 0.0
    for i in range(len(intervals) - 1):
        a = intervals[i]
        b = intervals[i + 1]
        total += (1 - 4 * a * b / (a + b) ** 2) * (1 + 4 * LVR_R_MS / (a + b))
    return 3 * total / (len(intervals) - 1)


def test_random_train_lvr():
    """Random firing with a 5 ms refractory period and a 100 ms mean interval: firing.lvr equals
    the term-by-term formula, and LvR is about 0.97, a little below 1."""
    generator = np.random.default_rng(0)
    intervals_ms = LVR_R_MS + generator.exponential(95.0, 2000)
    times_ms = np.cumsum(intervals_ms)  # spike times
    spikes = np.round(times_ms * FS / 1000).astype(np.int64)  # in samples
    value, pairs = lvr([spikes], FS)
    assert value == pytest.approx(lvr_term_by_term(spikes, FS), abs=1e-9)
    assert 0.9 <= value <= 1.05


def test_regular_train_lvr_is_zero():
    """Perfectly regular firing: 1000 spikes 100 ms apart (3000 samples at 30 kHz)."""
    spikes = np.arange(1, 1001) * 3000
    value, pairs = lvr([spikes], FS)
    assert value == pytest.approx(0, abs=1e-12)


def test_window_over_one_spike():
    """One window over the middle spike: that spike is dropped, no interval spans the window, and
    the window lasts 101 samples (both ends included)."""
    spikes = np.array([100, 200, 300, 400, 500], dtype=np.int64)
    starts = np.array([250], dtype=np.int64)
    stops = np.array([350], dtype=np.int64)
    inside = inside_windows(spikes, starts, stops)
    segments = split_at_windows(spikes[~inside], starts)
    value, pairs = lvr(segments, FS)
    assert inside.tolist() == [False, False, True, False, False]
    segment_lists = []
    for segment in segments:
        segment_lists.append(segment.tolist())
    assert segment_lists == [[100, 200], [400, 500]]
    assert pairs == 0
    assert np.isnan(value)
    assert window_seconds(starts, stops, FS) == pytest.approx(101 / FS, abs=1e-12)
