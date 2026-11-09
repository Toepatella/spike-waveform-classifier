"""Tests of the waveform-feature code on synthetic 30 kHz waveforms with known landmarks."""

import numpy as np
import pytest

from features import bombcell_non_somatic, waveform_features

# The rule's numbers as the README states them, written out here rather than imported, so that a
# change to them in features.py makes a test fail
PEAK_FROM_MS = 0.1
PEAK_TO_MS = 1.5
PEAK_TOP_FRACTION = 0.9
UPSAMPLE = 10

# Synthetic waveforms: 120 samples at 30 kHz, sorted spike time at 2.0 ms, as in the stored templates
FS = 30000.0
SAMPLES = 120
SORTED_MS = 2.0
TIMES_MS = np.arange(SAMPLES) * 1000 / FS
TIME_TOLERANCE_MS = 0.002  # 2 us


def gaussian(times_ms, centre_ms, width_ms):
    """A Gaussian bump of height 1."""
    return np.exp(-((times_ms - centre_ms) ** 2) / (2 * width_ms**2))


def sigmoid(times_ms, centre_ms, width_ms):
    """A smooth step from 0 to 1."""
    return 1 / (1 + np.exp(-(times_ms - centre_ms) / width_ms))


def tilted_plateau(times_ms):
    """A flat-topped bump from 2.35 to 2.85 ms, 6% higher at its start than at its end, so its
    maximum sits near the start rather than the middle of its top. On the x10 grid, the centre of
    its 90% top is 73 us after the maximum."""
    shape = sigmoid(times_ms, 2.35, 0.03) - sigmoid(times_ms, 2.85, 0.03)
    return 30 * shape * (1 + 0.06 * (2.85 - times_ms) / 0.5)


def double_bump(times_ms):
    """Two bumps 0.3 ms apart, the second 5% lower, with a deep dip between them. On the x10 grid,
    the centre of their 90% top is 118 us after the maximum."""
    return 30 * gaussian(times_ms, 2.45, 0.06) + 28.5 * gaussian(times_ms, 2.75, 0.06)


def top_centre(times_ms, values, trough_ms):
    """Independent version of the peak-time rule: the mean time of the samples from PEAK_FROM_MS to
    PEAK_TO_MS after the trough at or above PEAK_TOP_FRACTION of their maximum."""
    window = []
    for i in range(len(times_ms)):
        if trough_ms + PEAK_FROM_MS <= times_ms[i] <= trough_ms + PEAK_TO_MS:
            window.append(i)
    top = window[0]
    for i in window:
        if values[i] > values[top]:
            top = i
    top_times = []
    for i in window:
        if values[i] >= PEAK_TOP_FRACTION * values[top]:
            top_times.append(times_ms[i])
    return float(np.mean(top_times))


def expected_trough_to_peak(bump):
    """Trough-to-peak of a trough at 2.0 ms plus this bump, by the independent rule on the feature
    code's own x10 time grid: on a peak with two humps, each grid sample entering or leaving the
    top moves the centre by several us."""
    upsampled_ms = np.arange(SAMPLES * UPSAMPLE) * 1000 / (FS * UPSAMPLE)
    return top_centre(upsampled_ms, bump(upsampled_ms), 2.0) - 2.0


def test_gaussian_spike_landmarks():
    """A Gaussian trough at 2.0 ms (width 0.08 ms) and a Gaussian peak 0.6 ms later (width
    0.15 ms). rising_phase_ms isn't tested: the peak's tail moves its 10% crossing by about 2 us."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) + 30 * gaussian(TIMES_MS, 2.6, 0.15)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert features["trough_to_peak_ms"] == pytest.approx(0.6, abs=TIME_TOLERANCE_MS)
    # full width at half depth of a Gaussian
    half_width = 2 * np.sqrt(2 * np.log(2)) * 0.08
    assert features["half_width_ms"] == pytest.approx(half_width, abs=TIME_TOLERANCE_MS)
    # a Gaussian is at 10% of its depth this far from its centre
    falling_phase = np.sqrt(2 * np.log(10)) * 0.08
    assert features["falling_phase_ms"] == pytest.approx(falling_phase, abs=TIME_TOLERANCE_MS)
    # a Gaussian is at half its height this far from its centre
    peak_decay = np.sqrt(2 * np.log(2)) * 0.15
    assert features["peak_decay_ms"] == pytest.approx(peak_decay, abs=TIME_TOLERANCE_MS)
    # the falling branch's steepest point, one width after the centre
    assert features["repolarization_ms"] == pytest.approx(0.15, abs=TIME_TOLERANCE_MS)
    assert features["peak_trough_ratio"] == pytest.approx(0.3, abs=0.01)
    assert not bombcell_non_somatic(features)  # no pre-trough peak


def test_flat_peak_time():
    """The peak time of a flat-topped peak is the centre of its 90% top, not its maximum."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) + tilted_plateau(TIMES_MS)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    expected = expected_trough_to_peak(tilted_plateau)
    assert features["trough_to_peak_ms"] == pytest.approx(expected, abs=TIME_TOLERANCE_MS)


def test_double_peak_time():
    """The peak time of a double-humped peak is the centre of its 90% top, not its maximum."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) + double_bump(TIMES_MS)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    expected = expected_trough_to_peak(double_bump)
    assert features["trough_to_peak_ms"] == pytest.approx(expected, abs=TIME_TOLERANCE_MS)


def test_no_positive_peak():
    """A trough that recovers slowly from below the baseline, with no positive peak after it."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) - 20 * gaussian(TIMES_MS, 2.6, 0.3)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert "no_positive_peak" in features["missing"]
    assert np.isnan(features["trough_to_peak_ms"])


def test_rising_tail_at_window_end():
    """A trace still rising at the end of the peak search."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) + 30 * sigmoid(TIMES_MS, 3.3, 0.15)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert "peak_at_window_end" in features["missing"]


def test_top_at_window_end():
    """A peak at 0.5 ms whose top also includes a plateau reaching the end of the search, beyond
    which the top may go on."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.08) + 30 * gaussian(TIMES_MS, 2.5, 0.1)
    spike = spike + 29.5 * sigmoid(TIMES_MS, 3.4, 0.02)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert "peak_at_window_end" in features["missing"]


def test_top_at_window_start():
    """A fast rebound that is already falling when the search starts, 0.1 ms after the trough."""
    spike = -100 * gaussian(TIMES_MS, 2.0, 0.03) + 40 * gaussian(TIMES_MS, 2.06, 0.03)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert "peak_at_window_start" in features["missing"]


def test_bombcell_shape_flagged():
    """A narrow, tall pre-trough peak before a narrow trough: Bombcell's non-somatic shape."""
    spike = 40 * gaussian(TIMES_MS, 1.8, 0.04) - 100 * gaussian(TIMES_MS, 2.0, 0.05)
    spike = spike + 5 * gaussian(TIMES_MS, 2.5, 0.1)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert bombcell_non_somatic(features)
    assert features["pre_peak_ratio"] == pytest.approx(0.40, abs=0.01)
    # full width at half height of the pre-trough Gaussian
    pre_peak_width = 2 * np.sqrt(2 * np.log(2)) * 0.04
    assert features["pre_peak_width_ms"] == pytest.approx(pre_peak_width, abs=0.003)


def test_bombcell_shape_with_unknown_post_peak_not_flagged():
    """The same pre-trough peak with a tail still rising at the end of the peak search: not
    flagged, since the post-trough peak is unknown."""
    spike = 40 * gaussian(TIMES_MS, 1.8, 0.04) - 100 * gaussian(TIMES_MS, 2.0, 0.05)
    spike = spike + 30 * sigmoid(TIMES_MS, 3.3, 0.1)
    features, landmarks = waveform_features(spike, FS, SORTED_MS)
    assert not bombcell_non_somatic(features)
