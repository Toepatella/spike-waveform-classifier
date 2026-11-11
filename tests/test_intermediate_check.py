"""Tests of the intermediate-class check (intermediate_check.py) on made-up units."""

import numpy as np
import pandas as pd
import pytest

import classes
import intermediate_check as check
from good_cells import contamination_from_pairs
from mixture import N_INIT, choose_class_count

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
MOVED_MS = 0.033
SHARE_CHANGED = 0.10
FEW_RANDOM_BREAKS = 0.05
MAX_CONTAMINATION = 0.5

# The length and sampling rate of a 52-minute recording, for which analysis_plan.md lists the
# spike counts that make a unit testable
TOTAL_SAMPLES = 94028353
FS = 30000.158158995815
FILES = {("S1", "P"): {"total_samples": TOTAL_SAMPLES, "fs": FS}}


def test_stated_numbers():
    assert check.MOVED_MS == MOVED_MS
    assert check.SHARE_CHANGED == SHARE_CHANGED
    assert check.FEW_RANDOM_BREAKS == FEW_RANDOM_BREAKS
    assert check.RANDOM_REFITS == 200
    assert check.MIN_TESTABLE_MEMBERS == 3
    assert check.ENRICHED_BELOW == 0.05
    assert check.NEARBY_UM == 100.0
    assert (check.HOST_SHARE, check.DONOR_SHARE) == (0.75, 0.25)
    assert check.MAX_LAG_MS == 0.3
    assert check.TOO_MANY_BELOW == 0.05


def test_most_pairs_below_cut_is_the_last_count_that_passes():
    pairs = check.most_pairs_below_cut(10000, TOTAL_SAMPLES, FS)
    assert contamination_from_pairs(pairs, 10000, TOTAL_SAMPLES, FS) < MAX_CONTAMINATION
    assert contamination_from_pairs(pairs + 1, 10000, TOTAL_SAMPLES, FS) >= MAX_CONTAMINATION


def test_testable_spike_counts_are_those_of_the_plan():
    """7,577 to 7,726, 7,914 to 8,210, and 8,237 or more spikes."""
    for spikes in [7577, 7726, 7914, 8210, 8237, 20000]:
        assert check.is_testable(spikes, TOTAL_SAMPLES, FS)
    for spikes in [501, 7576, 7727, 7913, 8211, 8236]:
        assert not check.is_testable(spikes, TOTAL_SAMPLES, FS)


def test_breaks():
    broken, moved, changed = check.breaks(0.45, 0.20, [0.25, 0.80], [0.4, 0.6])
    assert broken and np.isnan(moved) and np.isnan(changed)  # no class in between
    broken, moved, changed = check.breaks(0.45, 0.20, [0.25, 0.46, 0.80], [0.30, 0.22, 0.48])
    assert not broken and moved == pytest.approx(0.01) and changed == pytest.approx(0.02)
    assert check.breaks(0.45, 0.20, [0.25, 0.484, 0.80], [0.30, 0.20, 0.50])[0]  # moved by 34 us
    assert not check.breaks(0.45, 0.20, [0.25, 0.482, 0.80], [0.30, 0.20, 0.50])[0]  # by 32 us
    assert check.breaks(0.45, 0.20, [0.25, 0.45, 0.80], [0.30, 0.31, 0.39])[0]  # share up by 11 points
    assert not check.breaks(0.45, 0.20, [0.25, 0.45, 0.80], [0.30, 0.29, 0.41])[0]  # by 9 points
    # of two classes in between, the nearer in mean trough-to-peak is compared
    broken, moved, changed = check.breaks(0.45, 0.20, [0.25, 0.44, 0.60, 0.80], [0.3, 0.2, 0.1, 0.4])
    assert not broken and moved == pytest.approx(-0.01)


def test_left_out_sets():
    assert check.left_out_sets(np.arange(3), 5, 1) == []  # fewer units than are to be left out
    sets = check.left_out_sets(np.array([4, 7, 9, 12, 15]), 2, 1)
    assert len(sets) == 10  # every pair once
    assert len(set(tuple(left_out) for left_out in sets)) == 10
    sets = check.left_out_sets(np.arange(30), 10, 1)
    assert len(sets) == check.RANDOM_REFITS
    for left_out in sets:
        assert len(set(left_out)) == 10
    assert sets == check.left_out_sets(np.arange(30), 10, 1)  # the draws are seeded
    assert sets != check.left_out_sets(np.arange(30), 10, 2)
    assert check.left_out_sets(np.arange(30), 0, 1) == [[]]  # nothing to leave out: one refit of every unit


def test_enrichment_p():
    contamination = np.array([0.40, 0.45, 0.30, 0.01, 0.02, 0.00, 0.03, 0.02, 0.50])
    members = np.array([True, True, True, False, False, False, False, False, True])
    testable = np.array([True, True, True, True, True, True, True, True, False])
    assert check.enrichment_p(contamination, members, testable) < 0.05
    assert check.enrichment_p(contamination, ~members, testable) > 0.95
    two_testable_members = testable & (contamination < 0.42)
    assert np.isnan(check.enrichment_p(contamination, members, two_testable_members))


def test_shifted():
    trace = np.array([1.0, 2.0, 3.0, 4.0])
    assert list(check.shifted(trace, 1)) == [1.0, 1.0, 2.0, 3.0]
    assert list(check.shifted(trace, -2)) == [3.0, 4.0, 4.0, 4.0]
    assert list(check.shifted(trace, 0)) == [1.0, 2.0, 3.0, 4.0]


def dip(times_ms, trough_ms, width_ms):
    """A downward Gaussian of depth 1."""
    return -np.exp(-0.5 * ((times_ms - trough_ms) / width_ms) ** 2)


def test_blend_lines_the_donor_up_and_scales_it():
    """A donor of the host's own shape, later, smaller and on another baseline, blends to the host."""
    fs = 30000.0
    times_ms = np.arange(120) * 1000 / fs
    host = 80 * dip(times_ms, 2.0, 0.1) + 5.0
    donor = 30 * dip(times_ms, 2.1, 0.1) - 2.0  # 3 samples later
    assert np.allclose(check.blend(host, donor, fs), host - 5.0, atol=1e-6)


def test_blend_is_three_quarters_host():
    fs = 30000.0
    times_ms = np.arange(120) * 1000 / fs
    host = 80 * dip(times_ms, 2.0, 0.1)
    donor = 40 * dip(times_ms, 2.0, 0.3)  # broader, lined up already
    expected = 0.75 * host + 0.25 * 2 * donor  # the donor scaled to the host's depth
    assert np.allclose(check.blend(host, donor, fs), expected, atol=1e-6)


def test_blend_needs_a_donor_that_goes_below_its_baseline():
    fs = 30000.0
    times_ms = np.arange(120) * 1000 / fs
    host = 80 * dip(times_ms, 2.0, 0.1)
    donor = np.zeros(120)
    donor[55:65] = 10.0  # upward only
    assert check.blend(host, donor, fs) is None


def test_reading():
    assert check.reading(True, 0.02, False, 3, False) == "possibly contaminated"
    assert check.reading(False, 0.30, True, 0, False) == "possibly contaminated"  # enriched, not broken
    assert check.reading(True, 0.05, False, 3, False) == "unstable"
    assert check.reading(True, np.nan, False, 3, False) == "unstable"  # no random refit could be made
    assert check.reading(False, 0.30, False, 0, False) == "passes"  # no slow member
    assert check.reading(False, 0.30, False, 4, True) == "passes"  # too many slow members to be blends
    assert check.reading(False, 0.30, False, 4, False) == "partly checked"


def three_group_units(seed, narrow, middle, broad):
    """A made-up unit table with three groups in trough-to-peak and peak decay, every unit with
    20,000 spikes (testable) and no contamination."""
    rng = np.random.default_rng(seed)
    centres = [(0.25, 0.15)] * narrow + [(0.45, 0.25)] * middle + [(0.80, 0.38)] * broad
    units = len(centres)
    table = pd.DataFrame({
        "session": "S1", "probe": "P", "unit_id": np.arange(units),
        "trough_to_peak_ms": [width for width, decay in centres] * 10 ** rng.normal(0, 0.03, units),
        "peak_decay_ms": [decay for width, decay in centres] * 10 ** rng.normal(0, 0.03, units),
        "num_spikes": 20000, "rp_contamination": 0.0, "rp_contamination_lower": 0.0,
        "rate_hz": rng.uniform(0.5, 10, units), "lvr": rng.uniform(0.6, 1.5, units),
    })
    return table


def fitted_version(table, positions, counts, seed, scaling):
    """One fitted version as classes.load_fitted returns it, for the units at `positions`."""
    units = table.iloc[positions].reset_index(drop=True)
    points = classes.to_points(units, "two_feature", scaling)
    width_ms = units.trough_to_peak_ms.to_numpy()
    chosen, rows, fits = choose_class_count(points, counts, N_INIT, seed)
    ordered = {}
    for count, numbers in fits.items():
        ordered[count] = classes.number_by_width(numbers, points, width_ms)
    return {"positions": positions, "units": units, "points": points, "counts": counts, "seed": seed, "chosen": chosen, "fits": ordered}


def scaling_of(table):
    """The mean and SD of each of the two features' log10 over a made-up table."""
    scaling = {}
    for name in classes.ANALYSES["two_feature"]:
        logs = np.log10(table[name])
        scaling[name] = {"mean": float(logs.mean()), "sd": float(logs.std(ddof=0))}
    return scaling


def fitted_of(table):
    """The main version and the version without the likely contaminated units of a made-up table."""
    scaling = scaling_of(table)
    everyone = np.arange(len(table))
    clean = np.flatnonzero((table.rp_contamination_lower <= 0.20).to_numpy())
    fitted = {
        "main": fitted_version(table, everyone, [1, 2, 3], 100, scaling),
        check.REFIT_VERSION: fitted_version(table, clean, [1, 2, 3], 10100, scaling),
    }
    return fitted, scaling


def test_claimed_classes_of_three_groups():
    fitted, scaling = fitted_of(three_group_units(1, 25, 15, 35))
    assert check.claimed_classes(fitted["main"]) == 3


def test_a_class_of_contaminated_units_reads_possibly_contaminated(monkeypatch):
    """The middle group is made of the likely contaminated units alone: without them it is gone,
    and leaving out as many clean units instead does not remove it."""
    monkeypatch.setattr(check, "RANDOM_REFITS", 8)
    table = three_group_units(2, 25, 15, 35)
    middle = np.arange(25, 40)
    table.loc[middle, "rp_contamination"] = 0.35
    table.loc[middle, "rp_contamination_lower"] = 0.30
    fitted, scaling = fitted_of(table)
    rows = check.check_fit("two_feature", "PFC", fitted, FILES, scaling)
    assert len(rows) == 1
    row = rows[0]
    assert row["class"] == 2 and row["members"] == 15 and row["called"] == "intermediate-width"
    assert row["likely_contaminated_units"] == 15 and row["likely_contaminated_members"] == 15
    assert row["refit_units"] == 60 and row["refit_classes"] == 2
    assert row["broken"] and np.isnan(row["moved_us"])
    assert row["random_refits"] == 8 and row["break_rate"] < FEW_RANDOM_BREAKS
    assert row["enriched"]  # the members' contamination is the highest of the testable units
    assert row["slow_members"] == 0
    assert row["reading"] == "possibly contaminated"


def test_a_clean_class_of_testable_units_passes(monkeypatch):
    """No unit is likely contaminated: the refit is the fit itself, nothing is enriched, and no
    member is slow."""
    monkeypatch.setattr(check, "RANDOM_REFITS", 8)
    fitted, scaling = fitted_of(three_group_units(3, 25, 15, 35))
    rows = check.check_fit("two_feature", "PFC", fitted, FILES, scaling)
    assert len(rows) == 1
    row = rows[0]
    assert not row["broken"] and abs(row["moved_us"]) < 1 and abs(row["share_change_points"]) < 1
    assert row["rand_index"] == pytest.approx(1.0)
    assert row["random_refits"] == 1  # nothing to leave out: one refit of every unit
    assert not row["enriched"] and row["slow_members"] == 0
    assert np.isnan(row["blends"])
    assert row["reading"] == "passes"


def test_two_groups_get_no_row():
    table = three_group_units(4, 30, 0, 40)
    fitted, scaling = fitted_of(table)
    assert check.check_fit("two_feature", "PFC", fitted, FILES, scaling) == []


def spike_shape(times_ms, trough_width_ms, peak_delay_ms, peak_width_ms):
    """A downward spike of depth 1 at 2.0 ms, followed by an upward bump of height 0.3."""
    bump = 0.3 * np.exp(-0.5 * ((times_ms - 2.0 - peak_delay_ms) / peak_width_ms) ** 2)
    return dip(times_ms, 2.0, trough_width_ms) + bump


def blend_files(stored_channels):
    """Made-up stored files of one probe with three units on four channels: a narrow unit on
    channel 1 that is also seen on channel 2, a broad unit 43 um away on channel 2 that is also
    seen on channel 1, and a broad unit 800 um away on channel 3."""
    fs = 30000.0
    times_ms = np.arange(120) * 1000 / fs
    narrow = spike_shape(times_ms, 0.07, 0.25, 0.10)
    broad = spike_shape(times_ms, 0.15, 0.70, 0.25)
    templates = np.zeros((3, 120, 4))
    templates[0][:, 1] = 80 * narrow
    templates[0][:, 2] = 30 * narrow
    templates[1][:, 2] = 60 * broad
    templates[1][:, 1] = 25 * broad
    templates[2][:, 3] = 60 * broad
    return {("S1", "P"): {
        "templates": templates, "fs": fs, "sorted_ms": 2.0, "unit_ids": [0, 1, 2],
        "stored_channels": stored_channels,
        "locations": np.array([[0.0, 100.0], [16.0, 140.0], [0.0, 900.0]]),
    }}


def test_blend_points():
    """The nearby narrow and broad units are blended in both directions; the unit far away is in
    no blend; a direction whose donor is not stored on the host's channel is skipped."""
    units = pd.DataFrame({"session": "S1", "probe": "P", "unit_id": [0, 1, 2], "channel": [1, 2, 3]})
    labels = np.array([0, 2, 2])  # the narrowest and the broadest class of a three-class fit
    likely = np.array([False, False, False])
    scaling = {"trough_to_peak_ms": {"mean": -0.4, "sd": 0.2}, "peak_decay_ms": {"mean": -0.6, "sd": 0.2}}
    files = blend_files({0: [0, 1, 2], 1: [1, 2, 3], 2: [3]})
    points, skipped = check.blend_points("two_feature", units, labels, likely, files, scaling)
    assert points.shape == (2, 2) and skipped == 0
    # blended with a broad donor, the narrow host's trough-to-peak is longer than its own
    own, landmarks = check.waveform_features(files[("S1", "P")]["templates"][0][:, 1], 30000.0, 2.0)
    blended_ms = 10 ** (points[0, 0] * 0.2 - 0.4)
    assert blended_ms > own["trough_to_peak_ms"]
    files = blend_files({0: [0, 1, 2], 1: [2, 3], 2: [3]})  # the broad unit is not stored on the narrow one's channel
    points, skipped = check.blend_points("two_feature", units, labels, likely, files, scaling)
    assert points.shape == (1, 2) and skipped == 1
    likely = np.array([False, True, False])  # a likely contaminated unit is in no blend
    points, skipped = check.blend_points("two_feature", units, labels, likely, files, scaling)
    assert points.shape == (0, 2) and skipped == 0
