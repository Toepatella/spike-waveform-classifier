"""Tests of the differences between classes: the AUC, the test across classes, the footprint decay
length on made-up footprints, the rows written for a made-up table with a narrow and a broad
group, depth within each session, and the agreement between the analyses."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import class_outside
from load_data import area_of
from tests.made_up import made_up_table


def one_column_template(amplitudes):
    """A template (time x channels) whose channel c has the peak-to-peak amplitude amplitudes[c]."""
    return np.array([np.zeros(len(amplitudes)), np.array(amplitudes, dtype=float)])


def classed_table():
    """The made-up unit table (30 narrow and 45 broad units of one area, "PFC") with what the
    comparisons read: the narrow units fire faster and have short footprints; one unit has no LvR
    and one broad unit no footprint. Returns the table and each unit's class, from 0."""
    table = made_up_table(1, 30, 45)
    rng = np.random.default_rng(101)
    narrow = np.arange(len(table)) < 30
    table["rate_hz"] = np.where(narrow, rng.uniform(8, 20, len(table)), rng.uniform(0.5, 4, len(table)))
    table.loc[0, "lvr"] = np.nan
    table["footprint_decay_um"] = np.where(narrow, 29.0, 31.0)  # either side of the 30 um cut
    table.loc[74, "footprint_decay_um"] = np.nan
    return table, np.where(narrow, 0, 1)


def test_auc():
    """The share of pairs in which the first group's value is the higher, a tie counting as half."""
    assert class_outside.auc(np.array([3.0, 4.0, 5.0]), np.array([1.0, 2.0])) == 1.0
    assert class_outside.auc(np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])) == 0.0
    assert class_outside.auc(np.array([1.0, 3.0]), np.array([2.0, 4.0])) == 0.25  # only 3 against 2 is won
    assert class_outside.auc(np.array([2.0, 2.0]), np.array([2.0])) == 0.5
    first = np.random.default_rng(0).normal(0.5, 1, 40)
    second = np.random.default_rng(1).normal(0.0, 1, 30)
    by_scipy = stats.mannwhitneyu(first, second).statistic / (40 * 30)
    assert class_outside.auc(first, second) == pytest.approx(by_scipy)


def test_auc_interval():
    """The interval contains the AUC, is the same for the same seed, and has no width when the
    groups do not overlap."""
    first = np.random.default_rng(0).normal(1.0, 1, 40)
    second = np.random.default_rng(1).normal(0.0, 1, 30)
    low, high = class_outside.auc_interval(first, second, 5)
    assert low < class_outside.auc(first, second) < high
    rng = np.random.default_rng(5)
    resampled = []
    for resample in range(class_outside.BOOTSTRAP_RESAMPLES):
        resampled.append(class_outside.auc(rng.choice(first, size=40), rng.choice(second, size=30)))
    assert (low, high) == (np.percentile(resampled, 2.5), np.percentile(resampled, 97.5))  # a 95% interval
    assert 0.05 < high - low < 0.35
    assert class_outside.auc_interval(first, second, 5) == (low, high)
    assert class_outside.auc_interval(first + 100, second, 5) == (1.0, 1.0)


def test_class_differences():
    """Two classes get a Mann-Whitney test and three a Kruskal-Wallis test; the AUC is the
    narrowest class against the broadest; units without a value are left out."""
    labels = np.array([0] * 10 + [1] * 10)
    values = np.concatenate([np.arange(10.0) + 20, np.arange(10.0)])
    values[3] = np.nan
    two = class_outside.class_differences(values, labels, 0)
    assert two["classes"] == 2
    assert two["test"] == "Mann-Whitney"
    assert two["units_1"] == 9
    assert two["units_2"] == 10
    assert two["auc"] == 1.0
    assert two["median_1"] > two["median_2"]
    assert two["p"] == pytest.approx(stats.mannwhitneyu(values[[0, 1, 2, 4, 5, 6, 7, 8, 9]], values[10:]).pvalue)
    three_labels = np.array([0] * 8 + [1] * 8 + [2] * 8)
    three_values = np.concatenate([np.arange(8.0), np.arange(8.0) + 50, np.arange(8.0) + 3])
    three = class_outside.class_differences(three_values, three_labels, 0)
    assert three["test"] == "Kruskal-Wallis"
    assert three["p"] == pytest.approx(stats.kruskal(three_values[:8], three_values[8:16], three_values[16:]).pvalue)
    assert three["auc"] == class_outside.auc(three_values[:8], three_values[16:])  # the middle class is not in the AUC
    none = class_outside.class_differences(np.full(20, np.nan), labels, 0)
    assert np.isnan(none["auc"])
    assert none["test"] == ""


def test_footprint_decay_um():
    """Sites 20 um apart in one column, the feature channel in the middle. The amplitude falls to
    1/e (36.8 of 100) between the first and second site upwards and between the second and third
    downwards; the decay length is the mean of the two crossings. Sites of the other column and
    channels that are not stored do not count."""
    # channels 0..6 in the column at x = 0, bottom to top; channel 7 beside the feature channel
    locations = np.array([[0.0, 20.0 * i] for i in range(7)] + [[32.0, 60.0]])
    amplitudes = [10.0, 30.0, 80.0, 100.0, 60.0, 20.0, 5.0, 1.0]
    template = one_column_template(amplitudes)
    level = 100.0 / np.e
    upward = 20.0 + (60.0 - level) / (60.0 - 20.0) * 20.0  # between 60 at 20 um and 20 at 40 um
    downward = 20.0 + (80.0 - level) / (80.0 - 30.0) * 20.0  # between 80 at 20 um and 30 at 40 um
    stored = [0, 1, 2, 3, 4, 5, 6, 7]
    assert class_outside.footprint_decay_um(template, stored, locations, 3) == pytest.approx((upward + downward) / 2)
    # without the lower sites among the stored channels only the upward direction reaches 1/e
    assert class_outside.footprint_decay_um(template, [3, 4, 5, 6, 7], locations, 3) == pytest.approx(upward)
    # a footprint that never falls to 1/e inside the stored channels has no decay length
    wide = one_column_template([90.0, 92.0, 95.0, 100.0, 96.0, 93.0, 91.0, 0.0])
    assert np.isnan(class_outside.footprint_decay_um(wide, stored, locations, 3))


def test_classed_units_follow_the_order_of_the_class_table():
    """The units of one analysis and area come in the class table's order, which fixes the
    bootstrap of each AUC, with their classes counted from 0."""
    table, labels = classed_table()
    class_units = pd.DataFrame({
        "analysis": "two_feature", "session": "first", "probe": "PFC", "unit_id": [40, 3, 41],
        "area": "PFC", "class": [2, 1, 2],
    })
    other = class_units.assign(analysis="four_feature", unit_id=[1, 2, 3])
    units, found = class_outside.classed_units(pd.concat([other, class_units]), table, "two_feature", "PFC")
    assert list(units.unit_id) == [40, 3, 41]
    assert list(found) == [1, 0, 1]
    assert units.rate_hz.iloc[1] == table.rate_hz[3]


def test_the_rows_of_the_differences_and_the_footprints():
    """Rate, LvR and SNR each get a row, narrowest class against broadest; the footprint rows count
    the units with a footprint and those that are axon-like."""
    table, labels = classed_table()
    rows = class_outside.difference_rows("two_feature", "PFC", table, labels, 0)
    assert list(rows[0]) == class_outside.DIFFERENCE_COLUMNS
    by_variable = {row["variable"]: row for row in rows}
    assert list(by_variable) == ["rate_hz", "lvr", "snr"]
    assert by_variable["rate_hz"]["test"] == "Mann-Whitney"
    assert by_variable["rate_hz"]["auc"] == 1.0
    assert by_variable["rate_hz"]["units_1"] == 30
    assert by_variable["rate_hz"]["units_2"] == 45
    assert by_variable["lvr"]["units_1"] == 29  # one narrow unit has no LvR
    assert 0.0 <= by_variable["snr"]["p"] <= 1.0
    footprints = class_outside.footprint_rows("two_feature", "PFC", table, labels)
    assert list(footprints[0]) == class_outside.FOOTPRINT_COLUMNS
    assert (footprints[0]["units"], footprints[0]["axon_like_units"], footprints[0]["axon_like_share"]) == (30, 30, 1.0)
    assert (footprints[1]["units"], footprints[1]["footprint_units"], footprints[1]["axon_like_units"]) == (45, 44, 0)
    assert footprints[1]["median_footprint_um"] == 31.0


def pairs_won(first, second):
    """The share of pairs, one value from each list, in which the first value is the higher, a tie
    counting as half, counted pair by pair."""
    won = 0.0
    for a in first:
        for b in second:
            if a > b:
                won += 1.0
            elif a == b:
                won += 0.5
    return won / (len(first) * len(second))


def test_the_rows_of_the_waveform_features():
    """Each of the nine features gets a row, in the order of WAVEFORM_FEATURES, marked by whether
    the fit was made on it. The AUC is counted on the stored values, so a downward slope that is
    steeper in the narrowest class reads below 0.5; a unit without a value is left out."""
    table, labels = classed_table()
    table.loc[2, "rise_slope"] = np.nan
    rows = class_outside.feature_rows("two_feature", "PFC", table, labels, 0)
    assert list(rows[0]) == class_outside.FEATURE_COLUMNS
    by_feature = {row["feature"]: row for row in rows}
    assert list(by_feature) == class_outside.WAVEFORM_FEATURES
    fitted = [name for name in by_feature if by_feature[name]["fitted"]]
    assert fitted == ["trough_to_peak_ms", "peak_decay_ms"]
    assert (by_feature["rise_slope"]["units_1"], by_feature["rise_slope"]["units_2"]) == (29, 45)
    narrow = labels == 0
    for name in class_outside.WAVEFORM_FEATURES:
        values = table[name].to_numpy(dtype=float)
        measured = ~np.isnan(values)
        assert by_feature[name]["auc"] == pytest.approx(pairs_won(values[narrow & measured], values[~narrow & measured]))
        assert by_feature[name]["median_1"] == np.median(values[narrow & measured])
    assert by_feature["fall_slope"]["auc"] < 0.1  # made-up centres: -22 trough depths per ms narrow, -11 broad
    assert by_feature["rise_slope"]["auc"] > 0.9  # 12 narrow, 5 broad


def test_the_stretch_of_an_area():
    """An area runs from the highest limit below its own to its own, as area_of assigns it, between
    the areas of those limits; the lowest area has no lower end and the highest no area above."""
    limits = {"DG": 1700.0, "CA3": 3500.0, "Cortex": 12500.0}
    assert class_outside.area_stretch(limits, "CA3") == (1700.0, 3500.0, "DG", "Cortex")
    low, high, below, above = class_outside.area_stretch(limits, "DG")
    assert np.isnan(low)
    assert (high, below, above) == (1700.0, "", "CA3")
    assert class_outside.area_stretch(limits, "Cortex") == (3500.0, 12500.0, "CA3", "")
    assert [area_of(1700.0, limits), area_of(1700.5, limits), area_of(3500.0, limits)] == ["DG", "CA3", "CA3"]


def test_depth_is_compared_within_each_session(monkeypatch):
    """Session a puts the narrow units above the broad ones and session b below them, so the AUC is
    1 in a and 0 in b, although taken together the depths of the two would overlap. Session c holds
    six narrow units only, so its broadest class has no unit and nothing is compared there; a
    session without units in the fit gets no row. Each row gives the area's stretch from that
    session's own limits."""
    limits = {
        "a": {"White Matter": 2350.0, "PFC": 3650.0}, "b": {"White Matter": 2700.0, "PFC": 3650.0},
        "c": {"PFC": 3600.0},
    }
    monkeypatch.setattr(class_outside, "load_area_limits", lambda session, probe: limits[session])
    table, labels = classed_table()
    narrow = labels == 0
    sessions = np.where(np.arange(75) % 2 == 0, "a", "b")
    sessions[:6] = "c"  # the first six units are narrow
    table["session"] = sessions
    depth = np.where(narrow, 2000.0, 1000.0) + np.arange(75)
    in_b = sessions == "b"
    depth[in_b] = np.where(narrow[in_b], 500.0, 3000.0) + np.arange(in_b.sum())
    table["depth_um"] = depth
    rows = class_outside.depth_rows("two_feature", "PFC", table, labels, ["c", "a", "d", "b"], 0)
    assert list(rows[0]) == class_outside.DEPTH_COLUMNS
    assert [row["session"] for row in rows] == ["c", "a", "b"]
    c, a, b = rows
    assert (c["units_1"], c["units_2"]) == (6, 0)
    assert np.isnan(c["auc"])
    assert (a["units_1"], a["units_2"], a["auc"]) == (12, 23, 1.0)
    assert (b["units_1"], b["units_2"], b["auc"]) == (12, 22, 0.0)
    assert a["median_2"] == np.median(depth[(sessions == "a") & ~narrow])
    assert (a["area_from_um"], a["area_to_um"], b["area_from_um"], b["area_to_um"]) == (2350.0, 3650.0, 2700.0, 3650.0)
    assert np.isnan(c["area_from_um"])
    assert c["area_to_um"] == 3600.0


def class_table(analysis, area, unit_ids, labels):
    """Rows of a made-up class table: one fit's units, all of session s, and their classes."""
    return pd.DataFrame({
        "analysis": analysis, "session": "s", "probe": "P", "unit_id": unit_ids, "area": area, "class": labels,
    })


def test_the_agreement_between_the_analyses():
    """Only units in both fits count, and the same class only where both fits have the same number
    of classes. In CA3 the classes of the six shared units are 1 1 1 2 2 2 and 1 1 2 2 2 2: 4 pairs of
    units share a class in both, 6 and 7 in each, of 15 pairs, so the adjusted Rand index is
    (4 - 6 x 7 / 15) / ((6 + 7) / 2 - 6 x 7 / 15). PFC, fitted by one analysis, and OFC, where one
    fit has one class, get no row."""
    class_units = pd.concat([
        class_table("two_feature", "CA3", [1, 2, 3, 4, 5, 6, 7], [1, 1, 1, 2, 2, 2, 2]),
        class_table("four_feature", "CA3", [1, 2, 3, 4, 5, 6], [1, 1, 2, 2, 2, 2]),
        class_table("two_feature", "DG", [1, 2, 3, 4], [1, 1, 2, 2]),
        class_table("four_feature", "DG", [1, 2, 3, 4], [1, 2, 3, 3]),
        class_table("two_feature", "PFC", [1, 2], [1, 2]),
        class_table("two_feature", "OFC", [1, 2, 3, 4], [1, 1, 2, 2]),
        class_table("four_feature", "OFC", [1, 2, 3, 4], [1, 1, 1, 1]),
    ])
    rows = class_outside.agreement_rows(class_units, ["PFC", "OFC", "CA3", "DG"])
    assert list(rows[0]) == class_outside.AGREEMENT_COLUMNS
    assert [row["area"] for row in rows] == ["CA3", "DG"]
    ca3, dg = rows
    assert (ca3["units"], ca3["classes_1"], ca3["classes_2"], ca3["same_class_units"]) == (6, 2, 2, 5)
    assert ca3["adjusted_rand"] == pytest.approx((4 - 6 * 7 / 15) / ((6 + 7) / 2 - 6 * 7 / 15))
    assert (dg["units"], dg["classes_1"], dg["classes_2"]) == (4, 2, 3)
    assert np.isnan(dg["same_class_units"])
