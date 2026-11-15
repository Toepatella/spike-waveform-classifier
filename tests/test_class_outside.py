"""Tests of the outside checks: the AUC, the Holm adjustment, the differences and trends between
and inside classes, the footprint decay length on made-up footprints, and the two tables on a
made-up unit table with a narrow and a broad group."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import class_outside
import classes
from report import versions
from tests.test_classes import made_up_table, model_of

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
AXON_LIKE_BELOW_UM = 30.0
MET_LEVEL = 0.05


def one_column_template(amplitudes):
    """A template (time x channels) whose channel c has the peak-to-peak amplitude amplitudes[c]."""
    return np.array([np.zeros(len(amplitudes)), np.array(amplitudes, dtype=float)])


def outside_table():
    """The made-up unit table (30 narrow and 45 broad units of one area, "PFC") with what the
    outside checks read: the narrow units fire faster and have short footprints; one unit has no
    LvR."""
    table = made_up_table(1, 30, 45)
    rng = np.random.default_rng(101)
    narrow = np.arange(len(table)) < 30
    table["rate_hz"] = np.where(narrow, rng.uniform(8, 20, len(table)), rng.uniform(0.5, 4, len(table)))
    table.loc[0, "lvr"] = np.nan
    for name in ["snr", "amplitude_median", "num_spikes", "rp_contamination", "depth_um", "pre_peak_ratio",
                 "pre_peak_width_ms"]:
        table[name] = rng.uniform(1, 2, len(table))
    table["footprint_decay_um"] = np.where(narrow, 20.0, 60.0)
    return table


def test_each_class_is_counted_by_session_in_the_order_given():
    """The by-class table counts a class's members by session over every session fitted, in the
    order given, whichever that is, zeros included."""
    table = outside_table()
    table.loc[:29, "session"] = "second"  # the narrow units all come from the second session
    labels = np.array([0] * 30 + [1] * 45)
    uncertain = np.zeros(75, dtype=bool)
    base = {"analysis": "two_feature", "fit": "PFC", "version": "main"}
    rows = class_outside.profile_rows(base, "PFC", table, labels, uncertain, ["first", "second"])
    assert [row["by_session"] for row in rows] == ["first 0; second 30", "first 45; second 0"]
    rows = class_outside.profile_rows(base, "PFC", table, labels, uncertain, ["second", "first"])
    assert [row["by_session"] for row in rows] == ["second 30; first 0", "second 0; first 45"]


def test_stated_numbers():
    """The numbers the rule states."""
    assert class_outside.AXON_LIKE_BELOW_UM == AXON_LIKE_BELOW_UM
    assert class_outside.MET_LEVEL == MET_LEVEL
    assert class_outside.DECAY_LEVEL == pytest.approx(1 / np.e)
    assert class_outside.DIRECTIONS == [("PFC", "rate_hz", "higher"), ("CA3", "rate_hz", "higher"), ("CA3", "lvr", "lower")]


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
    assert 0.05 < high - low < 0.35
    assert class_outside.auc_interval(first, second, 5) == (low, high)
    assert class_outside.auc_interval(first + 100, second, 5) == (1.0, 1.0)


def test_holm_adjusted():
    """The smallest p times the number of tests, the next times one fewer, never below the one
    before; a test that was not run counts with p = 1."""
    assert class_outside.holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert class_outside.holm_adjusted([0.01, np.nan, 0.04]) == pytest.approx([0.03, 1.0, 0.08])
    assert class_outside.holm_adjusted([0.5, 0.6, 0.7]) == pytest.approx([1.0, 1.0, 1.0])


def test_one_sided_p():
    """The p is small in the direction the values lie and large in the other."""
    high = np.arange(20.0) + 30
    low = np.arange(25.0)
    assert class_outside.one_sided_p(high, low, "higher") < 0.001
    assert class_outside.one_sided_p(high, low, "lower") > 0.999
    assert class_outside.one_sided_p(low, high, "lower") < 0.001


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


def test_within_class_trend():
    """Inside each class: 1 where the variable rises with trough-to-peak, -1 where it falls, NaN
    with fewer than three units that have a value."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    width = np.array([0.2, 0.25, 0.3, 0.35, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    values = np.array([1.0, 2.0, 3.0, 4.0, 9.0, 8.0, 7.0, 6.0, 1.0, np.nan, 2.0])
    trends = class_outside.within_class_trend(values, width, labels)
    assert trends[0][0] == pytest.approx(1.0)
    assert trends[1][0] == pytest.approx(-1.0)
    assert np.isnan(trends[2][0])
    assert np.isnan(trends[2][1])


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
    # the other column's small amplitude does not shorten the footprint
    assert upward > 20.0 and downward > 20.0


def test_mark_directions():
    """The three stated directions are Holm-adjusted together and marked; a row without a stated
    direction is left alone; a missing direction counts as a test."""
    def row(fit, variable, direction, p):
        return {"fit": fit, "variable": variable, "direction": direction, "p_one_sided": p, "p_holm": np.nan, "met": ""}
    rows = [
        row("PFC", "rate_hz", "higher in the narrowest class", 0.01),
        row("PFC", "lvr", "", np.nan),
        row("CA3", "rate_hz", "higher in the narrowest class", 0.04),
        row("CA3", "lvr", "lower in the narrowest class", 0.03),
    ]
    class_outside.mark_directions(rows)
    assert rows[0]["p_holm"] == pytest.approx(0.03)
    assert rows[0]["met"] == "met"
    assert rows[1]["met"] == ""
    assert np.isnan(rows[1]["p_holm"])
    assert rows[2]["p_holm"] == pytest.approx(0.06)
    assert rows[2]["met"] == "not met"
    assert rows[3]["p_holm"] == pytest.approx(0.06)
    alone = [row("PFC", "rate_hz", "higher in the narrowest class", 0.02)]
    class_outside.mark_directions(alone)
    assert alone[0]["p_holm"] == pytest.approx(0.06)  # 0.02 x 3: the two directions without a row count
    assert alone[0]["met"] == "not met"


def test_broadest_rows():
    """The broadest classes of the two named fits are compared in rate and LvR without a test; a
    fit with one class gives no rows."""
    first = pd.DataFrame({"rate_hz": [1.0, 2.0, 30.0, 40.0, 50.0], "lvr": [1.0, 1.0, 0.5, 0.6, 0.7]})
    second = pd.DataFrame({"rate_hz": [5.0, 6.0, 7.0, 8.0], "lvr": [1.0, 1.1, 1.2, 1.3]})
    classes_by_fit = {"CA3": (first, np.array([0, 0, 1, 1, 1])), "PFC": (second, np.array([0, 0, 1, 1]))}
    rows = class_outside.broadest_rows({"analysis": "two_feature", "version": "main"}, classes_by_fit, 0)
    assert len(rows) == 2
    assert rows[0]["fit"] == "CA3 against PFC"
    assert rows[0]["variable"] == "rate_hz"
    assert rows[0]["units_1"] == 3
    assert rows[0]["units_2"] == 2
    assert rows[0]["auc"] == 1.0  # 30, 40, 50 against 7, 8
    assert rows[1]["auc"] == 0.0  # LvR 0.5, 0.6, 0.7 against 1.2, 1.3
    assert "p" not in rows[0]
    # a broadest class without any LvR: its row keeps the units and holds no number
    no_lvr = second.copy()
    no_lvr.loc[2:, "lvr"] = np.nan
    classes_by_fit["PFC"] = (no_lvr, np.array([0, 0, 1, 1]))
    rows = class_outside.broadest_rows({"analysis": "two_feature", "version": "main"}, classes_by_fit, 0)
    assert rows[0]["auc"] == 1.0
    assert (rows[1]["units_1"], rows[1]["units_2"]) == (3, 0)
    for entry in ["median_1", "median_2", "auc", "auc_low", "auc_high"]:
        assert np.isnan(rows[1][entry])
    classes_by_fit["PFC"] = (second, np.array([0, 0, 0, 0]))
    assert class_outside.broadest_rows({"analysis": "two_feature", "version": "main"}, classes_by_fit, 0) == []


def test_outside_tables_on_two_groups():
    """On the made-up table the two-feature analysis has two classes in every version. The rate
    direction is met, no row is about a feature that formed the classes, features get an AUC and
    no test, and the narrow class holds the short footprints. The four-feature analysis has too
    few units to start and gives no rows. The narrow units come from one session and the broad
    from another, and every class's members are counted by session in the order the model lists
    the sessions, which is neither alphabetical nor the order of the table's rows, with a zero
    for a session that holds no unit of the fit."""
    table = outside_table()
    table.loc[30:, "session"] = "second"  # the broad units all come from the second session
    masks = versions(table)
    model = model_of(table, masks, {2: (0.05, 1.0), 4: (0.05, 1.0)})
    model["sessions"] = ["second", "third", "first"]  # not alphabetical; the third has no unit in the fit
    differences, profiles, main_classes = class_outside.outside_tables(
        table, masks, model, ["PFC"], ["PFC", classes.ALL_AREAS]
    )
    assert list(differences[0]) == class_outside.DIFFERENCE_COLUMNS
    assert list(profiles[0]) == class_outside.PROFILE_COLUMNS
    differences = pd.DataFrame(differences)
    profiles = pd.DataFrame(profiles)
    assert set(differences.analysis) == {"two_feature"}
    assert len(differences) == 6 * 11  # six versions; rate, LvR and the nine features not used
    used = classes.ANALYSES["two_feature"]
    assert not differences.variable.isin(used).any()
    main_rows = differences[differences.version == "main"].set_index("variable")
    rate = main_rows.loc["rate_hz"]
    assert rate["test"] == "Mann-Whitney"
    assert rate["auc"] == 1.0
    assert rate["units_1"] == 30
    assert rate["units_2"] == 45
    assert rate["direction"] == "higher in the narrowest class"
    assert rate["p_holm"] == pytest.approx(min(1.0, 3 * rate["p_one_sided"]))
    assert rate["met"] == "met"
    lvr = main_rows.loc["lvr"]
    assert lvr["units_1"] == 29  # one narrow unit has no LvR
    assert lvr["direction"] == ""
    assert lvr["met"] == ""
    assert 0.0 <= lvr["p"] <= 1.0
    features = differences[differences.kind == "feature not used by the analysis"]
    assert len(features) == 6 * 9
    assert (features.test == "").all()
    assert features.p.isna().all()
    assert features.auc.between(0, 1).all()
    assert main_rows.loc["half_width_ms"]["auc"] == 0.0  # every narrow unit's half-width is the smaller
    assert len(profiles) == 6 * 2
    main_profile = profiles[profiles.version == "main"].set_index("class")
    assert main_profile.loc[1]["units"] == 30
    assert main_profile.loc[2]["units"] == 45
    assert main_profile.loc[1]["axon_like_units"] == 30
    assert main_profile.loc[2]["axon_like_units"] == 0
    assert main_profile.loc[1]["median_footprint_um"] == 20.0
    assert main_profile.loc[1]["median_rate_hz"] > main_profile.loc[2]["median_rate_hz"]
    assert list(main_classes) == [("two_feature", "PFC")]
    assert list(main_profile.by_session) == ["second 0; third 0; first 30", "second 45; third 0; first 0"]
    for text in profiles.by_session:
        assert text.startswith("second ") and "; third 0; first " in text
