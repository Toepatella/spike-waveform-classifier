"""Tests of the class fits on a made-up unit table with a narrow and a broad group."""


import numpy as np
import pandas as pd
import pytest

import class_rules
import classes
import mixture
from mixture import hard_labels, sample_mixture
from report import versions
from tests.made_up import made_up_adopted, made_up_table

# The rule's number, written out here rather than imported
UNCERTAIN_BELOW = 0.9


def quick_fits(monkeypatch):
    """Fewer starts, simulated data sets and subsets: the same computations, sooner."""
    monkeypatch.setattr(classes, "TEST_REPEATS", 19)
    monkeypatch.setattr(classes, "SUBSETS", 5)
    monkeypatch.setattr(classes, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "TEST_STARTS", 1)
    monkeypatch.setattr(mixture, "TEST_STARTS", 1)


def two_group_numbers():
    """Two round classes of SD 1 in two dimensions, 6 SD apart, weights 0.4 and 0.6."""
    return {
        "weights": np.array([0.4, 0.6]),
        "means": np.array([[0.0, 0.0], [6.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2)]),
    }


def test_log_features():
    """Downward slopes are logged by their size; a zero, a wrong sign or a missing value is NaN."""
    table = pd.DataFrame({
        "trough_to_peak_ms": [0.1, 1.0, 0.0, np.nan],
        "recovery_slope": [-10.0, -1.0, 2.0, -0.1],
    })
    logs = classes.log_features(table, ["trough_to_peak_ms", "recovery_slope"])
    assert logs.trough_to_peak_ms[0] == pytest.approx(-1.0)
    assert logs.trough_to_peak_ms[1] == pytest.approx(0.0)
    assert np.isnan(logs.trough_to_peak_ms[2])
    assert np.isnan(logs.trough_to_peak_ms[3])
    assert logs.recovery_slope[0] == pytest.approx(1.0)
    assert np.isnan(logs.recovery_slope[2])  # an upward value where the feature is a downward slope


def test_the_scaling_is_taken_over_every_session_given():
    """The scaling is the mean and SD (divisor n) of each feature's log10 over the units given of
    every session together, a missing value left out of its feature. Without units there is
    nothing to scale by."""
    first = made_up_table(0, 30, 45)
    second = made_up_table(1, 30, 45)
    second["session"] = "second"
    second["trough_to_peak_ms"] = second["trough_to_peak_ms"] * 2
    table = pd.concat([first, second], ignore_index=True)
    table.loc[3, "peak_decay_ms"] = np.nan
    scaling = classes.fit_scaling(table, table.main_analysis)
    widths = np.log10(table["trough_to_peak_ms"].to_numpy())
    assert scaling["trough_to_peak_ms"]["mean"] == pytest.approx(widths.mean(), abs=1e-12)
    assert scaling["trough_to_peak_ms"]["sd"] == pytest.approx(widths.std(), abs=1e-12)
    decays = np.log10(table["peak_decay_ms"].to_numpy())
    assert scaling["peak_decay_ms"]["mean"] == pytest.approx(np.nanmean(decays), abs=1e-12)
    alone = classes.fit_scaling(first, first.main_analysis)
    assert abs(scaling["trough_to_peak_ms"]["mean"] - alone["trough_to_peak_ms"]["mean"]) > 0.1
    with pytest.raises(ValueError):
        classes.fit_scaling(table, table.session == "third")


def test_number_by_width():
    """Classes are put in order of their members' mean trough-to-peak, whatever order the fit
    returned them in."""
    points = sample_mixture(two_group_numbers(), 200, np.random.default_rng(1))
    width_ms = np.where(points[:, 0] < 3.0, 0.9, 0.2)  # the class around 0 is the broad one here
    numbers = classes.number_by_width(two_group_numbers(), points, width_ms)
    assert numbers["means"][0][0] == 6.0
    assert numbers["weights"][0] == 0.6
    labels = hard_labels(points, numbers)
    assert np.mean(width_ms[labels == 0]) < np.mean(width_ms[labels == 1])


def test_assign():
    """Classes count from 1 in the mixture's order; the probability is that of the class given; a
    unit between the classes is uncertain."""
    points = np.array([[0.0, 0.0], [6.0, 0.5], [3.0, 0.0]])
    assigned = classes.assign(two_group_numbers(), points)
    assert list(assigned["class"]) == [1, 2, 2]  # the point between them goes to the heavier class
    assert assigned.probability[0] > 0.99
    assert assigned.probability[2] == pytest.approx(0.6)
    assert assigned.probability[2] < UNCERTAIN_BELOW
    assert list(assigned.uncertain) == [False, False, True]


def test_a_narrow_and_a_broad_group_read_as_two_classes(monkeypatch):
    """A narrow and a broad group of 30 and 45 units: the two-feature analysis finds two classes,
    numbered narrow first; a unit without a feature is left out and counted; the strict version
    has its own eligible numbers of classes; four features need 87 units."""
    quick_fits(monkeypatch)
    table = made_up_table(1, 30, 45)
    table.loc[74, "peak_decay_ms"] = np.nan
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    entry = classes.version_input(table, masks, "two_feature", "PFC", "main", scaling, ["PFC"])
    assert entry["counts"] == [1, 2, 3, 4]  # 74 units: four classes need 69, five need 87
    assert len(entry["units"]) == 74
    assert entry["no_features"] == 1
    width_ms = entry["units"].trough_to_peak_ms.to_numpy()
    reading, rows, fits = classes.fit_and_read(entry["points"], width_ms, entry["counts"], entry["seed"], 0.05, 1.0)
    assert reading["bic_classes"] == 2
    assert reading["reading_1"] == "two classes"
    assert [row["classes"] for row in rows] == [1, 2, 3, 4]
    assert [row["chosen"] for row in rows] == [False, True, False, False]
    assert [row["chosen_by_icl"] for row in rows] == [False, True, False, False]
    assigned = classes.assign(fits[2], entry["points"])
    truth = np.where(entry["units"].unit_id < 30, 1, 2)
    assert (assigned["class"].to_numpy() == truth).mean() > 0.97
    summary = classes.class_summary("two_feature", "PFC", entry["units"], assigned, ["first"])
    assert [row["by_session"] for row in summary] == [f"first {row['units']}" for row in summary]
    assert [row["class"] for row in summary] == [1, 2]
    assert summary[0]["trough_to_peak_max_ms"] < summary[1]["trough_to_peak_min_ms"]
    assert summary[0]["units"] + summary[1]["units"] == 74
    strict = classes.version_input(table, masks, "two_feature", "PFC", "strict check", scaling, ["PFC"])
    assert strict["counts"] == [1, 2]  # 50 strict units (one lacks a feature): three classes need 51
    four = classes.version_input(table, masks, "four_feature", "PFC", "main", scaling, ["PFC"])
    assert 2 not in four["counts"]


def test_the_dip_test_of_each_area():
    """The dip test of an area takes its main units of the sessions that analyse it, those without
    a trough-to-peak left out; an area with too few units is not tested."""
    table = made_up_table(1, 30, 45)
    table.loc[0, "trough_to_peak_ms"] = np.nan
    table.loc[1, "main_analysis"] = False
    table.loc[2, "analysed"] = False
    table.loc[3:5, "area"] = "OFC"
    rows = classes.dip_rows(table, versions(table), ["PFC", "OFC"])
    assert [(row["area"], row["units"]) for row in rows] == [("PFC", 69), ("OFC", 3)]
    widths = table.trough_to_peak_ms[6:].to_numpy()
    assert (rows[0]["dip"], rows[0]["dip_p"]) == mixture.dip_test(widths)
    assert rows[0]["dip_p"] < 0.05  # two groups of trough-to-peak, far apart
    assert np.isnan(rows[1]["dip_p"])  # three units


def test_a_version_without_two_classes_eligible_reads_not_testable():
    """Its row names the version and its units, reads "not testable" twice and holds no number."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    entry = classes.version_input(table, masks, "four_feature", "PFC", "main", scaling, ["PFC"])
    row = classes.reading_row(entry, None, 0.05, 1.0, made_up_adopted())
    assert (row["reading_1"], row["reading_2"], row["failed_condition"]) == ("not testable", "not testable", "")
    assert row["units"] == 75
    assert row["two_eligible"] is False
    assert "bic_classes" not in row
    assert set(row) <= set(classes.READING_COLUMNS)


def test_an_area_holds_the_units_of_the_sessions_that_analyse_it():
    """A unit is in an area only if its own session analyses that area."""
    table = pd.DataFrame({
        "session": ["first", "first", "second", "second"],
        "area": ["PFC", "OFC", "PFC", "OFC"],
        "analysed": [True, False, True, True],  # only the second session analyses OFC
    })
    assert list(classes.in_area(table, "PFC")) == [True, False, True, False]
    assert list(classes.in_area(table, "OFC")) == [False, False, False, True]


def test_detection_rates():
    """Rates come from the size nearest to the fit's among those the calibration runs that truth
    at, for its number of features; a truth whose cell at that size has not been run, or has not
    finished its repeats, gives NaN, whatever its other sizes have."""
    adopted = pd.DataFrame({
        "dimensions": [2, 2, 2, 2, 4],
        "truth": ["two_classes", "two_classes", "third_20_at_4", "third_20_at_4", "two_classes"],
        "units": [51, 100, 51, 100, 100],
        "two_classes": [75, 70, 0, 0, 10],
        "more_than_two": [0, 0, 12, 3, 0],
        "repeats_done": [300, 100, 100, 40, 100],
        "repeats_planned": [300, 100, 100, 100, 100],
    })
    rates = classes.detection_rates(adopted, 2, 60)
    assert rates["detect_two_at_4_sd"] == pytest.approx(0.25)
    assert rates["detect_20_percent_third_at_4_sd"] == pytest.approx(0.12)
    assert classes.detection_rates(adopted, 2, 90)["detect_two_at_4_sd"] == pytest.approx(0.70)
    # at 90 units the nearest size is 100, where the third-class truth has done 40 of its 100 repeats
    assert np.isnan(classes.detection_rates(adopted, 2, 90)["detect_20_percent_third_at_4_sd"])
    assert np.isnan(classes.detection_rates(adopted, 4, 60)["detect_20_percent_third_at_4_sd"])  # never run
    assert classes.detection_rates(adopted, 4, 90)["detect_two_at_4_sd"] == pytest.approx(0.10)
