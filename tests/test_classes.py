"""Tests of the class fits on a made-up unit table with a narrow and a broad group."""

import json

import numpy as np
import pandas as pd
import pytest

import classes
from mixture import fit_mixture, hard_labels, sample_mixture
from report import versions
from sessions import REFERENCE_SESSION

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
UNCERTAIN_BELOW = 0.9
UNMATCHED_SHARE = 0.95

# Centres of the made-up narrow and broad groups, feature by feature
NARROW = {
    "trough_to_peak_ms": 0.25, "half_width_ms": 0.12, "peak_trough_ratio": 0.35, "recovery_slope": -2.2,
    "peak_decay_ms": 0.15, "falling_phase_ms": 0.07, "rising_phase_ms": 0.12, "fall_slope": -22.0,
    "rise_slope": 12.0,
}
BROAD = {
    "trough_to_peak_ms": 0.70, "half_width_ms": 0.25, "peak_trough_ratio": 0.25, "recovery_slope": -0.9,
    "peak_decay_ms": 0.35, "falling_phase_ms": 0.13, "rising_phase_ms": 0.30, "fall_slope": -11.0,
    "rise_slope": 5.0,
}


def made_up_table(seed, narrow_units, broad_units):
    """A unit table of one area ("PFC") of the reference session with a narrow and a broad group:
    each feature is its group's centre times 10 to a Gaussian of SD 0.05. Every unit is in the
    main and SNR-only versions; the first two thirds are in the strict version."""
    rng = np.random.default_rng(seed)
    units = narrow_units + broad_units
    table = pd.DataFrame({
        "session": REFERENCE_SESSION, "probe": "PFC", "unit_id": np.arange(units),
        "phy_cluster_id": np.arange(units) + 1000, "area": "PFC", "analysed": True,
        "main_analysis": True, "main_analysis_snr_only": True,
        "main_analysis_strict": np.arange(units) % 3 != 2,
        "rp_contamination_lower": 0.0, "near_wm_limit": False, "bombcell_non_somatic": False,
        "rate_hz": rng.uniform(0.5, 10, units), "lvr": rng.uniform(0.6, 1.5, units),
    })
    for name in NARROW:
        centres = np.array([NARROW[name]] * narrow_units + [BROAD[name]] * broad_units)
        table[name] = centres * 10 ** rng.normal(0, 0.05, units)
    return table


def model_of(table, masks, settings):
    """The model that classes.py would save for a made-up table, as read back from its file:
    every analysis that can be fitted in the area "PFC" under the adopted settings."""
    scaling = classes.fit_scaling(table, masks["main"])
    model = {"scaling": scaling, "fits": {}}
    for analysis in classes.ANALYSES:
        model["fits"][analysis] = {}
        inputs = classes.version_inputs(table, masks, analysis, "PFC", scaling, ["PFC", classes.ALL_AREAS])
        waiting = classes.waits_for_calibration(analysis, settings)
        rows, fitted = classes.fit_versions(analysis, "PFC", inputs, waiting)
        if "main" in fitted:
            model["fits"][analysis]["PFC"] = classes.saved_fit(analysis, fitted, None)
    return json.loads(json.dumps(model))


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


def test_scaling_gives_z_scores_on_the_reference_units():
    """On the units the scaling comes from, every feature of every analysis has mean 0 and SD 1."""
    table = made_up_table(0, 30, 45)
    scaling = classes.fit_scaling(table, table.main_analysis)
    for analysis in classes.ANALYSES:
        points = classes.to_points(table, analysis, scaling)
        assert points.shape == (75, len(classes.ANALYSES[analysis]))
        assert np.allclose(points.mean(axis=0), 0.0, atol=1e-9)
        assert np.allclose(points.std(axis=0), 1.0, atol=1e-9)


def test_scaling_needs_the_reference_session():
    """Without units of the reference session there is nothing to scale by."""
    table = made_up_table(0, 30, 45)
    table["session"] = "another session"
    with pytest.raises(ValueError):
        classes.fit_scaling(table, table.main_analysis)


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


def test_threshold_rank():
    """The rank is the smallest whole number at or above 0.95 x (units + 1): the 50th of 51 units,
    the 19th of 19, and none for 18."""
    assert classes.threshold_rank(51) == 50
    assert classes.threshold_rank(19) == 19
    assert classes.threshold_rank(18) is None
    assert classes.threshold_rank(100) == 96


def test_unmatched_rate_on_fresh_units():
    """A threshold from 200 units lets about 95% of fresh units of the same kind through, and it
    is not below the threshold scored in-sample by more than chance allows."""
    truth = two_group_numbers()
    points = sample_mixture(truth, 200, np.random.default_rng(2))
    numbers = fit_mixture(points, 2, 20, 0)
    result = classes.unmatched_threshold(points, numbers, 0)
    fresh = sample_mixture(truth, 20000, np.random.default_rng(3))
    unmatched = classes.assign(numbers, fresh, result["threshold"])["unmatched"]
    assert result["units"] == 200
    assert result["rank"] == 191
    assert 0.02 < unmatched.mean() < 0.09
    assert result["threshold"] > 0.9 * result["in_sample_threshold"]


def test_no_threshold_with_too_few_units():
    """With fewer than 19 units there is no 95% threshold, and no unit is called unmatched."""
    points = sample_mixture(two_group_numbers(), 18, np.random.default_rng(4))
    numbers = fit_mixture(points, 1, 20, 0)
    result = classes.unmatched_threshold(points, numbers, 0)
    assert result["threshold"] is None
    assert not classes.assign(numbers, points, result["threshold"])["unmatched"].any()


def test_assign():
    """Classes count from 1 in the mixture's order; probabilities sum to 1; the columns of classes
    the mixture does not have are empty; a unit between the classes is uncertain; a unit far from
    both is unmatched."""
    numbers = two_group_numbers()
    points = np.array([[0.0, 0.0], [6.0, 0.5], [3.0, 0.0], [20.0, 0.0]])
    assigned = classes.assign(numbers, points, 3.0)
    assert list(assigned["class"]) == [1, 2, 1, 2] or list(assigned["class"]) == [1, 2, 2, 2]
    assert np.allclose(assigned.probability_1 + assigned.probability_2, 1.0)
    assert assigned.probability_3.isna().all()
    assert assigned.distance_5.isna().all()
    assert assigned.distance_1[0] == pytest.approx(0.0)
    assert assigned.distance_2[3] == pytest.approx(14.0)
    assert list(assigned.uncertain) == [False, False, True, False]
    assert list(assigned.unmatched) == [False, False, False, True]
    assert assigned.probability_1[2] < UNCERTAIN_BELOW and assigned.probability_2[2] < UNCERTAIN_BELOW


def test_model_round_trip():
    """A mixture written to JSON and read back assigns the same classes and probabilities."""
    points = sample_mixture(two_group_numbers(), 100, np.random.default_rng(5))
    numbers = fit_mixture(points, 2, 20, 0)
    saved = json.loads(json.dumps(classes.plain(numbers)))
    before = classes.assign(numbers, points, 2.5)
    after = classes.assign(classes.from_plain(saved), points, 2.5)
    assert before.equals(after)


def test_version_counts():
    """The main version's eligible counts are reused for the "main without" versions, even with
    fewer units; the strict and SNR-only versions decide their own."""
    points = {
        "main": np.zeros((51, 2)), "strict check": np.zeros((34, 2)), "SNR-only check": np.zeros((51, 2)),
        "main without likely contaminated": np.zeros((50, 2)),
    }
    counts = classes.version_counts(points, 2)
    assert counts["main"] == [1, 2, 3]
    assert counts["main without likely contaminated"] == [1, 2, 3]
    assert counts["strict check"] == [1, 2]
    assert counts["SNR-only check"] == [1, 2, 3]


def test_fit_analysis_on_two_groups():
    """A narrow and a broad group of 30 and 45 units: the two-feature analysis finds two classes,
    numbered narrow first; the four-feature analysis has not started with 75 units (it needs 87);
    a unit without a feature is left out and counted."""
    table = made_up_table(1, 30, 45)
    table.loc[74, "peak_decay_ms"] = np.nan
    masks = versions(table)
    areas = ["PFC"]
    fits_listed = ["PFC", classes.ALL_AREAS]
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, fits_listed)
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    assert len(fitted) == 6
    main = fitted["main"]
    assert main["chosen"] == 2
    assert main["counts"] == [1, 2, 3, 4]  # 74 units: four classes need 69, five need 87
    assert len(main["units"]) == 74
    numbers = main["fits"][2]
    assigned = classes.assign(numbers, main["points"], None)
    truth = np.where(main["units"].unit_id < 30, 1, 2)
    assert (assigned["class"].to_numpy() == truth).mean() > 0.97
    main_rows = [row for row in rows if row["version"] == "main"]
    assert [row["classes"] for row in main_rows] == [1, 2, 3, 4]
    assert main_rows[0]["no_features"] == 1
    assert [row["chosen"] for row in main_rows] == [False, True, False, False]
    assert [row["chosen_by_icl"] for row in main_rows] == [False, True, False, False]
    assert main_rows[0]["dip"] == main_rows[3]["dip"]  # the dip test is of the version's units, not of a fit
    assert main_rows[0]["dip_p"] < 0.05  # two groups of trough-to-peak, far apart
    strict_rows = [row for row in rows if row["version"] == "strict check"]
    assert [row["classes"] for row in strict_rows] == [1, 2]  # 50 strict units: three classes need 51
    assert len({row["version"] for row in rows}) == 6
    assert fitted["strict check"]["counts"] == [1, 2]
    assert fitted["main without near white matter"]["counts"] == main["counts"]
    summary = classes.class_summary("two_feature", "PFC", main["units"], assigned)
    assert [row["class"] for row in summary] == [1, 2]
    assert summary[0]["trough_to_peak_max_ms"] < summary[1]["trough_to_peak_min_ms"]
    assert summary[0]["units"] + summary[1]["units"] == 74
    inputs = classes.version_inputs(table, masks, "four_feature", "PFC", scaling, fits_listed)
    rows, fitted = classes.fit_versions("four_feature", "PFC", inputs, False)
    assert fitted == {}
    assert {row["status"] for row in rows} == {"not yet estimable"}
    assert len(rows) == 6


def test_seeds_differ_between_fits():
    """Every analysis, fit and version has its own seed, 10,000 or more from any other."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    seeds = []
    for analysis in classes.ANALYSES:
        for fit in ["PFC", classes.ALL_AREAS]:
            inputs = classes.version_inputs(table, masks, analysis, fit, scaling, ["PFC", classes.ALL_AREAS])
            for version in inputs:
                seeds.append(inputs[version]["seed"])
    seeds.sort()
    assert len(seeds) == 4 * 2 * 6
    for i in range(1, len(seeds)):
        assert seeds[i] - seeds[i - 1] >= 10000


def test_too_many_units_without_a_feature():
    """More than 5% of an area's main units lacking a feature stops that analysis in that fit:
    6 of 75 lack peak decay, so the two-feature analysis is not fitted. The side check, which
    does not use peak decay, goes on; and 3 of 75 (4%) do not stop the analysis."""
    table = made_up_table(2, 30, 45)
    table.loc[0:5, "peak_decay_ms"] = np.nan
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    fits_listed = ["PFC", classes.ALL_AREAS]
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, fits_listed)
    assert classes.too_many_lack_a_feature(inputs)
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    assert fitted == {}
    assert {row["status"] for row in rows} == {"stopped: units lack a feature"}
    assert rows[0]["no_features"] == 6
    inputs = classes.version_inputs(table, masks, "width", "PFC", scaling, fits_listed)
    rows, fitted = classes.fit_versions("width", "PFC", inputs, False)
    assert "main" in fitted
    table = made_up_table(2, 30, 45)
    table.loc[0:2, "peak_decay_ms"] = np.nan
    inputs = classes.version_inputs(table, versions(table), "two_feature", "PFC", scaling, fits_listed)
    assert not classes.too_many_lack_a_feature(inputs)


def test_an_analysis_waits_for_its_calibration():
    """An analysis with statements is not fitted while no setting is adopted for its number of
    features: its rows say that it waits. The other analyses and the side check go on."""
    assert not classes.waits_for_calibration("two_feature", {2: (0.05, 1.0)})
    assert classes.waits_for_calibration("four_feature", {2: (0.05, 1.0)})
    assert classes.waits_for_calibration("nine_feature", {2: (0.05, 1.0), 4: (0.05, 0.9)})
    assert not classes.waits_for_calibration("width", {})
    table = made_up_table(2, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, True)
    assert fitted == {}
    assert [row["status"] for row in rows] == ["waiting: no calibration setting"] * 6
    # four features need 87 units for two classes: with 75 the analysis is not yet estimable, waiting or not
    inputs = classes.version_inputs(table, masks, "four_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    rows, fitted = classes.fit_versions("four_feature", "PFC", inputs, True)
    assert {row["status"] for row in rows} == {"not yet estimable"}


def test_stopped_comes_before_not_yet_estimable():
    """An analysis that lacks a feature in more than 5% of the fit's main units is stopped there,
    also when the units that are left are too few for two classes."""
    table = made_up_table(2, 15, 25)
    table.loc[0:9, "peak_decay_ms"] = np.nan  # 10 of 40: 30 units are left, and two classes need 33
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    assert not classes.has_started(inputs, "main")
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    assert {row["status"] for row in rows} == {"stopped: units lack a feature"}


def test_an_area_is_fitted_to_the_sessions_that_analyse_it():
    """A unit is in an area's fit, and in the fit of all areas, only if its own session analyses
    that area."""
    table = pd.DataFrame({
        "session": ["first", "first", "second", "second"],
        "area": ["PFC", "OFC", "PFC", "OFC"],
        "analysed": [True, False, True, True],  # only the second session analyses OFC
    })
    assert list(classes.in_fit(table, "PFC")) == [True, False, True, False]
    assert list(classes.in_fit(table, "OFC")) == [False, False, False, True]
    assert list(classes.in_fit(table, classes.ALL_AREAS)) == [True, False, True, True]


def test_fitted_versions_are_read_back_from_the_model():
    """The model's entry for a fit, written to JSON and read back, gives every fitted version's
    chosen number of classes and the same class for every unit. A model fitted to another number
    of units than the table holds, or to other features than the analysis has, stops the run."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    fits_listed = ["PFC", classes.ALL_AREAS]
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, fits_listed)
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    saved = json.loads(json.dumps(classes.saved_fit("two_feature", fitted, None)))
    assert saved["features"] == classes.ANALYSES["two_feature"]
    assert list(saved["other_versions"]) == [version for version in fitted if version != "main"]
    read_back = classes.load_fitted("two_feature", saved, inputs)
    assert list(read_back) == list(fitted)
    for version in fitted:
        assert read_back[version]["chosen"] == fitted[version]["chosen"]
        assert sorted(read_back[version]["fits"]) == sorted(fitted[version]["fits"])
        for class_count in fitted[version]["fits"]:
            before = hard_labels(fitted[version]["points"], fitted[version]["fits"][class_count])
            after = hard_labels(read_back[version]["points"], read_back[version]["fits"][class_count])
            assert (before == after).all()
    fewer = made_up_table(1, 30, 44)
    other_inputs = classes.version_inputs(fewer, versions(fewer), "two_feature", "PFC", scaling, fits_listed)
    with pytest.raises(SystemExit):
        classes.load_fitted("two_feature", saved, other_inputs)
    renamed = dict(saved)
    renamed["features"] = ["trough_to_peak_ms", "half_width_ms"]  # fitted when the analysis had another feature
    with pytest.raises(SystemExit):
        classes.load_fitted("two_feature", renamed, inputs)


def test_a_new_session_is_tested_before_it_is_pooled(tmp_path, monkeypatch):
    """A round of several sessions needs, for every session after the first, a replication table
    in which no fit failed and a chain table without a difference that makes it a different
    chain."""
    monkeypatch.setattr(classes, "OUTPUT_DIR", tmp_path)
    classes.require_tested(["first"])
    with pytest.raises(SystemExit):
        classes.require_tested(["first", "second"])
    table = tmp_path / "class_replication_second.csv"
    chain = tmp_path / "class_replication_chain_second.csv"
    table.write_text("analysis,verdict\ntwo_feature,replicated\nfour_feature,not tested: fewer than 10 main units\n", encoding="utf-8")
    chain.write_text("probe,fact,reference,new,blocking\nPFC,probe,NP1015,NP1016,False\n", encoding="utf-8")
    classes.require_tested(["first", "second"])
    with pytest.raises(SystemExit):
        classes.require_tested(["first", "second", "third"])
    table.write_text("analysis,verdict\n", encoding="utf-8")  # no fit to test: the session was tested
    chain.write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    classes.require_tested(["first", "second"])
    table.write_text("analysis,verdict\ntwo_feature,replicated\nfour_feature,error: ValueError('made up')\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        classes.require_tested(["first", "second"])
    table.write_text("analysis,verdict\ntwo_feature,replicated\n", encoding="utf-8")
    chain.write_text("probe,fact,reference,new,blocking\nPFC,HighpassFilterRecording freq_min,300,150,True\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        classes.require_tested(["first", "second"])


def test_a_version_with_fewer_units_than_classes_is_not_fitted():
    """A "main without" version takes the main version's eligible numbers of classes. Left with
    fewer units than the largest of them, it is not fitted; the other versions are."""
    table = made_up_table(1, 30, 45)
    table["near_wm_limit"] = True
    table.loc[0:1, "near_wm_limit"] = False  # two units are left in "main without near white matter"
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    assert len(inputs["main without near white matter"]["points"]) == 2
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    assert "main without near white matter" not in fitted
    assert "main" in fitted
    statuses = {row["version"]: row["status"] for row in rows}
    assert statuses["main without near white matter"] == "not yet estimable"
    assert statuses["main"] == "fitted"


def test_round_scaling_is_read_from_the_frozen_model(tmp_path, monkeypatch):
    """Before the reference session's round is frozen the scaling is fitted on its main units;
    afterwards it is read from the frozen model, whatever the table then holds."""
    table = made_up_table(0, 30, 45)
    masks = versions(table)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    fitted = classes.round_scaling(table, masks)
    assert fitted == classes.fit_scaling(table, masks["main"])
    (tmp_path / "models").mkdir()
    frozen = {"scaling": {"trough_to_peak_ms": {"mean": -0.3, "sd": 0.2}}}
    with open(tmp_path / "models" / f"class_model_{REFERENCE_SESSION}.json", "w", encoding="utf-8") as f:
        json.dump(frozen, f)
    assert classes.round_scaling(table, masks) == frozen["scaling"]


def test_width_boundary():
    """The side check's boundary lies between the two groups' trough-to-peak centres."""
    table = made_up_table(3, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "width", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    rows, fitted = classes.fit_versions("width", "PFC", inputs, False)
    main = fitted["main"]
    assert main["chosen"] == 2
    boundaries = classes.width_boundaries(main["fits"][2], scaling)
    assert len(boundaries) == 1
    assert 0.30 < boundaries[0] < 0.60
