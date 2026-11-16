"""Tests of the class fits on a made-up unit table with a narrow and a broad group."""

import json

import numpy as np
import pandas as pd
import pytest

import chain_check
import class_outside
import class_statements
import classes
import intermediate_check
import sessions
from load_data import PROJECT_DIR
from mixture import fit_mixture, hard_labels, log_likelihood, sample_mixture
from report import versions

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
    """A unit table of one area ("PFC") of a made-up session, "first", with a narrow and a broad
    group: each feature is its group's centre times 10 to a Gaussian of SD 0.05. Every unit is in
    the main and SNR-only versions; the first two thirds are in the strict version."""
    rng = np.random.default_rng(seed)
    units = narrow_units + broad_units
    table = pd.DataFrame({
        "session": "first", "probe": "PFC", "unit_id": np.arange(units),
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
    model = {"sessions": ["first"], "scaling": scaling, "fits": {}}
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


def test_scaling_gives_z_scores_on_the_units_it_comes_from():
    """On the units the scaling comes from, every feature of every analysis has mean 0 and SD 1."""
    table = made_up_table(0, 30, 45)
    scaling = classes.fit_scaling(table, table.main_analysis)
    for analysis in classes.ANALYSES:
        points = classes.to_points(table, analysis, scaling)
        assert points.shape == (75, len(classes.ANALYSES[analysis]))
        assert np.allclose(points.mean(axis=0), 0.0, atol=1e-9)
        assert np.allclose(points.std(axis=0), 1.0, atol=1e-9)


def test_the_scaling_is_taken_over_every_session_given():
    """The scaling is the mean and SD (divisor n) of each feature's log10 over the units given of
    every session together, here two sessions whose values differ, so that neither session's
    own constants are taken; a missing value is left out of its feature. Without units there is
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
    summary = classes.class_summary("two_feature", "PFC", main["units"], assigned, ["first"])
    assert [row["by_session"] for row in summary] == [f"first {row['units']}" for row in summary]
    assert [row["class"] for row in summary] == [1, 2]
    assert summary[0]["trough_to_peak_max_ms"] < summary[1]["trough_to_peak_min_ms"]
    assert summary[0]["units"] + summary[1]["units"] == 74
    inputs = classes.version_inputs(table, masks, "four_feature", "PFC", scaling, fits_listed)
    rows, fitted = classes.fit_versions("four_feature", "PFC", inputs, False)
    assert fitted == {}
    assert {row["status"] for row in rows} == {"not yet estimable"}
    assert len(rows) == 6


def test_the_summary_counts_each_class_by_session_in_the_order_given():
    """A class's members by session are counted over every session fitted, in the order given,
    zeros included."""
    table = made_up_table(1, 30, 45)
    table.loc[:29, "session"] = "second"  # the narrow units all come from the second session
    assigned = pd.DataFrame({"class": [1] * 30 + [2] * 45, "uncertain": False})
    summary = classes.class_summary("two_feature", "PFC", table, assigned, ["first", "second"])
    assert [row["by_session"] for row in summary] == ["first 0; second 30", "first 45; second 0"]
    summary = classes.class_summary("two_feature", "PFC", table, assigned, ["second", "first"])
    assert [row["by_session"] for row in summary] == ["second 30; first 0", "second 0; first 45"]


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


def test_a_session_is_fitted_only_with_the_chain_of_the_first(tmp_path, monkeypatch):
    """Every session given, other than the first session of the pool, needs a chain table against
    that first session with no blocking row. A fold's training sessions, which leave out some of
    the pool, are checked the same way; the first session alone needs none. A table made against
    another first session is not read."""
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "second", "third"])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    classes.require_same_chain(["first"])
    with pytest.raises(SystemExit):
        classes.require_same_chain(["first", "second"])
    header = "probe,fact,reference,new,blocking\n"
    (tmp_path / "class_chain_second_against_first.csv").write_text(header + "PFC,probe,NP1015,NP1016,False\n", encoding="utf-8")
    classes.require_same_chain(["first", "second"])
    classes.require_same_chain(["second"])  # a fold that leaves out the first session
    with pytest.raises(SystemExit):
        classes.require_same_chain(["first", "second", "third"])
    (tmp_path / "class_chain_third_against_second.csv").write_text(header, encoding="utf-8")
    with pytest.raises(SystemExit):
        classes.require_same_chain(["first", "third"])  # made against another first session
    (tmp_path / "class_chain_third_against_first.csv").write_text(header, encoding="utf-8")
    classes.require_same_chain(["first", "second", "third"])
    (tmp_path / "class_chain_third_against_first.csv").write_text(
        header + "PFC,HighpassFilterRecording freq_min,300,150,True\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        classes.require_same_chain(["first", "third"])


def test_nothing_is_written_under_a_frozen_name(tmp_path, monkeypatch):
    """A name whose model is frozen in models/ is refused; any other name is not."""
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    classes.refuse_frozen_name("pooled_first_to_second")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "class_model_first.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        classes.refuse_frozen_name("first")
    classes.refuse_frozen_name("pooled_first_to_second_without_second")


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


def test_a_fold_without_the_first_session_is_checked_against_it(tmp_path, monkeypatch):
    """Training sessions that leave out the first session of the pool are each still checked
    against that first session: without its table a session is refused, and a blocking table
    refuses it whatever sessions it comes with. A session that is listed but marked as a
    different chain is not in the pool and is refused, even when its table, written before it
    was marked, holds no blocking row."""
    made_up = {"first": {}, "second": {}, "third": {}, "fourth": {"different_chain": True}}
    monkeypatch.setattr(sessions, "SESSIONS", made_up)
    monkeypatch.setattr(classes, "SESSIONS", made_up)  # classes imports SESSIONS under its own name
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="no chain table"):
        classes.require_same_chain(["second"])
    header = "probe,fact,reference,new,blocking\n"
    (tmp_path / "class_chain_third_against_first.csv").write_text(header, encoding="utf-8")
    (tmp_path / "class_chain_second_against_first.csv").write_text(
        header + "PFC,HighpassFilterRecording freq_min,300,150,True\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="different chain"):
        classes.require_same_chain(["second", "third"])
    (tmp_path / "class_chain_fourth_against_first.csv").write_text(header, encoding="utf-8")
    with pytest.raises(SystemExit, match="not in the pool"):
        classes.require_same_chain(["first", "fourth"])


def freeze_made_up_model(tmp_path, monkeypatch, name):
    """Make classes.PROJECT_DIR a folder whose models/ holds a frozen model under `name`."""
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / f"class_model_{name}.json").write_text("{}", encoding="utf-8")


def test_the_class_scripts_refuse_a_frozen_name(tmp_path, monkeypatch):
    """classes.py, intermediate_check.py, class_statements.py and class_outside.py each stop before
    reading or writing anything when they are to write under the name of an analysis frozen in
    models/."""
    freeze_made_up_model(tmp_path, monkeypatch, "first")
    with pytest.raises(SystemExit, match="is frozen in models/"):
        classes.main(["first"], "first")
    with pytest.raises(SystemExit, match="is frozen in models/"):
        intermediate_check.main(["first"], "first")
    with pytest.raises(SystemExit, match="is frozen in models/"):
        class_statements.main(["first"], "first")
    with pytest.raises(SystemExit, match="is frozen in models/"):
        class_outside.main(["first"])


def stop_here(*arguments):
    """Stand in for the step after the guard under test."""
    raise SystemExit("the next step was reached")


def test_the_refusal_is_keyed_on_the_name_given(tmp_path, monkeypatch):
    """The class scripts that take a name check that name, not the name of their sessions: a fold
    whose training session alone has a frozen analysis goes on past the refusal."""
    freeze_made_up_model(tmp_path, monkeypatch, "first")
    fold = "pooled_first_to_second_without_second"
    monkeypatch.setattr(classes, "require_same_chain", stop_here)
    with pytest.raises(SystemExit, match="the next step was reached"):
        classes.main(["first"], fold)
    monkeypatch.setattr(classes, "load_model", stop_here)
    with pytest.raises(SystemExit, match="the next step was reached"):
        intermediate_check.main(["first"], fold)
    monkeypatch.setattr(class_statements, "adopted_settings", stop_here)
    with pytest.raises(SystemExit, match="the next step was reached"):
        class_statements.main(["first"], fold)


def model_without_fits():
    """A model file's content that holds no fit of any analysis."""
    fits = {}
    for analysis in classes.ANALYSES:
        fits[analysis] = {}
    return {"sessions": ["first"], "scaling": {}, "fits": fits}


def test_intermediate_check_main_reads_and_writes_under_the_name_given(tmp_path, monkeypatch):
    """intermediate_check.main reads the model written under the name it is given and writes its
    table under that name, never under the name of its sessions, whose outputs (a single
    session's, or a pool's) may be in outputs/."""
    fold = "pooled_first_to_second_without_second"
    names_read = []

    def read_model(name):
        names_read.append(name)
        return model_without_fits()

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(intermediate_check, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(classes, "load_model", read_model)
    monkeypatch.setattr(classes, "load_table", lambda sessions_listed: pd.DataFrame())
    monkeypatch.setattr(intermediate_check, "versions", lambda table: {})
    monkeypatch.setattr(classes, "analysed_areas", lambda sessions_listed: ["PFC"])
    monkeypatch.setattr(classes, "fit_names", lambda sessions_listed: ["PFC", classes.ALL_AREAS])
    intermediate_check.main(["first"], fold)
    assert names_read == [fold]
    written = sorted(path.name for path in outputs.iterdir())
    assert written == [f"class_intermediate_{fold}.csv"]


def test_class_statements_main_reads_and_writes_under_the_name_given(tmp_path, monkeypatch):
    """class_statements.main reads the model and the intermediate-class check written under the
    name it is given, and writes its three tables under that name, never under the name of its
    sessions."""
    fold = "pooled_first_to_second_without_second"
    names_read = []

    def read_model(name):
        names_read.append(("model", name))
        return model_without_fits()

    def read_check(name):
        names_read.append(("intermediate-class check", name))
        return {}

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # main sets it; the test leaves it as it was
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_statements, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(class_statements, "adopted_settings", lambda: ({}, None))
    monkeypatch.setattr(class_statements, "load_reliability", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "load_model", read_model)
    monkeypatch.setattr(classes, "load_table", lambda sessions_listed: pd.DataFrame())
    monkeypatch.setattr(class_statements, "versions", lambda table: {})
    monkeypatch.setattr(class_statements, "check_readings", read_check)
    monkeypatch.setattr(class_statements, "statement_groups", lambda *arguments: ([], {}, [], []))
    class_statements.main(["first"], fold)
    assert names_read == [("model", fold), ("intermediate-class check", fold)]
    written = sorted(path.name for path in outputs.iterdir())
    assert written == [f"class_agreement_{fold}.csv", f"class_statements_{fold}.csv", f"class_versions_{fold}.csv"]


def test_classes_main_needs_the_chain_tables(tmp_path, monkeypatch):
    """classes.main checks the chain of every session it is given before it fits anything, also
    of a fold's training sessions that leave out the first session of the pool."""
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "second", "third"])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(classes, "adopted_settings", stop_here)
    with pytest.raises(SystemExit, match="no chain table"):
        classes.main(["first", "second"], "pooled_first_to_second")
    (tmp_path / "class_chain_third_against_first.csv").write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no chain table"):
        classes.main(["second", "third"], "pooled_first_to_third_without_first")


def test_classes_main_writes_under_the_name_given(tmp_path, monkeypatch):
    """classes.main writes its fits table, unit table, summary and model under the name it is
    given and nothing under any other name, and the model records the sessions it was fitted to,
    not the pool, which holds one session more here, as for a fold. Its scaling is taken over
    the units fitted, not read from a model frozen under the session's name. The figures are
    not drawn; each figure function is given the same name."""
    table = made_up_table(3, 20, 30)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    decoy = {"sessions": ["first"], "scaling": {"trough_to_peak_ms": {"mean": 5.0, "sd": 9.0}}, "fits": {}}
    with open(tmp_path / "models" / "class_model_first.json", "w", encoding="utf-8") as f:
        json.dump(decoy, f)
    made_up = {"first": {"probes": {"PFC": ["PFC"]}}, "later": {"probes": {"PFC": ["PFC"]}}}
    monkeypatch.setattr(classes, "SESSIONS", made_up)
    monkeypatch.setattr(classes, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "later"])
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_table", lambda sessions_listed: table)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    names_drawn = []

    def draw(name, *arguments):
        names_drawn.append(name)

    monkeypatch.setattr(classes, "plot_map", draw)
    monkeypatch.setattr(classes, "plot_waveform_pca", draw)
    classes.main(["first"], "made_up_fold")
    written = sorted(path.name for path in outputs.iterdir())
    assert written == [
        "class_fits_made_up_fold.csv", "class_model_made_up_fold.json", "class_summary_made_up_fold.csv",
        "class_units_made_up_fold.csv",
    ]
    with open(outputs / "class_model_made_up_fold.json", encoding="utf-8") as f:
        model = json.load(f)
    assert model["sessions"] == ["first"]
    assert model["scaling"] == classes.fit_scaling(table, table.main_analysis & table.analysed)
    assert len(names_drawn) > 0
    for name in names_drawn:
        assert name == "made_up_fold"


def test_the_score_panel_says_lower_scores_are_better(tmp_path, monkeypatch):
    """The class map's panel of BIC and ICL has the number of classes on its x axis and says on its
    y axis, the axis of the scores, that a lower score is better. Would catch the label of x
    reading "number of classes (lower is better)", which reads as fewer classes being better."""
    table = made_up_table(3, 20, 30)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(classes, "SESSIONS", {"first": {"probes": {"PFC": ["PFC"]}}})
    monkeypatch.setattr(classes, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first"])
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_table", lambda sessions_listed: table)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    figures = []
    close = classes.plt.close
    monkeypatch.setattr(classes.plt, "close", lambda fig: figures.append(fig))  # keep each figure to read it
    classes.main(["first"], "made_up_pool")
    score_panels = []
    for fig in figures:
        for ax in fig.axes:
            if ax.get_visible() and ax.get_legend_handles_labels()[1] == ["BIC", "ICL"]:
                score_panels.append(ax)
    for fig in figures:
        close(fig)
    assert len(score_panels) > 0
    for ax in score_panels:
        assert ax.get_xlabel() == "number of classes"
        assert ax.get_ylabel() == "BIC and ICL (lower is better)"


def made_up_pool_table():
    """Two made-up sessions whose values differ, "later" and "first": every feature of "later" is
    drawn 1.6 times as large, and only "later" analyses OFC. Every fifth unit is in OFC, the next
    is an analysed unit outside the main analysis, and the next a main unit near the white-matter
    limit, so the PFC fit holds fewer units (15) than the scaling (18)."""
    first = made_up_table(3, 5, 8)
    later = made_up_table(4, 5, 8)
    later["session"] = "later"
    for name in NARROW:
        later[name] = later[name] * 1.6
    table = pd.concat([later, first], ignore_index=True)
    table.loc[table.index % 5 == 0, "area"] = "OFC"
    table.loc[(table.index % 5 == 0) & (table.session == "first"), "analysed"] = False
    table.loc[table.index % 5 == 1, "main_analysis"] = False
    table.loc[table.index % 5 == 2, "near_wm_limit"] = True
    return table


def stand_in_for_class_inputs(monkeypatch, tmp_path, table):
    """Point classes.main at a made-up table of the sessions "first" and "later", which SESSIONS
    lists in that order (only "later" analyses OFC), with a setting adopted for two features and
    the chain check, the waveform vectors and the figures stood in for. Returns the folder the
    outputs are written to."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    made_up = {"first": {"probes": {"PFC": ["PFC"]}}, "later": {"probes": {"PFC": ["PFC", "OFC"]}}}
    monkeypatch.setattr(classes, "SESSIONS", made_up)
    monkeypatch.setattr(classes, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_table", lambda sessions_listed: table)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    return outputs


def test_classes_main_takes_the_scaling_over_every_session_given(tmp_path, monkeypatch):
    """classes.main saves the scaling of the main units of the analysed areas of all the sessions
    it is given, scales every fit's points with it, names those sessions and counts each class's
    members by session in the order given, and saves no key beside the sessions, the scaling and
    the fits. The two made-up sessions of made_up_pool_table are given in an order that is
    neither alphabetical nor the order SESSIONS lists them in. Only the width side check is
    fitted: 18 units are too few for the two-feature analysis."""
    table = made_up_pool_table()
    outputs = stand_in_for_class_inputs(monkeypatch, tmp_path, table)
    classes.main(["later", "first"], "made_up_pool")
    with open(outputs / "class_model_made_up_pool.json", encoding="utf-8") as f:
        model = json.load(f)
    assert list(model["fits"]["width"]) == ["PFC", classes.ALL_AREAS]
    assert sorted(model) == ["fits", "scaling", "sessions"]
    assert model["sessions"] == ["later", "first"]
    summary = pd.read_csv(outputs / "class_summary_made_up_pool.csv")
    for text in summary.by_session:
        assert text.startswith("later ")  # each class's members by session, in the order given
    assert model["scaling"] == classes.fit_scaling(table, table.main_analysis & table.analysed)
    later_alone = classes.fit_scaling(table, table.main_analysis & table.analysed & (table.session == "later"))
    assert abs(model["scaling"]["trough_to_peak_ms"]["mean"] - later_alone["trough_to_peak_ms"]["mean"]) > 0.05
    # the saved PFC mixtures give the fits table's likelihoods on its units in the saved constants
    fits_table = pd.read_csv(outputs / "class_fits_made_up_pool.csv")
    pfc = table[table.main_analysis & table.analysed & (table.area == "PFC")]
    constants = model["scaling"]["trough_to_peak_ms"]
    logs = np.log10(pfc.trough_to_peak_ms.to_numpy())
    points = ((logs - constants["mean"]) / constants["sd"]).reshape(len(logs), 1)
    for count, numbers in model["fits"]["width"]["PFC"]["numbers"].items():
        row = fits_table[
            (fits_table.analysis == "width") & (fits_table.fit == "PFC") & (fits_table.version == "main")
            & (fits_table.classes == int(count))
        ]
        expected = row.log_likelihood.iloc[0]
        assert log_likelihood(points, classes.from_plain(numbers)) == pytest.approx(expected, abs=1e-9), count


def test_a_fit_without_units_of_a_session_counts_it_as_zero(tmp_path, monkeypatch):
    """classes.main counts each class's members by session over every session it is given, in the
    order given, also in a fit that holds no unit of one of them: in the OFC fit, which only
    "later" analyses, each class reads "later <its units>; first 0"."""
    first = made_up_table(3, 2, 3)
    later = made_up_table(4, 10, 15)
    later["session"] = "later"
    later["area"] = "OFC"
    table = pd.concat([later, first], ignore_index=True)
    outputs = stand_in_for_class_inputs(monkeypatch, tmp_path, table)
    classes.main(["later", "first"], "made_up_pool")
    summary = pd.read_csv(outputs / "class_summary_made_up_pool.csv")
    in_ofc = summary[summary.fit == "OFC"]
    assert len(in_ofc) > 0
    for row in in_ofc.itertuples():
        assert row.by_session == f"later {row.units}; first 0"


class FinishedTask:
    """A stand-in for the future that ProcessPoolExecutor.submit returns, of a task already run:
    its value, or the exception it raised."""

    def __init__(self, value, failure):
        self.value = value
        self.failure = failure

    def exception(self):
        """The exception the task raised, or None."""
        return self.failure

    def result(self):
        """The task's value; its exception, raised again, if it raised one."""
        if self.failure is not None:
            raise self.failure
        return self.value


class InProcessWorkers:
    """A stand-in for ProcessPoolExecutor that runs each task at once, in this process."""

    def __init__(self, max_workers):
        """Takes the number of processes asked for; none is started."""

    def submit(self, function, *arguments):
        """Run the task now, keeping an exception it raises for the caller, as a future does."""
        try:
            return FinishedTask(function(*arguments), None)
        except Exception as failure:
            return FinishedTask(None, failure)

    def shutdown(self, cancel_futures):
        """Nothing is left to stop."""
        return None


def test_a_fold_has_no_seed_of_its_own(tmp_path, monkeypatch):
    """A refitted fold is made with the seeds of a run of its training sessions alone (rule 14):
    classes.main writes the same tables and model for the same sessions under a fold's name as
    under their own name, and intermediate_check.main and class_statements.main give every fit
    and version they read the same seeds under both names. The two made-up sessions hold 50 main
    PFC units, so that the two-feature analysis is fitted beside the width side check; the
    intermediate-class check of each fit and the readings of each version are stood in for by
    recorders of those seeds."""
    first = made_up_table(3, 10, 15)
    later = made_up_table(4, 10, 15)
    later["session"] = "later"
    table = pd.concat([later, first], ignore_index=True)
    outputs = stand_in_for_class_inputs(monkeypatch, tmp_path, table)
    seeds = []

    def checking(analysis, fit, fitted, files, scaling):
        """A stand-in for intermediate_check.check_fit that records each version's seed."""
        for version in fitted:
            seeds.append(("intermediate check", analysis, fit, version, fitted[version]["seed"]))
        return []

    def reading(fitted_version, level, valley_limit, checked):
        """A stand-in for class_statements.read_version that records the version's seed."""
        seeds.append(("statements", fitted_version["seed"]))
        return {"reading_1": "two classes", "reading_2": "no third component shown"}

    monkeypatch.setattr(intermediate_check, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(intermediate_check, "claimed_classes", lambda version_fit: 3)  # every fit is checked
    monkeypatch.setattr(intermediate_check, "load_files", lambda units: None)
    monkeypatch.setattr(intermediate_check, "check_fit", checking)
    monkeypatch.setattr(class_statements, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(class_statements, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(class_statements, "load_reliability", lambda sessions_listed: None)
    monkeypatch.setattr(class_statements, "no_claim_reason", lambda *arguments: "")
    monkeypatch.setattr(class_statements, "detection_rates", lambda *arguments: {})
    monkeypatch.setattr(class_statements, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(class_statements, "read_version", reading)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # class_statements.main sets it; put back after the test
    seeds_by_name = {}
    for name in ["pooled_later_to_first", "pooled_later_to_third_without_third"]:
        seeds.clear()
        classes.main(["later", "first"], name)
        intermediate_check.main(["later", "first"], name)
        class_statements.main(["later", "first"], name)
        seeds_by_name[name] = list(seeds)
    for pattern in ["class_fits_{}.csv", "class_units_{}.csv", "class_summary_{}.csv", "class_model_{}.json"]:
        own = (outputs / pattern.format("pooled_later_to_first")).read_bytes()
        fold = (outputs / pattern.format("pooled_later_to_third_without_third")).read_bytes()
        assert own == fold, pattern
    with open(outputs / "class_model_pooled_later_to_first.json", encoding="utf-8") as f:
        model = json.load(f)
    assert "PFC" in model["fits"]["two_feature"]
    own = seeds_by_name["pooled_later_to_first"]
    kinds = set()
    for entry in own:
        kinds.add(entry[0])
    assert kinds == {"intermediate check", "statements"}
    assert own == seeds_by_name["pooled_later_to_third_without_third"]


def test_every_fitting_script_of_objective_1_uses_one_thread():
    """classes.py, intermediate_check.py, class_statements.py, replication.py, checks.py and
    class_calibration.py, the scripts of Objective 1 that fit mixtures in their own process or in
    processes they start, each limit their own process to one thread at the start of main, before
    anything is fitted. Would catch the limit left out of one of them, or set to another number."""
    for script in [
        "classes.py", "intermediate_check.py", "class_statements.py", "replication.py", "checks.py",
        "class_calibration.py",
    ]:
        text = (PROJECT_DIR / script).read_text(encoding="utf-8")
        main = text.split("\ndef main(")[1]
        after_docstring = main.split('"""')[2]
        assert after_docstring.startswith("\n    threadpool_limits(1)"), script


def test_every_script_that_starts_processes_gives_them_one_thread():
    """class_calibration.py, class_statements.py and replication.py, the scripts of Objective 1
    that start processes, set OMP_NUM_THREADS to 1 in the function that starts them, before they
    start: a process reads the variable when it starts, and threadpool_limits(1) reaches only its
    own process. Would catch the line left out of one of them, set to another number, or moved
    below the start of the processes."""
    for script in ["class_calibration.py", "class_statements.py", "replication.py"]:
        text = (PROJECT_DIR / script).read_text(encoding="utf-8")
        function = text.split("ProcessPoolExecutor(max_workers=")[0].split("\ndef ")[-1]
        assert '\n    os.environ["OMP_NUM_THREADS"] = "1"' in function, script
