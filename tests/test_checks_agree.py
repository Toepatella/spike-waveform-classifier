"""The independent recounts in checks.py against the code they check, on made-up inputs. Each
pair was written separately from the same rule, so where the two disagree one of them is wrong."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import chain_check
import checks
import class_calibration
import freeze
import class_outside
import class_rules
import class_statements
import classes
import intermediate_check
import mixture
import replication
from report import versions
from tests import test_replication
from tests.test_classes import BROAD, NARROW, InProcessWorkers, made_up_table


def test_readings_agree_with_the_rule_code():
    """checks.expected_readings and class_rules.statement give the same two readings and the same
    failed condition for every combination of numbers, setting and intermediate-class reading."""
    compared = 0
    for two_eligible in [True, False]:
        for three_eligible in [True, False]:
            for bic_classes in [1, 2, 3, 4]:
                for icl_classes in [1, 2, 3, 4]:
                    for p_one_two in [0.01, 0.05, 0.2, np.nan]:
                        for p_two_three in [0.01, 0.03, 0.2, np.nan]:
                            for valley in [0.5, 0.85, 1.0, np.nan]:
                                for share, overlap in [(0.9, 0.9), (0.8, 0.75), (0.5, 0.9), (0.9, 0.5), (np.nan, np.nan)]:
                                    numbers = {
                                        "two_eligible": two_eligible, "three_eligible": three_eligible,
                                        "bic_classes": bic_classes, "icl_classes": icl_classes,
                                        "p_one_two": p_one_two, "p_two_three": p_two_three,
                                        "two_valley": valley, "two_share": share, "two_overlap": overlap,
                                        "many_valley": valley, "many_share": share, "many_overlap": overlap,
                                    }
                                    row = SimpleNamespace(**numbers)
                                    for level, valley_limit in [(0.05, 1.0), (0.05, 0.9), (0.02, 0.8)]:
                                        for check in ["", "pending", "passes", "unstable", "possibly contaminated"]:
                                            by_rule = class_rules.statement(numbers, level, valley_limit, check)
                                            by_check = checks.expected_readings(row, level, valley_limit, check)
                                            assert by_check == (
                                                by_rule["reading_1"], by_rule["reading_2"], by_rule["failed_condition"]
                                            ), (numbers, level, valley_limit, check)
                                            compared += 1
    assert compared == 2 * 2 * 4 * 4 * 4 * 4 * 4 * 5 * 3 * 5


def test_holm_agrees():
    """The two Holm corrections agree on random p-values with ties and with tests that were not
    run."""
    rng = np.random.default_rng(0)
    for trial in range(3000):
        p_values = [float(p) for p in np.round(rng.random(3) ** 3, 2)]  # many small and tied values
        missing = rng.random(3) < 0.2
        for place in range(3):
            if missing[place]:
                p_values[place] = np.nan
        by_code = class_outside.holm_adjusted(p_values)
        by_check = checks.holm_three([None if np.isnan(p) else p for p in p_values])
        for place in range(3):
            if not missing[place]:
                assert abs(by_code[place] - by_check[place]) <= 1e-12, p_values


def test_auc_agrees():
    """The AUC from ranks equals the share of pairs won, counted pair by pair, with ties."""
    rng = np.random.default_rng(1)
    for trial in range(200):
        first = np.round(rng.normal(0.3, 1.0, rng.integers(3, 40)), 1)
        second = np.round(rng.normal(0.0, 1.0, rng.integers(3, 40)), 1)
        assert abs(class_outside.auc(first, second) - checks.pair_share(first, second)) <= 1e-12


def test_footprint_agrees():
    """The two footprint decay lengths agree on random footprints over two columns of sites, with
    channels that are not stored and footprints that never fall to 1/e."""
    rng = np.random.default_rng(2)
    locations = np.array([[0.0, 20.0 * i] for i in range(12)] + [[32.0, 20.0 * i] for i in range(12)])
    missing = 0
    for trial in range(300):
        channel = int(rng.integers(0, 24))
        distance = np.abs(locations[:, 1] - locations[channel, 1]) + np.abs(locations[:, 0] - locations[channel, 0])
        amplitudes = 100 * np.exp(-distance / rng.uniform(10, 200)) * rng.uniform(0.7, 1.0, 24)
        amplitudes[channel] = 100.0
        template = np.array([np.zeros(24), amplitudes])
        stored = [site for site in range(24) if site == channel or rng.random() < 0.8]
        by_code = class_outside.footprint_decay_um(template, stored, locations, channel)
        by_check = checks.decay_length_recount(template, stored, locations, channel)
        if np.isnan(by_code):
            missing += 1
            assert np.isnan(by_check)
        else:
            assert abs(by_code - by_check) <= 1e-9
    assert 0 < missing < 300  # both kinds of footprint occurred


def test_mixture_formulas_agree():
    """Probabilities, distances and the log-likelihood from the checks' own formulas equal those of
    mixture.py, for fitted mixtures of two and three classes in two and four features."""
    rng = np.random.default_rng(3)
    for features, classes in [(2, 2), (2, 3), (4, 2), (4, 3)]:
        points = rng.normal(0.0, 1.0, size=(150, features))
        points[:60, 0] += 4.0
        points[100:, 1] -= 3.0
        fit = mixture.fit_mixture(points, classes, 5, 0)
        probabilities, distances, log_density = checks.mixture_probabilities(points, fit)
        assert np.allclose(probabilities, mixture.responsibilities(points, fit), rtol=0, atol=1e-10)
        assert np.allclose(distances, mixture.class_distances(points, fit), rtol=0, atol=1e-10)
        assert abs(log_density.sum() - mixture.log_likelihood(points, fit)) <= 1e-8
        assert abs(log_density.sum() - fit["log_likelihood"]) <= 1e-8


def test_parameters_and_eligible_counts_agree():
    """Free parameters and eligible numbers of classes are counted alike."""
    for features in range(1, 10):
        for classes in range(1, 6):
            assert checks.free_parameters(classes, features) == mixture.parameter_count(classes, features)
        for units in range(0, 1200, 7):
            assert checks.eligible_counts(units, features) == mixture.eligible_class_counts(units, features)


def test_extra_class_names_agree():
    """The classes between the narrowest and the broadest get the same names from both."""
    rng = np.random.default_rng(4)
    for trial in range(300):
        classes = int(rng.integers(3, 6))
        centres = np.sort(rng.uniform(0.15, 0.9, classes))
        labels = np.repeat(np.arange(classes), 6)
        width = centres[labels] + rng.normal(0, 0.005, len(labels))
        by_code = class_statements.extra_class_names(width, labels)
        by_check = checks.extra_class_names(width, labels + 1)
        assert by_code == by_check


def plain_numbers(fit):
    """A fitted mixture as the model file holds it: nested lists."""
    return json.loads(json.dumps(classes.plain(fit)))


def test_marks_are_read_strictly():
    """A cell is a set mark only if it holds True; an empty cell, a number or other text is no
    mark at all."""
    assert checks.mark(True) is True
    assert checks.mark(np.True_) is True
    assert checks.mark("True") is True
    assert checks.mark(False) is False
    assert checks.mark(np.False_) is False
    assert checks.mark("False") is False
    for other in [np.nan, None, "", 1, 1.0, 0, "yes", "true"]:
        assert checks.mark(other) is None
    assert checks.marks(pd.Series([True, np.nan, False], dtype=object)) == [True, None, False]


def test_the_rule_numbers_agree():
    """The checks' own copies of the rules' numbers equal the numbers the scripts use."""
    assert checks.TEST_DATA_SETS == class_statements.TEST_REPEATS == 999
    assert checks.STABILITY_SUBSETS == class_statements.SUBSETS == 200
    assert checks.RIDGELINE_POINTS == mixture.RIDGELINE_POINTS
    assert (checks.MODEL_STARTS, checks.ADDED_VARIANCE) == (mixture.N_INIT, mixture.REG_COVAR)
    assert (checks.FIT_TOLERANCE, checks.MAX_ITERATIONS) == (mixture.TOLERANCE, mixture.MAX_ITERATIONS)
    assert checks.FOLDS == classes.FOLDS
    assert checks.MIN_GATED_UNITS == class_statements.MIN_GATED_UNITS
    assert checks.SETTINGS == class_calibration.SETTINGS
    assert checks.SETTINGS[0] == (class_rules.LOOSEST_LEVEL, class_rules.LOOSEST_VALLEY)
    assert checks.DETECTION_TRUTHS == class_statements.DETECTION_COLUMNS
    assert checks.OWN_RESAMPLES >= 10 * class_outside.BOOTSTRAP_RESAMPLES


def test_valleys_agree():
    """The valley ratio of a pair of classes, and the largest over every pair, equal those of the
    rule code: for fitted mixtures of two to four classes in two and four features, and for
    classes that overlap, that are far apart, and that differ in weight and spread."""
    rng = np.random.default_rng(5)
    compared = 0
    for features, class_count in [(2, 2), (2, 3), (2, 4), (4, 2), (4, 3)]:
        points = rng.normal(0.0, 1.0, size=(240, features))
        points[:80, 0] += 3.5
        points[160:, 1] -= 3.0
        fit = mixture.fit_mixture(points, class_count, 5, 0)
        saved = plain_numbers(fit)
        for first in range(class_count):
            for second in range(first + 1, class_count):
                by_code = mixture.ridgeline_valley(fit, first, second)
                assert abs(checks.valley_between(saved, first, second) - by_code) <= 1e-9
                compared += 1
        assert abs(checks.largest_valley(saved) - class_rules.largest_valley_ratio(fit)) <= 1e-9
    made_up_pairs = [(0.5, 0.5, 1.0), (1.9, 0.5, 1.0), (2.1, 0.5, 1.0), (4.0, 0.35, 1.0), (6.0, 0.1, 2.5), (3.0, 0.9, 0.3)]
    for distance, weight, spread in made_up_pairs:
        made_up = {
            "weights": np.array([weight, 1 - weight]),
            "means": np.array([[0.0, 0.0], [distance, 0.4]]),
            "covariances": np.array([np.eye(2), [[spread ** 2, 0.2 * spread], [0.2 * spread, 1.0]]]),
        }
        by_code = mixture.ridgeline_valley(made_up, 0, 1)
        assert abs(checks.valley_between(plain_numbers(made_up), 0, 1) - by_code) <= 1e-9
        compared += 1
    assert checks.valley_between(plain_numbers(made_up), 0, 1) < 1.0  # 3 SD apart with a narrow class: a valley
    assert compared == 1 + 3 + 6 + 1 + 3 + 6


def test_the_unmatched_threshold_agrees():
    """The threshold found again by fitting the ten folds equals that of classes.py, for models of
    one, two and three classes; with too few units for a threshold there is nothing to recount."""
    rng = np.random.default_rng(6)
    for class_count, units in [(1, 45), (2, 70), (3, 90)]:
        points = rng.normal(0.0, 1.0, size=(units, 2))
        points[: units // 3, 0] += 5.0
        if class_count == 3:
            points[-(units // 3):, 1] += 5.0
        numbers = mixture.fit_mixture(points, class_count, 20, 3)
        by_code = classes.unmatched_threshold(points, numbers, 77)
        assert by_code["seed"] == 77
        by_check = checks.threshold_recount(points, class_count, by_code["seed"], by_code["rank"])
        assert abs(by_check - by_code["threshold"]) <= 1e-8
    assert classes.unmatched_threshold(points[:18], numbers, 77)["threshold"] is None


def test_width_boundaries_agree():
    """The boundaries of a width mixture, found by halving, lie within half a step of the grid
    that classes.py scans: the same number of them, each within 0.0005 ms."""
    rng = np.random.default_rng(7)
    scaling = {"trough_to_peak_ms": {"mean": -0.35, "sd": 0.18}}
    for centres in [[-1.2, 1.0], [-1.5, 0.0, 1.4], [-1.0, -0.2, 0.3, 1.5]]:
        values = []
        for centre in centres:
            values.append(rng.normal(centre, 0.35, 60))
        points = np.concatenate(values).reshape(-1, 1)
        fit = mixture.fit_mixture(points, len(centres), 5, 1)
        by_code = classes.width_boundaries(fit, scaling)
        by_check = checks.boundaries_recount(plain_numbers(fit), scaling)
        assert len(by_check) == len(by_code) >= 1
        for one, other in zip(by_check, by_code):
            assert abs(one - other) <= 0.0005
    assert checks.written_boundaries("0.385; 0.512") == [0.385, 0.512]
    assert checks.written_boundaries(np.nan) == []


def made_up_round(tmp_path, monkeypatch):
    """Two made-up sessions written as unit, feature and firing tables: both analyse PFC, only
    the second analyses OFC, and neither analyses the white matter. Unit 1 of each session is a
    main unit without a lower bound of its contamination, and unit 3 a main unit near the
    white-matter limit. Every feature of the nine-feature analysis but trough-to-peak is drawn
    from a range 1.6 times as large in size in the second session (the two downward slopes more
    negative), and unit 2 of each session lacks its half-width. Every unit's LvR is 1. Returns
    the sessions."""
    made_up = {
        "first": {"probes": {"PFC": ["PFC"], "HPC": ["CA3"]}},
        "second": {"probes": {"PFC": ["PFC", "OFC"], "HPC": ["CA3"]}},
    }
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", made_up)
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    rng = np.random.default_rng(8)
    other_features = np.random.default_rng(9)  # no column drawn from rng depends on the draws of this one
    for session in made_up:
        probes = ["PFC"] * 12 + ["HPC"] * 8
        # the last three: units labelled PFC on the HPC probe, where no session analyses PFC
        areas = ["PFC"] * 6 + ["OFC"] * 4 + ["WM"] * 2 + ["CA3"] * 5 + ["PFC"] * 3
        count = len(probes)
        lower = rng.uniform(0.0, 0.4, count)
        lower[1] = np.nan
        units = pd.DataFrame({
            "session": session, "probe": probes, "unit_id": np.arange(count), "phy_cluster_id": np.arange(count) + 100,
            "area": areas, "main_analysis": rng.random(count) < 0.8, "main_analysis_strict": rng.random(count) < 0.5,
            "main_analysis_snr_only": rng.random(count) < 0.7, "rp_contamination_lower": lower,
            "near_wm_limit": rng.random(count) < 0.2,
        })
        units.loc[1, "main_analysis"] = True
        units.loc[3, "main_analysis"] = True
        units.loc[3, "near_wm_limit"] = True
        features = units[["session", "probe", "unit_id", "phy_cluster_id", "area"]].copy()
        features["bombcell_non_somatic"] = rng.random(count) < 0.2
        features["trough_to_peak_ms"] = rng.uniform(0.2, 0.9, count)
        larger = 1.0
        if session == "second":
            larger = 1.6
        features["half_width_ms"] = other_features.uniform(0.1, 0.4, count) * larger
        features["peak_trough_ratio"] = other_features.uniform(0.1, 1.0, count) * larger
        features["recovery_slope"] = -other_features.uniform(0.5, 5.0, count) * larger  # a downward slope
        features["peak_decay_ms"] = other_features.uniform(0.2, 2.0, count) * larger
        features["falling_phase_ms"] = other_features.uniform(0.05, 0.3, count) * larger
        features["rising_phase_ms"] = other_features.uniform(0.1, 0.6, count) * larger
        features["fall_slope"] = -other_features.uniform(1.0, 10.0, count) * larger  # a downward slope
        features["rise_slope"] = other_features.uniform(0.5, 5.0, count) * larger
        features.loc[2, "half_width_ms"] = np.nan
        firing = units[["session", "probe", "unit_id"]].copy()
        firing["rate_hz"] = rng.uniform(0.5, 20, count)
        firing["lvr"] = 1.0  # class_summary reads it
        units.to_csv(tmp_path / f"good_cells_{session}.csv", index=False)
        features.to_csv(tmp_path / f"features_{session}.csv", index=False)
        firing.to_csv(tmp_path / f"firing_{session}.csv", index=False)
    return list(made_up)


def test_the_scaling_agrees_over_two_sessions(tmp_path, monkeypatch):
    """The checks' recount of the scaling agrees with classes.fit_scaling over the main units of
    the analysed areas of two made-up sessions together, whose values differ, the missing values
    left out; neither is the first session's own scaling, and neither reads a model frozen under
    either session's name in models/."""
    sessions = made_up_round(tmp_path, monkeypatch)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    decoy = {}
    for feature in checks.ANALYSIS_FEATURES["nine_feature"]:
        decoy[feature] = {"mean": 5.0, "sd": 9.0}
    for session in sessions:
        with open(tmp_path / "models" / f"class_model_{session}.json", "w", encoding="utf-8") as f:
            json.dump({"sessions": [session], "scaling": decoy, "fits": {}}, f)
    table = classes.load_table(sessions)
    masks = versions(table)
    by_code = classes.fit_scaling(table, masks["main"] & table.analysed)
    units, features, firing, check_masks = checks.load_round(sessions)
    by_checks = checks.scaling_recount(units, features, check_masks)
    assert sorted(by_checks) == sorted(by_code) == sorted(checks.ANALYSIS_FEATURES["nine_feature"])
    for feature in by_code:
        assert by_checks[feature]["mean"] == pytest.approx(by_code[feature]["mean"], abs=1e-12), feature
        assert by_checks[feature]["sd"] == pytest.approx(by_code[feature]["sd"], abs=1e-12), feature
        assert by_code[feature]["mean"] != 5.0
    first_alone = classes.fit_scaling(table, masks["main"] & table.analysed & (table.session == "first"))
    assert abs(by_code["half_width_ms"]["mean"] - first_alone["half_width_ms"]["mean"]) > 0.05


def fit_made_up_round(monkeypatch, sessions, name):
    """Run classes.main on made-up sessions under `name`. The adopted setting stood in for is of
    nine features, which no made-up fit is large enough for, so only the width side check is
    fitted; the chain check, the waveform vectors and the figures are stood in for."""
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({9: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    classes.main(sessions, name)


def write_model(folder, name, model):
    """Write a model file under `name`, as classes.main writes it."""
    with open(folder / f"class_model_{name}.json", "w", encoding="utf-8") as f:
        json.dump(model, f, indent=1)


def test_the_model_check_recounts_the_scaling_and_the_sessions(tmp_path, monkeypatch):
    """checks.check_class_model passes the model that classes.main fits to two made-up sessions
    together, whose values differ, with main units outside the analysed areas, analysed units
    outside the main analysis and main units near the white-matter limit, while models frozen
    under either session's name and under the pool's name are in models/. It fails the same model
    naming the first session alone, the two sessions in the other order, or the two with a third
    between them (a list of the same name), or without its sessions; with the mean or the SD of
    any feature moved by 1e-11, or without the scaling of a feature that no fit uses; and the
    model that classes.main fits with the scaling of the first session's units alone."""
    sessions = made_up_round(tmp_path, monkeypatch)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "pool_sessions", lambda: sessions)
    (tmp_path / "models").mkdir()
    decoy = {}
    for feature in checks.ANALYSIS_FEATURES["nine_feature"]:
        decoy[feature] = {"mean": 5.0, "sd": 9.0}
    for session in sessions:
        write_model(tmp_path / "models", session, {"sessions": [session], "scaling": decoy, "fits": {}})
    write_model(tmp_path / "models", "pooled_first_to_second", {"sessions": sessions, "scaling": decoy, "fits": {}})
    fit_made_up_round(monkeypatch, sessions, "made_up_pool")
    with open(tmp_path / "class_model_made_up_pool.json", encoding="utf-8") as f:
        model = json.load(f)
    assert list(model["fits"]["width"]) == ["all_areas"]  # a fit whose mixtures the check recounts
    assert checks.check_class_model(sessions, "made_up_pool")
    for named in [["first"], ["second", "first"], ["first", "third", "second"]]:
        changed = json.loads(json.dumps(model))
        changed["sessions"] = named
        write_model(tmp_path, "made_up_pool", changed)
        assert not checks.check_class_model(sessions, "made_up_pool"), named
    changed = json.loads(json.dumps(model))
    del changed["sessions"]
    write_model(tmp_path, "made_up_pool", changed)
    assert not checks.check_class_model(sessions, "made_up_pool")
    # a move this small leaves the width fit's recounted numbers within their tolerances
    for feature in checks.ANALYSIS_FEATURES["nine_feature"]:
        for number in ["mean", "sd"]:
            changed = json.loads(json.dumps(model))
            changed["scaling"][feature][number] = changed["scaling"][feature][number] + 1e-11
            write_model(tmp_path, "made_up_pool", changed)
            assert not checks.check_class_model(sessions, "made_up_pool"), (feature, number)
    changed = json.loads(json.dumps(model))
    del changed["scaling"]["rise_slope"]
    write_model(tmp_path, "made_up_pool", changed)
    assert not checks.check_class_model(sessions, "made_up_pool")
    pooled = classes.fit_scaling
    monkeypatch.setattr(classes, "fit_scaling", lambda table, members: pooled(table, members & (table.session == "first")))
    fit_made_up_round(monkeypatch, sessions, "made_up_first_scaling")
    assert not checks.check_class_model(sessions, "made_up_first_scaling")


def test_the_model_check_fails_an_unmatched_seed_off_the_rule(tmp_path, monkeypatch):
    """checks.check_class_model passes the unmatched threshold of the model that classes.main fits
    to two made-up sessions, whose seed is the fit's seed plus 5000, and fails a seed moved by one
    or by the next fit's 100,000 even where the threshold saved is the one that seed gives (stood
    in for by a recount that returns the saved threshold): would catch a slip in the seeds of
    classes.py's unmatched thresholds, which the recount from the saved seed cannot see."""
    sessions = made_up_round(tmp_path, monkeypatch)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "pool_sessions", lambda: sessions)
    (tmp_path / "models").mkdir()
    fit_made_up_round(monkeypatch, sessions, "made_up_pool")
    with open(tmp_path / "class_model_made_up_pool.json", encoding="utf-8") as f:
        model = json.load(f)
    unmatched = model["fits"]["width"]["all_areas"]["unmatched"]
    assert unmatched["threshold"] is not None  # a threshold, and so a seed, that the check reads
    assert unmatched["seed"] == checks.main_fit_seed("width", "all_areas", sessions) + 5000
    monkeypatch.setattr(checks, "threshold_recount", lambda points, classes_count, seed, rank: unmatched["threshold"])
    assert checks.check_class_model(sessions, "made_up_pool")
    for moved in [1, 100_000]:
        changed = json.loads(json.dumps(model))
        changed["fits"]["width"]["all_areas"]["unmatched"]["seed"] = unmatched["seed"] + moved
        write_model(tmp_path, "made_up_pool", changed)
        assert not checks.check_class_model(sessions, "made_up_pool"), moved


def test_the_model_check_fails_a_scaling_that_no_unit_gives(tmp_path, monkeypatch, capsys):
    """checks.check_class_model fails the model that classes.main fits to two made-up sessions in
    which no unit has a rise slope, whose scaling of the rise slope is missing as its recount is,
    and the same model without that feature's scaling; in both, that scaling is the only
    problem."""
    sessions = made_up_round(tmp_path, monkeypatch)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for session in sessions:
        features = pd.read_csv(tmp_path / f"features_{session}.csv")
        features["rise_slope"] = np.nan
        features.to_csv(tmp_path / f"features_{session}.csv", index=False)
    fit_made_up_round(monkeypatch, sessions, "made_up_pool")
    with open(tmp_path / "class_model_made_up_pool.json", encoding="utf-8") as f:
        model = json.load(f)
    assert list(model["fits"]["width"]) == ["all_areas"]  # a fit whose mixtures the check recounts
    assert np.isnan(model["scaling"]["rise_slope"]["mean"])
    capsys.readouterr()
    assert not checks.check_class_model(sessions, "made_up_pool")
    assert "1 problems, first: scaling of rise_slope" in capsys.readouterr().out
    del model["scaling"]["rise_slope"]
    write_model(tmp_path, "made_up_pool", model)
    assert not checks.check_class_model(sessions, "made_up_pool")
    assert "1 problems, first: scaling of rise_slope" in capsys.readouterr().out


def test_the_model_check_compares_the_frozen_copies(tmp_path, monkeypatch):
    """checks.check_class_model passes an analysis of two made-up sessions frozen whole in models/
    under the name checked (its model, its statements and the two tables of its folds), with
    every SHA-256 in analysis_plan.md and the content of the outputs. It fails with the SHA-256 of
    the model, the statements or either table of the folds left out of analysis_plan.md, with the
    frozen model or the statements or a table of the folds of the outputs changed, without the
    statements or a table of the folds of the outputs, with any frozen file missing, and with
    only the tables of the folds frozen."""
    sessions = made_up_round(tmp_path, monkeypatch)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    fit_made_up_round(monkeypatch, sessions, "made_up_pool")
    statements = tmp_path / "class_statements_made_up_pool.csv"
    statements.write_text("analysis,fit\n", encoding="utf-8")  # the check reads it only as text
    (tmp_path / "models").mkdir()
    frozen_model = tmp_path / "models" / "class_model_made_up_pool.json"
    frozen_statements = tmp_path / "models" / "class_statements_made_up_pool.csv"
    frozen_model.write_bytes((tmp_path / "class_model_made_up_pool.json").read_bytes())
    frozen_statements.write_bytes(statements.read_bytes())
    model_line = checks.text_sha256(frozen_model)
    statements_line = checks.text_sha256(frozen_statements)
    table_lines = {}
    for file_name in ["class_replication_made_up_pool.csv", "class_replication_summary_made_up_pool.csv"]:
        (tmp_path / file_name).write_text(f"analysis,fit\n{file_name},PFC\n", encoding="utf-8")
        (tmp_path / "models" / file_name).write_bytes((tmp_path / file_name).read_bytes())
        table_lines[file_name] = checks.text_sha256(tmp_path / "models" / file_name)
    plan = tmp_path / "analysis_plan.md"

    def write_plan(lines):
        """analysis_plan.md with these lines."""
        plan.write_text("\n".join(lines) + "\n", encoding="utf-8")

    every_line = [model_line, statements_line] + list(table_lines.values())
    write_plan(every_line)
    assert checks.check_class_model(sessions, "made_up_pool")
    for left_out in every_line:
        kept = []
        for line in every_line:
            if line != left_out:
                kept.append(line)
        write_plan(kept)
        assert not checks.check_class_model(sessions, "made_up_pool"), left_out
    write_plan(every_line)
    statements.write_text("analysis,fit\nwidth,all_areas\n", encoding="utf-8")
    assert not checks.check_class_model(sessions, "made_up_pool")
    statements.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")
    statements.write_bytes(frozen_statements.read_bytes())
    with open(frozen_model, encoding="utf-8") as f:
        changed = json.load(f)
    changed["sessions"] = ["first"]
    write_model(tmp_path / "models", "made_up_pool", changed)
    write_plan([checks.text_sha256(frozen_model)] + every_line[1:])
    assert not checks.check_class_model(sessions, "made_up_pool")
    frozen_model.write_bytes((tmp_path / "class_model_made_up_pool.json").read_bytes())
    write_plan(every_line)
    assert checks.check_class_model(sessions, "made_up_pool")
    for file_name in table_lines:
        frozen_table = tmp_path / "models" / file_name
        written = (tmp_path / file_name).read_bytes()
        frozen_table.unlink()
        assert not checks.check_class_model(sessions, "made_up_pool"), file_name  # not frozen with the rest
        frozen_table.write_bytes(written)
        (tmp_path / file_name).write_text("analysis,fit\nwritten,again\n", encoding="utf-8")
        assert not checks.check_class_model(sessions, "made_up_pool"), file_name  # the table of the outputs changed
        (tmp_path / file_name).unlink()
        assert not checks.check_class_model(sessions, "made_up_pool"), file_name  # the table of the outputs missing
        (tmp_path / file_name).write_bytes(written)
    assert checks.check_class_model(sessions, "made_up_pool")
    frozen_statements.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")
    frozen_statements.write_bytes(statements.read_bytes())
    frozen_model.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")
    frozen_statements.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")  # only the tables of its folds frozen


def test_the_frozen_files_agree():
    """The checks' list of a frozen analysis's files is the list freeze.py copies: the model and
    the statements of one session, and from two sessions on also the two tables of the folds."""
    for listed in [["second"], ["second", "first"], ["second", "first", "third"]]:
        assert checks.frozen_files(listed) == freeze.frozen_file_names(listed), listed
    assert checks.frozen_files(["second", "first"]) == [
        "class_model_pooled_second_to_first.json", "class_statements_pooled_second_to_first.csv",
        "class_replication_pooled_second_to_first.csv", "class_replication_summary_pooled_second_to_first.csv",
    ]


def test_the_refitted_folds_agree_with_the_folds_replication_makes(tmp_path, monkeypatch):
    """checks.refitted_folds lists the refitted folds that replication.main makes, for pools of two
    and three made-up sessions listed in alphabetical order and out of it, with and without
    analyses frozen for the first session alone and for the second alone (the training session of
    a session that is not always the newest), and none for one session. The folds of the pool of
    two listed out of alphabetical order are also written out."""
    for module in [checks, replication, class_calibration, classes]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    test_replication.stand_in_for_the_held_out_test(monkeypatch, ["first", "second", "third"])
    (tmp_path / "models").mkdir()
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    assert checks.refitted_folds(["first"]) == []
    for frozen in [False, True]:
        if frozen:
            plan = ""
            for session in ["first", "second"]:
                (tmp_path / "models" / f"class_model_{session}.json").write_text(json.dumps({"sessions": [session]}), encoding="utf-8")
                (tmp_path / "models" / f"class_statements_{session}.csv").write_text("analysis,fit\n", encoding="utf-8")
                plan = plan + class_calibration.file_hash(f"models/class_model_{session}.json") + "\n"
                plan = plan + class_calibration.file_hash(f"models/class_statements_{session}.csv") + "\n"
            (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
        for pool in [["first", "second"], ["second", "first"], ["first", "second", "third"], ["second", "first", "third"]]:
            made = []
            monkeypatch.setattr(replication, "run_fold", lambda training, name: made.append((training, name)))
            replication.main(pool)
            assert made == checks.refitted_folds(pool), (frozen, pool)
    assert checks.refitted_folds(["first", "second"]) == [(["second"], "pooled_first_to_second_without_first")]
    assert checks.refitted_folds(["second", "first"]) == [(["first"], "pooled_second_to_first_without_second")]


def test_the_prospective_fold_check(tmp_path, monkeypatch):
    """check_prospective_fold skips one session and a pool whose other sessions have no frozen
    analysis; it passes the frozen files (of two sessions: the model, the statements and the two
    tables of the folds) with the SHA-256 of their text in analysis_plan.md and a model of exactly
    the pool's other sessions; it fails any of them missing or changed after the freeze, the
    tables of the folds alone in models/ or named alone in analysis_plan.md, the statements alone
    in models/, either the model or the statements named alone with neither in models/, and a
    model of other sessions. The newest session is the pool's last, whatever its name: a pool
    listed out of alphabetical order is skipped or failed by what is frozen for its own other
    sessions."""
    monkeypatch.setattr(checks, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    model_path = tmp_path / "models" / "class_model_pooled_first_to_second.json"
    statements_path = tmp_path / "models" / "class_statements_pooled_first_to_second.csv"
    tables = [
        tmp_path / "models" / "class_replication_pooled_first_to_second.csv",
        tmp_path / "models" / "class_replication_summary_pooled_first_to_second.csv",
    ]
    plan_path = tmp_path / "analysis_plan.md"

    def write_plan(paths):
        """analysis_plan.md with the SHA-256 of the text of each file."""
        lines = ""
        for frozen_path in paths:
            lines = lines + checks.text_sha256(frozen_path) + "\n"
        plan_path.write_text(lines, encoding="utf-8")

    plan_path.write_text("", encoding="utf-8")
    assert checks.check_prospective_fold(["first"])
    assert checks.check_prospective_fold(["first", "second", "third"])  # nothing frozen
    model_path.write_text(json.dumps({"sessions": ["first", "second"]}), encoding="utf-8")
    statements_path.write_text("analysis,fit\n", encoding="utf-8")
    tables[0].write_text("analysis,fit,held_out_session\n", encoding="utf-8")
    tables[1].write_text("analysis,fit,two_classes\n", encoding="utf-8")
    write_plan([model_path, statements_path] + tables)
    assert checks.check_prospective_fold(["first", "second", "third"])
    for table in tables:
        kept = table.read_bytes()
        table.unlink()
        assert not checks.check_prospective_fold(["first", "second", "third"]), table.name  # a table of the folds missing
        table.write_bytes(kept + b"changed,after,the freeze\n")
        assert not checks.check_prospective_fold(["first", "second", "third"]), table.name  # changed after the freeze
        table.write_bytes(kept)
    assert checks.check_prospective_fold(["first", "second", "third"])
    model_path.unlink()
    assert not checks.check_prospective_fold(["first", "second", "third"])  # the model missing
    model_path.write_text(json.dumps({"sessions": ["first", "second"], "fits": {}}), encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])  # the model's text changed
    model_path.write_text(json.dumps({"sessions": ["first", "second"]}), encoding="utf-8")
    statements_path.unlink()
    assert not checks.check_prospective_fold(["first", "second", "third"])
    statements_path.write_text("analysis,fit\nmoved,PFC\n", encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])
    statements_path.write_text("analysis,fit\n", encoding="utf-8")
    model_path.write_text(json.dumps({"sessions": ["second", "first"]}), encoding="utf-8")
    write_plan([model_path, statements_path] + tables)
    assert not checks.check_prospective_fold(["first", "second", "third"])
    model_path.unlink()
    statements_path.unlink()
    assert not checks.check_prospective_fold(["first", "second", "third"])  # the tables of its folds alone, in models/
    for table in tables:
        table.unlink()
    for table in tables:
        plan_path.write_text(f"`models/{table.name}`\n", encoding="utf-8")
        assert not checks.check_prospective_fold(["first", "second", "third"]), table.name  # a table of its folds alone, named only
    plan_path.write_text("`models/class_model_pooled_first_to_second.json`\n", encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])  # its model alone, named in analysis_plan.md only
    plan_path.write_text("`models/class_statements_pooled_first_to_second.csv`\n", encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])  # its statements alone, named in analysis_plan.md only
    assert checks.check_prospective_fold(["second", "first", "third"])  # nothing of the second and the first is frozen
    statements_path.write_text("analysis,fit\n", encoding="utf-8")
    plan_path.write_text("", encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])  # its statements alone, in models/ only
    statements_path.unlink()
    plan_path.write_text("`models/class_model_second.json`\n", encoding="utf-8")
    assert not checks.check_prospective_fold(["second", "first"])  # the newest is the last, whatever its name


def test_members_by_session_agree():
    """The checks' count of a class's members by session is the same text as the scripts', with the
    sessions in the order listed and zeros included."""
    members = pd.DataFrame({"session": ["third", "first", "third"]})
    for listed in [["first", "second", "third"], ["third", "second", "first"]]:
        assert checks.counted_by_session(members.session, listed) == classes.session_counts(members, listed)
    assert checks.counted_by_session(members.session, ["first", "second", "third"]) == "first 1; second 0; third 2"


def test_the_unit_check_recounts_the_members_by_session(tmp_path, monkeypatch):
    """check_class_units passes the class tables that classes.main writes for two made-up
    sessions given in the order opposite to SESSIONS and to the alphabetical order, whose summary
    counts each class's members by session in the order given, and fails them when a class's
    members by session are written in another order."""
    sessions = list(reversed(made_up_round(tmp_path, monkeypatch)))  # "second", then "first"
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    fit_made_up_round(monkeypatch, sessions, "made_up_pool")
    assert checks.check_class_units(sessions, "made_up_pool")
    path = tmp_path / "class_summary_made_up_pool.csv"
    summary = pd.read_csv(path)
    for text in summary.by_session:
        assert text.startswith("second ")
    reordered = []
    for text in summary.by_session:
        reordered.append("; ".join(reversed(text.split("; "))))
    summary["by_session"] = reordered
    summary.to_csv(path, index=False)
    assert not checks.check_class_units(sessions, "made_up_pool")


def test_the_outside_check_recounts_the_members_by_session(tmp_path, monkeypatch):
    """check_class_outside passes the by-class table that class_outside.main writes for two
    made-up sessions given in an order that is not alphabetical, whose rows count each class's
    members by session in that order, and fails it when they are written in another order. Only
    PFC is analysed, and each session's PFC units are written three more times, with features 1,
    2 and 3% larger, so that the two-feature analysis is fitted there; every unit's LvR is drawn
    anew, so that its correlations are defined."""
    made_up_round(tmp_path, monkeypatch)
    only_pfc = {"first": {"probes": {"PFC": ["PFC"]}}, "second": {"probes": {"PFC": ["PFC"]}}}
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", only_pfc)
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    sessions = ["second", "first"]
    rng = np.random.default_rng(3)
    for session in sessions:
        tables = {}
        for kind in ["good_cells", "features", "firing"]:
            tables[kind] = pd.read_csv(tmp_path / f"{kind}_{session}.csv")
        pfc = ((tables["good_cells"].probe == "PFC") & (tables["good_cells"].area == "PFC")).to_numpy()
        for kind in tables:
            copies = [tables[kind]]
            for copy in [1, 2, 3]:
                again = tables[kind][pfc].copy()
                again["unit_id"] = again["unit_id"] + 100 * copy
                if kind == "features":
                    for feature in checks.ANALYSIS_FEATURES["nine_feature"]:
                        again[feature] = again[feature] * (1 + 0.01 * copy)
                copies.append(again)
            table = pd.concat(copies, ignore_index=True)
            if kind == "good_cells":
                for name in class_outside.QUALITY:
                    table[name] = rng.uniform(1, 2, len(table))
            if kind == "features":
                for name in ["pre_peak_ratio", "pre_peak_width_ms"]:
                    table[name] = rng.uniform(0.1, 0.5, len(table))
            if kind == "firing":
                table["lvr"] = rng.uniform(0.5, 1.5, len(table))
            table.to_csv(tmp_path / f"{kind}_{session}.csv", index=False)
    monkeypatch.setattr(class_outside, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    monkeypatch.setattr(class_outside, "footprint_column", lambda table: np.full(len(table), np.nan))
    monkeypatch.setattr(class_outside, "plot_rate_and_lvr", lambda *arguments: None)
    classes.main(sessions, "pooled_second_to_first")
    class_outside.main(sessions)
    path = tmp_path / "class_outside_by_class_pooled_second_to_first.csv"
    by_class = pd.read_csv(path)
    assert (by_class.analysis == "two_feature").any()
    for text in by_class.by_session:
        assert text.startswith("second ")
    assert checks.check_class_outside(sessions, "pooled_second_to_first", None)
    reordered = []
    for text in by_class.by_session:
        reordered.append("; ".join(reversed(text.split("; "))))
    by_class["by_session"] = reordered
    by_class.to_csv(path, index=False)
    assert not checks.check_class_outside(sessions, "pooled_second_to_first", None)


def test_fit_members_and_versions_agree(tmp_path, monkeypatch):
    """The units of each fit and of each reporting version are the same in the checks' tables as
    in the scripts': a unit is in an area's fit only if its own session analyses that area on its
    probe, and a main unit without a lower bound stays in "main without likely contaminated"."""
    sessions = made_up_round(tmp_path, monkeypatch)
    table = classes.load_table(sessions)
    units, features, firing, masks = checks.load_round(sessions)
    assert list(checks.unit_keys(table)) == list(units.index)
    assert checks.analysed_areas(sessions) == classes.analysed_areas(sessions) == ["PFC", "CA3", "OFC"]
    for fit in ["PFC", "CA3", "OFC", checks.ALL_AREAS_FIT]:
        by_code = list(classes.in_fit(table, fit))
        assert list(checks.fit_members(units, fit)) == by_code
        assert 0 < sum(by_code) < len(table)
    assert int(checks.fit_members(units, "OFC").sum()) == 4  # the second session's only
    assert int(checks.fit_members(units, "PFC").sum()) == 12  # not the PFC labels on the HPC probe
    by_report = versions(table)
    assert list(masks) == list(by_report)
    for version in masks:
        assert list(masks[version]) == list(by_report[version])
    assert bool(masks["main without likely contaminated"].iloc[1])  # the first session's unit without a lower bound


def test_no_claim_reason_agrees():
    """The reason an analysis makes no claim, in the statements' own words, is the same from the
    checks' rule as from class_statements.py: over sessions with and without enough main units,
    reliabilities that are low, empty or missing, and fits of every size."""
    rng = np.random.default_rng(9)
    sessions = ["first", "second", "third"]
    reasons = set()
    for trial in range(300):
        rows = []
        tables = {}
        columns = ["session", "area", "feature", "units", "halves_correlation", "reliability"]
        for session in sessions:
            main_units = int(rng.choice([0, 9, 10, 30]))
            for unit in range(main_units + 3):
                rows.append({"session": session, "area": "PFC", "analysed": True, "main_analysis": unit < main_units})
            reliability_rows = []
            for feature in checks.ANALYSIS_FEATURES["four_feature"]:
                correlation = float(rng.choice([0.98, 0.82, 0.67, 0.65, 0.33, np.nan]))
                if rng.random() < 0.9:
                    reliability_rows.append({
                        "session": session, "area": "PFC", "feature": feature, "units": int(rng.integers(0, main_units + 1)),
                        "halves_correlation": correlation, "reliability": 2 * correlation / (1 + correlation),
                    })
            tables[session] = pd.DataFrame(reliability_rows, columns=columns)
            if rng.random() < 0.1:
                tables[session] = None
        units = pd.DataFrame(rows)
        masks = {"main": units.main_analysis}
        sizes = [int(size) for size in rng.choice([100, 217, 450], size=int(rng.integers(0, 3)), replace=False)]
        adopted_rows = []
        for size in sizes:
            for truth in checks.ONE_CLASS_TRUTHS + checks.TWO_CLASS_TRUTHS:
                finished = {"dimensions": 4, "truth": truth, "units": size, "repeats_done": 300, "repeats_planned": 300}
                adopted_rows.append(finished)
        adopted = pd.DataFrame(adopted_rows, columns=["dimensions", "truth", "units", "repeats_done", "repeats_planned"])
        fit_units = int(rng.choice([40, 200, 201, 434, 435, 901]))
        written = [pd.DataFrame(columns=columns)]
        for table in tables.values():
            if table is not None:
                written.append(table)
        together = pd.concat(written, ignore_index=True)
        gated_by_code = class_statements.gated_sessions(units, masks, "PFC", sessions)
        gated_by_check = checks.gated_sessions_recount(units, masks, "PFC", sessions)
        assert gated_by_check == gated_by_code
        by_code = class_statements.no_claim_reason("four_feature", "PFC", fit_units, gated_by_code, together, adopted)
        by_check = checks.no_claim_reason_recount("four_feature", "PFC", fit_units, gated_by_check, tables, adopted)
        assert by_check == by_code
        reasons.add(by_code.split(" of ")[0].split(" is ")[0][:14])
    assert len(reasons) >= 5  # no reason, no gated session, no reliability, a low one and a fit too large all occurred


def test_detection_rates_agree():
    """A detection rate is taken at the nearest planned size and is empty while that cell is
    unfinished, the same from the checks' copy of the plan as from the scripts'."""
    rng = np.random.default_rng(10)
    filled = 0
    for trial in range(15):
        rows = []
        for dimensions in [2, 4]:
            for truth, units, repeats in class_calibration.cells(dimensions):
                state = rng.random()
                if state < 0.25:
                    continue  # this cell has not been started
                done = repeats
                if state < 0.5:
                    done = int(rng.integers(1, repeats))
                rows.append({
                    "dimensions": dimensions, "truth": truth, "units": units, "repeats_planned": repeats,
                    "repeats_done": done, "two_classes": int(rng.integers(0, done + 1)),
                    "more_than_two": int(rng.integers(0, done + 1)),
                })
        adopted = pd.DataFrame(rows)
        for dimensions in [2, 4]:
            for units in [20, 51, 75, 76, 100, 158, 159, 217, 333, 334, 450, 2000]:
                by_code = class_statements.detection_rates(adopted, dimensions, units)
                for column, (truth, counted) in checks.DETECTION_TRUTHS.items():
                    by_check = checks.detection_rate(adopted, dimensions, truth, counted, units)
                    assert checks.same_number(by_check, by_code[column], 1e-12)
                    if not np.isnan(by_check):
                        filled += 1
    assert filled > 250


def test_the_calibration_plan_agrees():
    """The checks' copy of rule 11's tables lists the same cells, with the same repeats, as
    class_calibration.py, and gives each truth the same sizes."""
    for dimensions in [2, 4, 9]:
        by_code = class_calibration.cells(dimensions)
        by_check = checks.planned_cells(dimensions)
        assert sorted(by_check) == sorted(by_code)
        assert len(set(by_check)) == len(by_check)
        for truth in set(truth for truth, units, repeats in by_code):
            sizes = sorted(units for listed, units, repeats in by_check if listed == truth)
            assert sizes == class_calibration.planned_sizes(truth, dimensions)


def test_calibration_recounts_agree():
    """The exact interval of a share, the valley ratio of each truth's own density, and the
    readings counted in a cell's rows are the same from the checks as from class_calibration.py."""
    for count, total in [(0, 300), (1, 300), (21, 300), (150, 300), (299, 300), (300, 300), (7, 20)]:
        by_code = class_calibration.exact_interval(count, total)
        by_check = checks.exact_interval_recount(count, total)
        assert abs(by_check[0] - by_code[0]) <= 1e-12 and abs(by_check[1] - by_code[1]) <= 1e-12
    for truth in list(class_calibration.TRUTHS) + [class_calibration.FOUR_CLASS]:
        for dimensions in [2, 4]:
            by_code = class_calibration.true_valley_ratio(truth, dimensions)
            assert checks.same_number(checks.true_valley_recount(truth, dimensions), by_code, 1e-9)
    assert np.isnan(checks.true_valley_recount("one_skewed", 2))
    assert checks.true_valley_recount("two_at_2.0", 2) == 1.0  # two round classes 2 SD apart have no valley
    rng = np.random.default_rng(11)
    rows = pd.DataFrame({
        "two_eligible": True, "three_eligible": rng.random(400) < 0.7,
        "bic_classes": rng.integers(1, 5, 400), "icl_classes": rng.integers(1, 5, 400),
        "p_one_two": rng.choice([0.01, 0.03, 0.06, 0.5], 400), "p_two_three": rng.choice([0.01, 0.03, 0.2, np.nan], 400),
        "two_valley": rng.choice([0.3, 0.85, 0.95, 1.0], 400), "two_share": rng.choice([0.7, 0.8, 1.0, np.nan], 400),
        "two_overlap": rng.choice([0.7, 0.75, 1.0, np.nan], 400), "many_valley": rng.choice([0.3, 0.85, 1.0, np.nan], 400),
        "many_share": rng.choice([0.7, 0.9, np.nan], 400), "many_overlap": rng.choice([0.7, 0.9, np.nan], 400),
    })
    counted = set()
    for level, valley_limit in checks.SETTINGS:
        by_check = checks.count_readings(rows, level, valley_limit)
        assert by_check == class_calibration.reading_counts(rows, level, valley_limit)
        counted.add(by_check)
    assert len(counted) > 1  # the settings differ on these rows


def test_interval_brackets_hold():
    """The interval that class_outside.py writes for an AUC, from 2,000 resamples under any seed,
    lies within the checks' brackets; an interval with an end moved by a fifth of its width does
    not. Two groups that do not overlap give the interval 1 to 1 and brackets of no width."""
    rng = np.random.default_rng(12)
    drawn = {}  # the checks' own resamples, shared between the calls
    groups = [
        (rng.normal(0.4, 1.0, 21), rng.normal(0.0, 1.0, 30)),
        (np.round(rng.normal(1.2, 1.0, 9) * 2) / 2, np.round(rng.normal(0.0, 1.0, 12) * 2) / 2),  # small, with ties
        (rng.exponential(1.0, 60), rng.exponential(1.3, 45)),
    ]
    for first, second in groups:
        low_from, low_to, high_from, high_to = checks.interval_brackets(first, second, drawn)
        assert low_from <= low_to <= high_from <= high_to
        for seed in range(4):
            low, high = class_outside.auc_interval(first, second, seed)
            assert low_from - 1e-9 <= low <= low_to + 1e-9
            assert high_from - 1e-9 <= high <= high_to + 1e-9
            row = {"auc_low": low, "auc_high": high}
            assert not checks.interval_problem(row, first, second, drawn)
        width = high - low
        assert checks.interval_problem({"auc_low": low + 0.2 * width, "auc_high": high}, first, second, drawn)
        assert checks.interval_problem({"auc_low": low, "auc_high": high - 0.2 * width}, first, second, drawn)
        assert checks.interval_problem({"auc_low": np.nan, "auc_high": high}, first, second, drawn)
    apart = (np.array([5.0, 6.0, 7.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert checks.interval_brackets(apart[0], apart[1], drawn) == (1.0, 1.0, 1.0, 1.0)
    assert not checks.interval_problem({"auc_low": 1.0, "auc_high": 1.0}, apart[0], apart[1], drawn)
    assert checks.interval_problem({"auc_low": 0.98, "auc_high": 1.0}, apart[0], apart[1], drawn)
    empty = np.array([])
    assert not checks.interval_problem({"auc_low": np.nan, "auc_high": np.nan}, empty, groups[0][1], drawn)
    assert checks.interval_problem({"auc_low": 0.2, "auc_high": 0.8}, empty, groups[0][1], drawn)


def three_group_table():
    """The made-up table with a third group between the narrow and the broad one: 18 of its 36
    broad units are moved halfway towards the narrow group in every feature. Its 60 units allow up
    to three classes with two features."""
    table = made_up_table(4, 24, 36)
    middle = np.arange(24, 42)
    for feature in NARROW:
        halfway = np.sqrt(NARROW[feature] * BROAD[feature])
        table.loc[middle, feature] = table.loc[middle, feature] * halfway / BROAD[feature]
    return table


def test_statement_numbers_follow_the_rule(monkeypatch):
    """The numbers that class_statements.py writes for a version are those the checks expect to be
    there, with the valleys and the names of the extra classes that the checks recount: for one
    group, two groups and three groups of made-up units."""
    monkeypatch.setattr(class_statements, "TEST_REPEATS", 19)  # quick readings: the same numbers are written
    monkeypatch.setattr(class_statements, "SUBSETS", 10)
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    seen = []
    for table in [made_up_table(1, 0, 40), made_up_table(1, 20, 30), three_group_table()]:
        masks = versions(table)
        scaling = classes.fit_scaling(table, masks["main"])
        inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
        rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
        entry = json.loads(json.dumps(classes.saved_version(fitted["main"])))
        written = class_statements.read_version(fitted["main"], 0.05, 1.0, None)
        row = SimpleNamespace(**written)
        width = fitted["main"]["units"].trough_to_peak_ms.to_numpy(dtype=float)
        assert checks.statement_number_problems(row, entry, fitted["main"]["points"], width) == []
        seen.append((written["bic_classes"], written["extra_classes"]))
        # the same row with one number changed is not what the rule writes
        changes = [
            ("two_valley", written["two_valley"] * 0.5 + 0.01), ("drawn_one_two", 18), ("subsets", 20),
            ("fits_gain_one_two", written["fits_gain_one_two"] + 0.5),
        ]
        for column, value in changes:
            changed = dict(written)
            changed[column] = value
            problems = checks.statement_number_problems(SimpleNamespace(**changed), entry, fitted["main"]["points"], width)
            assert len(problems) == 1
    assert [bic_classes for bic_classes, names in seen] == [1, 2, 3]
    assert seen[2][1] == "class 2: intermediate-width"
    # the three groups, read with the intermediate-class check's reading of the fit: a blocking
    # reading stops the candidate, another does not; a check of another number of classes fails
    assert written["reading_2"] == "more than two classes (candidate), intermediate-class check pending"
    blocked = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, "unstable"))
    assert blocked["reading_2"] == "a third component, not shown to be a class"
    assert blocked["failed_condition"] == "intermediate-class check: unstable"
    passed = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, ""))
    assert passed["reading_2"] == "more than two classes (candidate)"
    with pytest.raises(ValueError):
        class_statements.read_version(fitted["main"], 0.05, 1.0, (4, "unstable"))


def test_intermediate_recounts_agree():
    """The checks' own copies of the intermediate-class check's rules against
    intermediate_check.py: which units are testable, when a refit breaks a class, and the reading."""
    total_samples = 94028353  # a 52-minute recording at about 30 kHz
    fs = 30000.158158995815
    for spikes in [501, 7576, 7577, 7726, 7727, 7914, 8210, 8211, 8237, 30000]:
        assert checks.testable_recount(spikes, total_samples, fs) == intermediate_check.is_testable(spikes, total_samples, fs)
    rng = np.random.default_rng(5)
    for trial in range(300):
        classes_in_refit = int(rng.integers(1, 6))
        means = np.sort(rng.uniform(0.2, 0.9, classes_in_refit)).tolist()
        shares = rng.dirichlet(np.ones(classes_in_refit)).tolist()
        mean_ms = float(rng.uniform(0.3, 0.7))
        share = float(rng.uniform(0.05, 0.4))
        by_code = intermediate_check.breaks(mean_ms, share, means, shares)
        by_check = checks.break_recount(mean_ms, share, means, shares)
        assert by_code[0] == by_check[0]
        assert checks.same_number(by_code[1], by_check[1], 1e-12)
        assert checks.same_number(by_code[2], by_check[2], 1e-12)
    for broken in [True, False]:
        for break_rate in [0.0, 0.04, 0.05, 0.5, np.nan]:
            for enriched in [True, False]:
                for slow_members in [0, 3]:
                    for too_many in [True, False]:
                        row = {
                            "broken": broken, "break_rate": break_rate, "enriched": enriched,
                            "slow_members": slow_members, "too_many": too_many,
                        }
                        by_code = intermediate_check.reading(broken, break_rate, enriched, slow_members, too_many)
                        assert checks.intermediate_reading(row) == by_code


def test_replication_recounts_agree():
    """The checks' own formulas for the test of a held-out session against those of
    replication.py: Fisher's exact test, the chi-square statistic, the unmatched test, the text of
    the class counts and a fold's verdict, the latter on rows as the code holds them and as they
    read back from the table (a refit that was not run leaves its cells empty)."""
    rng = np.random.default_rng(13)
    for trial in range(300):
        table = rng.integers(0, 25, size=(2, 2))
        if table.sum(axis=0).min() == 0 or table.sum(axis=1).min() == 0:
            continue
        by_code = stats.fisher_exact(table).pvalue
        assert abs(checks.fisher_two_sided(table) - by_code) <= 1e-9 * max(1.0, by_code)
    for trial in range(200):
        table = rng.integers(1, 30, size=(2, int(rng.integers(3, 6))))
        by_code = stats.chi2_contingency(table, correction=False).statistic
        assert abs(checks.chi_square(table) - by_code) <= 1e-9 * max(1.0, by_code)
    for trial in range(300):
        model_units = int(rng.integers(19, 400))
        rank = int(np.ceil(0.95 * (model_units + 1)))
        new_units = int(rng.integers(10, 150))
        unmatched = int(rng.integers(0, new_units + 1))
        by_code = replication.unmatched_p(unmatched, new_units, model_units, rank)
        by_check = checks.unmatched_p_recount(unmatched, new_units, model_units, rank)
        assert abs(by_check - by_code) <= 1e-9 + 1e-7 * by_code
    labels = rng.integers(1, 4, 80)
    by_code = replication.shares_text(replication.class_counts(labels, 3))
    assert checks.class_counts_text(labels, 3) == by_code
    two_components = "two components, not shown to be separate classes"
    for training_reading in ["two classes", "no classes shown", "no claim", two_components]:
        for held_out_reading in [None, "two classes", "no classes shown", two_components]:
            for rand_index in [0.5, 0.79, 0.8, 1.0]:
                for training_rand_index in [np.nan, 0.79, 0.8, 1.0]:
                    row = {"training_reading_1": training_reading, "training_rand_index_two": training_rand_index}
                    written = {
                        "training_reading_1": training_reading, "training_rand_index_two": training_rand_index,
                        "held_out_reading_1": "", "rand_index": np.nan,
                    }
                    if held_out_reading is not None:
                        row["held_out_reading_1"] = held_out_reading
                        row["rand_index"] = rand_index
                        written["held_out_reading_1"] = held_out_reading
                        written["rand_index"] = rand_index
                    assert checks.fold_verdict_recount(written) == replication.fold_verdict(row)


def test_share_p_recount_agrees(monkeypatch):
    """The p of class shares: Fisher's test for two classes; for three, the checks' own shuffles
    against those of replication.py, within the tolerance the check allows."""
    monkeypatch.setattr(replication, "SHARE_SHUFFLES", 999)  # fewer shuffles on both sides: the same comparison, sooner
    monkeypatch.setattr(checks, "REPLICATION_SHUFFLES", 999)
    rng = np.random.default_rng(14)
    earlier = rng.integers(1, 3, 60)
    new = rng.integers(1, 3, 40)
    p = checks.shares_p_recount(earlier, new, 2)
    assert abs(p - replication.class_shares_p(earlier, new, 2, 0)) <= 1e-9
    for shift in [0.0, 0.25]:  # the same shares, and a class that is more common among the new units
        earlier = rng.choice([1, 2, 3], 120, p=[0.3, 0.3, 0.4])
        new = rng.choice([1, 2, 3], 70, p=[0.3 + shift, 0.3 - shift, 0.4])
        p = checks.shares_p_recount(earlier, new, 3)
        for seed in range(3):
            by_code = replication.class_shares_p(earlier, new, 3, seed)
            assert abs(p - by_code) <= checks.shuffled_p_tolerance(by_code, p)
    assert np.isnan(checks.shares_p_recount(earlier, new, 1))
    assert checks.shuffled_p_tolerance(np.nan, 0.3) == 0.0


def test_gain_recount_agrees():
    """The held-out gain: the checks' mean and share of the largest units equal those of
    replication.py, whose interval ends lie within the checks' brackets and whose p within the
    tolerance, under any seed; an end moved by a fifth of the interval's width does not."""
    rng = np.random.default_rng(15)
    shapes = [
        (np.vstack([rng.normal(0.0, 1.0, (30, 2)), rng.normal([4.0, 0.0], 1.0, (40, 2))]), 2),  # two groups: a clear gain
        (rng.normal(0.0, 1.0, (65, 2)), 2),  # one group: a gain near zero
    ]
    for points, classes_fitted in shapes:
        larger = classes.plain(mixture.fit_mixture(points, classes_fitted, 5, 1))
        smaller = classes.plain(mixture.fit_mixture(points, 1, 5, 1))
        new_points = points + rng.normal(0.0, 0.3, points.shape)
        recount = checks.gain_recount(smaller, larger, new_points)
        for seed in range(3):
            by_code = replication.held_out_gain(classes.from_plain(smaller), classes.from_plain(larger), new_points, seed)
            assert abs(recount["gain"] - by_code["gain"]) <= 1e-9
            assert checks.same_number(recount["share_of_largest"], by_code["share_of_largest"], 1e-9)
            assert recount["low_from"] <= by_code["low"] <= recount["low_to"]
            assert recount["high_from"] <= by_code["high"] <= recount["high_to"]
            assert abs(recount["p"] - by_code["p"]) <= recount["p_tolerance"]
        width = by_code["high"] - by_code["low"]
        assert not recount["low_from"] <= by_code["low"] + 0.2 * width <= recount["low_to"]
        assert not recount["high_from"] <= by_code["high"] - 0.2 * width <= recount["high_to"]
    assert checks.percentile_bracket(0.025, 9999) == pytest.approx((0.0112, 0.0409), abs=0.0005)


def test_chain_marks_agree():
    """The checks' own reading of rule 14's list of differences against chain_check.is_blocking,
    and the marks that chain_check.chain_differences gives a fact or a probe that only one
    session has."""
    steps = "PhaseShiftRecording > HighpassFilterRecording > CommonReferenceRecording"
    differences = [
        ("sampling rate (Hz)", 30000.158, 30000.216), ("sampling rate (Hz)", 30000.158, 25000.0),
        ("sampling rate (Hz)", 30000.0, 30001.0), ("sampling rate (Hz)", 30000.0, 30001.5),
        ("processing steps", steps, steps + " > InterpolateMotionRecording"),
        ("processing steps", steps, steps + " > BandpassFilterRecording"),
        ("processing steps", steps, "PhaseShiftRecording > HighpassFilterRecording"),
        ("processing steps", steps, "PhaseShiftRecording > CommonReferenceRecording > HighpassFilterRecording"),
        ("saved results", "templates, waveforms", "templates"), ("gain (uV per bit)", "2.3438", "4.6875"),
        ("probe", "NP1015, serial 1", "NP1015, serial 2"), ("artifact events", "640", "512"),
        ("metric columns", "num_spikes, snr", "num_spikes, snr, extra"), ("metric columns", "num_spikes, snr", "num_spikes"),
        ("sorting properties", "group, original_cluster_id", "group"),
        ("sorting properties", "ch, main_channel_id", "main_channel_id"),
        ("HighpassFilterRecording freq_min", "300", "150"), ("HighpassFilterRecording margin_ms", "5.0", "10.0"),
        ("CommonReferenceRecording operator", "median", "average"), ("waveforms ms_after", "2.0", "3.0"),
        ("kind of sorting", "NumpySorting", "PhySortingExtractor"),
        ("probe's built-in high-pass filter", "0", "1"), ("probe's reference", "0", "1"),
    ]
    blocking = 0
    for fact, reference, new in differences:
        by_code = chain_check.is_blocking(fact, reference, new)
        assert checks.chain_row_blocks(fact, reference, new) == by_code, fact
        assert checks.chain_row_blocks(fact, str(reference), str(new)) == by_code, fact  # as read back from the table
        blocking += by_code
    assert 0 < blocking < len(differences)
    # a fact that one session lacks: a different chain unless the fact is recorded only
    assert checks.chain_row_blocks("HighpassFilterRecording direction", "missing", "forward-backward")
    assert checks.chain_row_blocks("probe's reference", "0", "missing")
    assert not checks.chain_row_blocks("artifact events", "640", "missing")
    # a probe that the later session lacks is recorded only; one that only it has is a different
    # chain
    assert not checks.chain_row_blocks("probe recorded", "yes", "no")
    assert checks.chain_row_blocks("probe recorded", "no", "yes")


def test_chain_marks_of_written_rows_agree(monkeypatch):
    """Every row that chain_check.chain_differences gives carries the mark the checks derive
    from it: a difference in a setting, a fact only one session records, a metric column that
    the later session lacks, a probe only one session has."""
    made_up = {
        "reference": {"probes": {"PFC": ["PFC"], "HPC": ["CA3"]}},
        "new": {"probes": {"PFC": ["PFC"], "HPC2": ["DG"]}},
    }
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    facts = {
        "reference": {
            "sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300", "artifact events": "640",
            "metric columns": "num_spikes, snr",
        },
        "new": {
            "sampling rate (Hz)": 30000.9, "HighpassFilterRecording freq_min": "150", "probe's reference": "0",
            "metric columns": "num_spikes",
        },
    }

    def made_up_facts(session, probe):
        return facts[session]

    monkeypatch.setattr(chain_check, "chain_facts", made_up_facts)
    rows = chain_check.chain_differences("new", "reference")
    assert len(rows) == 7
    for row in rows:
        assert checks.chain_row_blocks(row["fact"], row["reference"], row["new"]) == row["blocking"], row


def test_a_chain_table_is_read_back_as_texts(tmp_path, monkeypatch):
    """A setting written as 300 in one session and as 300.0 in the other differs, since
    chain_check compares settings as texts. The checks read the table back as texts and agree
    with its marks, even where every value in the table looks like a number."""
    made_up = {"first": {"probes": {"PFC": ["PFC"]}}, "second": {"probes": {"PFC": ["PFC"]}}}
    facts = {
        "first": {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300"},
        "second": {"sampling rate (Hz)": 30000.4, "HighpassFilterRecording freq_min": "300.0"},
    }
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    monkeypatch.setattr(chain_check, "chain_facts", lambda session, probe: facts[session])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit):
        chain_check.main(["first", "second"])
    problems = checks.chain_table_problems(tmp_path / "class_chain_second_against_first.csv")
    assert problems == ["the chain table holds a difference that makes the session a different chain"]


def test_chain_tables_are_read_where_chain_check_writes_them(tmp_path, monkeypatch):
    """checks.check_chain_tables reads, for each later session, the table that chain_check.main
    writes, under the same name. A missing table fails; a single session is skipped; a table
    with a blocking row fails."""
    made_up = {"first": {"probes": {"PFC": ["PFC"]}}, "second": {"probes": {"PFC": ["PFC"]}}}
    facts = {
        "first": {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300"},
        "second": {"sampling rate (Hz)": 30000.4, "HighpassFilterRecording freq_min": "300"},
    }

    def made_up_facts(session, probe):
        return facts[session]

    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    monkeypatch.setattr(chain_check, "chain_facts", made_up_facts)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    assert checks.check_chain_tables(["first"])
    assert not checks.check_chain_tables(["first", "second"])
    chain_check.main(["first", "second"])
    assert checks.check_chain_tables(["first", "second"])
    facts["second"]["HighpassFilterRecording freq_min"] = "150"
    with pytest.raises(SystemExit):
        chain_check.main(["first", "second"])
    assert not checks.check_chain_tables(["first", "second"])


def test_waited_at_an_earlier_size():
    """A "no claim" for size that names a size the calibration had reached before is accepted once
    the calibration has gone on; any other text is not."""
    rows = []
    for units in [51, 100, 217]:
        for truth in checks.ONE_CLASS_TRUTHS + checks.TWO_CLASS_TRUTHS:
            rows.append({"dimensions": 2, "truth": truth, "units": units, "repeats_done": 100, "repeats_planned": 100})
    now = pd.DataFrame(rows)  # the largest calibrated size is now 217; it was 100 when the table was written
    assert checks.largest_calibrated(now, 2) == 217
    earlier = "202 units are more than twice the largest calibrated size (100)"
    assert checks.waited_at_an_earlier_size(earlier, "", 202, 2, now)
    still = "500 units are more than twice the largest calibrated size (217)"
    assert checks.waited_at_an_earlier_size("500 units are more than twice the largest calibrated size (100)", still, 500, 2, now)
    assert not checks.waited_at_an_earlier_size("202 units are more than twice the largest calibrated size (150)", "", 202, 2, now)
    assert not checks.waited_at_an_earlier_size("202 units are more than twice the largest calibrated size (51)", "", 202, 2, now)
    assert not checks.waited_at_an_earlier_size("203 units are more than twice the largest calibrated size (100)", "", 202, 2, now)
    assert not checks.waited_at_an_earlier_size("130 units are more than twice the largest calibrated size (100)", "", 130, 2, now)
    assert not checks.waited_at_an_earlier_size(earlier, "reliability of peak_decay_ms is 0.50 in S1", 202, 2, now)
    assert not checks.waited_at_an_earlier_size("", "", 202, 2, now)
    before = now[now.units <= 100]  # the calibration as it was: nothing to accept, the texts must agree
    assert not checks.waited_at_an_earlier_size(earlier, earlier, 202, 2, before)


def test_refit_recount_agrees(monkeypatch):
    """A held-out session's own numbers of classes by BIC and by ICL, whether three classes are
    eligible, its two-class valley and its Rand index against the training two-class mixture,
    recounted by the checks from the seed, equal those of replication.refit, on held-out units of
    the training mixture's two groups, of one group between them, of two groups far apart (whose
    two-class stability is drawn and which read "two classes") and of three groups (whose second
    test rejects); a row whose numbers of classes, Rand index, valley or either reading differ,
    whose two-class share or overlap is below what its reading needs, with stability subsets
    where none were drawn, none where some were or another number, with a two-class share without
    them, or with a second test where the rules run none or without one where they run it, is
    found. A "two classes" row whose share and overlap are exactly 0.8 and 0.75 is accepted (the
    definition of *stable* says "at least"). Made-up rows of three classes show the subsets of the
    claimed classes' stability, drawn alone, and each second reading and failed condition the row
    decides: claimed classes with a valley between every pair that are stable read as the
    candidate pending the intermediate-class check, also with a share and an overlap of exactly
    0.8 and 0.75; those that are not stable (both under their marks, a share of 0.7, or an overlap
    of 0.7) as "a third component, not shown to be a class", not stable over subsets; a pair
    without a valley, and ICL choosing two, name those conditions. A made-up row is found with
    another reading 2, another failed condition, the second test's data sets, gain or fits gain
    wrong or written where it was not run, the claimed classes or their valley wrong, missing or
    written where no claim is made, or the claimed classes' stability written where it was not
    drawn, off the grid of the subsets or with an overlap above 1; a "two classes" row is found
    with its two-class overlap above 1."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)  # quick readings: the fits are the same
    monkeypatch.setattr(replication, "SUBSETS", 10)
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    rng = np.random.default_rng(16)
    training = np.vstack([rng.normal(0.0, 1.0, (40, 2)), rng.normal([5.0, 0.0], 1.0, (60, 2))])
    training_two = mixture.fit_mixture(training, 2, 20, 0)
    seen = []
    for held_out in [
        np.vstack([rng.normal(0.0, 1.0, (25, 2)), rng.normal([5.0, 0.0], 1.0, (35, 2))]),  # the same two groups
        rng.normal(2.5, 1.0, (60, 2)),  # one group between them
        np.vstack([rng.normal(0.0, 1.0, (30, 2)), rng.normal([9.0, 0.0], 1.0, (30, 2))]),  # two groups far apart
        np.vstack([
            rng.normal(0.0, 1.0, (30, 2)), rng.normal([9.0, 0.0], 1.0, (30, 2)), rng.normal([0.0, 9.0], 1.0, (30, 2)),
        ]),  # three groups
    ]:
        counts = mixture.eligible_class_counts(len(held_out), 2)
        by_code = replication.refit(held_out, counts, 4321, 0.05, 1.0, training_two)
        recount = checks.refit_recount(held_out, 2, by_code["refit_seed"], classes.plain(training_two))
        assert recount["bic_classes"] == by_code["held_out_bic_classes"]
        assert recount["icl_classes"] == by_code["held_out_icl_classes"]
        assert recount["three_eligible"] == (3 in counts)
        assert abs(recount["rand_index"] - by_code["rand_index"]) <= 1e-9
        assert abs(recount["two_valley"] - by_code["held_out_two_valley"]) <= 1e-8
        seen.append((by_code["held_out_bic_classes"], by_code["held_out_reading_1"], by_code["held_out_reading_2"]))
        row = dict(by_code)
        assert checks.held_out_refit_problems(row, recount, 0.05, 1.0) == []
        if row["held_out_reading_1"] == "two classes":  # its share and overlap moved onto the thresholds
            at_thresholds = dict(row)
            at_thresholds["held_out_two_share"] = 0.8  # 160 of 200 subsets
            at_thresholds["held_out_two_overlap"] = 0.75
            assert checks.held_out_refit_problems(at_thresholds, recount, 0.05, 1.0) == []
        changes = [
            ("held_out_bic_classes", row["held_out_bic_classes"] + 1),
            ("held_out_icl_classes", row["held_out_icl_classes"] + 1),
            ("rand_index", row["rand_index"] - 0.3),
            ("held_out_two_valley", row["held_out_two_valley"] + 0.1),
            ("held_out_gain_one_two", np.nan),
        ]
        if row["held_out_reading_1"] == "no classes shown":
            changes.append(("held_out_reading_1", "two classes"))
        else:
            changes.append(("held_out_reading_1", "no classes shown"))
        if row["held_out_reading_1"] == "two classes":
            changes.append(("held_out_reading_1", checks.TWO_COMPONENTS))
            changes.append(("held_out_two_share", 0.5))  # too few subsets choose two classes for "two classes"
            changes.append(("held_out_two_overlap", 0.5))
            changes.append(("held_out_two_overlap", 1.5))  # an overlap above 1, read as stable
        if row["held_out_reading_2"] != "not run":
            if row["held_out_reading_2"] == "not testable":
                changes.append(("held_out_reading_2", "no third component shown"))
            else:
                changes.append(("held_out_reading_2", "not testable"))
        if not pd.isna(row["held_out_subsets"]):
            changes.append(("held_out_subsets", 7))
        if pd.isna(row["held_out_subsets"]):
            changes.append(("held_out_subsets", 10))  # subsets where none were drawn
            changes.append(("held_out_two_share", 0.9))  # a share without them
            changes.append(("held_out_p_two_three", 0.5))  # a second test where none is run
        else:
            changes.append(("held_out_subsets", np.nan))  # none where some were
            changes.append(("held_out_p_two_three", np.nan))  # no second test where one is run
        for column, value in changes:
            changed = dict(row)
            changed[column] = value
            assert len(checks.held_out_refit_problems(changed, recount, 0.05, 1.0)) > 0, column
    assert seen == [  # the numbers of classes by BIC and the two readings of each of the four
        (2, "no classes shown", "not run"), (1, "no classes shown", "not run"), (2, "two classes", "no third component shown"),
        (3, "two classes", "more than two classes (candidate), intermediate-class check pending"),
    ]
    three = "more than two classes (candidate), intermediate-class check pending"
    unstable = "not stable over subsets"
    no_valley = "a pair of classes has no valley"
    icl_fewer = "ICL chooses fewer than three"
    met = (checks.TWO_COMPONENTS, three, "")
    not_met = (checks.TWO_COMPONENTS, checks.THIRD_COMPONENT, unstable)
    for p_one_two, icl_classes, claimed_valley, p_two_three, subsets, many_share, many_overlap, readings, wrong_readings in [
        # the stability of the claimed classes drawn alone, and met
        (0.05, 3, 0.2, 0.05, 10, 0.9, 0.9, met, ["no third component shown", "not testable", checks.THIRD_COMPONENT]),
        (0.05, 3, 0.2, 0.05, 10, 0.8, 0.75, met, [checks.THIRD_COMPONENT]),  # on the marks: "at least"
        # the stability of the claimed classes drawn and not met
        (0.05, 3, 0.2, 0.05, 10, 0.1, 0.1, not_met, ["no third component shown", "not testable", three]),
        (0.05, 3, 0.2, 0.05, 10, 0.7, 0.9, not_met, [three]),  # the share under its mark
        (0.05, 3, 0.2, 0.05, 10, 0.9, 0.7, not_met, [three]),  # the overlap under its mark
        (0.05, 3, 1.0, 0.05, np.nan, np.nan, np.nan, (checks.TWO_COMPONENTS, checks.THIRD_COMPONENT, no_valley), [three]),  # no valley there
        (0.05, 2, np.nan, 0.05, np.nan, np.nan, np.nan, (checks.TWO_COMPONENTS, checks.THIRD_COMPONENT, icl_fewer), [three]),  # ICL chooses two
        (0.05, 3, 0.2, 0.5, np.nan, np.nan, np.nan, (checks.TWO_COMPONENTS, "no third component shown", ""), [checks.THIRD_COMPONENT]),
        (0.5, 3, 0.2, np.nan, np.nan, np.nan, np.nan, ("no classes shown", "not run", ""), ["not testable"]),  # the first test does not reject
    ]:
        second_ran = not pd.isna(p_two_three)
        claimed_there = bool(second_ran and icl_classes >= 3 and p_two_three <= 0.05)
        made_up = {
            "held_out_bic_classes": 3, "held_out_icl_classes": icl_classes, "rand_index": 1.0, "held_out_two_valley": 1.0,
            "held_out_p_one_two": p_one_two, "held_out_drawn_one_two": 19, "held_out_gain_one_two": 5.0,
            "held_out_p_two_three": p_two_three, "held_out_drawn_two_three": 19 if second_ran else np.nan,
            "held_out_gain_two_three": 11.0 if second_ran else np.nan,
            "held_out_fits_gain_two_three": 12.0 if second_ran else np.nan,
            "held_out_claimed_classes": 3 if claimed_there else np.nan,
            "held_out_many_valley": claimed_valley if claimed_there else np.nan,
            "held_out_many_share": many_share, "held_out_many_overlap": many_overlap,
            "held_out_subsets": subsets, "held_out_two_share": np.nan, "held_out_two_overlap": np.nan,
            "held_out_reading_1": readings[0], "held_out_reading_2": readings[1], "held_out_failed_condition": readings[2],
        }
        recount = {
            "bic_classes": 3, "icl_classes": icl_classes, "three_eligible": True, "rand_index": 1.0, "two_valley": 1.0,
            "claimed_valley": claimed_valley, "fits_gain_two_three": 12.0,
        }
        assert checks.held_out_refit_problems(made_up, recount, 0.05, 1.0) == [], readings
        changes = []
        for reading in wrong_readings:
            changes.append(("held_out_reading_2", reading))
        for failed in ["", unstable, no_valley, icl_fewer]:  # every other text of the condition that failed
            if failed != readings[2]:
                changes.append(("held_out_failed_condition", failed))
        if pd.isna(subsets):
            changes.append(("held_out_subsets", 10))
            changes.append(("held_out_many_share", 0.9))  # a stability of the claimed classes where none was drawn
        else:
            changes.append(("held_out_subsets", np.nan))
            changes.append(("held_out_subsets", 7))
            changes.append(("held_out_many_share", 0.8025))  # not a count over the subsets
            changes.append(("held_out_many_overlap", np.nan))
            changes.append(("held_out_many_overlap", 1.5))  # an overlap above 1
        if second_ran:
            changes.append(("held_out_drawn_two_three", 7))
            changes.append(("held_out_gain_two_three", np.nan))
            changes.append(("held_out_fits_gain_two_three", 12.5))
        else:
            changes.append(("held_out_gain_two_three", 11.0))  # a number of a second test that was not run
        if claimed_there:
            changes.append(("held_out_claimed_classes", np.nan))
            changes.append(("held_out_claimed_classes", 4))
            changes.append(("held_out_many_valley", claimed_valley + 0.05))
        else:
            changes.append(("held_out_claimed_classes", 3))
            changes.append(("held_out_many_valley", 0.2))
        for column, value in changes:
            changed = dict(made_up)
            changed[column] = value
            assert len(checks.held_out_refit_problems(changed, recount, 0.05, 1.0)) > 0, (readings, column, value)


def test_the_refit_readings_follow_a_stricter_setting():
    """held_out_refit_problems reads a held-out session under its training statements' setting,
    whichever of rule 11's settings that is. On made-up rows whose p of the test of 1 against 2
    (0.03), two-class valley (0.85), p of the test of 2 against 3 (0.03) or valley of the claimed
    classes (0.85) lies between the loosest setting's level or limit and a stricter one, it
    passes the readings that class_rules.statement gives under each setting of checks.SETTINGS,
    and fails, under each setting where they differ, the readings that statement gives under the
    loosest. Where BIC and ICL both choose three and the p of 2 against 3 (0.03) lies between a
    stricter level and the loosest, the classes claimed and their valley, share and overlap stay
    in the row beside "no third component shown". Would catch a valley limit or a level of the
    readings taken from the loosest setting, and a claim taken at the stricter level."""
    data_sets = checks.TEST_DATA_SETS + 1
    cases = [
        # BIC, ICL, three classes eligible, p of 1 against 2, two-class valley, p of 2 against 3, valley of the claimed classes
        (2, 2, False, 30 / data_sets, 0.5, np.nan, np.nan),
        (2, 2, False, 10 / data_sets, 0.85, np.nan, np.nan),
        (3, 1, True, 10 / data_sets, 0.5, 30 / data_sets, np.nan),
        (3, 3, True, 10 / data_sets, 0.5, 10 / data_sets, 0.85),
        (3, 3, True, 10 / data_sets, 0.5, 30 / data_sets, 0.5),  # a claim at the loosest level only
    ]
    for bic, icl, three_eligible, p_one_two, two_valley, p_two_three, claimed_valley in cases:
        many_stability = np.nan
        check_reading = ""
        if not np.isnan(claimed_valley):
            many_stability = 0.9
            check_reading = "pending"  # replication.refit runs no intermediate-class check
        numbers = {
            "two_eligible": True, "three_eligible": three_eligible, "bic_classes": bic, "icl_classes": icl,
            "p_one_two": p_one_two, "two_valley": two_valley, "two_share": 0.9, "two_overlap": 0.9,
            "p_two_three": p_two_three, "many_valley": claimed_valley, "many_share": many_stability,
            "many_overlap": many_stability,
        }
        second_ran = three_eligible  # the first test rejects at the loosest level in every case
        claimed_there = bool(second_ran and min(bic, icl) >= 3 and p_two_three <= 0.05)
        row = {
            "held_out_bic_classes": bic, "held_out_icl_classes": icl, "rand_index": 1.0,
            "held_out_two_valley": two_valley, "held_out_p_one_two": p_one_two,
            "held_out_drawn_one_two": checks.TEST_DATA_SETS, "held_out_gain_one_two": 5.0,
            "held_out_p_two_three": p_two_three, "held_out_subsets": checks.STABILITY_SUBSETS,
            "held_out_two_share": 0.9, "held_out_two_overlap": 0.9,
            "held_out_drawn_two_three": checks.TEST_DATA_SETS if second_ran else np.nan,
            "held_out_gain_two_three": 10.0 if second_ran else np.nan,
            "held_out_fits_gain_two_three": 10.0 if second_ran else np.nan,
            "held_out_claimed_classes": min(bic, icl) if claimed_there else np.nan,
            "held_out_many_valley": claimed_valley if claimed_there else np.nan,
            "held_out_many_share": many_stability, "held_out_many_overlap": many_stability,
        }
        recount = {
            "bic_classes": bic, "icl_classes": icl, "three_eligible": three_eligible, "rand_index": 1.0,
            "two_valley": two_valley, "claimed_valley": claimed_valley,
            "fits_gain_two_three": 10.0 if three_eligible else np.nan,
        }
        first_level, first_limit = checks.SETTINGS[0]
        loosest = class_rules.statement(numbers, first_level, first_limit, check_reading)
        differ = 0
        for level, valley_limit in checks.SETTINGS:
            readings = class_rules.statement(numbers, level, valley_limit, check_reading)
            right = dict(row)
            right["held_out_reading_1"] = readings["reading_1"]
            right["held_out_reading_2"] = readings["reading_2"]
            right["held_out_failed_condition"] = readings["failed_condition"]
            assert checks.held_out_refit_problems(right, recount, level, valley_limit) == [], (bic, icl, level, valley_limit)
            if [readings[key] for key in ["reading_1", "reading_2", "failed_condition"]] != [
                loosest[key] for key in ["reading_1", "reading_2", "failed_condition"]
            ]:
                differ += 1
                wrong = dict(row)
                wrong["held_out_reading_1"] = loosest["reading_1"]
                wrong["held_out_reading_2"] = loosest["reading_2"]
                wrong["held_out_failed_condition"] = loosest["failed_condition"]
                assert len(checks.held_out_refit_problems(wrong, recount, level, valley_limit)) > 0, (bic, icl, level, valley_limit)
        assert differ > 0, (bic, icl)  # some stricter setting reads the row otherwise


def test_refit_recount_claimed_valley_agrees(monkeypatch):
    """The largest valley ratio of the claimed fit that the checks recount for a held-out session
    alone (the fit of the smaller of BIC's and ICL's numbers of classes) equals the rule code's, on
    held-out units of two far groups and a skewed group drawn twice: BIC chooses four classes and
    ICL five, then five and four. Each four-class fit has a pair of classes without a valley that is
    not its first two classes, and in each five-class fit every pair has a valley. A row whose
    reading 2 is then the candidate pending the intermediate-class check is found. Would catch the
    larger of the two numbers taken, either number alone, the valley of the first pair, or the
    lowest valley ratio over the pairs in place of the largest."""
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    for seed, bic_classes, icl_classes in [(55, 4, 5), (57, 5, 4)]:
        rng = np.random.default_rng(seed)
        held_out = np.vstack([
            rng.normal([0.0, 0.0], 1.0, (30, 2)), rng.normal([14.0, 0.0], 1.0, (30, 2)),
            np.column_stack([rng.lognormal(0.0, 0.8, 80), rng.normal(14.0, 1.0, 80)]),
        ])
        counts = mixture.eligible_class_counts(len(held_out), 2)
        chosen, scores, fits = mixture.choose_class_count(held_out, counts, mixture.N_INIT, 4321)  # as decide fits them
        assert (chosen, mixture.lowest_score(scores, "icl")) == (bic_classes, icl_classes)
        assert class_rules.largest_valley_ratio(fits[4]) == 1.0  # a pair of the claimed classes has no valley...
        assert mixture.ridgeline_valley(fits[4], 0, 1) < 1.0  # ...and it is not the first two
        assert class_rules.largest_valley_ratio(fits[5]) < 1.0  # every pair of the five classes has one
        recount = checks.refit_recount(held_out, 2, 4321, classes.plain(fits[2]))
        assert abs(recount["claimed_valley"] - class_rules.largest_valley_ratio(fits[4])) <= 1e-8
        row = {
            "held_out_bic_classes": bic_classes, "held_out_icl_classes": icl_classes, "rand_index": recount["rand_index"],
            "held_out_two_valley": recount["two_valley"], "held_out_p_one_two": 0.05, "held_out_drawn_one_two": 19,
            "held_out_gain_one_two": 5.0, "held_out_p_two_three": 0.05, "held_out_subsets": 10,
            "held_out_two_share": 1.0, "held_out_two_overlap": 1.0, "held_out_reading_1": "two classes",
            "held_out_reading_2": checks.THIRD_COMPONENT, "held_out_failed_condition": "a pair of classes has no valley",
            "held_out_drawn_two_three": 19, "held_out_gain_two_three": 10.0,
            "held_out_fits_gain_two_three": recount["fits_gain_two_three"], "held_out_claimed_classes": 4,
            "held_out_many_valley": recount["claimed_valley"], "held_out_many_share": np.nan, "held_out_many_overlap": np.nan,
        }
        assert checks.held_out_refit_problems(row, recount, 0.05, 1.0) == []
        row["held_out_reading_2"] = checks.PENDING  # rule 10 reads a third component: a pair has no valley
        row["held_out_failed_condition"] = ""
        assert len(checks.held_out_refit_problems(row, recount, 0.05, 1.0)) > 0, seed


def test_an_empty_detection_rate_is_accepted_only_while_its_cell_is_unfinished_or_the_analysis_is_frozen():
    """A detection rate may be left empty in a table only while its calibration cell is
    unfinished, the checks' own rate at the nearest size being empty too, or in a frozen analysis,
    which keeps a rate that was empty when it was frozen (rule 11). A written rate is never
    accepted here: its comparison with the calibration's rate decides it."""
    assert checks.empty_rate_accepted(np.nan, np.nan, False)
    assert not checks.empty_rate_accepted(np.nan, 0.28, False)
    assert checks.empty_rate_accepted(np.nan, 0.28, True)
    assert not checks.empty_rate_accepted(0.28, 0.28, True)
    assert not checks.empty_rate_accepted(0.28, np.nan, False)


def test_the_checks_seed_of_a_fit_is_the_class_scripts(monkeypatch):
    """checks.main_fit_seed, the checks' own copy of the seed of a fit's main version, equals
    classes.fit_seed for every analysis and fit of made-up sessions whose areas differ, listed in
    either order and one alone: would catch the place of the analysis, of the fit or of the
    version counted otherwise, or the fits listed in another order."""
    made_up = {
        "red": {"probes": {"PFC": ["PFC"], "HPC": ["CA3", "DG"]}},
        "blue": {"probes": {"HPC": ["DG", "CA3"], "OFC": ["OFC"]}},
    }
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", made_up)
    for sessions in [["red", "blue"], ["blue", "red"], ["blue"]]:
        fits_listed = classes.fit_names(sessions)
        assert fits_listed == checks.analysed_areas(sessions) + [checks.ALL_AREAS_FIT]
        for analysis in classes.ANALYSES:
            for fit in fits_listed:
                by_code = classes.fit_seed(analysis, fit, classes.MAIN, fits_listed, [classes.MAIN, "strict check"])
                assert checks.main_fit_seed(analysis, fit, sessions) == by_code, (sessions, analysis, fit)


def test_the_classifier_accuracy_recount_agrees(monkeypatch):
    """checks.classifier_accuracy_recount, the checks' own run of rule 14's classifier, gives the
    balanced accuracy of replication.session_classifier from the same points and seed, the
    training units first, on held-out units like the training units and on held-out units
    shifted from them, with two repeats: would catch the folds, the class weights, the repeats or
    the mean of the recalls taken otherwise."""
    monkeypatch.setattr(replication, "CLASSIFIER_SHUFFLES", 9)
    monkeypatch.setattr(replication, "CLASSIFIER_REPEATS", 2)
    monkeypatch.setattr(checks, "CLASSIFIER_REPEATS", 2)
    rng = np.random.default_rng(21)
    accuracies = []
    for shift in [0.0, 1.5]:
        training = rng.normal(0.0, 1.0, (60, 2))
        held_out = rng.normal(shift, 1.0, (35, 2))
        by_code = replication.session_classifier(training, held_out, 777)
        by_checks = checks.classifier_accuracy_recount(training, held_out, 777)
        assert abs(by_checks - by_code["classifier_accuracy"]) <= 1e-12, shift
        accuracies.append(by_checks)
    assert accuracies[1] > accuracies[0] + 0.2  # the shifted units are told apart


def test_a_refitted_fold_testable_for_three_is_not_read():
    """Only the prospective fold's mark of a fold testable for three, gain and agreement make the
    verdict on more than two classes (rule 14), in the code and in its recount; a refitted fold's,
    however strong, are reported only. Would catch either taking the first row testable for three
    as the prospective fold."""
    candidate = "more than two classes (candidate)"
    for prospective_three, prospective_p, expected in [
        (False, 0.001, "not yet held out"),
        (True, 0.9, "not replicated"),
        (True, 0.001, "replicated in this animal"),
    ]:
        rows = [
            {
                "analysis": "two_feature", "fit": "CA3", "held_out_session": "red", "training_analysis": "pool_without_red",
                "prospective": False, "verdict": "replicated", "testable_two": True, "testable_three": True,
                "gain_three_over_two_p": 0.001, "training_rand_index_three": 1.0,
            },
            {
                "analysis": "two_feature", "fit": "CA3", "held_out_session": "blue", "training_analysis": "pooled_red_to_green",
                "prospective": True, "verdict": "replicated", "testable_two": True, "testable_three": prospective_three,
                "gain_three_over_two_p": prospective_p, "training_rand_index_three": 1.0,
            },
        ]
        assert replication.third_class_verdict(rows, candidate, candidate, "pool", set()) == expected
        assert checks.third_class_verdict_recount(pd.DataFrame(rows), candidate, candidate, "pool", set()) == expected


def made_up_claim(many):
    """A made-up tested row of three classes claimed, with a valley between every pair (0.2) and
    the claimed classes' stability drawn over 10 subsets with this share and overlap, and the
    recount that goes with it, as the made-up rows of test_refit_recount_agrees. Its readings are
    left for the caller to write."""
    row = {
        "held_out_bic_classes": 3, "held_out_icl_classes": 3, "rand_index": 1.0, "held_out_two_valley": 1.0,
        "held_out_p_one_two": 0.05, "held_out_drawn_one_two": 19, "held_out_gain_one_two": 5.0,
        "held_out_p_two_three": 0.05, "held_out_drawn_two_three": 19, "held_out_gain_two_three": 11.0,
        "held_out_fits_gain_two_three": 12.0, "held_out_claimed_classes": 3, "held_out_many_valley": 0.2,
        "held_out_many_share": many, "held_out_many_overlap": many, "held_out_subsets": 10,
        "held_out_two_share": np.nan, "held_out_two_overlap": np.nan,
        "held_out_reading_1": checks.TWO_COMPONENTS, "held_out_reading_2": "", "held_out_failed_condition": "",
    }
    recount = {
        "bic_classes": 3, "icl_classes": 3, "three_eligible": True, "rand_index": 1.0, "two_valley": 1.0,
        "claimed_valley": 0.2, "fits_gain_two_three": 12.0,
    }
    return row, recount


def test_a_claim_read_with_the_other_stability_reading_is_found(monkeypatch):
    """A made-up claim of three classes with a valley between every pair reads, stable (share and
    overlap 0.9), the candidate pending the intermediate-class check with no condition failed,
    and, not stable (0.1), a third component not shown to be a class, not stable over subsets.
    Each written with the other's reading 2 and the other's failed condition together is found.
    Would catch held_out_refit_problems accepting either reading of a claim, each with its own
    failed condition."""
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    candidate = (checks.PENDING, "")
    not_stable = (checks.THIRD_COMPONENT, "not stable over subsets")
    for many, right, other in [(0.9, candidate, not_stable), (0.1, not_stable, candidate)]:
        row, recount = made_up_claim(many)
        row["held_out_reading_2"], row["held_out_failed_condition"] = right
        assert checks.held_out_refit_problems(row, recount, 0.05, 1.0) == [], many
        row["held_out_reading_2"], row["held_out_failed_condition"] = other
        assert len(checks.held_out_refit_problems(row, recount, 0.05, 1.0)) > 0, many


def test_a_stability_off_its_grid_or_out_of_range_is_found(monkeypatch):
    """A made-up "two classes" row whose two-class stability is drawn over 10 subsets, and a
    made-up stable claim of three classes, pass; each is found with a share off the grid of the
    subsets or an overlap above 1 that leaves its reading as it is (a share of 0.85, an overlap of
    1.5). Would catch the grid of the two-class share, or the range of either overlap, left
    unchecked."""
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    two = {
        "held_out_bic_classes": 2, "held_out_icl_classes": 2, "rand_index": 1.0, "held_out_two_valley": 0.3,
        "held_out_p_one_two": 0.05, "held_out_drawn_one_two": 19, "held_out_gain_one_two": 5.0,
        "held_out_p_two_three": np.nan, "held_out_drawn_two_three": np.nan, "held_out_gain_two_three": np.nan,
        "held_out_fits_gain_two_three": np.nan, "held_out_claimed_classes": np.nan, "held_out_many_valley": np.nan,
        "held_out_many_share": np.nan, "held_out_many_overlap": np.nan, "held_out_subsets": 10,
        "held_out_two_share": 0.9, "held_out_two_overlap": 0.9,
        "held_out_reading_1": "two classes", "held_out_reading_2": "not testable", "held_out_failed_condition": "",
    }
    two_recount = {
        "bic_classes": 2, "icl_classes": 2, "three_eligible": False, "rand_index": 1.0, "two_valley": 0.3,
        "claimed_valley": np.nan, "fits_gain_two_three": np.nan,
    }
    claim, claim_recount = made_up_claim(0.9)
    claim["held_out_reading_2"] = checks.PENDING
    for row, recount, changes in [
        (two, two_recount, [("held_out_two_share", 0.85), ("held_out_two_overlap", 1.5)]),
        (claim, claim_recount, [("held_out_many_overlap", 1.5)]),
    ]:
        assert checks.held_out_refit_problems(row, recount, 0.05, 1.0) == []
        for column, value in changes:
            changed = dict(row)
            changed[column] = value
            assert len(checks.held_out_refit_problems(changed, recount, 0.05, 1.0)) > 0, column


def test_the_statements_check_fails_an_empty_finished_rate_unless_frozen(tmp_path, monkeypatch):
    """check_class_statements passes the statements that class_statements.main writes, after
    classes.main, for the two made-up sessions of test_replication.write_red_and_blue under a
    setting adopted for two features (made_up_adopted: the rates of calling two classes 3 and 5
    SD apart are empty, as the made-up calibration has no cell of those truths). With the rate
    of calling two classes 4 SD apart, whose cell has finished, emptied in one row it fails; it
    passes the same table where the analysis is frozen (rule 11). Would catch
    check_class_statements accepting every empty rate, or not reading its frozen mark."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    for module in [classes, class_statements, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
        monkeypatch.setattr(module, "SESSIONS", test_replication.RED_AND_BLUE)
    test_replication.write_red_and_blue(outputs)
    adopted = test_replication.made_up_adopted()
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(class_statements, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(checks, "adopted_rows", lambda: adopted)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    monkeypatch.setattr(class_statements, "TEST_REPEATS", 19)
    monkeypatch.setattr(class_statements, "SUBSETS", 10)
    monkeypatch.setattr(class_statements, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
    monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # class_statements.main sets it; put back after the test
    classes.main(["red", "blue"], "made_up_pool")
    class_statements.main(["red", "blue"], "made_up_pool")
    assert checks.check_class_statements(["red", "blue"], "made_up_pool", False)
    path = outputs / "class_statements_made_up_pool.csv"
    statements = pd.read_csv(path)
    finished = list(statements.index[~statements.detect_two_at_4_sd.isna()])
    assert len(finished) > 0  # a rate whose calibration cell has finished
    assert statements.detect_two_at_3_sd.isna().all()  # rates whose cells are not finished, accepted empty
    emptied = statements.copy()
    emptied.loc[finished[0], "detect_two_at_4_sd"] = np.nan
    emptied.to_csv(path, index=False)
    assert not checks.check_class_statements(["red", "blue"], "made_up_pool", False)
    assert checks.check_class_statements(["red", "blue"], "made_up_pool", True)


def test_the_checks_word_the_readings_as_the_rule_code():
    """The texts of the readings that checks.py compares are those class_rules.statement writes: two
    components not shown to be separate classes, a third component not shown to be a class, the
    candidate pending the intermediate-class check, and the candidate. Would catch a misspelling of
    any of them, with which the fold check fails correct rows that read it."""
    numbers = {
        "two_eligible": True, "three_eligible": True, "bic_classes": 3, "icl_classes": 2, "p_one_two": 0.001,
        "two_valley": 1.0, "two_share": np.nan, "two_overlap": np.nan, "p_two_three": 0.001, "many_valley": np.nan,
        "many_share": np.nan, "many_overlap": np.nan,
    }
    readings = class_rules.statement(numbers, 0.05, 1.0, "")
    assert (readings["reading_1"], readings["reading_2"]) == (checks.TWO_COMPONENTS, checks.THIRD_COMPONENT)
    numbers.update({"icl_classes": 3, "many_valley": 0.2, "many_share": 1.0, "many_overlap": 1.0})
    assert class_rules.statement(numbers, 0.05, 1.0, "pending")["reading_2"] == checks.PENDING
    assert class_rules.statement(numbers, 0.05, 1.0, "")["reading_2"] == checks.CANDIDATE


def test_the_fits_not_converged_agree(tmp_path, monkeypatch):
    """replication.unconverged_fits and the checks' unconverged_recount find the same fits marked as
    not converged, in any version, under every name given, and no fit that was not fitted."""
    for module in [replication, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    tables = {
        "pool": [
            ("two_feature", "PFC", "main", "fitted", True), ("two_feature", "CA3", "strict check", "fitted", False),
            ("four_feature", "CA3", "main", "not yet estimable", None),
        ],
        "pool_without_red": [
            ("two_feature", "PFC", "SNR-only check", "fitted", False), ("two_feature", "DG", "main", "fitted", True),
        ],
    }
    for name, fit_rows in tables.items():
        pd.DataFrame(fit_rows, columns=["analysis", "fit", "version", "status", "converged"]).to_csv(
            tmp_path / f"class_fits_{name}.csv", index=False
        )
    expected = {("pool", "two_feature", "CA3"), ("pool_without_red", "two_feature", "PFC")}
    assert replication.unconverged_fits(["pool", "pool_without_red"]) == expected
    assert checks.unconverged_recount(["pool", "pool_without_red"]) == expected


def test_the_summary_check_recounts_the_summary_replication_writes(tmp_path, monkeypatch):
    """summary_problems finds nothing wrong in the summary that replication.summary_rows writes for
    made-up folds of a pool of three sessions listed out of alphabetical order: in PFC every fold
    testable and one not replicating; in CA3 a pooled candidate while the prospective fold,
    testable for three, has a frozen reading 2 that is not one (so "not yet held out"); without
    and with a fit marked as not converged in a refitted fold (CA3's two-class verdict waits) or in
    the pooled analysis (CA3's verdict on more than two waits too). It finds a summary changed in
    its count of replicated folds, and each summary written with a fit not converged when given
    none."""
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    candidate = "more than two classes (candidate)"
    rows = []
    for fit in ["PFC", "CA3"]:
        for session, training, prospective, verdict in [
            ("red", "pool_without_red", False, "replicated"),
            ("green", "pool_without_green", False, "not replicated: the refit's reading 1 is not two classes"),
            ("blue", "pooled_red_to_green", True, "replicated"),
        ]:
            rows.append({
                "analysis": "two_feature", "fit": fit, "held_out_session": session, "training_analysis": training,
                "prospective": prospective, "verdict": verdict, "testable_two": fit == "PFC", "testable_three": True,
                "gain_three_over_two_p": 0.01, "training_rand_index_three": 0.9, "detect_two_at_3_sd": 0.05,
                "detect_two_at_4_sd": 0.28, "detect_two_at_5_sd": np.nan,
            })
    columns = list(rows[0])
    table = pd.read_csv(io.StringIO(pd.DataFrame(rows, columns=columns).to_csv(index=False)))
    checks.empty_text(table, ["verdict"])
    pooled = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "CA3"], "version": "main", "reading_1": "two classes",
        "reading_2": ["no third component shown", candidate],
    })
    frozen = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "CA3"], "version": "main", "reading_1": "two classes",
        "reading_2": "no third component shown",
    })
    path = tmp_path / "class_replication_summary_pool.csv"
    for unconverged, more_than_two in [
        (set(), "not yet held out"),
        ({("pool_without_red", "two_feature", "CA3")}, "not yet held out"),
        ({("pool", "two_feature", "CA3")}, "waiting: a fit did not converge (rule 4)"),
    ]:
        summary = replication.summary_rows(rows, "pool", pooled, frozen, unconverged)
        counts = (summary[0]["testable_folds"], summary[0]["replicated_folds"], summary[0]["two_classes"])
        assert counts == (3, 2, "not replicated")
        assert summary[1]["more_than_two"] == more_than_two
        rates = "red: 3 SD 0.05, 4 SD 0.28; green: 3 SD 0.05, 4 SD 0.28; blue: 3 SD 0.05, 4 SD 0.28"
        assert summary[0]["fold_detection"] == rates  # the empty rate at 5 SD left out
        pd.DataFrame(summary, columns=replication.SUMMARY_COLUMNS).to_csv(path, index=False)
        assert checks.summary_problems(table, "pool", pooled, frozen, unconverged) == []
        if len(unconverged) > 0:
            assert len(checks.summary_problems(table, "pool", pooled, frozen, set())) > 0
    assert "summary two_feature CA3: more_than_two" in checks.summary_problems(table, "pool", pooled, frozen, set())
    changed = pd.read_csv(path)
    changed.loc[0, "replicated_folds"] = 3
    changed.to_csv(path, index=False)
    assert len(checks.summary_problems(table, "pool", pooled, frozen, unconverged)) > 0


def test_the_verdicts_of_the_folds_agree():
    """The checks' verdicts on two classes and on more than two, recounted from fold rows read back
    from a table, equal those of replication.py on the same rows as it holds them, over made-up
    folds of every kind of row (not tested, tested and testable or not, replicated or not, the
    prospective fold or not, ended in an error), pooled and frozen readings of every kind, and
    fits marked as not converged in the pooled analysis, a refitted fold, the prospective fold's
    frozen analysis or none."""
    candidate = "more than two classes (candidate)"
    pending = "more than two classes (candidate), intermediate-class check pending"
    rng = np.random.default_rng(23)
    verdicts = [
        "replicated", "not replicated: the refit's reading 1 is not two classes",
        "refit not run: two classes are not eligible in the held-out session alone",
        "not testable: the training analysis makes no claim there", "error: ValueError('a made-up failure')",
    ]
    for trial in range(400):
        rows = []
        for place, session in enumerate(["red", "green", "blue"]):
            prospective = bool(place == 2 and rng.random() < 0.7)
            training_analysis = f"pool_without_{session}"
            if prospective:
                training_analysis = "pooled_red_to_green"
            row = {
                "analysis": "two_feature", "fit": "CA3", "held_out_session": session,
                "training_analysis": training_analysis, "prospective": prospective,
            }
            if rng.random() < 0.2:
                row["verdict"] = "not tested: fewer than 10 main units"
            else:
                row["verdict"] = verdicts[int(rng.integers(len(verdicts)))]
                row["testable_two"] = bool(rng.random() < 0.6)
                row["testable_three"] = bool(rng.random() < 0.6)
                row["gain_three_over_two_p"] = float(rng.choice([0.01, 0.05, 0.2]))
                row["training_rand_index_three"] = float(rng.choice([0.5, 0.8, 0.95]))
            rows.append(row)
        unconverged = set()
        for name in ["pool", "pool_without_red", "pool_without_blue", "pooled_red_to_green"]:
            if rng.random() < 0.15:
                unconverged.add((name, "two_feature", "CA3"))
        columns = [
            "analysis", "fit", "held_out_session", "training_analysis", "prospective", "verdict", "testable_two",
            "testable_three", "gain_three_over_two_p", "training_rand_index_three",
        ]
        table = pd.read_csv(io.StringIO(pd.DataFrame(rows, columns=columns).to_csv(index=False)))
        checks.empty_text(table, ["verdict"])
        pooled_1 = str(rng.choice(["two classes", "no classes shown", ""]))
        pooled_2 = str(rng.choice(["no third component shown", "not run", candidate, pending, ""]))
        frozen_2 = str(rng.choice(["no third component shown", candidate, pending, ""]))
        by_code = replication.two_class_verdict(rows, pooled_1, "pool", unconverged)
        assert checks.two_class_verdict_recount(table, pooled_1, "pool", unconverged) == by_code, trial
        by_code = replication.third_class_verdict(rows, pooled_2, frozen_2, "pool", unconverged)
        assert checks.third_class_verdict_recount(table, pooled_2, frozen_2, "pool", unconverged) == by_code, trial


def test_the_fold_check_recounts_the_tables_replication_writes(tmp_path, monkeypatch):
    """check_leave_out passes the rows and the summary that replication.main writes for two made-up
    sessions received out of alphabetical order (test_replication.write_red_and_blue): the newest
    held out on the analysis frozen for the other, the other on a refitted fold whose tables are
    in outputs/, with every kind of row the sessions give, and the figure of the folds. The
    agreement of the training and the pooled labels is taken on each fold's training units. It
    fails the tables with one cell changed: a tested row's verdict, its agreement of the training
    and the pooled labels, its number of classes by ICL, its refit's reading 2, its refit's failed
    condition, claimed classes or claimed stability where none is claimed, its seed made not a
    whole number or off the seed rule (the fold's seed plus 1000) by one or by the next fit's
    100,000, an end of a gain's interval at the gain itself (the width of the brackets at the
    pipeline's 9,999 resamples is tested in test_gain_recount_agrees), its classifier's mark,
    counts, accuracy (out of range, or 0.01 off the accuracy run again) and p, its unmatched
    units, share and p, its class counts and shares p, its gains, a detection rate where the
    calibration has none, a row's mark of the prospective fold, its mark of a fold testable for
    three, a number in a row that holds only its reason, any of the 22 cells of a refit in the
    tested row whose refit was not run (blue's CA3); the summary's verdict, its frozen reading and
    its detection rates. It fails, as a FAIL and not an exception, a fold table without one of the
    columns of the refit's failed condition, second test, claimed classes and their stability, as
    a table written before those columns lacks them. It fails the refit's reading 1 changed with
    the verdict and the summary following it, a fold's mark of a testable fold for two classes
    changed with the summary following it, a rate left empty although its calibration cell has
    finished, with the summary following it (and passes that rate once the pool is frozen), a row
    left out, a row moved out of its place, two rows of the second fold swapped, a row of a
    session not in the pool with the summary counting it, a refitted fold without one of its
    tables, of the eight that FOLD_TABLES names, and outputs/ without any table of the pooled
    analysis or without the summary of the folds."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    for module in [classes, class_statements, replication, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [replication, checks, class_calibration, classes]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", test_replication.RED_AND_BLUE)
    test_replication.quick_held_out_tests(monkeypatch)
    for name, value in [
        ("TEST_DATA_SETS", 19), ("STABILITY_SUBSETS", 10), ("CLASSIFIER_SHUFFLES", 39), ("CLASSIFIER_REPEATS", 1),
        ("GAIN_RESAMPLES", 999), ("REPLICATION_SHUFFLES", 99),
        ("OWN_RESAMPLES", 2000),  # fewer of the checks' own resamples widen their brackets; no change below is near an edge
    ]:
        monkeypatch.setattr(checks, name, value)
    test_replication.write_red_and_blue(outputs)
    table = classes.load_table(["red", "blue"])
    frozen = test_replication.made_up_two_feature_model(table, ["red"], 1)
    with open(tmp_path / "models" / "class_model_red.json", "w", encoding="utf-8") as f:
        json.dump(frozen, f)
    frozen_statements = test_replication.made_up_statements(frozen, "two classes", "no third component shown")
    frozen_statements.to_csv(tmp_path / "models" / "class_statements_red.csv", index=False)
    plan = class_calibration.file_hash("models/class_model_red.json") + "\n"
    plan = plan + class_calibration.file_hash("models/class_statements_red.csv") + "\n"
    (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
    fold = "pooled_red_to_blue_without_red"
    for name, sessions_fitted, seed in [(fold, ["blue"], 2), ("pooled_red_to_blue", ["red", "blue"], 3)]:
        model = test_replication.made_up_two_feature_model(table, sessions_fitted, seed)
        with open(outputs / f"class_model_{name}.json", "w", encoding="utf-8") as f:
            json.dump(model, f)
        test_replication.made_up_statements(model, "two classes", "no third component shown").to_csv(
            outputs / f"class_statements_{name}.csv", index=False
        )
        fits = pd.DataFrame({"analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "status": ["fitted"], "converged": [True]})
        fits.to_csv(outputs / f"class_fits_{name}.csv", index=False)
    for pattern in ["class_units_{}.csv", "class_summary_{}.csv", "class_intermediate_{}.csv", "class_versions_{}.csv", "class_agreement_{}.csv"]:
        (outputs / pattern.format(fold)).write_text("analysis,fit\n", encoding="utf-8")
    pooled_tables = [  # the pooled analysis's other tables, which rule 14's order writes before the folds
        "class_units_{}.csv", "class_summary_{}.csv", "class_intermediate_{}.csv", "class_versions_{}.csv",
        "class_agreement_{}.csv", "class_outside_{}.csv", "class_outside_by_class_{}.csv",
    ]
    for pattern in pooled_tables:
        (outputs / pattern.format("pooled_red_to_blue")).write_text("analysis,fit\n", encoding="utf-8")
    adopted = test_replication.made_up_adopted()
    monkeypatch.setattr(replication, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(checks, "adopted_rows", lambda: adopted)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(replication, "run_fold", lambda training, name: None)  # its tables are written above
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)
    agreements = []
    agreement_recount = checks.training_agreement_recount

    def agreement_kept(model, pooled_model, analysis, fit, features_of_units, classes_count):
        """The checks' training agreement, keeping the sessions and the number of the units it is
        taken on, beside the training model's sessions and its fit's units."""
        taken_on = (sorted(set(features_of_units.session)), len(features_of_units))
        agreements.append((taken_on, (model["sessions"], model["fits"][analysis][fit]["units"])))
        return agreement_recount(model, pooled_model, analysis, fit, features_of_units, classes_count)

    monkeypatch.setattr(checks, "training_agreement_recount", agreement_kept)
    replication.main(["red", "blue"])
    assert (outputs / "class_replication_pooled_red_to_blue.png").exists()
    assert checks.check_leave_out(["red", "blue"])
    assert len(agreements) == 6  # two classes and three in each of the three tested rows
    for taken_on, training in agreements:
        assert taken_on == training
    rows_path = outputs / "class_replication_pooled_red_to_blue.csv"
    summary_path = outputs / "class_replication_summary_pooled_red_to_blue.csv"
    rows = pd.read_csv(rows_path)
    summary = pd.read_csv(summary_path)
    assert len(rows) == 2 * 3 * 4  # held-out sessions, analyses with statements, areas of the pool
    by_fit = {}
    for row in rows.itertuples():
        by_fit[(row.held_out_session, row.analysis, row.fit)] = row
    assert by_fit[("blue", "two_feature", "PFC")].training_analysis == "red"
    assert by_fit[("red", "two_feature", "PFC")].training_analysis == fold
    assert by_fit[("blue", "two_feature", "CA3")].verdict == "refit not run: two classes are not eligible in the held-out session alone"
    assert by_fit[("blue", "two_feature", "DG")].verdict == "not tested: fewer than 10 main units"
    assert by_fit[("red", "two_feature", "OFC")].verdict == "not tested: the area is not analysed in the training sessions"
    assert by_fit[("red", "two_feature", "CA3")].verdict == "not tested: the training analysis has no fit there"
    blue_pfc = rows.index[(rows.held_out_session == "blue") & (rows.analysis == "two_feature") & (rows.fit == "PFC")][0]
    red_pfc = rows.index[(rows.held_out_session == "red") & (rows.analysis == "two_feature") & (rows.fit == "PFC")][0]
    blue_ofc = rows.index[(rows.held_out_session == "blue") & (rows.analysis == "two_feature") & (rows.fit == "OFC")][0]
    blue_ca3 = rows.index[(rows.held_out_session == "blue") & (rows.analysis == "two_feature") & (rows.fit == "CA3")][0]

    def check_fails(path, changed):
        """Whether check_leave_out fails with the table at path replaced by `changed`; the file is
        put back as it was."""
        original = path.read_bytes()
        changed.to_csv(path, index=False)
        passed = checks.check_leave_out(["red", "blue"])
        path.write_bytes(original)
        return not passed

    assert (rows.loc[blue_pfc, "verdict"], rows.loc[red_pfc, "verdict"]) == ("replicated", "replicated")
    assert rows.loc[red_pfc, "held_out_reading_2"] == "not testable"  # 50 units: three classes not eligible
    for place, column, value in [
        (blue_pfc, "verdict", "not replicated: the refit's reading 1 is not two classes"),
        (blue_pfc, "training_rand_index_two", rows.loc[blue_pfc, "training_rand_index_two"] - 0.1),
        (red_pfc, "held_out_icl_classes", rows.loc[red_pfc, "held_out_icl_classes"] + 1),
        (red_pfc, "held_out_reading_2", "no third component shown"),
        (red_pfc, "refit_seed", rows.loc[red_pfc, "refit_seed"] + 0.5),
        (red_pfc, "refit_seed", rows.loc[red_pfc, "refit_seed"] + 1),  # a whole number off the seed rule
        (blue_pfc, "refit_seed", rows.loc[blue_pfc, "refit_seed"] + 100_000),  # the seed of the next fit
        (red_pfc, "held_out_failed_condition", "not stable over subsets"),  # a condition where reading 2 names none
        (red_pfc, "held_out_many_share", 0.9),  # a stability of claimed classes where no claim is made
        (red_pfc, "held_out_claimed_classes", 3),
        (red_pfc, "gain_two_over_one_low", rows.loc[red_pfc, "gain_two_over_one_gain"]),  # an interval end at the gain
        (blue_pfc, "sessions_differ", True),
        (blue_pfc, "classifier_shuffles", 40),
        (blue_pfc, "classifier_repeats", 2),
        (blue_pfc, "classifier_accuracy", 1.5),
        (blue_pfc, "classifier_accuracy", rows.loc[blue_pfc, "classifier_accuracy"] + 0.01),
        (blue_pfc, "classifier_p", 0.9125),  # off the grid of 1/40
        (red_pfc, "unmatched_p", 0.5),
        (red_pfc, "unmatched_units", rows.loc[red_pfc, "unmatched_units"] + 1),
        (red_pfc, "unmatched_share", rows.loc[red_pfc, "unmatched_share"] + 0.02),
        (red_pfc, "training_units_classes", rows.loc[blue_pfc, "training_units_classes"]),
        (red_pfc, "held_out_classes", rows.loc[blue_pfc, "held_out_classes"]),
        (blue_pfc, "class_shares_p", 0.5),
        (blue_pfc, "gain_two_over_one_gain", rows.loc[blue_pfc, "gain_two_over_one_gain"] + 0.1),
        (blue_pfc, "gain_three_over_two_gain", 0.1),  # a gain where the training model has no three-class mixture
        (blue_pfc, "detect_two_at_3_sd", 0.5),  # a rate where the calibration has none
        (red_pfc, "prospective", True),
        (blue_pfc, "testable_three", True),  # three classes not eligible in red's 50 units; no reading a candidate
        (blue_ofc, "held_out_units", 15),
    ]:
        changed = rows.copy()
        changed[column] = changed[column].astype(object)
        changed.loc[place, column] = value
        assert check_fails(rows_path, changed), column
    refit_cells = [  # the cells of the held-out session fitted alone, empty in blue's CA3 row (refit not run)
        "held_out_reading_1", "held_out_reading_2", "held_out_failed_condition", "held_out_bic_classes",
        "held_out_icl_classes", "held_out_p_one_two", "held_out_drawn_one_two", "held_out_gain_one_two",
        "held_out_two_valley", "held_out_two_share", "held_out_two_overlap", "held_out_p_two_three",
        "held_out_drawn_two_three", "held_out_gain_two_three", "held_out_fits_gain_two_three", "held_out_claimed_classes",
        "held_out_many_valley", "held_out_many_share", "held_out_many_overlap", "held_out_subsets", "refit_seed",
        "rand_index",
    ]
    assert checks.REFIT_COLUMNS == refit_cells
    for column in refit_cells:
        assert pd.isna(rows.loc[blue_ca3, column]), column
        value = 2
        if column in ["held_out_reading_1", "held_out_reading_2", "held_out_failed_condition"]:
            value = "two classes"
        changed = rows.copy()
        changed[column] = changed[column].astype(object)
        changed.loc[blue_ca3, column] = value
        assert check_fails(rows_path, changed), column
    for column in [  # the columns that a fold table written before them lacks (step 5's first, for one)
        "held_out_failed_condition", "held_out_drawn_two_three", "held_out_gain_two_three",
        "held_out_fits_gain_two_three", "held_out_claimed_classes", "held_out_many_valley",
        "held_out_many_share", "held_out_many_overlap",
    ]:
        assert check_fails(rows_path, rows.drop(columns=[column])), column  # a FAIL, not an exception
    assert check_fails(rows_path, rows.drop(index=blue_ca3))
    assert check_fails(rows_path, pd.concat([rows.drop(index=blue_pfc), rows.loc[[blue_pfc]]]))  # a row moved to the end
    order = list(rows.index)
    order[blue_pfc], order[blue_ofc] = order[blue_ofc], order[blue_pfc]
    assert check_fails(rows_path, rows.loc[order])  # two rows of the second fold swapped
    pfc = summary.index[(summary.analysis == "two_feature") & (summary.fit == "PFC")][0]

    def both_fail(changed_rows, changed_summary):
        """Whether check_leave_out fails with both tables replaced; both are put back as they were."""
        rows_written = rows_path.read_bytes()
        summary_written = summary_path.read_bytes()
        changed_rows.to_csv(rows_path, index=False)
        changed_summary.to_csv(summary_path, index=False)
        passed = checks.check_leave_out(["red", "blue"])
        rows_path.write_bytes(rows_written)
        summary_path.write_bytes(summary_written)
        return not passed

    written = (summary.loc[pfc, "two_classes"], summary.loc[pfc, "two_classes_folds"])
    assert written == ("replicated", "2 of 2 testable folds (of 2)")
    failed = "not replicated: the refit's reading 1 is not two classes"
    flipped = rows.copy()  # blue's refit read as two components, with its verdict and the summary following it
    for column in ["held_out_reading_1", "verdict"]:
        flipped[column] = flipped[column].astype(object)
    flipped.loc[blue_pfc, "held_out_reading_1"] = checks.TWO_COMPONENTS
    flipped.loc[blue_pfc, "verdict"] = failed
    following = summary.copy()
    for column in ["two_classes", "two_classes_folds", "fold_verdicts"]:
        following[column] = following[column].astype(object)
    following.loc[pfc, "two_classes"] = "not replicated"
    following.loc[pfc, "replicated_folds"] = 1
    following.loc[pfc, "two_classes_folds"] = "1 of 2 testable folds (of 2)"
    following.loc[pfc, "fold_verdicts"] = summary.loc[pfc, "fold_verdicts"].replace("blue: replicated", f"blue: {failed}")
    assert both_fail(flipped, following)
    unmarked = rows.copy()  # red's fold not marked testable for two classes, with the summary following it
    unmarked["testable_two"] = unmarked["testable_two"].astype(object)
    unmarked.loc[red_pfc, "testable_two"] = False
    counted_once = summary.copy()
    counted_once["two_classes_folds"] = counted_once["two_classes_folds"].astype(object)
    counted_once.loc[pfc, "testable_folds"] = 1
    counted_once.loc[pfc, "replicated_folds"] = 1
    counted_once.loc[pfc, "two_classes_folds"] = "1 of 1 testable folds (of 2)"
    assert both_fail(unmarked, counted_once)
    emptied = rows.copy()  # a rate whose calibration cell has finished (84 of 300 at 51 units) left empty...
    emptied.loc[red_pfc, "detect_two_at_4_sd"] = np.nan
    without_it = summary.copy()  # ...with the summary following it
    without_it["fold_detection"] = without_it["fold_detection"].astype(object)
    parts = []
    for place in [red_pfc, blue_pfc]:
        rates = replication.detection_text(emptied.loc[place].to_dict())
        if rates != "":
            parts.append(f"{emptied.loc[place, 'held_out_session']}: {rates}")
    without_it.loc[pfc, "fold_detection"] = "; ".join(parts)
    assert both_fail(emptied, without_it)
    frozen_record = tmp_path / "models" / "class_replication_pooled_red_to_blue.csv"
    frozen_record.write_text("", encoding="utf-8")
    assert not both_fail(emptied, without_it)  # a frozen pool keeps a rate that was empty when it was frozen
    frozen_record.unlink()
    blue_dg = rows.index[(rows.held_out_session == "blue") & (rows.analysis == "two_feature") & (rows.fit == "DG")][0]
    green = rows.loc[[blue_dg]].copy()  # a fold of a session not in the pool, counted in the summary as well
    green["held_out_session"] = "green"
    green["prospective"] = False
    dg = summary.index[(summary.analysis == "two_feature") & (summary.fit == "DG")][0]
    counted = summary.copy()
    for column in ["two_classes_folds", "fold_verdicts"]:
        counted[column] = counted[column].astype(object)
    counted.loc[dg, "folds"] = 3
    counted.loc[dg, "two_classes_folds"] = "0 of 0 testable folds (of 3)"
    counted.loc[dg, "fold_verdicts"] = counted.loc[dg, "fold_verdicts"] + "; green: " + green.verdict.iloc[0]
    assert both_fail(pd.concat([rows, green], ignore_index=True), counted)
    assert checks.FOLD_TABLES == [
        "class_fits_{}.csv", "class_units_{}.csv", "class_summary_{}.csv", "class_model_{}.json", "class_intermediate_{}.csv",
        "class_statements_{}.csv", "class_versions_{}.csv", "class_agreement_{}.csv",
    ]  # a refitted fold's eight tables, which check_leave_out needs in outputs/
    for column, value in [
        ("two_classes", "not tested by leaving sessions out"), ("prospective_reading_1", "no classes shown"),
        ("fold_detection", "red: 0.71; blue: 0.71"),
    ]:
        changed = summary.copy()
        changed[column] = changed[column].astype(object)
        changed.loc[pfc, column] = value
        assert check_fails(summary_path, changed), column
    versions_path = outputs / f"class_versions_{fold}.csv"
    versions_path.unlink()
    assert not checks.check_leave_out(["red", "blue"])
    versions_path.write_text("analysis,fit\n", encoding="utf-8")
    assert checks.check_leave_out(["red", "blue"])
    needed = [
        "class_model_pooled_red_to_blue.json", "class_statements_pooled_red_to_blue.csv",
        "class_fits_pooled_red_to_blue.csv", "class_replication_summary_pooled_red_to_blue.csv",
    ]
    for pattern in pooled_tables:
        needed.append(pattern.format("pooled_red_to_blue"))
    for file_name in needed:  # every table of the pooled analysis, and the summary of the folds
        file_path = outputs / file_name
        kept = file_path.read_bytes()
        file_path.unlink()
        assert not checks.check_leave_out(["red", "blue"]), file_name  # a FAIL, not an exception
        file_path.write_bytes(kept)
    assert checks.check_leave_out(["red", "blue"])


def test_the_fold_check_recounts_claims_settings_gates_and_fits_not_converged(tmp_path, monkeypatch):
    """check_leave_out passes the tables that replication.main writes for the two made-up sessions
    of test_replication.write_red_and_blue when the folds read otherwise than in the test above:
    the frozen analysis of red makes no claim, and one of blue's 40 PFC units lacks a feature; the
    refitted fold reads "no classes shown" in PFC under a stricter setting (level 0.04, valley
    limit 0.999), with three classes eligible and a fit marked as not converged there, and has a
    fit in CA3; 3 of blue's 12 CA3 units lack a feature; red's peak decay is unreliable in CA3;
    and the calibration plans 45 units, nearer blue's 39 measured PFC units than red's 50. The
    rows and the summary follow each of these: the marks of a testable fold, the refit's reading
    under the training setting (and the check reads each tested row under its training
    analysis's setting), the reasons of the rows not tested, the held-out units that lack a
    feature, the summary's counts and its wait, and the detection rate at the held-out session's
    size."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    for module in [classes, class_statements, replication, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [replication, checks, class_calibration, classes]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", test_replication.RED_AND_BLUE)
    test_replication.quick_held_out_tests(monkeypatch)
    for name, value in [
        ("TEST_DATA_SETS", 19), ("STABILITY_SUBSETS", 10), ("CLASSIFIER_SHUFFLES", 39), ("CLASSIFIER_REPEATS", 1),
        ("GAIN_RESAMPLES", 999), ("REPLICATION_SHUFFLES", 99), ("OWN_RESAMPLES", 2000),
    ]:
        monkeypatch.setattr(checks, name, value)
    sizes = {2: [45, 51, 100], 4: [100, 217], 9: [350, 500]}
    for module in [checks, class_calibration]:
        monkeypatch.setattr(module, "GATING_SIZES", sizes)
    test_replication.write_red_and_blue(outputs)
    features_table = pd.read_csv(outputs / "features_blue.csv")
    for place in [0, 40, 41, 42]:  # blue's first PFC unit and its first three CA3 units
        features_table.loc[place, "peak_decay_ms"] = np.nan
    features_table.to_csv(outputs / "features_blue.csv", index=False)
    reliability = pd.read_csv(outputs / "feature_reliability_red.csv")
    unreliable = (reliability.area == "CA3") & (reliability.feature == "peak_decay_ms")
    reliability.loc[unreliable, "halves_correlation"] = 0.3
    reliability.loc[unreliable, "reliability"] = 2 * 0.3 / 1.3
    reliability.to_csv(outputs / "feature_reliability_red.csv", index=False)
    table = classes.load_table(["red", "blue"])
    frozen = test_replication.made_up_two_feature_model(table, ["red"], 1)
    with open(tmp_path / "models" / "class_model_red.json", "w", encoding="utf-8") as f:
        json.dump(frozen, f)
    test_replication.made_up_statements(frozen, "no claim", "no claim").to_csv(
        tmp_path / "models" / "class_statements_red.csv", index=False
    )
    plan = class_calibration.file_hash("models/class_model_red.json") + "\n"
    plan = plan + class_calibration.file_hash("models/class_statements_red.csv") + "\n"
    (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
    fold = "pooled_red_to_blue_without_red"
    fold_model = test_replication.made_up_two_feature_model(table, ["blue"], 2)
    saved = fold_model["fits"]["two_feature"]["PFC"]
    blue_units = table[table.session == "blue"].reset_index(drop=True)
    units, points, lacking = replication.fit_points(blue_units, "two_feature", "PFC", fold_model["scaling"])
    three = classes.number_by_width(mixture.fit_mixture(points, 3, 5, 4), points, units.trough_to_peak_ms.to_numpy())
    saved["numbers"]["3"] = classes.plain(three)
    saved["eligible"] = [1, 2, 3]
    fold_model["fits"]["two_feature"]["CA3"] = json.loads(json.dumps(saved))  # a fit where red's units make no claim
    with open(outputs / f"class_model_{fold}.json", "w", encoding="utf-8") as f:
        json.dump(fold_model, f)
    fold_statements = test_replication.made_up_statements(fold_model, "no classes shown", "not run")
    fold_statements["level"] = 0.04
    fold_statements["valley_limit"] = 0.999
    fold_statements.to_csv(outputs / f"class_statements_{fold}.csv", index=False)
    fits = pd.DataFrame({
        "analysis": "two_feature", "fit": "PFC", "version": ["main", "strict check"], "status": "fitted",
        "converged": [True, False],
    })
    fits.to_csv(outputs / f"class_fits_{fold}.csv", index=False)
    for pattern in ["class_units_{}.csv", "class_summary_{}.csv", "class_intermediate_{}.csv", "class_versions_{}.csv", "class_agreement_{}.csv"]:
        (outputs / pattern.format(fold)).write_text("analysis,fit\n", encoding="utf-8")
    pooled = test_replication.made_up_two_feature_model(table, ["red", "blue"], 3)
    with open(outputs / "class_model_pooled_red_to_blue.json", "w", encoding="utf-8") as f:
        json.dump(pooled, f)
    test_replication.made_up_statements(pooled, "two classes", "no third component shown").to_csv(
        outputs / "class_statements_pooled_red_to_blue.csv", index=False
    )
    pooled_fits = pd.DataFrame({
        "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "status": ["fitted"], "converged": [True],
    })
    pooled_fits.to_csv(outputs / "class_fits_pooled_red_to_blue.csv", index=False)
    for pattern in [  # the pooled analysis's other tables, which check_leave_out needs once the folds are written
        "class_units_{}.csv", "class_summary_{}.csv", "class_intermediate_{}.csv", "class_versions_{}.csv",
        "class_agreement_{}.csv", "class_outside_{}.csv", "class_outside_by_class_{}.csv",
    ]:
        (outputs / pattern.format("pooled_red_to_blue")).write_text("analysis,fit\n", encoding="utf-8")
    adopted = test_replication.made_up_adopted()
    at_45 = adopted[adopted.units == 51].copy()
    at_45["units"] = 45
    at_45.loc[at_45.truth == "two_classes", "two_classes"] = 60
    adopted = pd.concat([at_45, adopted], ignore_index=True)
    monkeypatch.setattr(replication, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(checks, "adopted_rows", lambda: adopted)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(replication, "run_fold", lambda training, name: None)  # its tables are written above
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(replication, "plot_panels", lambda pool_name, panels: None)
    replication.main(["red", "blue"])
    rows = pd.read_csv(outputs / "class_replication_pooled_red_to_blue.csv")
    by_fit = {}
    for row in rows.itertuples():
        by_fit[(row.held_out_session, row.analysis, row.fit)] = row
    red_pfc = by_fit[("red", "two_feature", "PFC")]
    blue_pfc = by_fit[("blue", "two_feature", "PFC")]
    assert red_pfc.held_out_reading_1 == "no classes shown"  # under the fold's level of 0.04
    assert red_pfc.verdict == "not replicated: the training reading 1 is not two classes"
    assert (checks.mark(red_pfc.testable_two), checks.mark(red_pfc.testable_three)) == (True, True)
    assert (checks.mark(blue_pfc.testable_two), checks.mark(blue_pfc.testable_three)) == (False, False)
    assert (blue_pfc.held_out_units, blue_pfc.held_out_no_features, blue_pfc.detect_two_at_4_sd) == (39, 1, 0.2)
    assert red_pfc.detect_two_at_4_sd == 84 / 300  # 50 units, nearest 51
    assert by_fit[("blue", "two_feature", "CA3")].verdict == "not tested: 3 of 12 main units lack a feature"
    assert by_fit[("red", "two_feature", "CA3")].verdict == "no claim: reliability of peak_decay_ms is 0.46 in red"
    summary = pd.read_csv(outputs / "class_replication_summary_pooled_red_to_blue.csv")
    pfc = summary[(summary.analysis == "two_feature") & (summary.fit == "PFC")].iloc[0]
    assert (pfc.testable_folds, pfc.replicated_folds, pfc.two_classes) == (1, 0, "waiting: a fit did not converge (rule 4)")
    settings = []
    row_problems = checks.held_out_row_problems

    def row_problems_kept(row, saved_fit, analysis, training_points, held_out_points, calibration, level, valley_limit, seed, frozen):
        """The checks' recount of a tested row, keeping the setting it reads the row under."""
        settings.append((row["held_out_session"], row["fit"], level, valley_limit))
        return row_problems(
            row, saved_fit, analysis, training_points, held_out_points, calibration, level, valley_limit, seed, frozen
        )

    monkeypatch.setattr(checks, "held_out_row_problems", row_problems_kept)
    assert checks.check_leave_out(["red", "blue"])
    assert sorted(settings) == [("blue", "PFC", 0.05, 1.0), ("red", "PFC", 0.04, 0.999)]


# Three made-up sessions in the order received; green analyses the hippocampal probe only. The fits
# of green and blue are CA3, DG, PFC and all areas; sorted (blue, green) they list CA3 second, and
# the pool's fits (red analyses OFC) list it third.
RED_GREEN_BLUE = {
    "red": {"probes": {"PFC": ["PFC", "OFC"], "HPC": ["CA3", "DG"]}},
    "green": {"probes": {"HPC": ["CA3", "DG"]}},
    "blue": {"probes": {"PFC": ["PFC"], "HPC": ["CA3", "DG"]}},
}
# (session, probe, area, narrow units, broad units, seed of made_up_table) of green's units
GREEN_UNITS = [("green", "HPC", "CA3", 15, 20, 38), ("green", "HPC", "DG", 14, 21, 39)]


def test_a_fold_seed_comes_from_its_training_sessions_fits_in_their_order(tmp_path, monkeypatch):
    """replication.main holds red, green and blue out in turn, nothing frozen, each on a refitted
    fold of the other two. Red's 35 CA3 units are held out on green and blue, whose fits list CA3
    first: the refit's seed is 500,000,000 + 10,000,000 (two features) + 100,000 (the first fit)
    + 1000. check_leave_out passes the tables written. Would catch the fold's seed taken from the
    pool's fits (CA3 third) or from the training sessions sorted (CA3 second), in replication.py or
    in checks.py."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    for module in [classes, class_statements, replication, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [replication, checks, class_calibration, classes]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", RED_GREEN_BLUE)
    monkeypatch.setattr(test_replication, "RED_AND_BLUE", RED_GREEN_BLUE)
    monkeypatch.setattr(test_replication, "RED_AND_BLUE_UNITS", test_replication.RED_AND_BLUE_UNITS + GREEN_UNITS)
    test_replication.quick_held_out_tests(monkeypatch)
    for name, value in [
        ("TEST_DATA_SETS", 19), ("STABILITY_SUBSETS", 10), ("CLASSIFIER_SHUFFLES", 39), ("CLASSIFIER_REPEATS", 1),
        ("GAIN_RESAMPLES", 999), ("REPLICATION_SHUFFLES", 99), ("OWN_RESAMPLES", 2000),
    ]:
        monkeypatch.setattr(checks, name, value)
    test_replication.write_red_and_blue(outputs)
    pool = ["red", "green", "blue"]
    table = classes.load_table(pool)
    fitted = {  # the pooled analysis and its three refitted folds
        "pooled_red_to_blue": pool, "pooled_red_to_blue_without_red": ["green", "blue"],
        "pooled_red_to_blue_without_green": ["red", "blue"], "pooled_red_to_blue_without_blue": ["red", "green"],
    }
    seed = 2
    for name, sessions_fitted in fitted.items():
        model = test_replication.made_up_two_feature_model(table, sessions_fitted, seed)
        seed += 1
        with open(outputs / f"class_model_{name}.json", "w", encoding="utf-8") as f:
            json.dump(model, f)
        statements = test_replication.made_up_statements(model, "two classes", "no third component shown")
        statements.to_csv(outputs / f"class_statements_{name}.csv", index=False)
        fits = pd.DataFrame({
            "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "status": ["fitted"], "converged": [True],
        })
        fits.to_csv(outputs / f"class_fits_{name}.csv", index=False)
        for pattern in [
            "class_units_{}.csv", "class_summary_{}.csv", "class_intermediate_{}.csv", "class_versions_{}.csv",
            "class_agreement_{}.csv",
        ]:
            (outputs / pattern.format(name)).write_text("analysis,fit\n", encoding="utf-8")
    for pattern in ["class_outside_{}.csv", "class_outside_by_class_{}.csv"]:
        (outputs / pattern.format("pooled_red_to_blue")).write_text("analysis,fit\n", encoding="utf-8")
    adopted = test_replication.made_up_adopted()
    monkeypatch.setattr(replication, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(checks, "adopted_rows", lambda: adopted)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(replication, "run_fold", lambda training, name: None)  # its tables are written above
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(replication, "plot_panels", lambda pool_name, panels: None)
    replication.main(pool)
    rows = pd.read_csv(outputs / "class_replication_pooled_red_to_blue.csv")
    red_ca3 = rows[(rows.held_out_session == "red") & (rows.analysis == "two_feature") & (rows.fit == "CA3")].iloc[0]
    assert red_ca3.training_analysis == "pooled_red_to_blue_without_red"
    assert red_ca3.refit_seed == 500_000_000 + 10_000_000 + 100_000 + 1000
    assert checks.check_leave_out(pool)


def test_the_statements_check_counts_a_rate_kept_empty_by_the_freeze_apart(tmp_path, monkeypatch, capsys):
    """check_class_statements on one made-up two-feature fit of 51 units in its three tested
    versions, with every recount other than the detection rates stood in for. A rate left empty
    while its calibration cell is unfinished is counted as pending, in a frozen analysis too; a
    rate left empty whose cell has finished fails the check, and passes in a frozen analysis,
    counted as kept empty by the freeze and not as pending. Would catch the frozen mark not used,
    or a rate kept empty by the freeze counted as pending."""
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    keys = []
    for unit in range(51):
        keys.append(f"first PFC {unit}")
    features = pd.DataFrame({"trough_to_peak_ms": np.linspace(0.2, 0.8, 51)}, index=keys)
    monkeypatch.setattr(checks, "load_round", lambda sessions: (None, features, None, None))
    monkeypatch.setattr(checks, "analysed_areas", lambda sessions: ["PFC"])
    monkeypatch.setattr(checks, "version_keys", lambda *arguments: keys)
    monkeypatch.setattr(checks, "gated_sessions_recount", lambda *arguments: ["first"])
    monkeypatch.setattr(checks, "no_claim_reason_recount", lambda *arguments: "")
    monkeypatch.setattr(checks, "scaled_points", lambda *arguments: np.zeros((51, 2)))
    monkeypatch.setattr(checks, "statement_number_problems", lambda *arguments: [])
    monkeypatch.setattr(
        checks, "expected_readings", lambda row, level, valley_limit, check: (row.reading_1, row.reading_2, row.failed_condition)
    )
    calibration_rows = []
    for truth, counted in checks.DETECTION_TRUTHS.values():
        calibration_rows.append({
            "dimensions": 2, "truth": truth, "units": 51, "repeats_planned": 100, "repeats_done": 100,
            "level": 0.05, "valley_limit": 1.0, "two_classes": 28, "more_than_two": 3,
        })
    finished = pd.DataFrame(calibration_rows)
    unfinished = finished.copy()
    unfinished.loc[unfinished.truth == "two_classes", "repeats_done"] = 99
    fits_rows = []
    statement_rows = []
    for version in checks.TESTED_VERSIONS:
        for classes_count, bic in [(1, 300.0), (2, 310.0)]:
            fits_rows.append({
                "analysis": "two_feature", "fit": "PFC", "version": version, "status": "fitted", "classes": classes_count,
                "units": 51, "bic": bic, "icl": bic, "smallest_class": 20, "dip": 0.05, "dip_p": 0.3,
            })
        fragile = np.nan
        if version == "main":
            fragile = False
        row = {
            "analysis": "two_feature", "fit": "PFC", "version": version, "level": 0.05, "valley_limit": 1.0,
            "units": 51, "reading_1": "no classes shown", "reading_2": "not run", "failed_condition": "",
            "fragile_reading_1": fragile, "fragile_reading_2": fragile, "extra_classes": "",
        }
        for column in checks.STATEMENT_NUMBERS:
            row[column] = np.nan
        row.update({
            "eligible": "1 2", "bic_classes": 1, "icl_classes": 1, "two_eligible": True, "three_eligible": False,
            "dip": 0.05, "dip_p": 0.3,
        })
        for column, (truth, counted) in checks.DETECTION_TRUTHS.items():
            row[column] = 28 / 100
            if counted == "more_than_two":
                row[column] = 3 / 100
        statement_rows.append(row)
    pd.DataFrame(fits_rows).to_csv(tmp_path / "class_fits_made_up.csv", index=False)
    statements = pd.DataFrame(statement_rows)
    statements.loc[0, "detect_two_at_4_sd"] = np.nan  # the main version's rate of the cell two_classes at 51 units
    saved = {"numbers": {"2": {}}}
    model = {"scaling": {}, "fits": {"two_feature": {"PFC": {
        "numbers": {"2": {}}, "other_versions": {"strict check": saved, "SNR-only check": saved},
    }}}}
    with open(tmp_path / "class_model_made_up.json", "w", encoding="utf-8") as f:
        json.dump(model, f)
    monkeypatch.setattr(checks, "adopted_rows", lambda: finished)
    statements.to_csv(tmp_path / "class_statements_made_up.csv", index=False)
    assert not checks.check_class_statements(["first"], "made_up", False)
    assert capsys.readouterr().out == "FAIL  class statements: 1 problems, first: two_feature PFC main: detect_two_at_4_sd\n"
    assert checks.check_class_statements(["first"], "made_up", True)
    assert capsys.readouterr().out == (
        "PASS  class statements: 3 statements of 1 fits re-derived; 0 detection rates pending; "
        "1 kept empty by the freeze; 0 fits waited for a size calibrated since\n"
    )
    monkeypatch.setattr(checks, "adopted_rows", lambda: unfinished)
    statements.loc[[1, 2], "detect_two_at_4_sd"] = np.nan  # every rate of that cell, now unfinished
    statements.to_csv(tmp_path / "class_statements_made_up.csv", index=False)
    for frozen in [False, True]:
        assert checks.check_class_statements(["first"], "made_up", frozen)
        assert capsys.readouterr().out == (
            "PASS  class statements: 3 statements of 1 fits re-derived; 3 detection rates pending; "
            "0 kept empty by the freeze; 0 fits waited for a size calibrated since\n"
        )


def test_every_later_chain_table_is_checked(tmp_path, monkeypatch):
    """check_chain_tables reads the table of every later session against the first session of
    the pool: a later session without one fails the check although another later session's
    table is there, and so does a blocking table of any later session."""
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    sessions = ["first", "second", "third"]
    header = "probe,fact,reference,new,blocking\n"
    (tmp_path / "class_chain_third_against_first.csv").write_text(header, encoding="utf-8")
    assert not checks.check_chain_tables(sessions)
    (tmp_path / "class_chain_second_against_first.csv").write_text(
        header + "PFC,HighpassFilterRecording freq_min,300,150,True\n", encoding="utf-8"
    )
    assert not checks.check_chain_tables(sessions)
    (tmp_path / "class_chain_second_against_first.csv").write_text(header, encoding="utf-8")
    assert checks.check_chain_tables(sessions)


def test_a_wrong_mark_in_a_chain_table_fails_the_check(tmp_path, monkeypatch):
    """A row of a fact that is recorded only, marked as making the session a different chain, is
    a wrong mark, and so is a mark that is neither True nor False: the chain check fails although
    no row makes the session a different chain."""
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    path = tmp_path / "class_chain_second_against_first.csv"
    path.write_text("probe,fact,reference,new,blocking\nPFC,gain (uV per bit),2.3438,4.6875,True\n", encoding="utf-8")
    assert checks.chain_table_problems(path) == ["chain table, PFC gain (uV per bit): the blocking mark"]
    assert not checks.check_chain_tables(["first", "second"])
    path.write_text("probe,fact,reference,new,blocking\nPFC,gain (uV per bit),2.3438,4.6875,\n", encoding="utf-8")
    assert checks.chain_table_problems(path) == ["chain table, PFC gain (uV per bit): the blocking mark"]


# Every check that checks.main runs, each stood in for by a recorder in the tests below
MAIN_CHECKS = [
    "check_regression", "check_earlier_tables", "check_lower_bound", "check_features_table", "check_firing",
    "check_report", "check_reliability", "check_chain_tables", "check_class_fits",
    "check_class_units", "check_class_model", "check_class_statements", "check_class_versions",
    "check_class_outside", "check_class_intermediate", "check_prospective_fold", "check_leave_out",
    "check_calibration",
]
FOLDS_LINE = "The prospective fold, the folds of the pool and the calibration:"  # printed before their checks
PER_SESSION_CHECKS = MAIN_CHECKS[:7]  # the checks of each session's own tables, in the order checks.main runs them
CLASS_CHECKS = [
    "check_class_fits", "check_class_units", "check_class_model", "check_class_statements", "check_class_versions",
    "check_class_outside", "check_class_intermediate",
]


def recorder(calls, check_name):
    """A stand-in for one check that records what it was given in calls[check_name], prints the
    check's name and passes."""
    def record(*arguments):
        calls[check_name].append(arguments)
        print(check_name)
        return True
    return record


def recorded_calls(monkeypatch, sessions):
    """What each check was given when checks.main ran on these sessions, with every check that
    checks.main runs stood in for by a recorder and each session's recordings by a text that
    names the session."""
    calls = {}
    for check_name in MAIN_CHECKS:
        calls[check_name] = []
        monkeypatch.setattr(checks, check_name, recorder(calls, check_name))
    monkeypatch.setattr(checks, "load_analyzers", lambda session: {"probe": f"analyzer of {session}"})
    checks.main(sessions)
    return calls


def test_checks_main_checks_the_chain_the_pooled_tables_and_the_folds(tmp_path, monkeypatch, capsys):
    """checks.main gives the chain check the sessions it is given; each class check those sessions
    with the pool's name, and each but the outside checks every refitted fold's training sessions
    with the fold's name, in the pool's order; the two class checks that recount from the
    recordings every session's recordings; and the checks of the prospective fold and of the
    folds the pool. Every line it prints is compared: a line naming the pooled analysis, and each
    fold with its training sessions, comes right before its class checks, one more comes before
    the checks of the prospective fold, of the folds and of the calibration, and no other line
    is printed but the checks' and the count. An analysis frozen for the
    pool's other sessions leaves the newest session without a refitted fold. A pool of three
    sessions listed out of alphabetical order, whose folds have two training sessions each, is
    checked the same way, the recordings aside: would catch a check, or a fold's line, given
    the sessions sorted."""
    monkeypatch.setattr(checks, "PROJECT_DIR", tmp_path)
    calls = recorded_calls(monkeypatch, ["first", "second"])
    fold_checks = []
    for check_name in CLASS_CHECKS:
        if check_name != "check_class_outside":
            fold_checks.append(check_name)
    assert capsys.readouterr().out.splitlines() == (
        PER_SESSION_CHECKS * 2 + ["check_chain_tables", "Class tables of pooled_first_to_second:"] + CLASS_CHECKS
        + ["Class tables of pooled_first_to_second_without_first, fitted to second:"] + fold_checks
        + ["Class tables of pooled_first_to_second_without_second, fitted to first:"] + fold_checks
        + [FOLDS_LINE, "check_prospective_fold", "check_leave_out", "check_calibration"]
        + ["37 of 37 checks passed or were skipped"]
    )
    assert calls["check_chain_tables"] == [(["first", "second"],)]
    recordings = {"first": {"probe": "analyzer of first"}, "second": {"probe": "analyzer of second"}}
    analyses = [
        (["first", "second"], "pooled_first_to_second"), (["second"], "pooled_first_to_second_without_first"),
        (["first"], "pooled_first_to_second_without_second"),
    ]
    for check_name in CLASS_CHECKS:
        expected = []
        for fitted, name in analyses:
            if check_name == "check_class_intermediate":
                expected.append((fitted, name, recordings))
            elif check_name == "check_class_outside":
                if name == "pooled_first_to_second":
                    expected.append((fitted, name, recordings))
            elif check_name == "check_class_statements":
                expected.append((fitted, name, False))  # the pool is not frozen, and its folds take its mark
            else:
                expected.append((fitted, name))
        assert calls[check_name] == expected, check_name
    assert calls["check_prospective_fold"] == [(["first", "second"],)]
    assert calls["check_leave_out"] == [(["first", "second"],)]
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "class_model_first.json").write_text("{}", encoding="utf-8")
    calls = recorded_calls(monkeypatch, ["first", "second"])
    assert calls["check_class_fits"] == analyses[:2]
    capsys.readouterr()
    calls = recorded_calls(monkeypatch, ["second", "first", "third"])  # not in alphabetical order
    assert capsys.readouterr().out.splitlines() == (
        PER_SESSION_CHECKS * 3 + ["check_chain_tables", "Class tables of pooled_second_to_third:"] + CLASS_CHECKS
        + ["Class tables of pooled_second_to_third_without_second, fitted to first, third:"] + fold_checks
        + ["Class tables of pooled_second_to_third_without_first, fitted to second, third:"] + fold_checks
        + ["Class tables of pooled_second_to_third_without_third, fitted to second, first:"] + fold_checks
        + [FOLDS_LINE, "check_prospective_fold", "check_leave_out", "check_calibration"]
        + ["50 of 50 checks passed or were skipped"]
    )
    pool = ["second", "first", "third"]  # a list of its own: a pool sorted in place would differ from it
    analyses = [
        (pool, "pooled_second_to_third"), (["first", "third"], "pooled_second_to_third_without_second"),
        (["second", "third"], "pooled_second_to_third_without_first"),
        (["second", "first"], "pooled_second_to_third_without_third"),
    ]
    assert calls["check_chain_tables"] == [(pool,)]
    for check_name in CLASS_CHECKS:
        given = []
        for arguments in calls[check_name]:
            given.append((arguments[0], arguments[1]))
        if check_name == "check_class_outside":
            assert given == analyses[:1], check_name
        else:
            assert given == analyses, check_name
    assert calls["check_prospective_fold"] == [(pool,)]
    assert calls["check_leave_out"] == [(pool,)]


def test_checks_main_on_one_session_checks_its_own_class_tables(monkeypatch, capsys):
    """Given one session, checks.main gives the chain check that session alone and each class
    check that session under its own name, so that `checks.py <session>` still recounts the
    class tables fitted to that session alone (round 1's, for the first session), and prints a
    SKIP line for the refitted folds, which one session does not have, counted as a check
    passed. Every line it prints is compared. Would catch the class checks run only for several
    sessions, the SKIP line left out of the count, or the line naming the analysis printed only
    for several sessions."""
    calls = recorded_calls(monkeypatch, ["first"])
    assert capsys.readouterr().out.splitlines() == (
        PER_SESSION_CHECKS + ["check_chain_tables", "Class tables of first:"] + CLASS_CHECKS
        + ["SKIP  refitted folds: one session", FOLDS_LINE, "check_prospective_fold", "check_leave_out"]
        + ["check_calibration"]
        + ["19 of 19 checks passed or were skipped"]
    )
    assert calls["check_chain_tables"] == [(["first"],)]
    assert calls["check_prospective_fold"] == [(["first"],)]
    recordings = {"first": {"probe": "analyzer of first"}}
    for check_name in CLASS_CHECKS:
        expected = (["first"], "first")
        if check_name in ["check_class_outside", "check_class_intermediate"]:
            expected = (["first"], "first", recordings)
        if check_name == "check_class_statements":
            expected = (["first"], "first", False)  # nothing of "first" is frozen in this project
        assert calls[check_name] == [expected], check_name
    assert calls["check_leave_out"] == [(["first"],)]


def test_checks_main_gives_the_statements_check_the_frozen_mark_of_the_pool(tmp_path, monkeypatch, capsys):
    """Where models/ holds a file of the pool's frozen record, checks.main gives
    check_class_statements the mark True for the pool's statements and for each refitted fold's,
    whose tables replication.py writes no more once the pool is frozen: a frozen analysis keeps a
    detection rate that was empty when it was frozen (rule 11). Would catch the mark taken as
    False whatever models/ holds, or a fold given the mark of its own training sessions."""
    monkeypatch.setattr(checks, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "class_replication_pooled_first_to_second.csv").write_text("", encoding="utf-8")
    calls = recorded_calls(monkeypatch, ["first", "second"])
    capsys.readouterr()
    given = []
    for arguments in calls["check_class_statements"]:
        given.append((arguments[1], arguments[2]))
    assert given == [
        ("pooled_first_to_second", True), ("pooled_first_to_second_without_first", True),
        ("pooled_first_to_second_without_second", True),
    ]
