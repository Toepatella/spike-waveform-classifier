"""The independent recounts in checks.py against the code they check, on made-up inputs. Each
pair was written separately from the same rule, so where the two disagree one of them is wrong."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import chain_check
import checks
import class_calibration
import class_outside
import class_rules
import class_statements
import classes
import intermediate_check
import mixture
import replication
from report import versions
from tests.test_classes import BROAD, NARROW, made_up_table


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
    """checks.check_class_model passes a model and statements frozen in models/ under the name
    checked, with both SHA-256 in analysis_plan.md and the content of the outputs. It fails with
    either SHA-256 left out of analysis_plan.md, with the frozen model or the statements of the
    outputs changed, without the statements of the outputs, and with either frozen copy alone."""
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
    plan = tmp_path / "analysis_plan.md"
    plan.write_text(f"{model_line}\n{statements_line}\n", encoding="utf-8")
    assert checks.check_class_model(sessions, "made_up_pool")
    plan.write_text(f"{statements_line}\n", encoding="utf-8")
    assert not checks.check_class_model(sessions, "made_up_pool")
    plan.write_text(f"{model_line}\n", encoding="utf-8")
    assert not checks.check_class_model(sessions, "made_up_pool")
    plan.write_text(f"{model_line}\n{statements_line}\n", encoding="utf-8")
    statements.write_text("analysis,fit\nwidth,all_areas\n", encoding="utf-8")
    assert not checks.check_class_model(sessions, "made_up_pool")
    statements.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")
    statements.write_bytes(frozen_statements.read_bytes())
    with open(frozen_model, encoding="utf-8") as f:
        changed = json.load(f)
    changed["sessions"] = ["first"]
    write_model(tmp_path / "models", "made_up_pool", changed)
    plan.write_text(f"{checks.text_sha256(frozen_model)}\n{statements_line}\n", encoding="utf-8")
    assert not checks.check_class_model(sessions, "made_up_pool")
    frozen_model.write_bytes((tmp_path / "class_model_made_up_pool.json").read_bytes())
    plan.write_text(f"{model_line}\n{statements_line}\n", encoding="utf-8")
    frozen_statements.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")
    frozen_statements.write_bytes(statements.read_bytes())
    frozen_model.unlink()
    assert not checks.check_class_model(sessions, "made_up_pool")


def test_the_refitted_folds_agree_with_the_folds_replication_makes(tmp_path, monkeypatch):
    """checks.refitted_folds lists the refitted folds that replication.main makes, for pools of two
    and three made-up sessions listed in alphabetical order and out of it, with and without
    analyses frozen for the first session alone and for the second alone (the training session of
    a session that is not always the newest), and none for one session. The folds of the pool of
    two listed out of alphabetical order are also written out."""
    for module in [checks, replication, class_calibration]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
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
    analysis; it passes the frozen files with the SHA-256 of their text in analysis_plan.md and a
    model of exactly the pool's other sessions; it fails either file missing or with its SHA-256
    not in analysis_plan.md, the statements alone in models/, either file named alone in
    analysis_plan.md with neither in models/, and a model of other sessions. The newest session
    is the pool's last, whatever its name: a pool listed out of alphabetical order is skipped or
    failed by what is frozen for its own other sessions."""
    monkeypatch.setattr(checks, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    model_path = tmp_path / "models" / "class_model_pooled_first_to_second.json"
    statements_path = tmp_path / "models" / "class_statements_pooled_first_to_second.csv"
    plan_path = tmp_path / "analysis_plan.md"
    plan_path.write_text("", encoding="utf-8")
    assert checks.check_prospective_fold(["first"])
    assert checks.check_prospective_fold(["first", "second", "third"])  # nothing frozen
    model_path.write_text(json.dumps({"sessions": ["first", "second"]}), encoding="utf-8")
    statements_path.write_text("analysis,fit\n", encoding="utf-8")
    plan_path.write_text(checks.text_sha256(model_path) + "\n" + checks.text_sha256(statements_path) + "\n", encoding="utf-8")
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
    plan_path.write_text(checks.text_sha256(model_path) + "\n" + checks.text_sha256(statements_path) + "\n", encoding="utf-8")
    assert not checks.check_prospective_fold(["first", "second", "third"])
    model_path.unlink()
    statements_path.unlink()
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
    """The checks' own formulas for the test of a new session against those of replication.py:
    Fisher's exact test, the chi-square statistic, the unmatched test, the text of the class
    counts and the verdict."""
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
    for frozen_reading in ["two classes", "no classes shown", "no claim", "two components, not shown to be separate classes"]:
        for new_reading in ["two classes", "no classes shown", "two components, not shown to be separate classes"]:
            for rand_index in [0.5, 0.79, 0.8, 1.0]:
                by_code = replication.verdict(frozen_reading, new_reading, rand_index)
                assert checks.replication_verdict(frozen_reading, new_reading, rand_index) == by_code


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
    """A new session's own number of classes by BIC and its Rand index against the frozen
    two-class mixture, recounted by the checks from the seed, equal those of replication.refit;
    a row with stability subsets where none were drawn, or none where some were, is found."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)  # quick readings: the fits are the same
    monkeypatch.setattr(replication, "SUBSETS", 10)
    rng = np.random.default_rng(16)
    earlier = np.vstack([rng.normal(0.0, 1.0, (40, 2)), rng.normal([5.0, 0.0], 1.0, (60, 2))])
    frozen_two = mixture.fit_mixture(earlier, 2, 20, 0)
    seen = []
    for new in [
        np.vstack([rng.normal(0.0, 1.0, (25, 2)), rng.normal([5.0, 0.0], 1.0, (35, 2))]),  # the same two groups
        rng.normal(2.5, 1.0, (60, 2)),  # one group between them
    ]:
        counts = mixture.eligible_class_counts(len(new), 2)
        by_code = replication.refit(new, counts, 4321, 0.05, 1.0, frozen_two)
        recount = checks.refit_recount(new, 2, by_code["refit_seed"], classes.plain(frozen_two))
        assert recount["bic_classes"] == by_code["new_bic_classes"]
        assert abs(recount["rand_index"] - by_code["rand_index"]) <= 1e-9
        seen.append(by_code["new_bic_classes"])
        row = dict(by_code)
        row["frozen_reading_1"] = "two classes"
        row["verdict"] = replication.verdict("two classes", by_code["new_reading_1"], by_code["rand_index"])
        monkeypatch.setattr(checks, "TEST_DATA_SETS", 19)
        monkeypatch.setattr(checks, "STABILITY_SUBSETS", 10)
        assert checks.refit_problems(row, recount, 0.05, 1.0) == []
        changed = dict(row)
        changed["rand_index"] = row["rand_index"] - 0.3
        assert "rand_index" in checks.refit_problems(changed, recount, 0.05, 1.0)
        changed = dict(row)
        changed["new_reading_1"] = "two classes" if row["new_reading_1"] == "no classes shown" else "no classes shown"
        assert len(checks.refit_problems(changed, recount, 0.05, 1.0)) > 0
        changed = dict(row)
        changed["new_subsets"] = 10 if pd.isna(row["new_subsets"]) else np.nan  # subsets where none were drawn, or none where some were
        assert len(checks.refit_problems(changed, recount, 0.05, 1.0)) > 0
    assert seen == [2, 1]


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
    "check_class_outside", "check_class_intermediate", "check_prospective_fold", "check_replication",
    "check_calibration",
]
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
    recordings every session's recordings; the check of the prospective fold the pool; and the
    test of a new session each session in turn. Every line it prints is compared: a line naming
    the pooled analysis, and each fold with its training sessions, comes right before its class
    checks, and no other line is printed but the checks' and the count. An analysis frozen for the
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
        + ["check_prospective_fold", "check_replication", "check_replication", "check_calibration"]
        + ["38 of 38 checks passed or were skipped"]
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
            else:
                expected.append((fitted, name))
        assert calls[check_name] == expected, check_name
    assert calls["check_prospective_fold"] == [(["first", "second"],)]
    assert calls["check_replication"] == [("first",), ("second",)]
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
        + ["check_prospective_fold", "check_replication", "check_replication", "check_replication"]
        + ["check_calibration", "52 of 52 checks passed or were skipped"]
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
    assert calls["check_replication"] == [("second",), ("first",), ("third",)]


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
        + ["SKIP  refitted folds: one session", "check_prospective_fold", "check_replication", "check_calibration"]
        + ["19 of 19 checks passed or were skipped"]
    )
    assert calls["check_chain_tables"] == [(["first"],)]
    assert calls["check_prospective_fold"] == [(["first"],)]
    recordings = {"first": {"probe": "analyzer of first"}}
    for check_name in CLASS_CHECKS:
        expected = (["first"], "first")
        if check_name in ["check_class_outside", "check_class_intermediate"]:
            expected = (["first"], "first", recordings)
        assert calls[check_name] == [expected], check_name
    assert calls["check_replication"] == [("first",)]
