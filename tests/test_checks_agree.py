"""The recounts in checks.py against the code they check, on made-up inputs that the recorded
sessions often never reach, and the checks of whole tables on what the scripts write for made-up
sessions. Recount and code were written separately, so where they disagree one of them is wrong."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import chain_check
import checks
import class_calibration
import class_outside
import class_rules
import class_statements
import classes
import freeze
import good_cells
import intermediate_check
import mixture
import replication
from report import versions
from tests import test_replication
from tests.test_classes import BROAD, NARROW, InProcessWorkers, made_up_table


def quick_readings(monkeypatch):
    """Fewer simulated data sets, subsets and starts in the tests behind a reading, in
    class_statements.py and replication.py alike: the same computations, sooner."""
    for module in [class_statements, replication]:
        monkeypatch.setattr(module, "TEST_REPEATS", 19)
        monkeypatch.setattr(module, "SUBSETS", 5)
    monkeypatch.setattr(class_rules, "TEST_STARTS", 1)
    monkeypatch.setattr(mixture, "TEST_STARTS", 1)


def quick_fits(monkeypatch):
    """Fewer starts in the fits that give classes, in classes.py and in the rule code alike."""
    monkeypatch.setattr(classes, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "N_INIT", 5)


def red_and_blue(tmp_path, monkeypatch):
    """The two made-up sessions of test_replication.write_red_and_blue in tmp_path/outputs, beside
    an empty models/ and analysis_plan.md, with every script reading from there and the made-up
    calibration adopted for two features. Returns the outputs folder."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    for module in [classes, class_statements, class_outside, replication, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [classes, replication, checks, class_calibration]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", test_replication.RED_AND_BLUE)
    test_replication.write_red_and_blue(outputs)
    adopted = test_replication.made_up_adopted()
    for module in [classes, class_statements, replication]:
        monkeypatch.setattr(module, "adopted_settings", lambda: ({2: (0.05, 1.0)}, adopted))
    monkeypatch.setattr(checks, "adopted_rows", lambda: adopted)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions: None)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # the scripts set it; put back after the test
    return outputs


def test_readings_agree_with_the_rule_code():
    """checks.expected_readings and class_rules.statement give the same two readings and the same
    failed condition for every combination of numbers, setting and intermediate-class reading."""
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


def test_extra_class_names_agree():
    """The classes between the narrowest and the broadest get the same names from both."""
    rng = np.random.default_rng(4)
    for trial in range(300):
        class_count = int(rng.integers(3, 6))
        centres = np.sort(rng.uniform(0.15, 0.9, class_count))
        labels = np.repeat(np.arange(class_count), 6)
        width = centres[labels] + rng.normal(0, 0.005, len(labels))
        assert class_statements.extra_class_names(width, labels) == checks.extra_class_names(width, labels + 1)


def plain_numbers(fit):
    """A fitted mixture as the model file holds it: nested lists."""
    return json.loads(json.dumps(classes.plain(fit)))


def test_valleys_agree():
    """The valley ratio of a pair of classes, and the largest over every pair, equal those of the
    rule code: for fitted mixtures of two to four classes in two and four features, and for
    classes that overlap, that are far apart, and that differ in weight and spread."""
    rng = np.random.default_rng(5)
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
    assert checks.valley_between(plain_numbers(made_up), 0, 1) < 1.0  # 3 SD apart with a narrow class: a valley


def test_the_kept_piece_of_a_split_neuron_agrees():
    """The piece of a split neuron that a version keeps, and the units it keeps, are the same from
    the checks as from good_cells.py, on random passes and on spike counts with ties."""
    rng = np.random.default_rng(6)
    neurons = [[0, 1, 2], [4, 6]]
    for trial in range(500):
        passes = rng.random(8) < 0.6
        preferred = passes & (rng.random(8) < 0.5)
        spikes = rng.integers(501, 504, 8)
        for members in neurons:
            by_code = good_cells.choose_keeper(members, passes, preferred, spikes)
            assert checks.kept_piece(members, passes, preferred, spikes) == by_code
        by_code = good_cells.one_piece_per_neuron(neurons, passes, preferred, spikes)
        assert list(checks.one_piece_each(passes, preferred, spikes, neurons)) == list(by_code)


def varied_red_and_blue(tmp_path, monkeypatch):
    """The sessions of red_and_blue with units that the rules treat differently: labels of areas
    that a session does not analyse on that probe, random versions, a main unit without a lower
    bound and one without a peak decay, and narrow units that fire faster. Returns the outputs."""
    outputs = red_and_blue(tmp_path, monkeypatch)
    rng = np.random.default_rng(8)
    for session in test_replication.RED_AND_BLUE:
        units = pd.read_csv(outputs / f"good_cells_{session}.csv")
        features = pd.read_csv(outputs / f"features_{session}.csv")
        for table in [units, features]:
            table.loc[[0, 1, 2], "area"] = "OFC"  # on the PFC probe: only red analyses it
            table.loc[table.index[-3:], "area"] = "PFC"  # on the HPC probe, where no session analyses it
        for column, share in [
            ("main_analysis", 0.8), ("main_analysis_strict", 0.5), ("main_analysis_snr_only", 0.7), ("near_wm_limit", 0.2),
        ]:
            units[column] = rng.random(len(units)) < share
        features["bombcell_non_somatic"] = rng.random(len(units)) < 0.2
        units["rp_contamination_lower"] = rng.uniform(0.0, 0.4, len(units))
        units.loc[[3, 4], "main_analysis"] = True
        units.loc[3, "rp_contamination_lower"] = np.nan
        features.loc[4, "peak_decay_ms"] = np.nan
        firing = pd.read_csv(outputs / f"firing_{session}.csv")
        firing.loc[features.trough_to_peak_ms < 0.4, "rate_hz"] *= 1.5
        units.to_csv(outputs / f"good_cells_{session}.csv", index=False)
        features.to_csv(outputs / f"features_{session}.csv", index=False)
        firing.to_csv(outputs / f"firing_{session}.csv", index=False)
    return outputs


def test_the_units_of_each_fit_and_version_agree(tmp_path, monkeypatch):
    """The units of each fit and reporting version are the same from the checks as from the
    scripts: a fit holds a unit only if its own session analyses that area on its probe, and a
    unit without a lower bound counts as not contaminated."""
    varied_red_and_blue(tmp_path, monkeypatch)
    sessions = list(test_replication.RED_AND_BLUE)
    table = classes.load_table(sessions)
    units, features, firing, masks = checks.load_tables(sessions)
    assert list(checks.unit_keys(table)) == list(units.index)
    assert checks.analysed_areas(sessions) == classes.analysed_areas(sessions)
    for fit in classes.fit_names(sessions):
        assert list(checks.fit_members(units, fit)) == list(classes.in_fit(table, fit)), fit
    in_ofc = checks.fit_members(units, "OFC")
    assert in_ofc[units.session == "red"].any() and not in_ofc[units.session == "blue"].any()
    assert not checks.fit_members(units, "PFC")[units.probe == "HPC"].any()
    by_report = versions(table)
    assert list(masks) == list(by_report)
    for version in masks:
        assert list(masks[version]) == list(by_report[version]), version
    assert masks["main without likely contaminated"].iloc[3]  # red's unit without a lower bound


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
            for feature in classes.ANALYSES["four_feature"]:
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
            for truth in class_calibration.ONE_CLASS_TRUTHS + class_calibration.TWO_CLASS_TRUTHS:
                adopted_rows.append({"dimensions": 4, "truth": truth, "units": size, "repeats_done": 300, "repeats_planned": 300})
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
    unfinished, the same from the checks as from the scripts."""
    rng = np.random.default_rng(10)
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
            for units in [20, 51, 75, 76, 100, 158, 159, 217, 333, 334, 450, 675, 2000]:
                by_code = class_statements.detection_rates(adopted, dimensions, units)
                for column, (truth, counted) in class_statements.DETECTION_COLUMNS.items():
                    by_check = checks.detection_rate(adopted, dimensions, truth, counted, units)
                    assert checks.same_number(by_check, by_code[column], 1e-12)


def test_calibration_counts_agree():
    """The readings counted in a calibration cell's rows are the same from the checks as from
    class_calibration.py under every setting."""
    rng = np.random.default_rng(11)
    runs = 2000
    rows = pd.DataFrame({
        "two_eligible": True, "three_eligible": rng.random(runs) < 0.7,
        "bic_classes": rng.integers(1, 5, runs), "icl_classes": rng.integers(1, 5, runs),
        "p_one_two": rng.choice([0.01, 0.03, 0.06, 0.5], runs), "p_two_three": rng.choice([0.01, 0.03, 0.2, np.nan], runs),
        "two_valley": rng.choice([0.3, 0.85, 0.95, 1.0], runs), "two_share": rng.choice([0.7, 0.8, 1.0, np.nan], runs),
        "two_overlap": rng.choice([0.7, 0.75, 1.0, np.nan], runs), "many_valley": rng.choice([0.3, 0.85, 1.0, np.nan], runs),
        "many_share": rng.choice([0.7, 0.9, np.nan], runs), "many_overlap": rng.choice([0.7, 0.9, np.nan], runs),
    })
    for level, valley_limit in class_calibration.SETTINGS:
        assert checks.count_readings(rows, level, valley_limit) == class_calibration.reading_counts(rows, level, valley_limit)
    assert class_calibration.reading_counts(rows, 0.05, 1.0)[1] > 0  # some runs read more than two classes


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


def statement_agrees(written, entry, points, width, check_reading):
    """Whether a row that class_statements.read_version wrote under the first setting holds the
    numbers and the readings that the checks expect of it."""
    row = SimpleNamespace(**written)
    readings = (written["reading_1"], written["reading_2"], written["failed_condition"])
    if checks.statement_number_problems(row, entry, points, width) != []:
        return False
    return checks.expected_readings(row, 0.05, 1.0, check_reading) == readings


def test_statement_numbers_follow_the_rule(monkeypatch):
    """The numbers and readings that class_statements.read_version writes are those the checks
    expect, for one, two and three groups of made-up units; the three groups' second reading
    follows the intermediate-class check's reading of the fit."""
    quick_readings(monkeypatch)
    quick_fits(monkeypatch)
    chosen = []
    for table in [made_up_table(1, 0, 40), made_up_table(1, 20, 30), three_group_table()]:
        masks = versions(table)
        scaling = classes.fit_scaling(table, masks["main"])
        inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
        rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
        entry = json.loads(json.dumps(classes.saved_version(fitted["main"])))
        points = fitted["main"]["points"]
        width = fitted["main"]["units"].trough_to_peak_ms.to_numpy(dtype=float)
        written = class_statements.read_version(fitted["main"], 0.05, 1.0, None)
        assert statement_agrees(written, entry, points, width, "pending")
        chosen.append(written["bic_classes"])
    assert chosen == [1, 2, 3]
    assert written["extra_classes"] == "class 2: intermediate-width"
    assert written["reading_2"] == replication.PENDING
    blocked = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, "unstable"))
    assert statement_agrees(blocked, entry, points, width, "unstable")
    assert blocked["failed_condition"] == "intermediate-class check: unstable"
    passed = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, ""))
    assert statement_agrees(passed, entry, points, width, "")
    assert passed["reading_2"] == replication.CANDIDATE
    with pytest.raises(ValueError):  # a check made on another number of classes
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


def test_the_verdict_of_a_fold_agrees():
    """A fold's verdict is the same from the checks, on the row as it reads back from the table (a
    refit that was not run leaves its cells empty), as from replication.py on the row it holds; so
    is the text of the class counts."""
    labels = np.random.default_rng(13).integers(1, 4, 80)
    assert checks.class_counts_text(labels, 3) == replication.shares_text(replication.class_counts(labels, 3))
    two_components = "two components, not shown to be separate classes"
    for training_reading in ["two classes", "no classes shown", "no claim", two_components]:
        for held_out_reading in [None, "two classes", "no classes shown", two_components]:
            for rand_index in [0.5, 0.79, 0.8, 1.0]:
                for training_rand_index in [np.nan, 0.79, 0.8, 1.0]:
                    row = {"training_reading_1": training_reading, "training_rand_index_two": training_rand_index}
                    written = dict(row, held_out_reading_1="", rand_index=np.nan)
                    if held_out_reading is not None:
                        row.update(held_out_reading_1=held_out_reading, rand_index=rand_index)
                        written.update(row)
                    assert checks.fold_verdict_recount(written) == replication.fold_verdict(row)


def test_a_refitted_fold_testable_for_three_is_not_read():
    """Only the prospective fold's mark of a fold testable for three, gain and agreement make the
    verdict on more than two classes (rule 14), in the code and in its recount; a refitted fold's,
    however strong, are reported only."""
    candidate = replication.CANDIDATE
    for prospective_three, prospective_p, expected in [
        (False, 0.001, "not yet held out"),
        (True, 0.9, "not replicated"),
        (True, 0.001, "replicated in this animal"),
    ]:
        refitted = {
            "analysis": "two_feature", "fit": "CA3", "held_out_session": "red", "training_analysis": "pool_without_red",
            "prospective": False, "verdict": "replicated", "testable_two": True, "testable_three": True,
            "gain_three_over_two_p": 0.001, "training_rand_index_three": 1.0,
        }
        prospective = dict(refitted, held_out_session="blue", training_analysis="pooled_red_to_green", prospective=True)
        prospective.update(testable_three=prospective_three, gain_three_over_two_p=prospective_p)
        rows = [refitted, prospective]
        assert replication.third_class_verdict(rows, candidate, candidate, "pool", set()) == expected
        assert checks.third_class_verdict_recount(pd.DataFrame(rows), candidate, candidate) == expected


def test_the_verdicts_of_the_summary_agree():
    """The checks' verdicts on two classes and on more than two, from fold rows read back from a
    table, equal replication.py's on the rows it holds, over made-up folds of every kind that can
    pass the checks (no error, every fit converged) and pooled and frozen readings of every kind."""
    rng = np.random.default_rng(23)
    verdicts = [
        "replicated", "not replicated: the refit's reading 1 is not two classes",
        "refit not run: two classes are not eligible in the held-out session alone",
        "not testable: the training analysis makes no claim there",
    ]
    columns = [
        "analysis", "fit", "held_out_session", "training_analysis", "prospective", "verdict", "testable_two",
        "testable_three", "gain_three_over_two_p", "training_rand_index_three",
    ]
    for trial in range(400):
        rows = []
        for place, session in enumerate(["red", "green", "blue"]):
            row = {
                "analysis": "two_feature", "fit": "CA3", "held_out_session": session,
                "training_analysis": f"pool_without_{session}", "prospective": bool(place == 2 and rng.random() < 0.7),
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
        table = pd.read_csv(io.StringIO(pd.DataFrame(rows, columns=columns).to_csv(index=False)))
        pooled_1 = str(rng.choice(["two classes", "no classes shown", ""]))
        pooled_2 = str(rng.choice(["no third component shown", "not run", replication.CANDIDATE, replication.PENDING, ""]))
        frozen_2 = str(rng.choice(["no third component shown", replication.CANDIDATE, replication.PENDING, ""]))
        by_code = replication.two_class_verdict(rows, pooled_1, "pool", set())
        assert checks.two_class_verdict_recount(table, pooled_1) == by_code, trial
        by_code = replication.third_class_verdict(rows, pooled_2, frozen_2, "pool", set())
        assert checks.third_class_verdict_recount(table, pooled_2, frozen_2) == by_code, trial


def far_groups_and_a_skewed_one(seed):
    """Two groups 14 SD apart and a skewed group of 80 points level with the second."""
    rng = np.random.default_rng(seed)
    return np.vstack([
        rng.normal([0.0, 0.0], 1.0, (30, 2)), rng.normal([14.0, 0.0], 1.0, (30, 2)),
        np.column_stack([rng.lognormal(0.0, 0.8, 80), rng.normal(14.0, 1.0, 80)]),
    ])


def test_the_refit_recount_agrees(monkeypatch):
    """What the checks find by fitting a held-out session alone, and the readings they expect from
    it, equal replication.refit under the first setting and a stricter one: for one to three
    groups of held-out units and for groups on which BIC and ICL choose different numbers."""
    quick_readings(monkeypatch)
    rng = np.random.default_rng(16)
    training = np.vstack([rng.normal(0.0, 1.0, (40, 2)), rng.normal([5.0, 0.0], 1.0, (60, 2))])
    training_two = mixture.fit_mixture(training, 2, 20, 0)
    chosen = []
    for held_out in [
        rng.normal(2.5, 1.0, (60, 2)),  # one group between the training groups
        np.vstack([rng.normal(0.0, 1.0, (30, 2)), rng.normal([9.0, 0.0], 1.0, (30, 2))]),  # two groups far apart
        np.vstack([
            rng.normal(0.0, 1.0, (30, 2)), rng.normal([9.0, 0.0], 1.0, (30, 2)), rng.normal([0.0, 9.0], 1.0, (30, 2)),
        ]),  # three groups
        far_groups_and_a_skewed_one(55),
        far_groups_and_a_skewed_one(57),
    ]:
        counts = mixture.eligible_class_counts(len(held_out), 2)
        recount = checks.refit_recount(held_out, 2, 4321, classes.plain(training_two))
        by_code = replication.refit(held_out, counts, 4321, 0.05, 1.0, training_two)
        chosen.append((by_code["held_out_bic_classes"], by_code["held_out_icl_classes"]))
        assert (recount["bic_classes"], recount["icl_classes"]) == chosen[-1]
        assert recount["three_eligible"] == (3 in counts)
        assert abs(recount["rand_index"] - by_code["rand_index"]) <= 1e-9
        assert abs(recount["two_valley"] - by_code["held_out_two_valley"]) <= 1e-8
        if not np.isnan(by_code["held_out_many_valley"]):  # the fit of the smaller number of classes
            assert abs(recount["claimed_valley"] - by_code["held_out_many_valley"]) <= 1e-8
        assert checks.held_out_refit_problems(by_code, recount, 0.05, 1.0) == []
        stricter = replication.refit(held_out, counts, 4321, 0.02, 0.8, training_two)
        assert checks.held_out_refit_problems(stricter, recount, 0.02, 0.8) == []
        if stricter["held_out_reading_1"] != by_code["held_out_reading_1"]:
            assert len(checks.held_out_refit_problems(by_code, recount, 0.02, 0.8)) > 0
    assert chosen == [(1, 1), (2, 2), (3, 3), (4, 5), (5, 4)]


# probe, unit, spikes, rp_contamination, SNR, median amplitude (uV), review verdict, polarity, the
# piece of a split neuron it copies, and whether the main rule, the strict check and the SNR-only
# check keep the unit
GOOD_CELL_UNITS = [
    ("PFC", 0, 1000, 0.05, 5.0, 50.0, "", "negative", None, True, True, True),
    ("PFC", 1, 1000, 0.30, 5.0, 50.0, "keep", "negative", None, True, False, True),  # above the strict cut
    ("PFC", 2, 1000, 0.30, 2.0, 40.0, "", "negative", None, True, False, False),  # passes by its amplitude alone
    ("PFC", 3, 1000, 0.50, 5.0, 50.0, "", "negative", None, False, False, False),  # at the cut, which it must be below
    ("PFC", 4, 500, 0.05, 5.0, 50.0, "", "negative", None, False, False, False),  # needs more than 500 spikes
    ("PFC", 5, 1000, 0.05, 2.0, 30.0, "", "negative", None, False, False, False),  # amplitude not above 30 uV
    ("PFC", 6, 1000, 0.05, 5.0, 50.0, "exclude", "negative", None, False, False, False),
    ("PFC", 7, 1000, 0.10, 3.0, 20.0, "", "positive", None, True, True, True),  # upward: good, not in the main analysis
    # a split neuron: the main rule and the strict check keep unit 9, the SNR-only check unit 10
    ("PFC", 8, 3000, 0.30, 2.0, 40.0, "", "negative", 9, False, False, False),
    ("PFC", 9, 2000, 0.05, 2.0, 40.0, "", "negative", None, True, True, False),
    ("PFC", 10, 1000, 0.30, 5.0, 50.0, "", "negative", 9, False, False, True),
    # a split neuron on the other probe, with unit IDs that the first probe uses too: most spikes decide
    ("HPC", 0, 1000, 0.05, 5.0, 50.0, "", "negative", 1, False, False, False),
    ("HPC", 1, 2000, 0.05, 5.0, 50.0, "", "negative", None, True, True, True),
]


def test_the_good_cell_check(tmp_path, monkeypatch):
    """check_good_cells passes a made-up unit table whose marks follow the rule, with the edges of
    each cut and a split neuron whose kept piece differs between versions, and fails it with any
    one version's mark of a piece changed."""
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    table = pd.DataFrame(GOOD_CELL_UNITS, columns=[
        "probe", "unit_id", "num_spikes", "rp_contamination", "snr", "amplitude_median", "review_verdict", "polarity",
        "same_neuron_as", "good", "good_strict", "good_snr_only",
    ])
    downward = table.polarity == "negative"
    table["main_analysis"] = table.good & downward
    table["main_analysis_strict"] = table.good_strict & downward
    table["main_analysis_snr_only"] = table.good_snr_only & downward
    path = tmp_path / "good_cells_made_up.csv"
    table.to_csv(path, index=False)
    assert checks.check_good_cells("made_up")
    for column in ["good", "good_strict", "good_snr_only", "main_analysis", "main_analysis_strict", "main_analysis_snr_only"]:
        for place in [9, 10]:  # the two pieces that the versions choose between
            changed = table.copy()
            changed.loc[place, column] = not changed.loc[place, column]
            changed.to_csv(path, index=False)
            assert not checks.check_good_cells("made_up"), (column, place)


def test_the_reviewed_tables_check(tmp_path, monkeypatch):
    """check_reviewed_tables skips without the reviewed folder, passes files identical to the
    reviewed copies, whatever else outputs/ holds, and fails a changed or a missing file."""
    reviewed = tmp_path / "reviewed"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(checks, "REVIEWED_DIR", reviewed)
    monkeypatch.setattr(checks, "OUTPUT_DIR", outputs)
    assert checks.check_reviewed_tables()
    reviewed.mkdir()
    for folder in [reviewed, outputs]:
        (folder / "first.csv").write_bytes(b"unit,value\n1,2\n")
        (folder / "second.csv").write_bytes(b"unit,value\n3,4\n")
    (outputs / "not_reviewed.csv").write_bytes(b"unit\n5\n")
    assert checks.check_reviewed_tables()
    (outputs / "second.csv").write_bytes(b"unit,value\n3,5\n")
    assert not checks.check_reviewed_tables()
    (outputs / "second.csv").unlink()
    assert not checks.check_reviewed_tables()


def freeze_made_up(folder, sessions):
    """Write in models/ and in outputs/ the files that freeze.py copies for an analysis of these
    sessions, the model naming them. Returns the files' names as models/<file>."""
    names = []
    for file_name in freeze.frozen_file_names(sessions):
        text = f"the table {file_name}\n"
        if file_name.endswith(".json"):
            text = json.dumps({"sessions": sessions})
        (folder / "models" / file_name).write_text(text, encoding="utf-8")
        (folder / "outputs" / file_name).write_text(text, encoding="utf-8")
        names.append(f"models/{file_name}")
    return names


def write_plan(folder, names):
    """analysis_plan.md with the SHA-256 that freeze.py prints for each of the named files."""
    lines = []
    for name in names:
        lines.append(class_calibration.file_hash(name))
    (folder / "analysis_plan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_frozen_analyses_check(tmp_path, monkeypatch):
    """check_frozen skips where nothing is frozen and passes the complete frozen analyses of the
    pool's earlier sessions and of the pool. It fails with any file missing, a SHA-256 not in
    analysis_plan.md, a frozen table that differs from outputs/, and a model of other sessions."""
    (tmp_path / "models").mkdir()
    (tmp_path / "outputs").mkdir()
    for module in [checks, class_calibration]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path / "outputs")
    pool = ["first", "second"]
    write_plan(tmp_path, [])
    assert checks.check_frozen(pool)
    names = freeze_made_up(tmp_path, ["first"])
    write_plan(tmp_path, names)
    assert checks.check_frozen(pool)
    names = names + freeze_made_up(tmp_path, pool)
    write_plan(tmp_path, names)
    assert checks.check_frozen(pool)
    for name in names:
        kept = (tmp_path / name).read_bytes()
        (tmp_path / name).unlink()
        assert not checks.check_frozen(pool), name
        (tmp_path / name).write_bytes(kept)
        write_plan(tmp_path, [other for other in names if other != name])
        assert not checks.check_frozen(pool), name
        write_plan(tmp_path, names)
    assert checks.check_frozen(pool)
    (tmp_path / "outputs" / "class_statements_pooled_first_to_second.csv").write_text("written again\n", encoding="utf-8")
    assert not checks.check_frozen(pool)
    freeze_made_up(tmp_path, pool)
    (tmp_path / "models" / "class_model_first.json").write_text(json.dumps({"sessions": ["second"]}), encoding="utf-8")
    write_plan(tmp_path, names)
    assert not checks.check_frozen(pool)


def test_the_chain_tables_check(tmp_path, monkeypatch):
    """check_chain_tables skips one session, fails a later session without the table that
    chain_check.main writes, passes the tables without a blocking row and fails one with such a
    row."""
    pool = ["first", "second", "third"]
    made_up = {}
    facts = {}
    for session in pool:
        made_up[session] = {"probes": {"PFC": ["PFC"]}}
        facts[session] = {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300"}
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    monkeypatch.setattr(chain_check, "chain_facts", lambda session, probe: facts[session])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(checks, "OUTPUT_DIR", tmp_path)
    assert checks.check_chain_tables(["first"])
    assert not checks.check_chain_tables(pool)
    chain_check.main(pool)
    assert checks.check_chain_tables(pool)
    (tmp_path / "class_chain_second_against_first.csv").unlink()
    assert not checks.check_chain_tables(pool)
    facts["second"]["HighpassFilterRecording freq_min"] = "150"
    with pytest.raises(SystemExit):
        chain_check.main(pool)
    assert not checks.check_chain_tables(pool)


def test_the_class_checks_pass_what_the_class_scripts_write(tmp_path, monkeypatch):
    """check_class_fits, check_class_model, check_class_statements and check_class_outside pass the
    tables that the class scripts write for the varied made-up sessions together, and each fails
    with one number or reading of what it recounts changed."""
    outputs = varied_red_and_blue(tmp_path, monkeypatch)
    pool = list(test_replication.RED_AND_BLUE)
    name = "pooled_red_to_blue"
    quick_readings(monkeypatch)
    quick_fits(monkeypatch)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    monkeypatch.setattr(class_statements, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(class_outside, "BOOTSTRAP_RESAMPLES", 20)
    monkeypatch.setattr(class_outside, "RELIABLE_FEATURES", classes.ANALYSES["nine_feature"])  # the made-up units' features
    monkeypatch.setattr(class_outside, "profile_rows", lambda *arguments: [])  # it reads columns they do not have
    monkeypatch.setattr(class_outside, "footprint_column", lambda table: np.full(len(table), np.nan))
    monkeypatch.setattr(class_outside, "plot_rate_and_lvr", lambda *arguments: None)
    classes.main(pool, name)
    class_statements.main(pool, name)
    class_outside.main(pool)
    for check in [checks.check_class_fits, checks.check_class_model, checks.check_class_statements, checks.check_class_outside]:
        assert check(pool, name), check.__name__

    def fails_with_cell(table_name, column, value, check):
        """Whether a check fails with one cell changed in the first row of the two-feature main
        version of PFC in one of the class tables; the file is put back."""
        path = outputs / f"class_{table_name}_{name}.csv"
        written = path.read_bytes()
        table = pd.read_csv(path)
        first = table.index[(table.analysis == "two_feature") & (table.fit == "PFC") & (table.version == "main")][0]
        table[column] = table[column].astype(object)  # an empty column reads back as numbers
        table.loc[first, column] = value
        table.to_csv(path, index=False)
        passed = check(pool, name)
        path.write_bytes(written)
        return not passed

    assert fails_with_cell("fits", "parameters", 0, checks.check_class_fits)
    assert fails_with_cell("fits", "converged", False, checks.check_class_fits)
    assert fails_with_cell("statements", "failed_condition", "not stable over subsets", checks.check_class_statements)
    assert fails_with_cell("outside", "auc", 0.0, checks.check_class_outside)
    model_path = outputs / f"class_model_{name}.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    model["fits"]["two_feature"]["PFC"]["numbers"]["2"]["weights"] = [0.3, 0.7]
    model_path.write_text(json.dumps(model), encoding="utf-8")
    assert not checks.check_class_model(pool, name)


def write_analysis(folder, name, model, level):
    """Write under `name` a made-up model and its statements, which read two classes in every fit
    under this test level."""
    with open(folder / f"class_model_{name}.json", "w", encoding="utf-8") as f:
        json.dump(model, f)
    statements = test_replication.made_up_statements(model, "two classes", "no third component shown")
    statements["level"] = level
    statements.to_csv(folder / f"class_statements_{name}.csv", index=False)


def test_the_fold_check_passes_what_replication_writes(tmp_path, monkeypatch):
    """check_leave_out passes the tables that replication.main writes for the two made-up sessions,
    with a prospective fold, a refitted fold under a stricter test level and every kind of row not
    tested. It fails each of five changes, made with whatever follows from them."""
    outputs = red_and_blue(tmp_path, monkeypatch)
    test_replication.quick_held_out_tests(monkeypatch)
    pool = list(test_replication.RED_AND_BLUE)
    features = pd.read_csv(outputs / "features_red.csv")
    features.loc[features.index[features.area == "DG"][:2], "peak_decay_ms"] = np.nan
    features.to_csv(outputs / "features_red.csv", index=False)
    reliability = pd.read_csv(outputs / "feature_reliability_red.csv")
    reliability.loc[(reliability.area == "CA3") & (reliability.feature == "peak_decay_ms"), "halves_correlation"] = 0.3
    reliability.to_csv(outputs / "feature_reliability_red.csv", index=False)
    table = classes.load_table(pool)
    write_analysis(tmp_path / "models", "red", test_replication.made_up_two_feature_model(table, ["red"], 1), 0.05)
    write_plan(tmp_path, ["models/class_model_red.json", "models/class_statements_red.csv"])
    fold = "pooled_red_to_blue_without_red"
    fold_model = test_replication.made_up_two_feature_model(table, ["blue"], 2)
    for fit in ["CA3", "DG"]:  # so that red's units of these areas reach the gates of a held-out session
        fold_model["fits"]["two_feature"][fit] = fold_model["fits"]["two_feature"]["PFC"]
    write_analysis(outputs, fold, fold_model, 0.04)
    pooled_model = test_replication.made_up_two_feature_model(table, pool, 3)
    for constants in pooled_model["scaling"].values():  # the pooled analysis in constants of its own, 3 SD away
        constants["mean"] += 3 * constants["sd"]
    for saved in pooled_model["fits"]["two_feature"].values():
        for numbers in saved["numbers"].values():
            numbers["means"] = (np.array(numbers["means"]) - 3).tolist()
    write_analysis(outputs, "pooled_red_to_blue", pooled_model, 0.05)
    for name in [fold, "pooled_red_to_blue"]:
        fits = pd.DataFrame({
            "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "status": ["fitted"], "converged": [True],
        })
        fits.to_csv(outputs / f"class_fits_{name}.csv", index=False)
    folds_made = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds_made.append((training, name)))
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(replication, "plot_panels", lambda pool_name, panels: None)
    replication.main(pool)
    assert folds_made == checks.refitted_folds(pool) == [(["blue"], fold)]
    assert checks.check_leave_out(pool)
    rows_path = outputs / "class_replication_pooled_red_to_blue.csv"
    summary_path = outputs / "class_replication_summary_pooled_red_to_blue.csv"
    rows = pd.read_csv(rows_path)
    summary = pd.read_csv(summary_path)

    def row_of(held_out, fit):
        """The place of a fold's two-feature row of one area."""
        return rows.index[(rows.held_out_session == held_out) & (rows.analysis == "two_feature") & (rows.fit == fit)][0]

    blue_pfc = row_of("blue", "PFC")
    red_pfc = row_of("red", "PFC")
    pfc = summary.index[(summary.analysis == "two_feature") & (summary.fit == "PFC")][0]
    assert rows.loc[blue_pfc, "training_analysis"] == "red" and rows.loc[red_pfc, "training_analysis"] == fold
    assert rows.loc[blue_pfc, "verdict"] == "replicated"
    assert rows.loc[red_pfc, "held_out_reading_1"] == "no classes shown"  # under the fold's level of 0.04
    assert rows.loc[row_of("blue", "CA3"), "verdict"] == "refit not run: two classes are not eligible in the held-out session alone"
    assert rows.loc[row_of("blue", "DG"), "verdict"] == "not tested: fewer than 10 main units"
    assert rows.loc[row_of("blue", "OFC"), "verdict"] == "not tested: the training analysis has no fit there"
    assert rows.loc[row_of("red", "OFC"), "verdict"] == "not tested: the area is not analysed in the training sessions"
    assert rows.loc[row_of("red", "DG"), "verdict"] == "not tested: 2 of 35 main units lack a feature"
    assert rows.loc[row_of("red", "CA3"), "verdict"] == "no claim: reliability of peak_decay_ms is 0.46 in red"
    assert summary.loc[pfc, "two_classes"] == "not replicated"

    def fails_with(row_changes, summary_changes):
        """Whether check_leave_out fails with these (place, column, value) changes in the rows and
        in the summary; both files are put back."""
        rows_written = rows_path.read_bytes()
        summary_written = summary_path.read_bytes()
        changed_rows = rows.copy()
        changed_summary = summary.copy()
        for place, column, value in row_changes:
            changed_rows.loc[place, column] = value
        for place, column, value in summary_changes:
            changed_summary.loc[place, column] = value
        changed_rows.to_csv(rows_path, index=False)
        changed_summary.to_csv(summary_path, index=False)
        passed = checks.check_leave_out(pool)
        rows_path.write_bytes(rows_written)
        summary_path.write_bytes(summary_written)
        return not passed

    assert not fails_with([], [])  # the tables written again unchanged
    assert fails_with(  # blue's verdict, with the summary following it
        [(blue_pfc, "verdict", "not replicated: the refit's reading 1 is not two classes")],
        [(pfc, "two_classes_folds", "0 of 2 testable folds (of 2)")],
    )
    assert fails_with(  # red's refit read as two classes, with its verdict and the summary following it
        [(red_pfc, "held_out_reading_1", "two classes"), (red_pfc, "verdict", "replicated")],
        [(pfc, "two_classes", "replicated"), (pfc, "two_classes_folds", "2 of 2 testable folds (of 2)")],
    )
    assert fails_with([(blue_pfc, "training_rand_index_two", rows.loc[blue_pfc, "training_rand_index_two"] - 0.1)], [])
    assert fails_with([(blue_pfc, "held_out_classes", rows.loc[red_pfc, "held_out_classes"])], [])
    assert fails_with([], [(pfc, "two_classes", "replicated")])
    assert checks.check_leave_out(pool)
