"""The recounts in checks.py against the code they check, on made-up inputs that the recorded
sessions often never reach, and the checks of whole tables on what the scripts write for made-up
sessions. Recount and code were written separately, so where they disagree one of them is wrong."""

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
import good_cells
import mixture
from report import versions
from tests.made_up import (
    BROAD, NARROW, RED_AND_BLUE, InProcessWorkers, made_up_adopted, made_up_table, write_red_and_blue,
)

CANDIDATE = "more than two classes (candidate)"  # reading 2 of a third class, as class_rules writes it
PENDING = "more than two classes (candidate), intermediate-class check pending"


def quick_readings(monkeypatch):
    """Fewer simulated data sets, subsets and starts in the tests behind a reading: the same
    computations, sooner."""
    monkeypatch.setattr(class_statements, "TEST_REPEATS", 19)
    monkeypatch.setattr(class_statements, "SUBSETS", 5)
    monkeypatch.setattr(class_rules, "TEST_STARTS", 1)
    monkeypatch.setattr(mixture, "TEST_STARTS", 1)


def quick_fits(monkeypatch):
    """Fewer starts in the fits that give classes, in classes.py and in the rule code alike."""
    monkeypatch.setattr(classes, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "N_INIT", 5)


def red_and_blue(tmp_path, monkeypatch):
    """The two made-up sessions of write_red_and_blue in tmp_path/outputs, with every script reading
    from there and the made-up calibration adopted for two features. Returns the outputs folder."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    for module in [classes, class_statements, class_outside, checks]:
        monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    for module in [classes, checks, class_calibration]:
        monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    for module in [classes, checks]:
        monkeypatch.setattr(module, "SESSIONS", RED_AND_BLUE)
    write_red_and_blue(outputs)
    adopted = made_up_adopted()
    for module in [classes, class_statements]:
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
    for session in RED_AND_BLUE:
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
    sessions = list(RED_AND_BLUE)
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
    assert written["reading_2"] == PENDING
    blocked = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, "unstable"))
    assert statement_agrees(blocked, entry, points, width, "unstable")
    assert blocked["failed_condition"] == "intermediate-class check: unstable"
    passed = class_statements.read_version(fitted["main"], 0.05, 1.0, (3, ""))
    assert statement_agrees(passed, entry, points, width, "")
    assert passed["reading_2"] == CANDIDATE
    with pytest.raises(ValueError):  # a check made on another number of classes
        class_statements.read_version(fitted["main"], 0.05, 1.0, (4, "unstable"))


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
    pool = list(RED_AND_BLUE)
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
