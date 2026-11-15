"""Tests of the parts of the statements run that need no recordings: the names of extra classes,
the fragile marks, the comparison of versions and analyses, and the detection rates."""

import numpy as np
import pandas as pd
import pytest

import class_statements
import classes
from report import versions
from tests.test_classes import made_up_table, model_of

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
QUARTER = 0.25
RELIABLE_FROM = 0.8


def test_extra_class_names():
    """A middle class is intermediate-width only if it lies at least a quarter of the gap from
    both ends; otherwise it is named by the side it lies on."""
    labels = np.array([0, 0, 1, 1, 2, 2])
    middle = np.array([0.20, 0.20, 0.45, 0.45, 0.70, 0.70])
    assert class_statements.extra_class_names(middle, labels) == "class 2: intermediate-width"
    near_narrow = np.array([0.20, 0.20, 0.30, 0.30, 0.70, 0.70])  # 0.10 of a 0.50 gap: under a quarter
    assert class_statements.extra_class_names(near_narrow, labels) == "class 2: additional narrow-side class"
    near_broad = np.array([0.20, 0.20, 0.60, 0.60, 0.70, 0.70])
    assert class_statements.extra_class_names(near_broad, labels) == "class 2: additional broad-side class"
    on_the_line = np.array([0.20, 0.20, 0.20 + QUARTER * 0.5, 0.20 + QUARTER * 0.5, 0.70, 0.70])
    assert class_statements.extra_class_names(on_the_line, labels) == "class 2: intermediate-width"
    assert class_statements.extra_class_names(middle[:4], labels[:4]) == ""
    four = np.array([0, 1, 2, 3])
    names = class_statements.extra_class_names(np.array([0.2, 0.25, 0.5, 0.8]), four)
    assert names == "class 2: additional narrow-side class; class 3: intermediate-width"


def read_row(reading_1, reading_2, two_eligible, three_eligible):
    """A statement row of a version that was read."""
    return {
        "reading_1": reading_1, "reading_2": reading_2, "two_eligible": two_eligible,
        "three_eligible": three_eligible,
    }


def test_mark_fragile():
    """A reading is fragile when the strict or SNR-only version reads differently and the classes
    it is about are eligible in both versions."""
    rows = [
        read_row("two classes", "no third component shown", True, True),
        read_row("two components, not shown to be separate classes", "not testable", True, False),
        read_row("two classes", "no third component shown", True, True),
    ]
    class_statements.mark_fragile(rows)
    assert rows[0]["fragile_reading_1"] is True
    assert rows[0]["fragile_reading_2"] is False
    rows = [
        read_row("two classes", "more than two classes (candidate)", True, True),
        {"reading_1": "not testable", "reading_2": "not testable"},  # a version with too few units is not read
        read_row("two classes", "no third component shown", True, True),
    ]
    class_statements.mark_fragile(rows)
    assert rows[0]["fragile_reading_1"] is False
    assert rows[0]["fragile_reading_2"] is True


def test_not_fragile_where_three_classes_are_not_eligible():
    """The strict version shows no classes, so its second reading is "not run"; three classes are
    not eligible there, so the main version's second reading is not fragile. The first one is."""
    rows = [
        read_row("two classes", "no third component shown", True, True),
        read_row("no classes shown", "not run", True, False),
        read_row("two classes", "no third component shown", True, True),
    ]
    class_statements.mark_fragile(rows)
    assert rows[0]["fragile_reading_1"] is True
    assert rows[0]["fragile_reading_2"] is False
    no_claim = [{"reading_1": "no claim", "reading_2": "no claim"}] * 3
    no_claim = [dict(row) for row in no_claim]
    class_statements.mark_fragile(no_claim)
    assert no_claim[0]["fragile_reading_1"] is False
    assert no_claim[0]["fragile_reading_2"] is False


def calibrated(sizes):
    """Adopted calibration rows in which every truth without an extra class has finished at each
    of the sizes given, with two features."""
    rows = []
    for units in sizes:
        for truth in ["one_class", "one_skewed", "one_scatter", "two_classes", "two_skewed", "two_scatter"]:
            rows.append({"dimensions": 2, "truth": truth, "units": units, "repeats_done": 300, "repeats_planned": 300})
    return pd.DataFrame(rows)


def reliability_table(session, values, units=50):
    """A reliability table of one session for the area "PFC": {feature: reliability}, each
    measured on `units` units, with the correlation between the halves that corrects to it."""
    rows = []
    for feature, value in values.items():
        rows.append({
            "session": session, "area": "PFC", "feature": feature, "units": units,
            "halves_correlation": value / (2 - value), "reliability": value,
        })
    return pd.DataFrame(rows)


def test_gated_sessions():
    """A session enters an area's reliability if it has 10 or more main units there: one with
    fewer, or that does not analyse the area, is left out."""
    rows = []
    for session, main_units, analysed in [("first", 12, True), ("second", 9, True), ("third", 10, True), ("fourth", 30, False)]:
        for unit in range(main_units + 4):
            rows.append({"session": session, "area": "PFC", "analysed": analysed, "main_analysis": unit < main_units})
        rows.append({"session": session, "area": "DG", "analysed": True, "main_analysis": True})
    table = pd.DataFrame(rows)
    masks = {"main": table.main_analysis}
    sessions = ["first", "second", "third", "fourth"]
    assert class_statements.gated_sessions(table, masks, "PFC", sessions) == ["first", "third"]
    assert class_statements.gated_sessions(table, masks, "DG", sessions) == []


def test_pooled_reliability():
    """Sessions are asked together: their correlations between the halves are averaged with their
    units as weights and then corrected. One session gives its own reliability."""
    tables = pd.concat([
        reliability_table("first", {"peak_decay_ms": 0.9}, units=60),
        reliability_table("second", {"peak_decay_ms": 0.7}, units=20),
    ])
    alone, without_row = class_statements.pooled_reliability(tables, ["first"], "PFC", "peak_decay_ms")
    assert alone == pytest.approx(0.9)
    assert without_row is None
    together, without_row = class_statements.pooled_reliability(tables, ["first", "second"], "PFC", "peak_decay_ms")
    correlation = (60 * 0.9 / 1.1 + 20 * 0.7 / 1.3) / 80
    assert together == pytest.approx(2 * correlation / (1 + correlation))
    assert 0.7 < together < 0.9
    value, without_row = class_statements.pooled_reliability(tables, ["first", "third"], "PFC", "peak_decay_ms")
    assert np.isnan(value) and without_row == "third"
    value, without_row = class_statements.pooled_reliability(tables, ["first"], "DG", "peak_decay_ms")
    assert without_row == "first"


def test_a_session_without_a_correlation_has_no_weight():
    """A session in which fewer than two units have the feature in both halves has a row without
    a correlation: the other sessions' value stands, and with no other session there is none."""
    for units in [0, 1]:
        unmeasured = reliability_table("second", {"peak_decay_ms": 0.7}, units=units)
        unmeasured["halves_correlation"] = np.nan
        unmeasured["reliability"] = np.nan
        tables = pd.concat([reliability_table("first", {"peak_decay_ms": 0.9}, units=60), unmeasured])
        together, without_row = class_statements.pooled_reliability(tables, ["first", "second"], "PFC", "peak_decay_ms")
        assert together == pytest.approx(0.9) and without_row is None
        alone, without_row = class_statements.pooled_reliability(tables, ["second"], "PFC", "peak_decay_ms")
        assert np.isnan(alone) and without_row is None


def test_no_claim_reason():
    """An analysis makes a claim in an area only if each of its features is reliable there over
    the gated sessions together and the fit is no more than twice the largest calibrated size."""
    sessions = ["first", "second"]
    good = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": RELIABLE_FROM}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.9}),
    ])
    adopted = calibrated([51, 100])
    assert class_statements.no_claim_reason("two_feature", "PFC", 200, sessions, good, adopted) == ""
    too_large = class_statements.no_claim_reason("two_feature", "PFC", 201, sessions, good, adopted)
    assert too_large == "201 units are more than twice the largest calibrated size (100)"
    # one session that reads below 0.8 does not silence the area: the two together read 0.85
    one_low = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.79}),
    ])
    assert class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, one_low, adopted) == ""
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, ["second"], one_low, adopted)
    assert reason == "reliability of peak_decay_ms is 0.79 in second"
    both_low = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.78}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.76}),
    ])
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, both_low, adopted)
    assert reason == "reliability of peak_decay_ms is 0.77 over 2 sessions"
    missing = reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9})
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, missing, adopted)
    assert reason == "no reliability of trough_to_peak_ms in second"
    empty = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": np.nan, "peak_decay_ms": 0.9}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.9}),
    ])
    assert class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, empty, adopted) != ""
    # a session that is not gated is not asked; with no gated session there is no reliability to show
    assert class_statements.no_claim_reason("two_feature", "PFC", 100, ["first"], missing, adopted) == ""
    assert class_statements.no_claim_reason("two_feature", "PFC", 100, ["second"], empty, adopted) == ""
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, [], good, adopted)
    assert reason == "no session has 10 or more main units in PFC: no reliability"


def test_load_reliability_needs_every_session(tmp_path, monkeypatch):
    """A session without a reliability table stops the run."""
    monkeypatch.setattr(class_statements, "OUTPUT_DIR", tmp_path)
    reliability_table("first", {"trough_to_peak_ms": 0.99}).to_csv(tmp_path / "feature_reliability_first.csv", index=False)
    assert len(class_statements.load_reliability(["first"])) == 1
    with pytest.raises(SystemExit):
        class_statements.load_reliability(["first", "second"])


def test_statement_groups(monkeypatch):
    """On the made-up table the two-feature analysis gets three versions to read in its area; with
    an unreliable feature its rows read "no claim" and nothing is read; a model that holds an
    analysis without a setting for its number of features stops the run before anything is read."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    monkeypatch.setattr(classes, "SESSIONS", {"first": {"probes": {"PFC": ["PFC"]}}})
    sessions = ["first"]
    model = model_of(table, masks, {2: (0.05, 0.9)})
    reliable = reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9})
    groups, to_read, version_rows, agreement = class_statements.statement_groups(
        sessions, table, masks, model, {2: (0.05, 0.9)}, calibrated([51, 100]), reliable, {}
    )
    assert len(groups) == 1
    assert [row["version"] for row in groups[0]] == ["main", "strict check", "SNR-only check"]
    assert [row["units"] for row in groups[0]] == [75, 50, 75]
    assert list(to_read) == [("two_feature", "PFC", version) for version in ["main", "strict check", "SNR-only check"]]
    assert to_read[("two_feature", "PFC", "main")][1:] == (0.05, 0.9, None)  # the check has not been run
    assert len(version_rows) == 12  # six versions of the two-feature analysis and of the side check
    assert len(agreement) == 1
    # with the intermediate-class check run: the main version gets its classes and reading, the
    # other versions the reading alone
    checked = {("two_feature", "PFC"): (3, "unstable")}
    groups, to_read, version_rows, agreement = class_statements.statement_groups(
        sessions, table, masks, model, {2: (0.05, 0.9)}, calibrated([51, 100]), reliable, checked
    )
    assert to_read[("two_feature", "PFC", "main")][3] == (3, "unstable")
    assert to_read[("two_feature", "PFC", "strict check")][3] == (None, "unstable")
    unreliable = reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.5})
    groups, to_read, version_rows, agreement = class_statements.statement_groups(
        sessions, table, masks, model, {2: (0.05, 0.9)}, calibrated([51, 100]), unreliable, {}
    )
    assert to_read == {}
    assert {row["reading_1"] for row in groups[0]} == {"no claim"}
    assert groups[0][0]["failed_condition"] == "reliability of peak_decay_ms is 0.50 in first"
    with pytest.raises(SystemExit):
        class_statements.statement_groups(
            sessions, table, masks, model, {4: (0.05, 0.9)}, calibrated([51, 100]), reliable, {}
        )


def test_check_readings(tmp_path, monkeypatch):
    """A fit's reading of the intermediate-class check is the blocking reading of any of its
    checked classes; without the check's table there is none."""
    monkeypatch.setattr(class_statements, "OUTPUT_DIR", tmp_path)
    assert class_statements.check_readings("first") == {}
    pd.DataFrame({
        "analysis": ["two_feature", "two_feature", "two_feature", "four_feature"],
        "fit": ["PFC", "PFC", "DG", "CA3"],
        "class": [2, 3, 2, 2],
        "classes": [4, 4, 3, 3],
        "reading": ["passes", "unstable", "possibly contaminated", "partly checked"],
    }).to_csv(tmp_path / "class_intermediate_first.csv", index=False)
    assert class_statements.check_readings("first") == {
        ("two_feature", "PFC"): (4, "unstable"), ("two_feature", "DG"): (3, "possibly contaminated"),
        ("four_feature", "CA3"): (3, ""),
    }


def test_every_column_of_a_statement_is_written():
    """The statements table names its columns: a row that was read has no entry outside them, so
    that none is left out of the table."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    inputs = classes.version_inputs(table, masks, "two_feature", "PFC", scaling, ["PFC", classes.ALL_AREAS])
    rows, fitted = classes.fit_versions("two_feature", "PFC", inputs, False)
    original = (class_statements.TEST_REPEATS, class_statements.SUBSETS)
    class_statements.TEST_REPEATS, class_statements.SUBSETS = 19, 10  # a quick reading: the entries are the same
    try:
        row = class_statements.read_version(fitted["main"], 0.05, 1.0, None)
    finally:
        class_statements.TEST_REPEATS, class_statements.SUBSETS = original
    no_cells = pd.DataFrame(columns=["dimensions", "truth", "units", "repeats_done", "repeats_planned"])
    row.update(class_statements.detection_rates(no_cells, 2, 75))
    row.update({"analysis": "", "fit": "", "version": "", "level": 0.05, "valley_limit": 1.0, "eligible": ""})
    row.update({"fragile_reading_1": False, "fragile_reading_2": False})
    assert set(row) == set(class_statements.STATEMENT_COLUMNS)
    assert row["subsets"] == 10
    # two groups this far apart: the test's own fits are the fits that give the classes
    assert row["fits_gain_one_two"] == pytest.approx(row["gain_one_two"], abs=0.01)
    version_row = class_statements.version_rows("two_feature", "PFC", fitted)[0]
    assert list(version_row) == class_statements.VERSION_COLUMNS


def test_the_rule_numbers_of_the_statements():
    """Rule 7's 999 simulated data sets and rule 9's 200 subsets."""
    assert class_statements.TEST_REPEATS == 999
    assert class_statements.SUBSETS == 200


def test_write_table(tmp_path):
    """A table is written with its named columns, also without rows; if its file cannot be
    replaced it goes to a file beside it."""
    path = tmp_path / "table.csv"
    assert class_statements.write_table([], ["a", "b"], path) == path
    assert list(pd.read_csv(path).columns) == ["a", "b"]
    assert class_statements.write_table([{"a": 1, "b": 2}], ["a", "b"], path) == path
    assert pd.read_csv(path).b[0] == 2
    blocked = tmp_path / "folder.csv"
    blocked.mkdir()  # a folder of that name: the file cannot be written
    written = class_statements.write_table([{"a": 1, "b": 2}], ["a", "b"], blocked)
    assert written == tmp_path / "folder.unsaved.csv"
    assert pd.read_csv(written).a[0] == 1


def test_detection_rates():
    """Rates come from the size nearest to the fit's among those the calibration runs that truth
    at, for its number of features; a truth whose cell at that size has not been run, or has not
    finished its repeats, gives NaN, whatever its other sizes have."""
    adopted = pd.DataFrame({
        "dimensions": [2, 2, 2, 4, 2],
        "truth": ["two_classes", "two_classes", "two_at_5.0", "two_classes", "third_20_at_3"],
        "units": [51, 100, 51, 100, 51],
        "two_classes": [75, 70, 300, 10, 20],
        "more_than_two": [0, 0, 0, 0, 3],
        "repeats_done": [300, 100, 300, 100, 40],
        "repeats_planned": [300, 100, 300, 100, 100],
    })
    rates = class_statements.detection_rates(adopted, 2, 60)
    assert rates["detect_two_at_4_sd"] == pytest.approx(0.25)
    assert rates["detect_two_at_5_sd"] == pytest.approx(1.0)
    assert np.isnan(rates["detect_two_at_3_sd"])
    assert np.isnan(rates["detect_20_percent_third_at_3_sd"])  # 40 of its 100 repeats done
    assert class_statements.detection_rates(adopted, 2, 90)["detect_two_at_4_sd"] == pytest.approx(0.70)
    # at 90 units the nearest size is 100: the truth at 5 SD has finished at 51 only, so it has no rate yet
    assert np.isnan(class_statements.detection_rates(adopted, 2, 90)["detect_two_at_5_sd"])
    assert class_statements.detection_rates(adopted, 4, 90)["detect_two_at_4_sd"] == pytest.approx(0.10)


def test_versions_and_analyses_agree_on_two_groups():
    """On a made-up table with a narrow and a broad group, every version's classes agree with the
    main version's, and the two-feature analysis agrees with the width side check."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    areas = ["PFC"]
    fits_listed = ["PFC", classes.ALL_AREAS]
    scaling = classes.fit_scaling(table, masks["main"])
    main_fits = {}
    for analysis in ["two_feature", "width"]:
        inputs = classes.version_inputs(table, masks, analysis, "PFC", scaling, fits_listed)
        rows, fitted = classes.fit_versions(analysis, "PFC", inputs, False)
        main_fits[analysis] = fitted["main"]
        version_rows = class_statements.version_rows(analysis, "PFC", fitted)
        assert len(version_rows) == 6
        for row in version_rows:
            assert row["classes"] == 2
            assert row["rand_index_against_main"] > 0.9
        assert version_rows[0]["units_shared_with_main"] == 75
        assert version_rows[1]["units_shared_with_main"] == 50  # the strict version's units
    agreement = class_statements.agreement_rows("PFC", main_fits)
    assert len(agreement) == 1
    assert agreement[0]["units_shared"] == 75
    assert agreement[0]["rand_index"] > 0.9
