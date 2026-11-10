"""Tests of the parts of the statements run that need no recordings: the names of extra classes,
the fragile marks, the comparison of versions and analyses, and the detection rates."""

import numpy as np
import pandas as pd
import pytest

import class_statements
import classes
from report import versions
from sessions import REFERENCE_SESSION
from tests.test_classes import made_up_table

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


def reliability_table(session, values):
    """A reliability table of one session for the area "PFC": {feature: reliability}."""
    rows = []
    for feature, value in values.items():
        rows.append({"session": session, "area": "PFC", "feature": feature, "reliability": value})
    return pd.DataFrame(rows)


def test_no_claim_reason():
    """An analysis makes a claim in an area only if each of its features is reliable there in
    every session and the fit is no more than twice the largest calibrated size."""
    sessions = ["first", "second"]
    good = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": RELIABLE_FROM}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.9}),
    ])
    adopted = calibrated([51, 100])
    assert class_statements.no_claim_reason("two_feature", "PFC", 200, sessions, good, adopted) == ""
    too_large = class_statements.no_claim_reason("two_feature", "PFC", 201, sessions, good, adopted)
    assert too_large == "201 units are more than twice the largest calibrated size (100)"
    unreliable = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.79}),
    ])
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, unreliable, adopted)
    assert reason == "reliability of peak_decay_ms is 0.79 in second"
    missing = reliability_table("first", {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9})
    reason = class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, missing, adopted)
    assert reason == "no reliability of trough_to_peak_ms in second"
    empty = pd.concat([
        reliability_table("first", {"trough_to_peak_ms": np.nan, "peak_decay_ms": 0.9}),
        reliability_table("second", {"trough_to_peak_ms": 0.95, "peak_decay_ms": 0.9}),
    ])
    assert class_statements.no_claim_reason("two_feature", "PFC", 100, sessions, empty, adopted) != ""


def test_load_reliability_needs_every_session(tmp_path, monkeypatch):
    """A session without a reliability table stops the run."""
    monkeypatch.setattr(class_statements, "OUTPUT_DIR", tmp_path)
    reliability_table("first", {"trough_to_peak_ms": 0.99}).to_csv(tmp_path / "feature_reliability_first.csv", index=False)
    assert len(class_statements.load_reliability(["first"])) == 1
    with pytest.raises(SystemExit):
        class_statements.load_reliability(["first", "second"])


def test_statement_groups(tmp_path, monkeypatch):
    """On the made-up table the two-feature analysis gets three versions to read in its area; with
    an unreliable feature its rows read "no claim" and nothing is read; without a setting for its
    number of features the run stops before anything is read."""
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)  # no frozen model: the scaling is fitted
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    sessions = [REFERENCE_SESSION]
    reliable = reliability_table(REFERENCE_SESSION, {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.9})
    groups, to_read, version_rows, agreement = class_statements.statement_groups(
        sessions, table, masks, {2: (0.05, 0.9)}, calibrated([51, 100]), reliable
    )
    assert len(groups) == 1
    assert [row["version"] for row in groups[0]] == ["main", "strict check", "SNR-only check"]
    assert [row["units"] for row in groups[0]] == [75, 50, 75]
    assert list(to_read) == [("two_feature", "PFC", version) for version in ["main", "strict check", "SNR-only check"]]
    assert to_read[("two_feature", "PFC", "main")][1:] == (0.05, 0.9)
    assert len(version_rows) == 12  # six versions of the two-feature analysis and of the side check
    assert len(agreement) == 1
    unreliable = reliability_table(REFERENCE_SESSION, {"trough_to_peak_ms": 0.99, "peak_decay_ms": 0.5})
    groups, to_read, version_rows, agreement = class_statements.statement_groups(
        sessions, table, masks, {2: (0.05, 0.9)}, calibrated([51, 100]), unreliable
    )
    assert to_read == {}
    assert {row["reading_1"] for row in groups[0]} == {"no claim"}
    assert groups[0][0]["failed_condition"] == f"reliability of peak_decay_ms is 0.50 in {REFERENCE_SESSION}"
    with pytest.raises(SystemExit):
        class_statements.statement_groups(sessions, table, masks, {4: (0.05, 0.9)}, calibrated([51, 100]), reliable)


def test_detection_rates():
    """Rates come from the calibrated size nearest to the fit's, for its number of features; a
    truth that has not been run, or whose nearest cell has not finished its repeats, gives NaN."""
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
        inputs = classes.version_inputs(table, masks, analysis, "PFC", areas, scaling, fits_listed)
        rows, fitted = classes.fit_versions(analysis, "PFC", inputs)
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
