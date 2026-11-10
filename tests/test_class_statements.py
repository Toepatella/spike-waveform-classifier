"""Tests of the parts of the statements run that need no recordings: the names of extra classes,
the fragile marks, the comparison of versions and analyses, and the detection rates."""

import numpy as np
import pandas as pd
import pytest

import class_statements
import classes
from report import versions
from tests.test_classes import made_up_table

QUARTER = 0.25  # as analysis_plan.md states it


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


def test_mark_fragile():
    """A reading is fragile when the strict or SNR-only version reads differently; a version with
    too few units to be tested does not make it fragile."""
    rows = [
        {"reading_1": "two classes", "reading_2": "no third component shown"},
        {"reading_1": "two components, not shown to be separate classes", "reading_2": "not testable"},
        {"reading_1": "two classes", "reading_2": "no third component shown"},
    ]
    class_statements.mark_fragile(rows)
    assert rows[0]["fragile_reading_1"] is True
    assert rows[0]["fragile_reading_2"] is False
    rows = [
        {"reading_1": "two classes", "reading_2": "more than two classes (candidate)"},
        {"reading_1": "not testable", "reading_2": "not testable"},
        {"reading_1": "two classes", "reading_2": "no third component shown"},
    ]
    class_statements.mark_fragile(rows)
    assert rows[0]["fragile_reading_1"] is False
    assert rows[0]["fragile_reading_2"] is True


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
