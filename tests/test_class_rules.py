"""Tests of the rules that turn points into readings: the statement on made-up numbers, and
decide and the stability on synthetic points with known classes."""

import numpy as np

import class_rules
from mixture import eligible_class_counts, fit_mixture

# The readings and thresholds as analysis_plan.md states them, written out here rather than
# imported, so that a change to them in class_rules.py makes a test fail
READINGS_1 = ["no classes shown", "two components, not shown to be separate classes", "two classes"]
READINGS_2 = [
    "not run", "not testable", "no third component shown", "a third component, not shown to be a class",
    "more than two classes (candidate)", "more than two classes (candidate), intermediate-class check pending",
]
LEVEL = 0.05
VALLEY_LIMIT = 1.0
STABLE_SHARE = 0.8
STABLE_OVERLAP = 0.75


def round_classes(seed, sizes, centres):
    """Points in two dimensions from round classes of SD 1: sizes[k] points centred at centres[k]
    on the first axis."""
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(len(sizes)):
        part = rng.normal(0.0, 1.0, size=(sizes[k], 2))
        part[:, 0] += centres[k]
        parts.append(part)
    return np.vstack(parts)


def numbers_for(bic_classes, icl_classes, p_one_two, p_two_three, valley, share, overlap, three_eligible):
    """Made-up numbers of a fit in which the two-class and the many-class claims share one valley
    ratio and one pair of stability figures."""
    return {
        "units": 100, "bic_classes": bic_classes, "icl_classes": icl_classes, "three_eligible": three_eligible,
        "p_one_two": p_one_two, "two_valley": valley, "two_share": share, "two_overlap": overlap,
        "p_two_three": p_two_three, "claimed_classes": min(bic_classes, icl_classes),
        "many_valley": valley, "many_share": share, "many_overlap": overlap,
    }


def test_statement_gives_one_reading_each():
    """Every combination of inputs gives exactly one reading 1 and one reading 2 from the lists,
    and a failed condition only beside "a third component"."""
    combinations = 0
    for bic_classes in [1, 2, 3, 4]:
        for icl_classes in [1, 2, 3, 4]:
            for p_one_two in [0.01, 0.05, 0.2, np.nan]:
                for p_two_three in [0.01, 0.2, np.nan]:
                    for valley in [0.5, 0.95, 1.0, np.nan]:
                        for share in [0.9, 0.5, np.nan]:
                            for overlap in [0.9, 0.5]:
                                for three_eligible in [True, False]:
                                    for check in ["", "pending", "passes", "unstable", "possibly contaminated"]:
                                        numbers = numbers_for(
                                            bic_classes, icl_classes, p_one_two, p_two_three, valley, share,
                                            overlap, three_eligible,
                                        )
                                        result = class_rules.statement(numbers, LEVEL, 0.9, check)
                                        assert result["reading_1"] in READINGS_1
                                        assert result["reading_2"] in READINGS_2
                                        third = result["reading_2"] == "a third component, not shown to be a class"
                                        assert (result["failed_condition"] != "") == third
                                        combinations += 1
    assert combinations == 4 * 4 * 4 * 3 * 4 * 3 * 2 * 2 * 5


def test_no_classes_shown():
    """BIC choosing one class, a test that does not reject, or a test that was not run, each give
    "no classes shown", and the second reading is then not run."""
    for numbers in [
        numbers_for(1, 1, 0.01, 0.01, 0.5, 0.9, 0.9, True),
        numbers_for(3, 3, 0.051, 0.01, 0.5, 0.9, 0.9, True),
        numbers_for(3, 3, np.nan, 0.01, 0.5, 0.9, 0.9, True),
    ]:
        result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
        assert result["reading_1"] == "no classes shown"
        assert result["reading_2"] == "not run"


def test_two_classes_need_valley_and_stability():
    """A rejecting test gives "two classes" only with a valley and both stability thresholds met.
    A p equal to the level rejects."""
    good = numbers_for(2, 2, 0.05, np.nan, 0.5, STABLE_SHARE, STABLE_OVERLAP, True)
    assert class_rules.statement(good, LEVEL, VALLEY_LIMIT, "")["reading_1"] == "two classes"
    components = "two components, not shown to be separate classes"
    no_valley = numbers_for(2, 2, 0.01, np.nan, 1.0, 0.9, 0.9, True)
    assert class_rules.statement(no_valley, LEVEL, VALLEY_LIMIT, "")["reading_1"] == components
    few_subsets = numbers_for(2, 2, 0.01, np.nan, 0.5, 0.79, 0.9, True)
    assert class_rules.statement(few_subsets, LEVEL, VALLEY_LIMIT, "")["reading_1"] == components
    low_overlap = numbers_for(2, 2, 0.01, np.nan, 0.5, 0.9, 0.74, True)
    assert class_rules.statement(low_overlap, LEVEL, VALLEY_LIMIT, "")["reading_1"] == components
    not_computed = numbers_for(2, 2, 0.01, np.nan, 0.5, np.nan, np.nan, True)
    assert class_rules.statement(not_computed, LEVEL, VALLEY_LIMIT, "")["reading_1"] == components


def test_second_reading_ladder():
    """The second reading, case by case."""
    two = numbers_for(2, 2, 0.01, np.nan, 0.5, 0.9, 0.9, False)
    assert class_rules.statement(two, LEVEL, VALLEY_LIMIT, "")["reading_2"] == "not testable"
    two["three_eligible"] = True
    assert class_rules.statement(two, LEVEL, VALLEY_LIMIT, "")["reading_2"] == "no third component shown"
    not_rejected = numbers_for(3, 3, 0.01, 0.2, 0.5, 0.9, 0.9, True)
    assert class_rules.statement(not_rejected, LEVEL, VALLEY_LIMIT, "")["reading_2"] == "no third component shown"
    candidate = numbers_for(3, 3, 0.01, 0.01, 0.5, 0.9, 0.9, True)
    assert class_rules.statement(candidate, LEVEL, VALLEY_LIMIT, "")["reading_2"] == "more than two classes (candidate)"
    assert class_rules.statement(candidate, LEVEL, VALLEY_LIMIT, "passes")["reading_2"] == (
        "more than two classes (candidate)"
    )
    assert class_rules.statement(candidate, LEVEL, VALLEY_LIMIT, "pending")["reading_2"] == (
        "more than two classes (candidate), intermediate-class check pending"
    )
    third = "a third component, not shown to be a class"
    blocked = class_rules.statement(candidate, LEVEL, VALLEY_LIMIT, "unstable")
    assert blocked["reading_2"] == third
    assert blocked["failed_condition"] == "intermediate-class check: unstable"
    by_icl = class_rules.statement(numbers_for(3, 2, 0.01, 0.01, 0.5, 0.9, 0.9, True), LEVEL, VALLEY_LIMIT, "")
    assert by_icl["reading_2"] == third
    assert by_icl["failed_condition"] == "ICL chooses fewer than three"
    by_valley = class_rules.statement(numbers_for(3, 3, 0.01, 0.01, 1.0, 0.9, 0.9, True), LEVEL, VALLEY_LIMIT, "")
    assert by_valley["failed_condition"] == "a pair of classes has no valley"
    by_stability = class_rules.statement(numbers_for(4, 3, 0.01, 0.01, 0.5, 0.9, 0.5, True), LEVEL, VALLEY_LIMIT, "")
    assert by_stability["failed_condition"] == "not stable over subsets"


def test_third_class_without_two_separate_classes():
    """A three-class fit can pass although the two-class fit has no valley: the readings are then
    "two components" and "more than two classes (candidate)"."""
    numbers = numbers_for(3, 3, 0.01, 0.01, 0.5, 0.9, 0.9, True)
    numbers["two_valley"] = 1.0
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert result["reading_1"] == "two components, not shown to be separate classes"
    assert result["reading_2"] == "more than two classes (candidate)"


def test_stricter_settings():
    """A valley ratio of 0.85 counts at the limit 1.0 and not at 0.8; a p of 0.03 rejects at 0.05
    and not at 0.02."""
    numbers = numbers_for(2, 2, 0.03, np.nan, 0.85, 0.9, 0.9, True)
    assert class_rules.statement(numbers, 0.05, 1.0, "")["reading_1"] == "two classes"
    assert class_rules.statement(numbers, 0.05, 0.8, "")["reading_1"] == (
        "two components, not shown to be separate classes"
    )
    assert class_rules.statement(numbers, 0.02, 1.0, "")["reading_1"] == "no classes shown"


def test_decide_on_one_class():
    """One round class: no classes shown, and what follows the first test is not computed."""
    points = round_classes(1, [60], [0.0])
    numbers, fits = class_rules.decide(points, eligible_class_counts(60, 2), 0, 19, 10, None)
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert result["reading_1"] == "no classes shown"
    assert numbers["p_one_two"] > LEVEL
    assert np.isnan(numbers["p_two_three"])
    assert np.isnan(numbers["two_share"])
    again, fits = class_rules.decide(points, eligible_class_counts(60, 2), 0, 19, 10, None)
    assert again["p_one_two"] == numbers["p_one_two"]  # the same seed gives the same numbers


def test_decide_on_two_classes():
    """Two classes 5 SD apart: two classes, and no third component."""
    points = round_classes(2, [25, 35], [0.0, 5.0])
    numbers, fits = class_rules.decide(points, eligible_class_counts(60, 2), 0, 19, 10, None)
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert numbers["bic_classes"] == 2
    assert numbers["p_one_two"] == 1 / 20
    assert numbers["two_valley"] < 0.5
    assert numbers["two_share"] >= STABLE_SHARE
    assert numbers["two_overlap"] >= STABLE_OVERLAP
    assert result["reading_1"] == "two classes"
    assert result["reading_2"] == "no third component shown"


def test_decide_on_three_classes():
    """Three classes 6 SD apart with 150 units: more than two classes (candidate)."""
    points = round_classes(3, [45, 45, 60], [0.0, 6.0, 12.0])
    numbers, fits = class_rules.decide(points, eligible_class_counts(150, 2), 0, 19, 10, None)
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert numbers["bic_classes"] == 3
    assert numbers["icl_classes"] == 3
    assert numbers["claimed_classes"] == 3
    assert numbers["p_two_three"] == 1 / 20
    assert numbers["many_valley"] < 0.5
    assert result["reading_2"] == "more than two classes (candidate)"


def test_subset_stability():
    """Two classes 6 SD apart reappear in every subset. Forcing three classes onto them does not:
    the made-up third class has a low overlap."""
    points = round_classes(4, [40, 60], [0.0, 6.0])
    counts = eligible_class_counts(100, 2)
    share, overlap = class_rules.subset_stability(points, fit_mixture(points, 2, 20, 0), counts, 10, 0)
    assert share == 1.0
    assert overlap > 0.95
    share, overlap = class_rules.subset_stability(points, fit_mixture(points, 3, 20, 0), counts, 10, 0)
    assert share < STABLE_SHARE
    assert overlap < STABLE_OVERLAP
