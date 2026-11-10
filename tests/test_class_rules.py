"""Tests of the rules that turn points into readings: the statement on made-up numbers, and
decide and the stability on synthetic points with known classes."""

import numpy as np
import pytest

import class_rules
from mixture import eligible_class_counts, fit_mixture

# The readings and thresholds as analysis_plan.md states them, written out here rather than
# imported, so that a change to them in class_rules.py makes a test fail
READINGS_1 = [
    "not testable", "no classes shown", "two components, not shown to be separate classes", "two classes",
]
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
        "units": 100, "bic_classes": bic_classes, "icl_classes": icl_classes, "two_eligible": True,
        "three_eligible": three_eligible,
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


def test_stricter_settings_second_reading():
    """The second reading follows the setting too: a p of 0.03 for the test of 2 against 3 rejects
    at 0.05 and not at 0.02; a largest valley ratio of 0.85 counts at the limit 1.0 and not at
    0.8."""
    numbers = numbers_for(3, 3, 0.01, 0.03, 0.85, 0.9, 0.9, True)
    assert class_rules.statement(numbers, 0.05, 1.0, "")["reading_2"] == "more than two classes (candidate)"
    assert class_rules.statement(numbers, 0.02, 1.0, "")["reading_2"] == "no third component shown"
    at_limit = class_rules.statement(numbers, 0.05, 0.8, "")
    assert at_limit["reading_2"] == "a third component, not shown to be a class"
    assert at_limit["failed_condition"] == "a pair of classes has no valley"


def test_not_testable_without_two_classes():
    """Where two classes are not eligible, both readings are "not testable" and no test is run."""
    points = round_classes(1, [30], [0.0])
    counts = eligible_class_counts(30, 2)
    assert counts == [1]
    numbers, fits = class_rules.decide(points, counts, 0, 19, 10, None)
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert np.isnan(numbers["p_one_two"])
    assert result["reading_1"] == "not testable"
    assert result["reading_2"] == "not testable"


def test_statement_refuses_a_looser_setting():
    """decide computes its numbers for settings no looser than (0.05, 1.0); a looser one is an
    error, not a reading."""
    numbers = numbers_for(2, 2, 0.01, np.nan, 0.5, 0.9, 0.9, True)
    with pytest.raises(ValueError):
        class_rules.statement(numbers, 0.10, VALLEY_LIMIT, "")
    with pytest.raises(ValueError):
        class_rules.statement(numbers, LEVEL, 1.1, "")


def test_stated_numbers():
    """The rule's numbers that no other test depends on."""
    assert class_rules.SUBSET_SHARE == 0.8
    assert class_rules.STABLE_SHARE == STABLE_SHARE
    assert class_rules.STABLE_OVERLAP == STABLE_OVERLAP
    assert class_rules.LOOSEST_LEVEL == LEVEL
    assert class_rules.LOOSEST_VALLEY == VALLEY_LIMIT


def test_largest_valley_ratio():
    """Every pair counts: with classes at 0, 1.5 and 8 on the first axis the first two have no
    valley between them, so the largest ratio is 1 although the other pairs have deep valleys."""
    fit = {
        "weights": np.array([0.3, 0.3, 0.4]),
        "means": np.array([[0.0, 0.0], [1.5, 0.0], [8.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2), np.eye(2)]),
    }
    assert class_rules.largest_valley_ratio(fit) == 1.0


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
    assert numbers["p_two_three"] > LEVEL  # the test of 2 against 3, not a second test of 1 against 2
    assert numbers["gain_one_two"] > numbers["gain_two_three"]
    assert numbers["drawn_one_two"] == 19


def test_decide_without_three_classes():
    """Two classes 5 SD apart with 40 units: three classes are not eligible, so the second test is
    not run and the second reading is "not testable"."""
    points = round_classes(2, [17, 23], [0.0, 5.0])
    counts = eligible_class_counts(40, 2)
    assert counts == [1, 2]
    numbers, fits = class_rules.decide(points, counts, 0, 19, 10, None)
    result = class_rules.statement(numbers, LEVEL, VALLEY_LIMIT, "")
    assert np.isnan(numbers["p_two_three"])
    assert result["reading_1"] == "two classes"
    assert result["reading_2"] == "not testable"


def test_decide_claims_the_smaller_of_bic_and_icl():
    """Classes at 0, 7, 14 and 16.8: the last two overlap, so BIC chooses four classes and ICL
    three. The claim of more than two classes is made about the three-class fit: its valleys and
    its stability, not the four-class fit's."""
    points = round_classes(1, [40, 40, 60, 60], [0.0, 7.0, 14.0, 16.8])
    counts = eligible_class_counts(200, 2)
    numbers, fits = class_rules.decide(points, counts, 0, 19, 10, None)
    assert numbers["bic_classes"] == 4
    assert numbers["icl_classes"] == 3
    assert numbers["claimed_classes"] == 3
    assert numbers["many_valley"] == class_rules.largest_valley_ratio(fits[3])
    assert numbers["many_valley"] < 0.1
    share, overlap = class_rules.subset_stability(points, fits[3], counts, 10, 400)
    assert numbers["many_share"] == share
    assert numbers["many_overlap"] == overlap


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


def test_subset_stability_counts_more_classes():
    """A claim of two classes is stable when the subsets choose three: with classes at 0, 4 and
    14, the two-class fit joins the first two, every subset chooses three classes by BIC, which
    is two or more, and each subset's own two-class fit joins the same two."""
    points = round_classes(5, [45, 45, 60], [0.0, 4.0, 14.0])
    counts = eligible_class_counts(150, 2)
    share, overlap = class_rules.subset_stability(points, fit_mixture(points, 2, 20, 0), counts, 10, 0)
    assert share == 1.0
    assert overlap > 0.95


def test_subset_stability_takes_the_lowest_class():
    """Four classes 7 SD apart fitted with five: four classes reappear and the split one does
    not. The lowest class's mean overlap is what is returned, and it is below the threshold."""
    points = round_classes(6, [40, 40, 40, 40], [0.0, 7.0, 14.0, 21.0])
    counts = eligible_class_counts(160, 2)
    share, overlap = class_rules.subset_stability(points, fit_mixture(points, 5, 20, 0), counts, 10, 0)
    assert overlap < STABLE_OVERLAP
