"""The rules that turn one set of points into Objective 1's readings: the number of classes by
BIC and ICL, the tests by simulation, the valleys between classes, the stability of the classes
over random subsets, and the statement these give. The calibration on simulated units and the
statements on recorded units both go through decide and statement."""

import numpy as np

from mixture import (
    N_INIT, TEST_STARTS, choose_class_count, hard_labels, jaccard_by_class, lowest_score, ridgeline_valley,
    simulation_test,
)

SUBSET_SHARE = 0.8  # each stability subset holds this share of the units
STABLE_SHARE = 0.8  # stable: at least this share of subsets choose the claimed class count or more...
STABLE_OVERLAP = 0.75  # ...and every class's mean Jaccard overlap with its best match is at least this
LOOSEST_LEVEL = 0.05  # the first test level tried; the calibration may adopt a stricter one
LOOSEST_VALLEY = 1.0  # the first valley limit tried: any dip counts

# Readings of the intermediate-class check (analysis_plan.md) that stop a third class being claimed
BLOCKING_CHECK_READINGS = ["possibly contaminated", "unstable"]


def subset_stability(points, fit, counts, subsets, seed):
    """How well the classes of a fitted mixture reappear in random subsets of the units.

    Each subset holds SUBSET_SHARE of the units, drawn without replacement. In each, the class
    count is chosen again by BIC among `counts`, and a mixture with the fit's own class count is
    compared with the fit's labels on the same units. Returns (share of subsets choosing at least
    the fit's class count, the lowest of the classes' mean Jaccard overlaps).
    """
    classes = len(fit["weights"])
    full_labels = hard_labels(points, fit)
    size = int(round(SUBSET_SHARE * len(points)))
    rng = np.random.default_rng(seed)
    chose_as_many = 0
    overlap_sums = {}
    for label in np.unique(full_labels):
        overlap_sums[int(label)] = 0.0
    for subset in range(subsets):
        keep = np.sort(rng.choice(len(points), size=size, replace=False))
        chosen, rows, fits = choose_class_count(points[keep], counts, TEST_STARTS, seed + 1000 + 10 * subset)
        if chosen >= classes:
            chose_as_many += 1
        subset_labels = hard_labels(points[keep], fits[classes])
        overlaps = jaccard_by_class(full_labels[keep], subset_labels)
        for label in overlap_sums:
            overlap_sums[label] += overlaps.get(label, 0.0)  # 0 if the class has no unit in the subset
    lowest_mean = min(overlap_sums.values()) / subsets
    return chose_as_many / subsets, lowest_mean


def largest_valley_ratio(fit):
    """The largest valley ratio over every pair of classes of a fitted mixture: that of the pair
    least separated."""
    classes = len(fit["weights"])
    largest = 0.0
    for first in range(classes):
        for second in range(first + 1, classes):
            largest = max(largest, ridgeline_valley(fit, first, second))
    return largest


def decide(points, counts, seed, repeats, subsets, stop_after):
    """The numbers a statement needs, for one set of points and its eligible class counts.

    The tests draw `repeats` simulated data sets (`stop_after` as in mixture.simulation_test), and
    the stability uses `subsets` random subsets. The second test, and each stability, is computed
    only when the conditions before it hold at the loosest setting (LOOSEST_LEVEL, LOOSEST_VALLEY);
    otherwise its entry stays NaN, and no stricter setting could use it. Returns (numbers, fits):
    the numbers as a dict, and the fitted mixtures by class count.
    """
    chosen, rows, fits = choose_class_count(points, counts, N_INIT, seed)
    numbers = {
        "units": len(points),
        "bic_classes": chosen,
        "icl_classes": lowest_score(rows, "icl"),
        "two_eligible": 2 in counts,
        "three_eligible": 3 in counts,
        "gain_one_two": np.nan,
        "p_one_two": np.nan,
        "drawn_one_two": np.nan,
        "two_valley": np.nan,
        "two_share": np.nan,
        "two_overlap": np.nan,
        "gain_two_three": np.nan,
        "p_two_three": np.nan,
        "drawn_two_three": np.nan,
        "claimed_classes": np.nan,
        "many_valley": np.nan,
        "many_share": np.nan,
        "many_overlap": np.nan,
    }
    if 2 not in counts:
        return numbers, fits
    numbers["gain_one_two"], numbers["p_one_two"], numbers["drawn_one_two"] = simulation_test(
        points, 1, repeats, seed + 100, stop_after
    )
    numbers["two_valley"] = ridgeline_valley(fits[2], 0, 1)
    first_rejects = numbers["bic_classes"] >= 2 and numbers["p_one_two"] <= LOOSEST_LEVEL
    if not first_rejects:
        return numbers, fits
    if numbers["two_valley"] < LOOSEST_VALLEY:
        numbers["two_share"], numbers["two_overlap"] = subset_stability(points, fits[2], counts, subsets, seed + 300)
    if 3 not in counts:
        return numbers, fits
    numbers["gain_two_three"], numbers["p_two_three"], numbers["drawn_two_three"] = simulation_test(
        points, 2, repeats, seed + 200, stop_after
    )
    claimed = min(numbers["bic_classes"], numbers["icl_classes"])  # the smaller of the two choices
    if claimed >= 3 and numbers["p_two_three"] <= LOOSEST_LEVEL:
        numbers["claimed_classes"] = claimed
        numbers["many_valley"] = largest_valley_ratio(fits[claimed])
        if numbers["many_valley"] < LOOSEST_VALLEY:
            numbers["many_share"], numbers["many_overlap"] = subset_stability(
                points, fits[claimed], counts, subsets, seed + 400
            )
    return numbers, fits


def rejects(p, level):
    """Whether a test with this p rejects at this level. A test that was not run (NaN) does not."""
    return bool(p <= level)  # a comparison with NaN is False


def has_valley(ratio, valley_limit):
    """Whether a valley ratio counts as a valley under this limit. A ratio that was not computed
    (NaN) does not."""
    return bool(ratio < valley_limit)  # a comparison with NaN is False


def is_stable(share, overlap):
    """Whether a claim meets both stability thresholds. Stability that was not computed does not."""
    return bool(share >= STABLE_SHARE and overlap >= STABLE_OVERLAP)


def statement(numbers, level, valley_limit, check_reading):
    """The two readings of one fit under a setting (test level, valley limit).

    `check_reading` is what the intermediate-class check says of the fit's classes other than the
    narrowest and broadest: "" when there is nothing to check or the check passed, "pending" when
    it has not been run, or one of its readings. Returns a dict: reading_1, reading_2 and
    failed_condition (why a third component is not a class; "" otherwise). Raises ValueError for a
    setting looser than (LOOSEST_LEVEL, LOOSEST_VALLEY), for which decide computed nothing.
    """
    if level > LOOSEST_LEVEL or valley_limit > LOOSEST_VALLEY:
        raise ValueError("the setting is looser than the one the numbers were computed for")
    result = {"reading_1": "", "reading_2": "not run", "failed_condition": ""}
    if not numbers["two_eligible"]:
        result["reading_1"] = "not testable"
        result["reading_2"] = "not testable"
        return result
    if numbers["bic_classes"] == 1 or not rejects(numbers["p_one_two"], level):
        result["reading_1"] = "no classes shown"
        return result
    if has_valley(numbers["two_valley"], valley_limit) and is_stable(numbers["two_share"], numbers["two_overlap"]):
        result["reading_1"] = "two classes"
    else:
        result["reading_1"] = "two components, not shown to be separate classes"
    if not numbers["three_eligible"]:
        result["reading_2"] = "not testable"
        return result
    if numbers["bic_classes"] < 3 or not rejects(numbers["p_two_three"], level):
        result["reading_2"] = "no third component shown"
        return result
    failed = ""  # the first condition of a class that the third component does not meet
    if numbers["icl_classes"] < 3:
        failed = "ICL chooses fewer than three"
    elif not has_valley(numbers["many_valley"], valley_limit):
        failed = "a pair of classes has no valley"
    elif not is_stable(numbers["many_share"], numbers["many_overlap"]):
        failed = "not stable over subsets"
    elif check_reading in BLOCKING_CHECK_READINGS:
        failed = f"intermediate-class check: {check_reading}"
    if failed:
        result["reading_2"] = "a third component, not shown to be a class"
        result["failed_condition"] = failed
    elif check_reading == "pending":
        result["reading_2"] = "more than two classes (candidate), intermediate-class check pending"
    else:
        result["reading_2"] = "more than two classes (candidate)"
    return result
