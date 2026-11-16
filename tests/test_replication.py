"""Tests of the parts of the replication that need no recordings: which fold holds out each
session of a pool and how a refitted fold is made, the comparison of class shares, the unmatched
test, the held-out gain, the session classifier, the refit, the rows of a fold, the verdicts and
their summary, on made-up files, points and labels. The chain check is tested in
test_chain_check.py."""

import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import chain_check
import class_calibration
import class_statements
import classes
import intermediate_check
import replication
import sessions
from mixture import eligible_class_counts, fit_mixture
from report import versions
from tests.test_classes import NARROW, FinishedTask, InProcessWorkers, made_up_table, stop_here

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
MIN_TRANSFER_UNITS = 10
REPLICATED_RAND = 0.8


def two_groups(seed, sizes, distance):
    """Points in two dimensions from two round groups of SD 1, `distance` apart on the first axis."""
    rng = np.random.default_rng(seed)
    points = rng.normal(0.0, 1.0, size=(sizes[0] + sizes[1], 2))
    points[sizes[0]:, 0] += distance
    return points


def test_stated_numbers():
    """The numbers the rule states."""
    assert replication.MIN_TRANSFER_UNITS == MIN_TRANSFER_UNITS
    assert replication.REPLICATED_RAND == REPLICATED_RAND
    assert replication.SHARE_SHUFFLES == 9999
    assert replication.GAIN_RESAMPLES == 9999
    assert replication.LARGEST_UNITS == 5
    assert (replication.CLASSIFIER_FOLDS, replication.CLASSIFIER_REPEATS, replication.CLASSIFIER_SHUFFLES) == (10, 10, 1999)
    assert replication.DIFFER_LEVEL == 0.05
    assert replication.THIRD_CLASS_LEVEL == 0.05
    assert replication.REPLICATION_SEED == 500_000_000
    assert replication.CANDIDATE == "more than two classes (candidate)"
    assert replication.PENDING == "more than two classes (candidate), intermediate-class check pending"


def test_class_counts_and_text():
    """Units per class, and the text that lists them with their shares."""
    labels = np.array([1, 1, 2, 3, 3, 3, 3, 3])
    assert replication.class_counts(labels, 3) == [2, 1, 5]
    assert replication.class_counts(labels, 4) == [2, 1, 5, 0]
    assert replication.shares_text([1, 3]) == "class 1: 1 (0.25); class 2: 3 (0.75)"


def test_class_shares_p(monkeypatch):
    """Two classes use Fisher's exact test; more use shuffles: equal shares give a large p, very
    different shares the smallest p the shuffles allow; one class gives no p."""
    monkeypatch.setattr(replication, "SHARE_SHUFFLES", 499)
    earlier = np.array([1] * 20 + [2] * 30)
    new = np.array([1] * 25 + [2] * 15)
    by_fisher = stats.fisher_exact([[20, 30], [25, 15]]).pvalue
    assert replication.class_shares_p(earlier, new, 2, 0) == pytest.approx(by_fisher)
    earlier = np.array([1] * 20 + [2] * 20 + [3] * 20)
    same = np.array([1] * 10 + [2] * 10 + [3] * 10)
    different = np.array([1] * 28 + [2] * 1 + [3] * 1)
    assert replication.class_shares_p(earlier, same, 3, 0) > 0.9
    assert replication.class_shares_p(earlier, different, 3, 0) == 1 / 500
    assert replication.class_shares_p(earlier, same, 3, 0) == replication.class_shares_p(earlier, same, 3, 0)
    assert np.isnan(replication.class_shares_p(np.ones(10), np.ones(5), 1, 0))


def test_unmatched_p_against_simulation():
    """The beta-binomial p equals how often at least that many new units lie beyond a threshold
    that was itself the 50th smallest of 51 like units."""
    rng = np.random.default_rng(0)
    runs = 20000
    at_least_five = 0
    for run in range(runs):
        threshold = np.sort(rng.random(51))[50 - 1]
        if np.sum(rng.random(40) > threshold) >= 5:
            at_least_five += 1
    assert replication.unmatched_p(5, 40, 51, 50) == pytest.approx(at_least_five / runs, abs=0.01)
    assert replication.unmatched_p(0, 40, 51, 50) == pytest.approx(1.0, abs=1e-12)
    assert replication.unmatched_p(0, 40, 51, 50) <= 1.0
    assert replication.unmatched_p(30, 40, 51, 50) < 1e-6
    # a very small p keeps its digits: one of 2 new units beyond the largest of 3 has the chance
    # 1 - (3/4)(4/5) = 0.4, and all 60 new units beyond the 50th of 51 is far below 1e-15
    assert replication.unmatched_p(1, 2, 3, 3) == pytest.approx(0.4, rel=1e-12)
    assert 0 < replication.unmatched_p(60, 60, 51, 50) < 1e-20


def test_held_out_gain(monkeypatch):
    """A second class that is there predicts new units better; a second class that is not there
    does not. The same seed gives the same numbers."""
    monkeypatch.setattr(replication, "GAIN_RESAMPLES", 999)
    earlier = two_groups(1, [60, 90], 5.0)
    new = two_groups(2, [40, 60], 5.0)
    real = replication.held_out_gain(fit_mixture(earlier, 1, 5, 0), fit_mixture(earlier, 2, 5, 0), new, 3)
    assert real["gain"] > 0.3
    assert real["low"] > 0
    assert real["low"] < real["gain"] < real["high"]
    assert real["p"] <= 0.01
    assert 0 < real["share_of_largest"] < 0.5
    assert real == replication.held_out_gain(fit_mixture(earlier, 1, 5, 0), fit_mixture(earlier, 2, 5, 0), new, 3)
    one_group = two_groups(3, [150, 0], 0.0)
    more_of_it = two_groups(4, [100, 0], 0.0)
    none = replication.held_out_gain(fit_mixture(one_group, 1, 5, 0), fit_mixture(one_group, 2, 5, 0), more_of_it, 3)
    assert none["gain"] < 0.05
    assert none["p"] > 0.05


def test_unit_log_densities():
    """One round class of SD 1 at the origin: the log-density at the centre is -ln(2 pi)."""
    numbers = {"weights": np.array([1.0]), "means": np.zeros((1, 2)), "covariances": np.array([np.eye(2)])}
    values = replication.unit_log_densities(np.array([[0.0, 0.0], [1.0, 0.0]]), numbers)
    assert values[0] == pytest.approx(-np.log(2 * np.pi))
    assert values[1] == pytest.approx(-np.log(2 * np.pi) - 0.5)


def test_session_classifier(monkeypatch):
    """Units from one distribution cannot be told apart by session; units shifted by 3 SD can."""
    monkeypatch.setattr(replication, "CLASSIFIER_REPEATS", 1)
    monkeypatch.setattr(replication, "CLASSIFIER_SHUFFLES", 39)
    earlier = two_groups(5, [80, 0], 0.0)
    alike = two_groups(6, [40, 0], 0.0)
    result = replication.session_classifier(earlier, alike, 0)
    assert 0.3 < result["classifier_accuracy"] < 0.65
    assert result["classifier_p"] > 0.05
    assert (result["classifier_shuffles"], result["classifier_repeats"]) == (39, 1)
    shifted = alike + np.array([3.0, 0.0])
    result = replication.session_classifier(earlier, shifted, 0)
    assert result["classifier_accuracy"] > 0.9
    assert result["classifier_p"] == 1 / 40


def test_the_refit_of_a_held_out_session(monkeypatch):
    """Held-out units with the same two groups as the training mixture read "two classes", rest on
    the stability subsets, give the numbers behind their readings (the numbers of classes by BIC
    and by ICL, the first test's gain, the two-class valley, share and overlap, the second test's
    p, data sets and gain, with the gain between the fits of two and three classes beside it) and
    agree with the training labels; no third class is claimed, so no condition failed and no
    claimed classes, valley or stability are written. One group only reads "no classes shown",
    draws no subsets, and has no share, overlap or second test. Would catch subsets written where
    none were drawn, or the second test's numbers left out or written where it was not run."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)
    monkeypatch.setattr(replication, "SUBSETS", 10)
    training_two = fit_mixture(two_groups(1, [40, 60], 6.0), 2, 20, 0)
    held_out = two_groups(2, [25, 35], 6.0)
    result = replication.refit(held_out, [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert result["held_out_reading_1"] == "two classes"
    assert result["rand_index"] > 0.9
    assert (result["held_out_drawn_one_two"], result["held_out_subsets"], result["refit_seed"]) == (19, 10, 0)
    assert (result["held_out_bic_classes"], result["held_out_icl_classes"]) == (2, 2)
    assert result["held_out_gain_one_two"] > 0
    assert result["held_out_two_valley"] < 0.5
    assert not np.isnan(result["held_out_two_share"]) and not np.isnan(result["held_out_two_overlap"])
    assert 0 < result["held_out_p_two_three"] <= 1  # the first test rejects and three classes are eligible
    assert result["held_out_drawn_two_three"] == 19
    assert not np.isnan(result["held_out_gain_two_three"]) and not np.isnan(result["held_out_fits_gain_two_three"])
    assert result["held_out_failed_condition"] == ""
    for name in ["claimed_classes", "many_valley", "many_share", "many_overlap"]:
        assert np.isnan(result[f"held_out_{name}"]), name
    one_group = two_groups(3, [60, 0], 0.0)
    result = replication.refit(one_group, [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert result["held_out_reading_1"] == "no classes shown"
    assert np.isnan(result["held_out_subsets"])  # no stability was drawn
    assert np.isnan(result["held_out_two_share"]) and np.isnan(result["held_out_two_overlap"])
    assert np.isnan(result["held_out_p_two_three"])
    for name in ["drawn_two_three", "gain_two_three", "fits_gain_two_three", "claimed_classes", "many_valley"]:
        assert np.isnan(result[f"held_out_{name}"]), name
    assert result["held_out_failed_condition"] == ""


def test_the_refit_reads_the_training_valley_limit(monkeypatch):
    """refit reads its numbers under the valley limit it is given (rule 14: the setting of the
    training statements), here numbers fixed in place of decide's: a stable two-class fit with a
    valley of 0.9 reads "two components" under a limit of 0.8 and "two classes" under 1.0; a
    claimed three-class fit whose largest valley is 0.9 reads "a third component, not shown to be
    a class" under 0.8, naming the pair without a valley, and the candidate pending the
    intermediate-class check under 1.0, with no condition failed; the same claim with a share of
    0.125 and an overlap of 0.387 reads a third component under 1.0, not stable over subsets. The
    claimed classes, their largest valley and their stability are written as decide gives them,
    and the gain between the fits of two and three classes beside the second test's. Would catch a
    refit read under the loosest valley limit, or its failed condition or claimed numbers left
    out."""
    training_two = fit_mixture(two_groups(1, [40, 60], 6.0), 2, 20, 0)
    training_three = fit_mixture(two_groups(1, [40, 60], 6.0), 3, 20, 0)
    held_out = two_groups(2, [25, 35], 6.0)
    numbers = {
        "units": 60, "bic_classes": 2, "icl_classes": 2, "two_eligible": True, "three_eligible": True,
        "gain_one_two": 5.0, "p_one_two": 0.05, "drawn_one_two": 19, "two_valley": 0.9, "two_share": 1.0,
        "two_overlap": 1.0, "gain_two_three": 1.0, "p_two_three": 0.5, "drawn_two_three": 19,
        "claimed_classes": np.nan, "many_valley": np.nan, "many_share": np.nan, "many_overlap": np.nan,
    }
    fits = {2: training_two, 3: training_three}
    monkeypatch.setattr(replication, "decide", lambda *arguments: (dict(numbers), fits))
    strict = replication.refit(held_out, [1, 2, 3], 0, 0.05, 0.8, training_two)
    loose = replication.refit(held_out, [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert strict["held_out_reading_1"] == "two components, not shown to be separate classes"
    assert loose["held_out_reading_1"] == "two classes"
    fits_gain = 2 * (training_three["log_likelihood"] - training_two["log_likelihood"])
    assert (loose["held_out_gain_two_three"], loose["held_out_drawn_two_three"]) == (1.0, 19)
    assert abs(loose["held_out_fits_gain_two_three"] - fits_gain) <= 1e-12
    numbers.update({
        "bic_classes": 3, "icl_classes": 3, "two_valley": 1.0, "two_share": np.nan, "two_overlap": np.nan,
        "p_two_three": 0.05, "claimed_classes": 3, "many_valley": 0.9, "many_share": 1.0, "many_overlap": 1.0,
    })
    strict = replication.refit(held_out, [1, 2, 3], 0, 0.05, 0.8, training_two)
    loose = replication.refit(held_out, [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert strict["held_out_reading_2"] == "a third component, not shown to be a class"
    assert strict["held_out_failed_condition"] == "a pair of classes has no valley"
    assert loose["held_out_reading_2"] == replication.PENDING
    assert loose["held_out_failed_condition"] == ""
    assert (strict["held_out_claimed_classes"], strict["held_out_many_valley"]) == (3, 0.9)
    assert (strict["held_out_many_share"], strict["held_out_many_overlap"]) == (1.0, 1.0)
    numbers.update({"many_share": 0.125, "many_overlap": 0.387})
    unstable = replication.refit(held_out, [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert unstable["held_out_reading_2"] == "a third component, not shown to be a class"
    assert unstable["held_out_failed_condition"] == "not stable over subsets"
    assert (unstable["held_out_many_share"], unstable["held_out_many_overlap"]) == (0.125, 0.387)


def test_a_fold_verdict_names_the_first_condition_that_failed():
    """A tested row is not a testable fold where its training analysis makes no claim there, and its
    refit is not run where two classes are not eligible in the held-out session alone. A testable
    fold replicates the two classes only when the training reading 1 and the refit's reading 1 are
    "two classes" and both adjusted Rand indices are 0.8 or more (0.8 itself included); otherwise
    its verdict names the first of these that failed, in rule 14's order."""
    replicated = {
        "training_reading_1": "two classes", "held_out_reading_1": "two classes", "rand_index": REPLICATED_RAND,
        "training_rand_index_two": REPLICATED_RAND,
    }
    assert replication.fold_verdict(dict(replicated)) == "replicated"
    cases = [
        ("training_reading_1", "no claim", "not testable: the training analysis makes no claim there"),
        ("training_reading_1", "no classes shown", "not replicated: the training reading 1 is not two classes"),
        ("held_out_reading_1", "no classes shown", "not replicated: the refit's reading 1 is not two classes"),
        ("rand_index", 0.79, "not replicated: the refit's adjusted Rand index is under 0.8"),
        ("training_rand_index_two", 0.79, "not replicated: the training and the pooled two-class labels agree under 0.8"),
        ("training_rand_index_two", np.nan, "not replicated: the training and the pooled two-class labels agree under 0.8"),
    ]
    for column, value, expected in cases:
        row = dict(replicated)
        row[column] = value
        assert replication.fold_verdict(row) == expected, (column, value)
    row = dict(replicated)  # the first condition that fails is named, whatever fails after it
    row["training_reading_1"] = "no classes shown"
    row["held_out_reading_1"] = "no classes shown"
    row["rand_index"] = 0.1
    assert replication.fold_verdict(row) == "not replicated: the training reading 1 is not two classes"
    row = dict(replicated)
    row["held_out_reading_1"] = "two components, not shown to be separate classes"
    row["rand_index"] = 0.1
    assert replication.fold_verdict(row) == "not replicated: the refit's reading 1 is not two classes"
    no_refit = {"training_reading_1": "no classes shown", "training_rand_index_two": 1.0}  # a claim, and no refit
    assert replication.fold_verdict(no_refit) == "refit not run: two classes are not eligible in the held-out session alone"
    no_claim = {"training_reading_1": "no claim", "training_rand_index_two": 1.0}
    assert replication.fold_verdict(no_claim) == "not testable: the training analysis makes no claim there"


def fold_row(held_out, verdict, testable_two, training_analysis, prospective=False):
    """A made-up row of the fold table for the verdict tests, of the analysis "two_feature" in
    "CA3"."""
    return {
        "analysis": "two_feature", "fit": "CA3", "held_out_session": held_out, "verdict": verdict,
        "testable_two": testable_two, "training_analysis": training_analysis, "prospective": prospective,
    }


def test_the_two_class_verdict_of_an_analysis_and_area():
    """The pooled two classes are replicated when a fold is testable and every testable fold
    replicates them, not replicated when a testable fold does not, and not tested by leaving
    sessions out when no fold is testable; any other pooled reading has nothing to replicate. A
    fold that ended in an error leaves no verdict. A verdict waits while the pooled analysis or the
    training analysis of any fold holds a fit of the analysis and area marked as not converged,
    also a fold not tested there and where no fold is testable, unless a testable fold that rests
    on no such fit has failed."""
    replicated = fold_row("red", "replicated", True, "pool_without_red")
    failed = fold_row("green", "not replicated: the refit's reading 1 is not two classes", True, "pool_without_green")
    untested = fold_row("blue", "refit not run: two classes are not eligible in the held-out session alone", False, "pool_without_blue")
    reason = {
        "analysis": "two_feature", "fit": "CA3", "held_out_session": "amber", "verdict": "not tested: fewer than 10 main units",
        "training_analysis": "pool_without_amber", "prospective": False,
    }
    error = fold_row("green", "error: ValueError('a made-up failure')", True, "pool_without_green")
    verdict = replication.two_class_verdict
    assert verdict([replicated, untested, reason], "two classes", "pool", set()) == "replicated"
    assert verdict([replicated, failed], "two classes", "pool", set()) == "not replicated"
    assert verdict([untested, reason], "two classes", "pool", set()) == "not tested by leaving sessions out"
    assert verdict([replicated, failed], "no classes shown", "pool", set()) == "nothing to replicate"
    assert verdict([replicated, failed], "", "pool", set()) == "nothing to replicate"  # no pooled statement there
    assert verdict([failed, error], "two classes", "pool", set()) == "waiting: a fold ended in an error"
    waiting = "waiting: a fit did not converge (rule 4)"
    assert verdict([replicated, untested], "two classes", "pool", {("pool_without_red", "two_feature", "CA3")}) == waiting
    assert verdict([replicated, failed], "two classes", "pool", {("pool", "two_feature", "CA3")}) == waiting
    assert verdict([replicated, failed], "two classes", "pool", {("pool_without_red", "two_feature", "CA3")}) == "not replicated"
    assert verdict([replicated, failed], "two classes", "pool", {("pool_without_green", "two_feature", "CA3")}) == waiting
    assert verdict([replicated, reason], "two classes", "pool", {("pool_without_amber", "two_feature", "CA3")}) == waiting
    assert verdict([untested, reason], "two classes", "pool", {("pool", "two_feature", "CA3")}) == waiting
    other_fits = {("pool", "two_feature", "DG"), ("pool", "four_feature", "CA3"), ("pool_without_red", "two_feature", "DG")}
    assert verdict([replicated, untested], "two classes", "pool", other_fits) == "replicated"


def test_the_third_class_verdict_of_an_analysis_and_area():
    """More than two classes are replicated in this animal only on the prospective fold: the pooled
    reading 2 and the prospective fold's frozen reading 2 are candidates, the fold is testable for
    three, the held-out gain of three classes over two has a p of 0.05 or less (0.05 itself
    included) and the frozen and the pooled three-class labels of the training units agree at
    0.8 or more. Without a prospective fold, with its frozen reading 2 not a candidate, or with it
    not testable for three (a row not tested included), the third class is not yet held out; with
    neither reading a candidate there is no third class to replicate; a pending
    intermediate-class check (pooled or frozen), an error and a fit not converged leave the
    verdict waiting. The pooled analysis's fit not converged makes it wait also where the third
    class would not yet be held out; a refitted fold's does not, nor one of the prospective fold's
    training analysis, whose fits are not read (it is frozen, and rule 4 freezes no analysis
    holding a fit not converged without a dated note)."""
    candidate = "more than two classes (candidate)"
    pending = "more than two classes (candidate), intermediate-class check pending"
    prospective = {
        "analysis": "two_feature", "fit": "DG", "held_out_session": "blue",
        "verdict": "not replicated: the refit's reading 1 is not two classes", "training_analysis": "pooled_red_to_green",
        "prospective": True, "testable_two": True, "testable_three": True, "gain_three_over_two_p": 0.05,
        "training_rand_index_three": REPLICATED_RAND,
    }
    refitted = fold_row("red", "replicated", True, "pool_without_red")
    refitted["fit"] = "DG"
    verdict = replication.third_class_verdict
    assert verdict([refitted, prospective], candidate, candidate, "pool", set()) == "replicated in this animal"
    for column, value in [("gain_three_over_two_p", 0.0501), ("training_rand_index_three", 0.79)]:
        changed = dict(prospective)
        changed[column] = value
        assert verdict([refitted, changed], candidate, candidate, "pool", set()) == "not replicated", column
    assert verdict([refitted, prospective], "no third component shown", candidate, "pool", set()) == "not replicated"
    changed = dict(prospective)
    changed["testable_three"] = False
    assert verdict([refitted, changed], candidate, candidate, "pool", set()) == "not yet held out"
    assert verdict([refitted, prospective], candidate, "no third component shown", "pool", set()) == "not yet held out"
    assert verdict([refitted], candidate, "", "pool", set()) == "not yet held out"  # no prospective fold
    not_tested = {
        "analysis": "two_feature", "fit": "DG", "held_out_session": "blue", "verdict": "not tested: fewer than 10 main units",
        "training_analysis": "pooled_red_to_green", "prospective": True,
    }
    assert verdict([refitted, not_tested], candidate, candidate, "pool", set()) == "not yet held out"
    neither = "no third component shown"
    assert verdict([refitted, prospective], neither, neither, "pool", set()) == "no third class to replicate"
    assert verdict([refitted, prospective], pending, "", "pool", set()) == "waiting: the intermediate-class check is pending"
    assert verdict([refitted, prospective], candidate, pending, "pool", set()) == "waiting: the intermediate-class check is pending"
    error = dict(refitted)
    error["verdict"] = "error: ValueError('a made-up failure')"
    assert verdict([error, prospective], candidate, candidate, "pool", set()) == "waiting: a fold ended in an error"
    waiting = "waiting: a fit did not converge (rule 4)"
    assert verdict([refitted, prospective], candidate, candidate, "pool", {("pool", "two_feature", "DG")}) == waiting
    assert verdict([refitted], candidate, "", "pool", {("pool", "two_feature", "DG")}) == waiting  # no prospective fold
    not_a_candidate = "no third component shown"
    assert verdict([refitted, prospective], candidate, not_a_candidate, "pool", {("pool", "two_feature", "DG")}) == waiting
    elsewhere = {("pool_without_red", "two_feature", "DG"), ("pool", "two_feature", "CA3")}  # not what the verdict rests on
    assert verdict([refitted, prospective], candidate, candidate, "pool", elsewhere) == "replicated in this animal"
    frozen_fit = {("pooled_red_to_green", "two_feature", "DG")}  # the prospective fold's training (frozen) analysis
    assert verdict([refitted, prospective], candidate, candidate, "pool", frozen_fit) == "replicated in this animal"


def test_no_verdict_comes_before_the_waits_of_an_error_or_a_fit_not_converged():
    """Where the pooled reading 1 is not "two classes" there is nothing to replicate, whatever the
    folds hold; where neither reading 2 is a candidate there is no third class to replicate; a
    pending intermediate-class check waits first. A refitted fold's fit not converged, in a fold
    not testable there (its refit not run), does not stop "not replicated". Would catch either of
    the two readings that give no verdict moved after the waits in both replication.py and its
    recount (a move in the recount alone is caught by test_the_verdicts_of_the_folds_agree)."""
    failed = fold_row("green", "not replicated: the refit's reading 1 is not two classes", True, "pool_without_green")
    error = fold_row("red", "error: ValueError('a made-up failure')", True, "pool_without_red")
    untested = fold_row("blue", "refit not run: two classes are not eligible in the held-out session alone", False, "pool_without_blue")
    two = replication.two_class_verdict
    assert two([failed, error], "no classes shown", "pool", set()) == "nothing to replicate"
    assert two([failed, untested], "no classes shown", "pool", {("pool", "two_feature", "CA3")}) == "nothing to replicate"
    assert two([failed, untested], "two classes", "pool", {("pool_without_blue", "two_feature", "CA3")}) == "not replicated"
    neither = "no third component shown"
    pending = "more than two classes (candidate), intermediate-class check pending"
    prospective = {
        "analysis": "two_feature", "fit": "CA3", "held_out_session": "blue", "verdict": "replicated",
        "training_analysis": "pooled_red_to_green", "prospective": True, "testable_two": True,
        "testable_three": True, "gain_three_over_two_p": 0.01, "training_rand_index_three": REPLICATED_RAND,
    }
    three = replication.third_class_verdict
    assert three([error, prospective], neither, neither, "pool", set()) == "no third class to replicate"
    assert three([failed, prospective], neither, "", "pool", {("pool", "two_feature", "CA3")}) == "no third class to replicate"
    assert three([error, prospective], pending, "", "pool", {("pool", "two_feature", "CA3")}) == (
        "waiting: the intermediate-class check is pending"
    )


def width_model(table, scaling, narrow_units):
    """A made-up model of the width side check in "PFC": the given constants, and a two-class
    mixture whose classes are the narrow and the broad units of the made-up table, scaled with
    those constants."""
    logs = np.log10(table.trough_to_peak_ms.to_numpy())
    points = (logs - scaling["trough_to_peak_ms"]["mean"]) / scaling["trough_to_peak_ms"]["sd"]
    narrow = points[:narrow_units]
    broad = points[narrow_units:]
    numbers = {
        "weights": np.array([len(narrow) / len(points), len(broad) / len(points)]),
        "means": np.array([[narrow.mean()], [broad.mean()]]),
        "covariances": np.array([[[narrow.var()]], [[broad.var()]]]),
    }
    return {"scaling": scaling, "fits": {"width": {"PFC": {"numbers": {"2": classes.plain(numbers)}}}}}


def test_the_training_and_the_pooled_labels_are_each_taken_in_their_own_constants():
    """training_rand_index labels the training units with the training model's mixture on points
    scaled with the training model's constants, and with the pooled analysis's mixture on points
    scaled with the pooled constants: two models whose constants differ by several SD give the
    same two classes (an index of 1), while either mixture on the other's points does not. A
    number of classes that either model has no mixture of gives NaN, and so does an area the
    pooled analysis has no fit in."""
    table = made_up_table(5, 20, 30)
    logs = np.log10(table.trough_to_peak_ms.to_numpy())
    own_scaling = {"trough_to_peak_ms": {"mean": float(logs.mean()), "sd": float(logs.std())}}
    pooled_scaling = {"trough_to_peak_ms": {"mean": float(logs.mean()) + 3 * float(logs.std()), "sd": 2 * float(logs.std())}}
    own = width_model(table, own_scaling, 20)
    pooled = width_model(table, pooled_scaling, 20)
    assert replication.training_rand_index(own, pooled, "width", "PFC", table, 2) == 1.0
    crossed = {"scaling": own_scaling, "fits": pooled["fits"]}  # the pooled mixture in the training constants
    assert replication.training_rand_index(own, crossed, "width", "PFC", table, 2) < 0.5
    crossed_other = {"scaling": pooled_scaling, "fits": own["fits"]}  # the training mixture in the pooled constants
    assert replication.training_rand_index(crossed_other, pooled, "width", "PFC", table, 2) < 0.5
    assert np.isnan(replication.training_rand_index(own, pooled, "width", "PFC", table, 3))
    elsewhere = {"scaling": pooled_scaling, "fits": {"width": {}}}
    assert np.isnan(replication.training_rand_index(own, elsewhere, "width", "PFC", table, 2))


def test_not_tested_reason():
    """An analysis is tested on a new session in an area with 10 or more main units, of which no
    more than 5% lack a feature, and whose features are reliable in that session."""
    reliability = pd.DataFrame({
        "session": "new", "area": "PFC", "feature": ["trough_to_peak_ms", "peak_decay_ms"], "units": 40,
        "halves_correlation": [0.99 / 1.01, 0.9 / 1.1], "reliability": [0.99, 0.9],
    })
    adopted = pd.DataFrame({
        "dimensions": 2, "truth": ["one_class", "one_skewed", "one_scatter", "two_classes", "two_skewed", "two_scatter"],
        "units": 51, "repeats_done": 300, "repeats_planned": 300,
    })
    assert replication.not_tested_reason("two_feature", "PFC", "new", 40, 0, reliability, adopted) == ""
    assert replication.not_tested_reason("two_feature", "PFC", "new", 20, 1, reliability, adopted) == ""  # 1 of 21
    few = replication.not_tested_reason("two_feature", "PFC", "new", 8, 1, reliability, adopted)
    assert few == "not tested: fewer than 10 main units"
    lacking = replication.not_tested_reason("two_feature", "PFC", "new", 18, 2, reliability, adopted)
    assert lacking == "not tested: 2 of 20 main units lack a feature"
    unreliable = reliability.copy()
    unreliable.loc[1, "halves_correlation"] = 0.55 / 1.45
    unreliable.loc[1, "reliability"] = 0.55
    reason = replication.not_tested_reason("two_feature", "PFC", "new", 40, 0, unreliable, adopted)
    assert reason == "no claim: reliability of peak_decay_ms is 0.55 in new"
    reason = replication.not_tested_reason("two_feature", "CA3", "new", 40, 0, reliability, adopted)
    assert reason == "no claim: no reliability of trough_to_peak_ms in new"
    large = replication.not_tested_reason("two_feature", "PFC", "new", 103, 0, reliability, adopted)
    assert large == "no claim: 103 units are more than twice the largest calibrated size (51)"


# The two made-up sessions of the tests of a fold's rows, in the order received (not alphabetical)
RED_AND_BLUE = {
    "red": {"probes": {"PFC": ["PFC", "OFC"], "HPC": ["CA3", "DG"]}},
    "blue": {"probes": {"PFC": ["PFC"], "HPC": ["CA3", "DG"]}},
}
# (session, probe, area, narrow units, broad units, seed of made_up_table) of their units
RED_AND_BLUE_UNITS = [
    ("red", "PFC", "PFC", 20, 30, 31), ("red", "PFC", "OFC", 6, 9, 32), ("red", "HPC", "CA3", 15, 20, 33),
    ("red", "HPC", "DG", 14, 21, 34), ("blue", "PFC", "PFC", 16, 24, 35), ("blue", "HPC", "CA3", 5, 7, 36),
    ("blue", "HPC", "DG", 2, 2, 37),
]


def write_red_and_blue(folder):
    """Write in folder the unit, feature, firing and reliability tables of the two made-up sessions
    of RED_AND_BLUE: each area's units a narrow and a broad group (made_up_table), every one a
    main unit with every feature. Red has 50 PFC, 15 OFC, 35 CA3 and 35 DG units, blue 40 PFC,
    12 CA3 and 4 DG units; only red analyses OFC. Every feature is reliable in every analysed
    area of both sessions."""
    for session in RED_AND_BLUE:
        parts = []
        for listed, probe, area, narrow, broad, seed in RED_AND_BLUE_UNITS:
            if listed == session:
                part = made_up_table(seed, narrow, broad)
                part["probe"] = probe
                part["area"] = area
                parts.append(part)
        table = pd.concat(parts, ignore_index=True)
        table["session"] = session
        table["unit_id"] = np.arange(len(table))
        table["phy_cluster_id"] = np.arange(len(table)) + 1000
        unit_columns = [
            "session", "probe", "unit_id", "phy_cluster_id", "area", "main_analysis", "main_analysis_strict",
            "main_analysis_snr_only", "rp_contamination_lower", "near_wm_limit",
        ]
        table[unit_columns].to_csv(folder / f"good_cells_{session}.csv", index=False)
        feature_columns = ["session", "probe", "unit_id", "phy_cluster_id", "area", "bombcell_non_somatic"] + list(NARROW)
        table[feature_columns].to_csv(folder / f"features_{session}.csv", index=False)
        table[["session", "probe", "unit_id", "rate_hz", "lvr"]].to_csv(folder / f"firing_{session}.csv", index=False)
        reliability = []
        for probe_areas in RED_AND_BLUE[session]["probes"].values():
            for area in probe_areas:
                for feature in NARROW:
                    reliability.append({
                        "session": session, "area": area, "feature": feature, "units": 40, "halves_correlation": 0.98,
                        "reliability": 2 * 0.98 / 1.98,
                    })
        pd.DataFrame(reliability).to_csv(folder / f"feature_reliability_{session}.csv", index=False)


def made_up_two_feature_model(table, sessions_fitted, seed):
    """A model as classes.py saves it, made here of the listed sessions' units of a made-up table:
    the scaling over their main units of the analysed areas, and in each analysed area where two
    classes are eligible a two-feature fit of the main units (every eligible number of classes,
    each with its classes in order of trough-to-peak, two chosen, the unmatched threshold); no fit
    of the other analyses."""
    units = table[table.session.isin(sessions_fitted)].reset_index(drop=True)
    scaling = classes.fit_scaling(units, versions(units)[classes.MAIN] & units.analysed)
    model = {"sessions": sessions_fitted, "scaling": scaling, "fits": {}}
    for analysis in classes.ANALYSES:
        model["fits"][analysis] = {}
    for fit in classes.analysed_areas(sessions_fitted):
        fit_units, points, lacking = replication.fit_points(units, "two_feature", fit, scaling)
        counts = eligible_class_counts(len(points), 2)
        if 2 not in counts:
            continue
        numbers = {}
        width_ms = fit_units.trough_to_peak_ms.to_numpy()
        for classes_count in counts:
            fitted = fit_mixture(points, classes_count, 5, seed + classes_count)
            numbers[str(classes_count)] = classes.plain(classes.number_by_width(fitted, points, width_ms))
        unmatched = classes.unmatched_threshold(points, classes.from_plain(numbers["2"]), seed + 5000)
        model["fits"]["two_feature"][fit] = {
            "features": classes.ANALYSES["two_feature"], "units": len(points), "eligible": [int(count) for count in counts],
            "chosen": 2, "numbers": numbers, "unmatched": unmatched, "other_versions": {},
        }
    return json.loads(json.dumps(model))


def made_up_statements(model, reading_1, reading_2):
    """A statements table of the main version of each two-feature fit of a model, with the two
    readings given, under the first setting."""
    rows = []
    for fit in model["fits"]["two_feature"]:
        rows.append({
            "analysis": "two_feature", "fit": fit, "version": classes.MAIN, "level": 0.05, "valley_limit": 1.0,
            "reading_1": reading_1, "reading_2": reading_2,
        })
    return pd.DataFrame(rows, columns=["analysis", "fit", "version", "level", "valley_limit", "reading_1", "reading_2"])


def made_up_adopted():
    """Adopted calibration rows for two features: every truth without an extra class finished at
    51 and 100 units, and two classes 4 SD apart called in 84 of 300 runs at 51 units and in 213 at
    100."""
    rows = []
    for units in [51, 100]:
        for truth in ["one_class", "one_skewed", "one_scatter", "two_classes", "two_skewed", "two_scatter"]:
            called = 0
            if truth == "two_classes" and units == 51:
                called = 84
            if truth == "two_classes" and units == 100:
                called = 213
            rows.append({
                "dimensions": 2, "truth": truth, "units": units, "level": 0.05, "valley_limit": 1.0, "adopted": True,
                "repeats_done": 300, "repeats_planned": 300, "two_classes": called, "more_than_two": 0,
            })
    return pd.DataFrame(rows)


def quick_held_out_tests(monkeypatch):
    """Fewer simulated data sets, subsets, shuffles and resamples in replication.py's tests of a
    held-out session: the same computations, sooner."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)
    monkeypatch.setattr(replication, "SUBSETS", 10)
    monkeypatch.setattr(replication, "CLASSIFIER_SHUFFLES", 39)
    monkeypatch.setattr(replication, "CLASSIFIER_REPEATS", 1)
    monkeypatch.setattr(replication, "GAIN_RESAMPLES", 999)
    monkeypatch.setattr(replication, "SHARE_SHUFFLES", 99)


def stand_in_for_the_held_out_test(monkeypatch, sessions_listed):
    """Stand in for what replication.main does besides choosing the folds: the pooled analysis
    (pooled_analysis), the folds' models and statements, the rows of the folds and the tables
    written, so that a test sees only which folds are made. SESSIONS lists the made-up sessions
    given, each analysing PFC."""
    made_up = {}
    for session in sessions_listed:
        made_up[session] = {"probes": {"PFC": ["PFC"]}}
    monkeypatch.setattr(classes, "SESSIONS", made_up)
    monkeypatch.setattr(replication, "pooled_analysis", lambda pool: ({"fits": {}}, None))
    monkeypatch.setattr(classes, "load_model", lambda name: {"fits": {}})
    monkeypatch.setattr(replication, "read_statements", lambda name: None)
    monkeypatch.setattr(replication, "adopted_settings", lambda: ({}, None))
    monkeypatch.setattr(replication, "held_out_rows", lambda *arguments: ([], {}, []))
    monkeypatch.setattr(replication, "write_table", lambda rows, columns, path: path)
    monkeypatch.setattr(replication, "unconverged_fits", lambda names: set())
    monkeypatch.setattr(replication, "print_verdicts", lambda summary, rows, pool: None)
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)


def test_a_fold_lays_out_every_kind_of_row(tmp_path, monkeypatch):
    """held_out_rows and finish_rows on two made-up sessions (write_red_and_blue): one row per
    analysis with statements and area of the pool, in that order. A row is not tested, and holds
    only its reason, where the area is not analysed in the training sessions, where the training
    analysis has no fit there, and where the held-out session has fewer than 10 main units; it
    holds the transfer, the gains and the classifier but no refit where two classes are not
    eligible in the held-out session alone, and the refit as well otherwise. Its seeds are
    REPLICATION_SEED plus the training sessions' seed of the fit (classes.fit_seed): the
    transfer's as it is, with 100 and the number of classes added for the gains, 200 for the
    classifier and 1000 for the refit. The refit reads the held-out units under the training
    statements' setting (here a valley limit of 0.999), each model labels the training units in
    its own constants (here 3 SD and twice the SD from the training model's), and the figure draws
    the fold's tested rows. After the first fold the refit and the classifier are stood in for:
    the later folds are read for their rows not tested, their names and a classifier that fails,
    which leaves its row "error" with the reason."""
    quick_held_out_tests(monkeypatch)
    write_red_and_blue(tmp_path)
    monkeypatch.setattr(classes, "SESSIONS", RED_AND_BLUE)
    for module in [classes, class_statements]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    table = classes.load_table(["red", "blue"])
    red = made_up_two_feature_model(table, ["red"], 1)
    pooled = made_up_two_feature_model(table, ["red", "blue"], 3)
    shifted = {}  # the pooled mixtures fitted again in constants far from the training model's
    for feature, constants in red["scaling"].items():
        shifted[feature] = {"mean": constants["mean"] + 3 * constants["sd"], "sd": 2 * constants["sd"]}
    red_units = table[table.session == "red"].reset_index(drop=True)
    units, points, lacking = replication.fit_points(red_units, "two_feature", "PFC", shifted)
    pooled["scaling"] = shifted
    pooled["fits"]["two_feature"]["PFC"]["numbers"]["2"] = classes.plain(fit_mixture(points, 2, 5, 9))
    statements = made_up_statements(red, "two classes", "no third component shown")
    statements["valley_limit"] = 0.999  # a stricter setting than the first, under which these units read the same
    seeds = {}
    given = {}

    def recording(function, name, place):
        """The function, recording under `name` the seed it is given as its argument at `place`."""
        def recorded(*arguments):
            seeds.setdefault(name, []).append(arguments[place])
            return function(*arguments)
        return recorded

    monkeypatch.setattr(replication, "held_out_gain", recording(replication.held_out_gain, "gain", 3))
    monkeypatch.setattr(replication, "session_classifier", recording(replication.session_classifier, "classifier", 2))

    def keeping(function, name):
        """The function, keeping under `name` in `given` all the arguments it is given."""
        def kept(*arguments):
            given.setdefault(name, []).append(arguments)
            return function(*arguments)
        return kept

    monkeypatch.setattr(replication, "refit", recording(keeping(replication.refit, "refit"), "refit", 2))
    monkeypatch.setattr(replication, "class_shares_p", recording(replication.class_shares_p, "shares", 3))
    monkeypatch.setattr(replication, "training_rand_index", keeping(replication.training_rand_index, "training_rand_index"))
    areas = classes.analysed_areas(["red", "blue"])
    assert areas == ["PFC", "OFC", "CA3", "DG"]
    rows, tasks, panels = replication.held_out_rows(
        "blue", ["red"], "red", red, statements, True, areas, pooled, made_up_adopted(), InProcessWorkers(1)
    )
    assert replication.finish_rows(rows, tasks, made_up_adopted()) == 0
    identity = []
    for row in rows:
        identity.append((row["analysis"], row["fit"]))
    expected_identity = []
    for analysis in classes.STATEMENT_ANALYSES:
        for fit in areas:
            expected_identity.append((analysis, fit))
    assert identity == expected_identity
    by_fit = {}
    for row in rows:
        by_fit[(row["analysis"], row["fit"])] = row
    only_reason = ["analysis", "fit", "held_out_session", "training_analysis", "prospective", "verdict"]
    for key, reason in [
        (("two_feature", "OFC"), "not tested: the training analysis has no fit there"),
        (("two_feature", "DG"), "not tested: fewer than 10 main units"),
        (("four_feature", "PFC"), "not tested: the training analysis has no fit there"),
        (("nine_feature", "CA3"), "not tested: the training analysis has no fit there"),
    ]:
        assert by_fit[key]["verdict"] == reason, key
        assert sorted(by_fit[key]) == sorted(only_reason), key
    pfc = by_fit[("two_feature", "PFC")]
    ca3 = by_fit[("two_feature", "CA3")]
    assert (pfc["held_out_session"], pfc["training_analysis"], pfc["prospective"]) == ("blue", "red", True)
    assert (pfc["held_out_units"], pfc["held_out_no_features"], pfc["training_classes"]) == (40, 0, 2)
    assert pfc["training_reading_1"] == "two classes"
    assert pfc["testable_two"] is True and pfc["testable_three"] is False  # 50 training units: three not eligible
    assert pfc["training_units_classes"] == "class 1: 20 (0.40); class 2: 30 (0.60)"
    assert pfc["held_out_reading_1"] == "two classes"
    assert pfc["training_rand_index_two"] == 1.0  # each model in its own constants
    assert np.isnan(pfc["training_rand_index_three"])
    assert pfc["verdict"] == "replicated"
    assert pfc["detect_two_at_4_sd"] == 84 / 300
    assert "held_out_reading_1" not in ca3
    assert (ca3["held_out_units"], ca3["testable_two"]) == (12, False)
    assert ca3["classifier_shuffles"] == 39
    assert ca3["verdict"] == "refit not run: two classes are not eligible in the held-out session alone"
    held_out_versions = list(versions(table[table.session == "blue"]))
    base = {}
    for fit in ["PFC", "CA3"]:
        base[fit] = replication.REPLICATION_SEED + classes.fit_seed("two_feature", fit, classes.MAIN, classes.fit_names(["red"]), held_out_versions)
    assert seeds["gain"] == [base["PFC"] + 102, base["CA3"] + 102]
    assert seeds["classifier"] == [base["PFC"] + 200, base["CA3"] + 200]
    assert seeds["refit"] == [base["PFC"] + 1000]
    assert pfc["refit_seed"] == base["PFC"] + 1000
    assert seeds["shares"] == [base["PFC"], base["CA3"]]  # the transfer's seed
    setting = []
    for arguments in given["refit"]:
        setting.append((arguments[3], arguments[4]))
    assert setting == [(0.05, 0.999)]  # the refit reads the held-out units under the training statements' setting
    labelled = []
    for arguments in given["training_rand_index"]:
        labelled.append(sorted(set(arguments[4].session)))
    assert labelled == [["red"], ["red"], ["red"], ["red"]]  # each tested row's training units, two and three classes
    assert len(panels) == 2
    monkeypatch.setattr(replication, "OUTPUT_DIR", tmp_path)
    replication.plot_panels("pooled_red_to_blue", panels)
    assert (tmp_path / "class_replication_pooled_red_to_blue.png").exists()
    monkeypatch.setattr(replication, "refit", lambda *arguments: {"held_out_reading_1": "two classes", "rand_index": 1.0})
    monkeypatch.setattr(replication, "session_classifier", lambda *arguments: {
        "classifier_accuracy": 0.5, "classifier_p": 0.5, "classifier_shuffles": 39, "classifier_repeats": 1,
    })
    blue = made_up_two_feature_model(table, ["blue"], 2)
    rows, tasks, panels = replication.held_out_rows(
        "red", ["blue"], "pooled_red_to_blue_without_red", blue, made_up_statements(blue, "two classes", "not run"),
        False, areas, pooled, made_up_adopted(), InProcessWorkers(1),
    )
    replication.finish_rows(rows, tasks, made_up_adopted())
    by_fit = {}
    for row in rows:
        by_fit[(row["analysis"], row["fit"])] = row
    assert by_fit[("two_feature", "OFC")]["verdict"] == "not tested: the area is not analysed in the training sessions"
    assert sorted(by_fit[("two_feature", "OFC")]) == sorted(only_reason)
    assert by_fit[("two_feature", "CA3")]["verdict"] == "not tested: the training analysis has no fit there"
    assert rows[0]["training_analysis"] == "pooled_red_to_blue_without_red" and rows[0]["prospective"] is False

    def failing(*arguments):
        """A classifier that fails."""
        raise ValueError("a made-up failure")

    monkeypatch.setattr(replication, "session_classifier", failing)
    rows, tasks, panels = replication.held_out_rows(
        "blue", ["red"], "red", red, statements, True, areas, pooled, made_up_adopted(), InProcessWorkers(1)
    )
    assert replication.finish_rows(rows, tasks, made_up_adopted()) == 2
    assert rows[0]["verdict"] == "error: ValueError('a made-up failure')"


def test_the_figures_are_drawn_without_a_window():
    """The tests draw their figures, those of replication.main among them, with Agg
    (tests/conftest.py), which opens no Tk window."""
    assert matplotlib.get_backend().lower() == "agg"


def test_finish_rows_enters_each_task_and_its_failure():
    """finish_rows enters in a tested row its classifier, marking "sessions differ" at a p of 0.05
    or less (0.05 itself included), its refit, its detection rates and its verdict; a row whose
    refit failed reads "error" with the reason and is counted, also when its classifier ran. A
    row not tested is left as it was."""
    classifier = {"classifier_accuracy": 0.7, "classifier_p": 2 / 40, "classifier_shuffles": 39, "classifier_repeats": 1}
    refitted = {"held_out_reading_1": "two classes", "held_out_reading_2": "no third component shown", "rand_index": 0.9}
    rows = []
    tasks = {}
    for fit, refit_task in [("PFC", FinishedTask(refitted, None)), ("CA3", FinishedTask(None, ValueError("a made-up failure")))]:
        rows.append({
            "analysis": "two_feature", "fit": fit, "held_out_session": "blue", "training_reading_1": "two classes",
            "training_rand_index_two": 1.0, "held_out_units": 51,
        })
        tasks[("two_feature", fit, "classifier")] = FinishedTask(dict(classifier), None)
        tasks[("two_feature", fit, "refit")] = refit_task
    not_tested = {"analysis": "two_feature", "fit": "DG", "held_out_session": "blue", "verdict": "not tested: fewer than 10 main units"}
    rows.append(dict(not_tested))
    assert replication.finish_rows(rows, tasks, made_up_adopted()) == 1
    assert rows[0]["sessions_differ"] is True
    assert (rows[0]["held_out_reading_1"], rows[0]["detect_two_at_4_sd"], rows[0]["verdict"]) == ("two classes", 84 / 300, "replicated")
    assert rows[1]["verdict"] == "error: ValueError('a made-up failure')"
    assert "classifier_p" not in rows[1]
    assert rows[2] == not_tested


def test_a_fold_marks_its_testable_folds_from_the_training_claim(tmp_path, monkeypatch):
    """held_out_rows marks a row a testable fold for two classes where the training analysis makes a
    claim there, whatever the claim ("no classes shown" included), with two classes eligible in
    the held-out session alone, and for three where it makes a claim with three classes eligible;
    a training analysis that makes no claim gives neither mark. The held-out units that lack a
    feature are counted, the gain of three classes over two takes the seed plus 103, and the
    refit's labels are compared with the training two-class mixture's, also where the training
    analysis chose three classes or one. The classifier and the refit are stood in for: what the
    refit is given is recorded."""
    quick_held_out_tests(monkeypatch)
    write_red_and_blue(tmp_path)
    features = pd.read_csv(tmp_path / "features_blue.csv")
    features.loc[0, "peak_decay_ms"] = np.nan  # one of blue's 40 PFC units lacks a feature
    features.to_csv(tmp_path / "features_blue.csv", index=False)
    monkeypatch.setattr(classes, "SESSIONS", RED_AND_BLUE)
    for module in [classes, class_statements]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    table = classes.load_table(["red", "blue"])
    red = made_up_two_feature_model(table, ["red"], 1)
    saved = red["fits"]["two_feature"]["PFC"]
    red_units = table[table.session == "red"].reset_index(drop=True)
    units, points, lacking = replication.fit_points(red_units, "two_feature", "PFC", red["scaling"])
    three = classes.number_by_width(fit_mixture(points, 3, 5, 4), points, units.trough_to_peak_ms.to_numpy())
    saved["numbers"]["3"] = classes.plain(three)
    saved["eligible"] = [1, 2, 3]
    saved["chosen"] = 3
    pooled = made_up_two_feature_model(table, ["red", "blue"], 3)
    given = []

    def refit_given(*arguments):
        """Stand in for the refit, keeping the training mixture its labels are compared with."""
        given.append(arguments[5])
        return {"held_out_reading_1": "two classes", "rand_index": 1.0}

    gain_seeds = []
    held_out_gain = replication.held_out_gain

    def gain_kept(smaller, larger, held_out_points, seed):
        """The held-out gain, keeping its seed."""
        gain_seeds.append(seed)
        return held_out_gain(smaller, larger, held_out_points, seed)

    monkeypatch.setattr(replication, "held_out_gain", gain_kept)
    monkeypatch.setattr(replication, "refit", refit_given)
    monkeypatch.setattr(replication, "session_classifier", lambda *arguments: {
        "classifier_accuracy": 0.5, "classifier_p": 0.5, "classifier_shuffles": 39, "classifier_repeats": 1,
    })
    areas = classes.analysed_areas(["red", "blue"])
    marks = {}
    for reading in ["no classes shown", "no claim"]:
        statements = made_up_statements(red, reading, "not run")
        rows, tasks, panels = replication.held_out_rows(
            "blue", ["red"], "red", red, statements, True, areas, pooled, made_up_adopted(), InProcessWorkers(1)
        )
        replication.finish_rows(rows, tasks, made_up_adopted())
        pfc = rows[0]
        assert (pfc["analysis"], pfc["fit"]) == ("two_feature", "PFC")
        assert (pfc["held_out_units"], pfc["held_out_no_features"], pfc["training_classes"]) == (39, 1, 3)
        marks[reading] = (pfc["testable_two"], pfc["testable_three"], pfc["verdict"])
    assert marks["no classes shown"] == (True, True, "not replicated: the training reading 1 is not two classes")
    assert marks["no claim"] == (False, False, "not testable: the training analysis makes no claim there")
    base = replication.REPLICATION_SEED + classes.fit_seed(
        "two_feature", "PFC", classes.MAIN, classes.fit_names(["red"]), list(versions(table[table.session == "blue"]))
    )
    assert gain_seeds[:2] == [base + 102, base + 103]  # 100 and the larger number of classes
    saved["chosen"] = 1  # as round 1's PFC
    rows, tasks, panels = replication.held_out_rows(
        "blue", ["red"], "red", red, made_up_statements(red, "no classes shown", "not run"), True, areas, pooled,
        made_up_adopted(), InProcessWorkers(1),
    )
    assert rows[0]["training_classes"] == 1
    two_classes = classes.from_plain(saved["numbers"]["2"])
    assert len(given) == 3
    for mixture in given:
        for part in ["weights", "means", "covariances"]:
            assert np.array_equal(mixture[part], two_classes[part])


def test_the_summary_of_the_folds():
    """summary_rows gives one row per analysis and area, in the order of the fold rows: the pooled
    analysis's main readings (empty where it has no statement), the prospective fold's session
    and frozen main readings (empty where the frozen statements have no row, and without a
    prospective fold), the counts of folds, testable folds and replicated folds and "m of k
    testable folds (of n)", each fold's verdict, each tested fold's rates of calling two classes 3,
    4 and 5 SD apart (an empty rate left out), and the two verdicts, which wait on the pooled
    analysis's fit not converged where there is a verdict to give. A prospective fold testable
    for three, whose frozen reading 2 is not a candidate, leaves a pooled candidate not yet held
    out."""
    candidate = "more than two classes (candidate)"
    rows = [
        {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": "red", "training_analysis": "pool_without_red",
            "prospective": False, "verdict": "replicated", "testable_two": True, "testable_three": False,
            "detect_two_at_3_sd": 0.06, "detect_two_at_4_sd": 0.7066666666666667, "detect_two_at_5_sd": 0.97,
        },
        {
            "analysis": "two_feature", "fit": "CA3", "held_out_session": "red", "training_analysis": "pool_without_red",
            "prospective": False, "verdict": "not tested: the training analysis has no fit there",
        },
        {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": "blue", "training_analysis": "red",
            "prospective": True, "verdict": "replicated", "testable_two": True, "testable_three": False,
            "detect_two_at_4_sd": 0.28,
        },
        {
            "analysis": "two_feature", "fit": "CA3", "held_out_session": "blue", "training_analysis": "red",
            "prospective": True, "verdict": "refit not run: two classes are not eligible in the held-out session alone",
            "testable_two": False, "testable_three": False, "detect_two_at_4_sd": np.nan,
        },
    ]
    pooled = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "PFC", "CA3"], "version": ["strict check", "main", "main"],
        "reading_1": ["no claim", "two classes", "two classes"], "reading_2": ["not run", "no third component shown", candidate],
    })
    frozen = pd.DataFrame({
        "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "reading_1": ["no classes shown"],
        "reading_2": ["not run"],
    })
    summary = replication.summary_rows(rows, "pool", pooled, frozen, set())
    assert summary[0] == {
        "analysis": "two_feature", "fit": "PFC", "pooled_reading_1": "two classes",
        "pooled_reading_2": "no third component shown", "prospective_session": "blue",
        "prospective_reading_1": "no classes shown", "prospective_reading_2": "not run", "folds": 2,
        "testable_folds": 2, "replicated_folds": 2, "two_classes": "replicated",
        "two_classes_folds": "2 of 2 testable folds (of 2)", "more_than_two": "no third class to replicate",
        "fold_verdicts": "red: replicated; blue: replicated",
        "fold_detection": "red: 3 SD 0.06, 4 SD 0.71, 5 SD 0.97; blue: 4 SD 0.28",
    }
    assert list(summary[0]) == replication.SUMMARY_COLUMNS
    ca3 = summary[1]
    assert (ca3["analysis"], ca3["fit"], ca3["folds"], ca3["testable_folds"]) == ("two_feature", "CA3", 2, 0)
    assert (ca3["prospective_session"], ca3["prospective_reading_1"], ca3["prospective_reading_2"]) == ("blue", "", "")
    assert ca3["two_classes"] == "not tested by leaving sessions out"
    assert ca3["more_than_two"] == "not yet held out"  # a pooled candidate, the prospective fold not testable for three
    assert ca3["fold_detection"] == ""
    assert ca3["two_classes_folds"] == "0 of 0 testable folds (of 2)"
    waiting = replication.summary_rows(rows, "pool", pooled, frozen, {("pool", "two_feature", "PFC")})
    assert waiting[0]["two_classes"] == "waiting: a fit did not converge (rule 4)"
    assert waiting[0]["more_than_two"] == "no third class to replicate"  # neither reading 2 a candidate
    waiting = replication.summary_rows(rows, "pool", pooled, frozen, {("pool", "two_feature", "CA3")})
    assert waiting[1]["more_than_two"] == "waiting: a fit did not converge (rule 4)"
    rows[3]["testable_three"] = True  # the prospective fold is testable for three; its frozen reading 2 is not a candidate
    rows[3]["gain_three_over_two_p"] = 0.01
    rows[3]["training_rand_index_three"] = 0.9
    assert replication.summary_rows(rows, "pool", pooled, frozen, set())[1]["more_than_two"] == "not yet held out"
    for row in rows:
        row["prospective"] = False
    without = replication.summary_rows(rows, "pool", pooled, None, set())
    assert (without[0]["prospective_session"], without[0]["prospective_reading_1"]) == ("", "")
    assert without[1]["more_than_two"] == "not yet held out"
    nothing = replication.summary_rows(rows, "pool", pooled.iloc[:1], None, set())  # the pool has no main statement
    assert (nothing[0]["pooled_reading_1"], nothing[0]["two_classes"]) == ("", "nothing to replicate")


def test_main_tests_each_fold_on_its_training_analysis(tmp_path, monkeypatch):
    """replication.main gives held_out_rows, for each held-out session of a pool listed out of
    alphabetical order, its training sessions, the training analysis's name, model and
    statements (the frozen ones for the prospective fold, read with load_frozen; a refitted
    fold's from outputs/ under its name), whether it is the prospective fold, the pool's analysed
    areas, the pooled model and the adopted calibration; finishes every fold's rows; looks for
    fits not converged in the pooled analysis and the refitted folds only; and writes the rows
    and the summary under the pool's name, the summary with the frozen readings."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    monkeypatch.setattr(classes, "analysed_areas", lambda sessions_listed: ["PFC"])
    (tmp_path / "models").mkdir()
    frozen = pd.DataFrame({
        "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "reading_1": ["no classes shown"],
        "reading_2": ["not run"],
    })
    (tmp_path / "models" / "class_model_red.json").write_text(json.dumps({"sessions": ["red"], "name": "frozen red"}), encoding="utf-8")
    frozen.to_csv(tmp_path / "models" / "class_statements_red.csv", index=False)
    write_plan(tmp_path, [class_calibration.file_hash("models/class_model_red.json"), class_calibration.file_hash("models/class_statements_red.csv")])
    folds = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds.append((training, name)))

    def load_model(name):
        """A model named by its name; the pooled analysis's is of the pool's sessions."""
        model = {"name": name}
        if name == "pooled_red_to_blue":
            model["sessions"] = ["red", "blue"]
        return model

    monkeypatch.setattr(classes, "load_model", load_model)
    monkeypatch.setattr(replication, "read_statements", lambda name: pd.DataFrame({
        "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "reading_1": [f"reading of {name}"],
        "reading_2": ["not run"],
    }))
    monkeypatch.setattr(replication, "adopted_settings", lambda: ({2: (0.05, 1.0)}, "the adopted rows"))
    laid_out = []

    def held_out_rows(held_out, training, training_name, model, statements, prospective, areas, pooled_model, adopted, workers):
        """Record what the fold is given, and give one tested row."""
        laid_out.append((held_out, training, training_name, model, list(statements.reading_1), prospective, areas, pooled_model, adopted))
        row = {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": held_out, "training_analysis": training_name,
            "prospective": prospective, "verdict": "replicated", "testable_two": True,
        }
        return [row], {}, []

    monkeypatch.setattr(replication, "held_out_rows", held_out_rows)
    finished = []
    monkeypatch.setattr(replication, "finish_rows", lambda rows, tasks, adopted: finished.append(rows[0]["held_out_session"]) or 0)
    looked_for = []
    monkeypatch.setattr(replication, "unconverged_fits", lambda names: looked_for.append(list(names)) or set())
    written = {}

    def write_table(rows, columns, path):
        """Record the rows written under the file's name."""
        written[path.name] = (list(rows), columns)
        return path

    monkeypatch.setattr(replication, "write_table", write_table)
    monkeypatch.setattr(replication, "plot_panels", lambda pool_name, panels: None)
    monkeypatch.setattr(replication, "ProcessPoolExecutor", InProcessWorkers)
    replication.main(["red", "blue"])
    fold = "pooled_red_to_blue_without_red"
    assert folds == [(["blue"], fold)]
    pooled_model = {"name": "pooled_red_to_blue", "sessions": ["red", "blue"]}
    assert laid_out == [
        ("red", ["blue"], fold, {"name": fold}, [f"reading of {fold}"], False, ["PFC"], pooled_model, "the adopted rows"),
        ("blue", ["red"], "red", {"sessions": ["red"], "name": "frozen red"}, ["no classes shown"], True, ["PFC"],
         pooled_model, "the adopted rows"),
    ]
    assert finished == ["red", "blue"]
    assert looked_for == [["pooled_red_to_blue", fold]]
    rows, columns = written["class_replication_pooled_red_to_blue.csv"]
    assert columns == replication.REPLICATION_COLUMNS
    assert [row["held_out_session"] for row in rows] == ["red", "blue"]
    summary, columns = written["class_replication_summary_pooled_red_to_blue.csv"]
    assert columns == replication.SUMMARY_COLUMNS
    assert summary[0]["pooled_reading_1"] == "reading of pooled_red_to_blue"
    assert (summary[0]["prospective_session"], summary[0]["prospective_reading_1"]) == ("blue", "no classes shown")
    assert summary[0]["two_classes"] == "nothing to replicate"


def test_main_writes_its_tables_before_it_ends_with_an_error(tmp_path, monkeypatch):
    """A run in which a table had to be written under another name, or one row ended in an
    error, writes both tables and then ends with an error. A pool whose pooled analysis cannot be
    read (pooled_analysis), or whose own analysis is frozen in models/, stops before any fold is
    made and writes nothing. A frozen pool is refused before its chain check, its prospective
    fold and its pooled analysis are reached."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    (tmp_path / "models").mkdir()
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    stand_in_for_the_held_out_test(monkeypatch, ["red", "blue"])
    folds = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds.append(name))
    written = []

    def write_table(rows, columns, path):
        """Record the file written; the summary goes under another name."""
        written.append(path.name)
        if "summary" in path.name:
            return path.with_name(path.name.replace(".csv", ".unsaved.csv"))
        return path

    monkeypatch.setattr(replication, "write_table", write_table)
    tables = ["class_replication_pooled_red_to_blue.csv", "class_replication_summary_pooled_red_to_blue.csv"]
    with pytest.raises(SystemExit, match="Written under another name"):
        replication.main(["red", "blue"])
    assert written == tables
    written.clear()
    finished = []

    def one_failed_row(rows, tasks, adopted):
        """One row of the first fold ended in an error, and none of the second fold's."""
        finished.append(rows)
        if len(finished) == 1:
            return 1
        return 0

    monkeypatch.setattr(replication, "finish_rows", one_failed_row)
    with pytest.raises(SystemExit, match="^1 rows of the folds could not be tested"):
        replication.main(["red", "blue"])
    assert written == tables
    written.clear()
    folds.clear()

    def unreadable(pool):
        """A pooled analysis that cannot be read."""
        raise SystemExit("outputs/class_model_pooled_red_to_blue.json is missing")

    monkeypatch.setattr(replication, "pooled_analysis", unreadable)
    with pytest.raises(SystemExit, match="is missing"):
        replication.main(["red", "blue"])
    assert (folds, written) == ([], [])
    (tmp_path / "models" / "class_model_pooled_red_to_blue.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(classes, "require_same_chain", stop_here)
    monkeypatch.setattr(replication, "prospective_model", stop_here)
    with pytest.raises(SystemExit, match="is frozen in models/"):
        replication.main(["red", "blue"])
    assert (folds, written) == ([], [])


def test_the_pooled_analysis_is_of_the_pool_and_read_whole(tmp_path, monkeypatch):
    """pooled_analysis reads the pooled model and statements from outputs/. It stops if either is
    missing, if the model under the pool's name was fitted to other sessions (as when a middle
    session of a pool is later marked as a different chain and the pool without it keeps the
    name) or to the pool's sessions in another order (from four sessions on, the same name), and
    if a reading of the statements failed, in any version."""
    for module in [classes, replication]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    pool = ["red", "blue"]
    with pytest.raises(SystemExit, match="is missing"):
        replication.pooled_analysis(pool)
    model_path = tmp_path / "class_model_pooled_red_to_blue.json"
    model_path.write_text(json.dumps({"sessions": ["red", "green", "blue"], "fits": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="fitted to red, green, blue, not to the pool"):
        replication.pooled_analysis(pool)
    model_path.write_text(json.dumps({"sessions": ["red", "blue"], "fits": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="is missing"):
        replication.pooled_analysis(pool)
    statements = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "PFC"], "version": ["main", "strict check"],
        "reading_1": ["two classes", "error"], "reading_2": ["not run", "error"],
    })
    statements.to_csv(tmp_path / "class_statements_pooled_red_to_blue.csv", index=False)
    with pytest.raises(SystemExit, match="A reading in the pooled statements failed"):
        replication.pooled_analysis(pool)
    statements.loc[1, "reading_1"] = "no classes shown"
    statements.loc[1, "reading_2"] = "not run"
    statements.to_csv(tmp_path / "class_statements_pooled_red_to_blue.csv", index=False)
    model, read = replication.pooled_analysis(pool)
    assert model["sessions"] == pool
    assert list(read.reading_1) == ["two classes", "no classes shown"]
    model_path.write_text(json.dumps({"sessions": ["red", "yellow", "green", "blue"], "fits": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="fitted to red, yellow, green, blue, not to the pool"):
        replication.pooled_analysis(["red", "green", "yellow", "blue"])  # the same sessions in another order


def test_each_verdict_is_printed_with_what_rule_14_prints(capsys):
    """Each analysis and area's verdicts are printed with each of its folds: the verdict and, for a
    row with a transfer, its held-out units, its rates of calling two classes 3, 4 and 5 SD apart
    (an empty rate left out, as in a row that ended in an error), its unmatched units with their p
    where there is one, and "sessions differ" with the classifier's p where the row is marked (not
    where it is not, whatever its p); a row of another area is not printed under it. Then what
    rule 14 prints with every verdict, what the unmatched p depends on, the sentence on one animal
    and, for a pool of two sessions only, that the pooled readings are not tested out of sample."""
    summary = [{
        "analysis": "two_feature", "fit": "PFC", "two_classes": "replicated",
        "two_classes_folds": "1 of 1 testable folds (of 3)", "more_than_two": "no third class to replicate",
    }]
    rows = [
        {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": "red", "verdict": "replicated",
            "held_out_units": 50, "unmatched_units": 2, "unmatched_p": 0.39696, "detect_two_at_3_sd": 0.06,
            "detect_two_at_4_sd": 0.28, "detect_two_at_5_sd": 0.97, "classifier_p": 0.01, "sessions_differ": False,
        },
        {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": "green",
            "verdict": "refit not run: two classes are not eligible in the held-out session alone", "held_out_units": 12,
            "unmatched_units": 0, "unmatched_p": np.nan, "detect_two_at_3_sd": np.nan, "detect_two_at_4_sd": np.nan,
            "detect_two_at_5_sd": np.nan, "classifier_p": 0.016, "sessions_differ": True,
        },
        {
            "analysis": "two_feature", "fit": "PFC", "held_out_session": "blue",
            "verdict": "error: ValueError('a made-up failure')", "held_out_units": 40, "unmatched_units": 1, "unmatched_p": 0.5,
        },
        {"analysis": "two_feature", "fit": "CA3", "held_out_session": "red", "verdict": "not tested: fewer than 10 main units"},
    ]
    expected = [
        "two_feature, PFC: two classes replicated (1 of 1 testable folds (of 3)); more than two: no third class to replicate",
        "  red held out: replicated (50 units; the calibration's rates of calling two classes this many SD apart at the"
        " calibrated size nearest this one: 3 SD 0.06, 4 SD 0.28, 5 SD 0.97; 2 unmatched, p 0.397)",
        "  green held out: refit not run: two classes are not eligible in the held-out session alone (12 units; 0 unmatched;"
        " sessions differ: classifier p 0.016)",
        "  blue held out: error: ValueError('a made-up failure') (40 units; 1 unmatched, p 0.5)",
        "The folds share training units and seeds, so their results are not independent, and no correction is made across"
        " them; each added session adds a fold whose own refit must read two classes at one session's size, so 'not"
        " replicated' is weak evidence that the classes are absent.",
        "Each fold's unmatched threshold depends on the seeded shuffle that splits its training units into 10 folds, so"
        " its unmatched p moves with that shuffle.",
        "Sessions from one animal on one track replicate across units, not across animals.",
    ]
    replication.print_verdicts(summary, rows, ["red", "green", "blue"])
    assert capsys.readouterr().out.splitlines() == expected
    replication.print_verdicts(summary, rows, ["red", "blue"])
    assert capsys.readouterr().out.splitlines() == expected + [
        "The pooled readings are not tested out of sample: every fold trains on a single session."
    ]


def test_a_row_not_tested_is_printed_with_its_reason_alone():
    """A fold row that is not tested holds only its reason (held_out_rows), and its line under its
    analysis and area's verdicts is the session held out and that reason, with nothing after it."""
    row = {
        "analysis": "two_feature", "fit": "PFC", "held_out_session": "amber",
        "training_analysis": "pooled_red_to_amber_without_amber", "prospective": False,
        "verdict": "not tested: fewer than 10 main units",
    }
    assert replication.fold_line(row) == "  amber held out: not tested: fewer than 10 main units"


def test_training_sessions_and_the_newest():
    """A held-out session's training sessions are the pool's other sessions, in the pool's order;
    the newest session is the pool's last, also in a pool listed out of alphabetical order."""
    pool = ["first", "second", "third"]
    assert replication.training_sessions(pool, "first") == ["second", "third"]
    assert replication.training_sessions(pool, "second") == ["first", "third"]
    assert replication.training_sessions(pool, "third") == ["first", "second"]
    assert replication.newest_session(pool) == "third"
    received = ["red", "green", "blue", "amber"]  # in the order received, which is not alphabetical
    assert replication.training_sessions(received, "green") == ["red", "blue", "amber"]
    assert replication.newest_session(received) == "amber"


def write_frozen(folder, sessions_fitted, plan_lines):
    """Write in folder/models the files of an analysis frozen for these sessions (its model and
    statements, and from two sessions on the two tables of its folds, each of its own text), and
    add to plan_lines each file's name with the SHA-256 of its text."""
    name = sessions.dataset_name(sessions_fitted)
    contents = {
        f"models/class_model_{name}.json": json.dumps({"sessions": sessions_fitted}),
        f"models/class_statements_{name}.csv": "analysis,fit\n",
    }
    if len(sessions_fitted) > 1:
        contents[f"models/class_replication_{name}.csv"] = "analysis,fit,held_out_session\n"
        contents[f"models/class_replication_summary_{name}.csv"] = "analysis,fit,two_classes\n"
    for file_name, content in contents.items():
        (folder / file_name).write_text(content, encoding="utf-8")
        plan_lines.append(f"`{file_name}`: {class_calibration.file_hash(file_name)}")


def write_plan(folder, plan_lines):
    """Write analysis_plan.md in folder as the lines given."""
    (folder / "analysis_plan.md").write_text("\n".join(plan_lines) + "\n", encoding="utf-8")


def test_the_prospective_model_is_the_analysis_frozen_for_the_other_sessions(tmp_path, monkeypatch):
    """The newest session of a pool is held out on the analysis frozen for exactly the pool's
    other sessions. There is none where models/ holds none of its files and analysis_plan.md
    names none, even when an analysis of fewer sessions is frozen; where some of its files are in
    models/ or named (in each case here with the two tables of its folds in models/), the run
    stops if a file is missing or its SHA-256 is not in analysis_plan.md."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    plan_lines = []
    write_frozen(tmp_path, ["first"], plan_lines)
    write_plan(tmp_path, plan_lines)
    assert replication.prospective_model(["first", "second", "third"]) is None
    model, statements = replication.prospective_model(["first", "second"])
    assert model["sessions"] == ["first"]
    write_frozen(tmp_path, ["first", "second"], plan_lines)
    write_plan(tmp_path, plan_lines)
    model, statements = replication.prospective_model(["first", "second", "third"])
    assert model["sessions"] == ["first", "second"]
    assert list(statements.columns) == ["analysis", "fit"]
    statements_path = tmp_path / "models" / "class_statements_pooled_first_to_second.csv"
    statements_path.unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])
    (tmp_path / "models" / "class_model_pooled_first_to_second.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # the model and the statements named only
    write_frozen(tmp_path, ["first", "second"], [])
    write_plan(tmp_path, plan_lines[:2])
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.prospective_model(["first", "second", "third"])  # in models/ only
    (tmp_path / "models" / "class_model_pooled_first_to_second.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # no model, in models/ only
    write_frozen(tmp_path, ["first", "second"], [])
    (tmp_path / "models" / "class_statements_pooled_first_to_second.csv").unlink()
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.prospective_model(["first", "second", "third"])  # no statements, in models/ only
    (tmp_path / "models" / "class_model_pooled_first_to_second.json").unlink()
    write_plan(tmp_path, plan_lines[:2] + plan_lines[3:])
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # all but the model named
    write_plan(tmp_path, plan_lines[:3])
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # the model alone named


def test_a_frozen_pool_is_read_only_with_the_tables_of_its_folds(tmp_path, monkeypatch):
    """An analysis of two or more sessions is frozen with the two tables of its folds (rule 14):
    the prospective fold is read only when both are in models/ with the SHA-256 of their text in
    analysis_plan.md, and the run stops, never giving the newest session a refitted fold, where
    one is missing or changed after the freeze, or where only the tables of its folds are left.
    An analysis of one session is frozen as its model and its statements alone. The pool is
    listed out of alphabetical order."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    plan_lines = []
    write_frozen(tmp_path, ["second"], plan_lines)
    write_plan(tmp_path, plan_lines)
    model, statements = replication.prospective_model(["second", "first"])  # one session: two files
    assert model["sessions"] == ["second"]
    write_frozen(tmp_path, ["second", "first"], plan_lines)
    write_plan(tmp_path, plan_lines)
    pool = ["second", "first", "third"]
    model, statements = replication.prospective_model(pool)
    assert model["sessions"] == ["second", "first"]
    for table in ["class_replication_pooled_second_to_first.csv", "class_replication_summary_pooled_second_to_first.csv"]:
        table_path = tmp_path / "models" / table
        kept = table_path.read_bytes()
        table_path.write_bytes(kept + b"changed,after,the freeze\n")
        with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
            replication.prospective_model(pool)
        table_path.unlink()
        with pytest.raises(SystemExit, match="is missing"):
            replication.prospective_model(pool)
        table_path.write_bytes(kept)
    assert replication.prospective_model(pool)[0]["sessions"] == ["second", "first"]
    for file_name in ["class_model_pooled_second_to_first.json", "class_statements_pooled_second_to_first.csv"]:
        (tmp_path / "models" / file_name).unlink()
    tables_only = []
    for line in plan_lines:
        if "class_replication_" in line:
            tables_only.append(line)
    write_plan(tmp_path, tables_only)
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(pool)  # only the tables of its folds are left
    for table in ["class_replication_pooled_second_to_first.csv", "class_replication_summary_pooled_second_to_first.csv"]:
        (tmp_path / "models" / table).unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(pool)  # only the tables of its folds are named


def test_each_file_of_a_frozen_pool_alone_stops_the_run(tmp_path, monkeypatch):
    """Each file of the analysis frozen for the pool's other sessions (the model, the statements
    and the two tables of its folds), alone in models/ without its SHA-256 or named alone in
    analysis_plan.md, stops the run: the newest session never gets a refitted fold in place of
    its prospective fold (rule 14)."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    names = [
        "class_model_pooled_first_to_second.json", "class_statements_pooled_first_to_second.csv",
        "class_replication_pooled_first_to_second.csv", "class_replication_summary_pooled_first_to_second.csv",
    ]
    for alone in names:
        write_frozen(tmp_path, ["first", "second"], [])
        for file_name in names:
            if file_name != alone:
                (tmp_path / "models" / file_name).unlink()
        write_plan(tmp_path, [])
        if alone == names[0]:
            stop = "is not in analysis_plan.md"  # the model, read first, has no SHA-256 there
        else:
            stop = "class_model_pooled_first_to_second.json is missing"
        with pytest.raises(SystemExit, match=stop):
            replication.prospective_model(["first", "second", "third"])  # alone in models/
        (tmp_path / "models" / alone).unlink()
        write_plan(tmp_path, [f"`models/{alone}`"])
        with pytest.raises(SystemExit, match="class_model_pooled_first_to_second.json is missing"):
            replication.prospective_model(["first", "second", "third"])  # named alone


def test_load_frozen_needs_the_model_of_exactly_these_sessions(tmp_path, monkeypatch):
    """A frozen model is read only if the sessions saved in it are exactly those asked for: a model
    of other sessions under the same name is refused, whether it holds fewer sessions or more (as
    when a session of a frozen pool is later marked as a different chain, and the pool without
    it has the frozen record's name) or the same sessions in another order, and so is a file
    whose SHA-256 is not in analysis_plan.md."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    plan_lines = []
    write_frozen(tmp_path, ["first", "second", "third"], plan_lines)  # its model then replaced
    model_file = "models/class_model_pooled_first_to_third.json"
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "third"]}), encoding="utf-8")
    write_plan(tmp_path, plan_lines + [class_calibration.file_hash(model_file)])
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "second", "third"])
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "second", "third"], "fits": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.load_frozen(["first", "second", "third"])
    write_plan(tmp_path, plan_lines + [class_calibration.file_hash(model_file)])
    model, statements = replication.load_frozen(["first", "second", "third"])
    assert model["sessions"] == ["first", "second", "third"]
    assert list(statements.columns) == ["analysis", "fit"]
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "third"])
    plan_lines = []
    write_frozen(tmp_path, ["first", "second", "third", "fourth"], plan_lines)
    model_file = "models/class_model_pooled_first_to_fourth.json"
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "third", "second", "fourth"]}), encoding="utf-8")
    write_plan(tmp_path, plan_lines + [class_calibration.file_hash(model_file)])
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "second", "third", "fourth"])  # the same sessions in another order


def test_no_fold_is_made_without_the_pool_and_its_chain_tables(tmp_path, monkeypatch):
    """No fold is made and no frozen analysis of the other sessions looked for if the pool holds
    fewer than two sessions, if a session is not in the pool (the first given included), or if a
    session other than the first of the pool has no chain table against that first session."""
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    done = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: done.append(name))
    monkeypatch.setattr(replication, "prospective_model", lambda pool: done.append("frozen files looked for"))
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first"])
    with pytest.raises(SystemExit, match="two or more"):
        replication.main(["first"])
    with pytest.raises(SystemExit, match="second is not in the pool"):
        replication.main(["first", "second"])
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "middle", "second"])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="middle has no chain table"):
        replication.main(["first", "middle", "second"])
    (tmp_path / "class_chain_middle_against_first.csv").write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="second has no chain table"):
        replication.main(["first", "middle", "second"])
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["middle", "second"])  # the first given is not in the pool
    (tmp_path / "class_chain_second_against_middle.csv").write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="first is not in the pool"):
        replication.main(["first", "middle", "second"])
    assert done == []


def test_each_session_is_held_out_in_turn(tmp_path, monkeypatch, capsys):
    """Of a pool of three sessions with analyses frozen for the first and for the first two, the
    newest is held out on the one frozen for the first two, the only frozen analysis read, and
    the first and the second on refitted folds of the other sessions under the fold's name, in
    the pool's order. Where no analysis of the other sessions is frozen, the run says "no
    prospective fold" and the newest session gets a refitted fold too. In a pool listed out of
    alphabetical order the newest session is still the last. Every line printed is compared:
    would catch a line naming another analysis than the fold made, or "no prospective fold"
    said of a session other than the newest."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    stand_in_for_the_held_out_test(monkeypatch, ["first", "second", "third", "red", "green", "blue"])
    folds = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds.append((training, name)))
    read = []
    load_frozen = replication.load_frozen

    def reading(earlier):
        """load_frozen, recording the sessions it is asked for."""
        read.append(list(earlier))
        return load_frozen(earlier)

    monkeypatch.setattr(replication, "load_frozen", reading)
    (tmp_path / "models").mkdir()
    plan_lines = []
    write_frozen(tmp_path, ["first"], plan_lines)
    write_frozen(tmp_path, ["first", "second"], plan_lines)
    write_plan(tmp_path, plan_lines)
    replication.main(["first", "second", "third"])
    assert folds == [
        (["second", "third"], "pooled_first_to_third_without_first"),
        (["first", "third"], "pooled_first_to_third_without_second"),
    ]
    assert read == [["first", "second"]]
    assert capsys.readouterr().out.splitlines() == [
        "first: refitted fold pooled_first_to_third_without_first",
        "second: refitted fold pooled_first_to_third_without_second",
        "third: the prospective fold, on the analysis frozen for pooled_first_to_second",
    ]
    folds.clear()
    read.clear()
    replication.main(["second", "third"])
    assert folds == [(["third"], "pooled_second_to_third_without_second"), (["second"], "pooled_second_to_third_without_third")]
    assert read == []
    assert capsys.readouterr().out.splitlines() == [
        "second: refitted fold pooled_second_to_third_without_second",
        "third: no prospective fold",
        "third: refitted fold pooled_second_to_third_without_third",
    ]
    folds.clear()
    write_frozen(tmp_path, ["red", "green"], plan_lines)
    write_plan(tmp_path, plan_lines)
    replication.main(["red", "green", "blue"])  # in the order received, which is not alphabetical
    assert folds == [(["green", "blue"], "pooled_red_to_blue_without_red"), (["red", "blue"], "pooled_red_to_blue_without_green")]
    assert read == [["red", "green"]]
    assert capsys.readouterr().out.splitlines() == [
        "red: refitted fold pooled_red_to_blue_without_red",
        "green: refitted fold pooled_red_to_blue_without_green",
        "blue: the prospective fold, on the analysis frozen for pooled_red_to_green",
    ]


def test_a_broken_prospective_fold_stops_the_run_before_any_fold(tmp_path, monkeypatch):
    """Where the analysis frozen for the pool's other sessions is in models/ or named, but its
    files have no SHA-256 lines, a file was changed after the freeze (a table of its folds
    included), a file is missing, or the model is of other sessions, the run stops before any fold
    is made: the newest session never gets a refitted fold in place of its prospective fold (rule
    14)."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    folds = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds.append(name))
    (tmp_path / "models").mkdir()
    plan_lines = []
    write_frozen(tmp_path, ["first", "second"], plan_lines)
    write_plan(tmp_path, [])
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.main(["first", "second", "third"])  # in models/ without their SHA-256
    write_plan(tmp_path, plan_lines)
    statements_path = tmp_path / "models" / "class_statements_pooled_first_to_second.csv"
    statements_path.write_text("analysis,fit\nmoved,PFC\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.main(["first", "second", "third"])  # changed after the freeze
    statements_path.unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.main(["first", "second", "third"])
    plan_lines = []
    write_frozen(tmp_path, ["first", "second"], plan_lines)
    write_plan(tmp_path, plan_lines)
    summary_path = tmp_path / "models" / "class_replication_summary_pooled_first_to_second.csv"
    summary_path.write_text("analysis,fit\nmoved,PFC\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.main(["first", "second", "third"])  # a table of its folds changed after the freeze
    plan_lines = []
    write_frozen(tmp_path, ["first", "middle", "second"], plan_lines)  # saved under the same name
    write_plan(tmp_path, plan_lines)
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.main(["first", "second", "third"])
    assert folds == []


def test_a_fold_is_made_by_the_class_scripts_on_its_training_sessions(monkeypatch):
    """A refitted fold runs the fits, the intermediate-class check and the statements, in that
    order, on exactly its training sessions and under the fold's name."""
    calls = []
    monkeypatch.setattr(classes, "main", lambda sessions_listed, name: calls.append(("classes", sessions_listed, name)))
    monkeypatch.setattr(
        intermediate_check, "main", lambda sessions_listed, name: calls.append(("intermediate_check", sessions_listed, name))
    )
    monkeypatch.setattr(
        class_statements, "main", lambda sessions_listed, name: calls.append(("class_statements", sessions_listed, name))
    )
    name = "pooled_third_to_second_without_second"
    replication.run_fold(["third", "first"], name)  # in the pool's order, which is not alphabetical
    assert calls == [
        ("classes", ["third", "first"], name), ("intermediate_check", ["third", "first"], name),
        ("class_statements", ["third", "first"], name),
    ]


def test_each_refitted_fold_is_the_analysis_of_its_training_sessions(tmp_path, monkeypatch):
    """replication.main, with the real run_fold and classes.main, writes for each refitted fold of
    a pool of three made-up sessions listed out of alphabetical order the same fits, units,
    summary and model as classes.main run on the fold's training sessions, written out here,
    under a name of its own. Nothing is frozen, so every session gets a refitted fold; the
    intermediate-class check and the statements are recorded, not run. Each session holds 9 PFC
    units, so that each fold's 18 are fitted only in the width side check, with one or two
    classes. Would catch the training sessions sorted or reordered on their way to the class
    scripts."""
    pool = ["third", "first", "second"]
    parts = []
    for number, session in enumerate(pool):
        part = made_up_table(number + 3, 4, 5)
        part["session"] = session
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)

    def load_table(sessions_listed):
        """The made-up units of these sessions, session by session in the order given."""
        chosen = []
        for session in sessions_listed:
            chosen.append(table[table.session == session])
        return pd.concat(chosen, ignore_index=True)

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    made_up = {}
    for session in pool:
        made_up[session] = {"probes": {"PFC": ["PFC"]}}
    monkeypatch.setattr(classes, "SESSIONS", made_up)
    monkeypatch.setattr(classes, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(classes, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    stand_in_for_the_held_out_test(monkeypatch, pool)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0)}, None))
    monkeypatch.setattr(classes, "load_table", load_table)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions_listed, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    calls = []
    monkeypatch.setattr(
        intermediate_check, "main", lambda sessions_listed, name: calls.append(("intermediate_check", sessions_listed, name))
    )
    monkeypatch.setattr(
        class_statements, "main", lambda sessions_listed, name: calls.append(("class_statements", sessions_listed, name))
    )
    replication.main(pool)
    folds = [
        (["first", "second"], "pooled_third_to_second_without_third"),
        (["third", "second"], "pooled_third_to_second_without_first"),
        (["third", "first"], "pooled_third_to_second_without_second"),
    ]
    expected_calls = []
    for training, fold in folds:
        expected_calls.append(("intermediate_check", training, fold))
        expected_calls.append(("class_statements", training, fold))
    assert calls == expected_calls
    for training, fold in folds:
        classes.main(training, "made_up_alone")
        for pattern in ["class_fits_{}.csv", "class_units_{}.csv", "class_summary_{}.csv", "class_model_{}.json"]:
            alone = (outputs / pattern.format("made_up_alone")).read_bytes()
            made = (outputs / pattern.format(fold)).read_bytes()
            assert made == alone, (fold, pattern)
