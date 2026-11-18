"""Tests of the parts of the replication that need no recordings, on made-up files, points and
labels: the statistics of a held-out session, its refit, the verdicts of rule 14, the rows of a
fold, the reading of the frozen analysis and the choice of folds."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import class_calibration
import class_statements
import classes
import intermediate_check
import replication
import sessions
from mixture import eligible_class_counts, fit_mixture
from report import versions
from tests.test_classes import NARROW, InProcessWorkers, made_up_table

REPLICATED_RAND = 0.8  # the least adjusted Rand index of a replication, as analysis_plan.md states it


def two_groups(seed, sizes, distance):
    """Points in two dimensions from two round groups of SD 1, `distance` apart on the first axis."""
    rng = np.random.default_rng(seed)
    points = rng.normal(0.0, 1.0, size=(sizes[0] + sizes[1], 2))
    points[sizes[0]:, 0] += distance
    return points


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
    """Held-out units with the training mixture's two groups read "two classes", agree with its
    labels and claim no third class; units of one group read "no classes shown"."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)
    monkeypatch.setattr(replication, "SUBSETS", 10)
    training_two = fit_mixture(two_groups(1, [40, 60], 6.0), 2, 20, 0)
    result = replication.refit(two_groups(2, [25, 35], 6.0), [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert result["held_out_reading_1"] == "two classes"
    assert result["rand_index"] > 0.9
    assert (result["held_out_bic_classes"], result["held_out_icl_classes"]) == (2, 2)
    assert result["held_out_two_valley"] < 0.5
    assert (result["held_out_drawn_one_two"], result["held_out_subsets"]) == (19, 10)
    assert result["held_out_failed_condition"] == ""
    assert np.isnan(result["held_out_claimed_classes"])
    result = replication.refit(two_groups(3, [60, 0], 0.0), [1, 2, 3], 0, 0.05, 1.0, training_two)
    assert result["held_out_reading_1"] == "no classes shown"
    assert np.isnan(result["held_out_subsets"])  # no stability was drawn
    assert np.isnan(result["held_out_p_two_three"])  # the second test was not run


def test_the_refit_is_read_under_the_valley_limit_it_is_given(monkeypatch):
    """With decide's numbers fixed, a valley of 0.9 is no valley under a limit of 0.8 and is one
    under 1.0. A third class claimed in a session alone stays pending, or names what it failed. The
    Rand index compares the session's own labels with those of the training mixture given."""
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

    def refit_under(valley_limit):
        """The refit of the held-out units under this valley limit."""
        return replication.refit(held_out, [1, 2, 3], 0, 0.05, valley_limit, training_two)

    assert refit_under(0.8)["held_out_reading_1"] == "two components, not shown to be separate classes"
    loose = refit_under(1.0)
    assert loose["held_out_reading_1"] == "two classes"
    fits_gain = 2 * (training_three["log_likelihood"] - training_two["log_likelihood"])
    assert abs(loose["held_out_fits_gain_two_three"] - fits_gain) <= 1e-12
    assert loose["rand_index"] > 0.9
    shifted = fit_mixture(two_groups(1, [40, 60], 6.0) - np.array([3.0, 0.0]), 2, 20, 0)  # its boundary cuts the first group
    assert replication.refit(held_out, [1, 2, 3], 0, 0.05, 1.0, shifted)["rand_index"] < 0.5
    numbers.update({
        "bic_classes": 3, "icl_classes": 3, "two_valley": 1.0, "two_share": np.nan, "two_overlap": np.nan,
        "p_two_three": 0.05, "claimed_classes": 3, "many_valley": 0.9, "many_share": 1.0, "many_overlap": 1.0,
    })
    strict = refit_under(0.8)
    assert strict["held_out_reading_2"] == "a third component, not shown to be a class"
    assert strict["held_out_failed_condition"] == "a pair of classes has no valley"
    loose = refit_under(1.0)
    assert (loose["held_out_reading_2"], loose["held_out_failed_condition"]) == (replication.PENDING, "")


def test_a_fold_verdict_names_the_first_condition_that_failed():
    """A testable fold replicates only when both readings 1 are "two classes" and both Rand indices
    are 0.8 or more; otherwise its verdict names the first condition that failed, in rule 14's
    order. A row without a training claim or without a refit is not a testable fold."""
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


def fold_row(held_out, verdict, testable_two, training_analysis, prospective=False, fit="CA3"):
    """A made-up row of the fold table, of the analysis "two_feature"."""
    return {
        "analysis": "two_feature", "fit": fit, "held_out_session": held_out, "verdict": verdict,
        "testable_two": testable_two, "training_analysis": training_analysis, "prospective": prospective,
    }


def test_the_two_class_verdict_of_an_analysis_and_area():
    """Replicated when every testable fold (at least one) replicates, not replicated when one does
    not, not tested when none is testable, nothing to replicate under another pooled reading. It
    waits on an error, and on a fit not converged unless a fold resting on no such fit has failed."""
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
    assert verdict([failed, error], "no classes shown", "pool", {("pool", "two_feature", "CA3")}) == "nothing to replicate"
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
    """Replicated in this animal only on the prospective fold: both readings 2 candidates, testable
    for three, a held-out gain with p of 0.05 or less and labels agreeing at 0.8 or more. It waits
    on a pending check, an error, or the pooled analysis's fit not converged."""
    candidate = "more than two classes (candidate)"
    pending = "more than two classes (candidate), intermediate-class check pending"
    prospective = {
        "analysis": "two_feature", "fit": "DG", "held_out_session": "blue",
        "verdict": "not replicated: the refit's reading 1 is not two classes", "training_analysis": "pooled_red_to_green",
        "prospective": True, "testable_two": True, "testable_three": True, "gain_three_over_two_p": 0.05,
        "training_rand_index_three": REPLICATED_RAND,
    }
    refitted = fold_row("red", "replicated", True, "pool_without_red", fit="DG")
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
    assert verdict([error, prospective], neither, neither, "pool", set()) == "no third class to replicate"
    assert verdict([error, prospective], pending, "", "pool", set()) == "waiting: the intermediate-class check is pending"
    waiting = "waiting: a fit did not converge (rule 4)"
    assert verdict([refitted, prospective], candidate, candidate, "pool", {("pool", "two_feature", "DG")}) == waiting
    assert verdict([refitted], candidate, "", "pool", {("pool", "two_feature", "DG")}) == waiting  # no prospective fold
    assert verdict([refitted, prospective], candidate, neither, "pool", {("pool", "two_feature", "DG")}) == waiting
    elsewhere = {("pool_without_red", "two_feature", "DG"), ("pool", "two_feature", "CA3")}  # not what the verdict rests on
    assert verdict([refitted, prospective], candidate, candidate, "pool", elsewhere) == "replicated in this animal"
    frozen_fit = {("pooled_red_to_green", "two_feature", "DG")}  # the prospective fold's training (frozen) analysis
    assert verdict([refitted, prospective], candidate, candidate, "pool", frozen_fit) == "replicated in this animal"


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
    """Each model labels the training units on points scaled with its own constants: models whose
    constants differ by several SD agree (index 1), a mixture on the other's points does not. A
    number of classes or an area that a model has no fit of gives NaN."""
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
    lacking = replication.not_tested_reason("two_feature", "PFC", "new", 9, 1, reliability, adopted)
    assert lacking == "not tested: 1 of 10 main units lack a feature"  # units without a feature count as main units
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
    """Write in folder the unit, feature, firing and reliability tables of RED_AND_BLUE: narrow and
    broad groups of main units (made_up_table), red 50 PFC, 15 OFC, 35 CA3 and 35 DG, blue 40 PFC,
    12 CA3 and 4 DG, every feature measured and reliable."""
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
    """A model as classes.py saves it, of the listed sessions' units of a made-up table: their
    scaling and, in each analysed area where two classes are eligible, a two-feature fit of the
    main units with two classes chosen."""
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
    """Stand in for what replication.main does besides choosing the folds: the pooled analysis, the
    folds' models and statements, their rows and the tables written. SESSIONS lists the made-up
    sessions given, each analysing PFC."""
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


def made_up_fold_inputs(folder, monkeypatch):
    """The sessions of RED_AND_BLUE written in folder and read back, with quick held-out tests:
    (their table, red's model, the pooled model of both)."""
    quick_held_out_tests(monkeypatch)
    write_red_and_blue(folder)
    monkeypatch.setattr(classes, "SESSIONS", RED_AND_BLUE)
    for module in [classes, class_statements]:
        monkeypatch.setattr(module, "OUTPUT_DIR", folder)
    table = classes.load_table(["red", "blue"])
    red = made_up_two_feature_model(table, ["red"], 1)
    pooled = made_up_two_feature_model(table, ["red", "blue"], 3)
    return table, red, pooled


def rows_of_a_fold(held_out, training, model, statements, pooled):
    """The finished rows of the fold that holds out one session of RED_AND_BLUE on the other's
    analysis, by (analysis, fit), and how many of them ended in an error."""
    adopted = made_up_adopted()
    areas = classes.analysed_areas(["red", "blue"])
    rows, tasks, panels = replication.held_out_rows(
        held_out, [training], training, model, statements, True, areas, pooled, adopted, InProcessWorkers(1)
    )
    errors = replication.finish_rows(rows, tasks, adopted)
    by_fit = {}
    for row in rows:
        by_fit[(row["analysis"], row["fit"])] = row
    return by_fit, errors


def failing_step(*arguments):
    """A classifier or a refit that fails."""
    raise ValueError("a made-up failure")


def test_the_rows_of_a_fold(tmp_path, monkeypatch):
    """Blue held out on red: its 40 PFC units take red's two classes and read two classes alone, so
    the fold replicates; its 12 CA3 units are too few for a refit; other rows hold only why they are
    not tested. A row whose refit or classifier fails reads "error" and is counted."""
    table, red, pooled = made_up_fold_inputs(tmp_path, monkeypatch)
    statements = made_up_statements(red, "two classes", "no third component shown")
    rows, errors = rows_of_a_fold("blue", "red", red, statements, pooled)
    assert errors == 0
    pfc = rows[("two_feature", "PFC")]
    assert (pfc["held_out_units"], pfc["held_out_no_features"], pfc["training_classes"]) == (40, 0, 2)
    assert pfc["training_units_classes"] == "class 1: 20 (0.40); class 2: 30 (0.60)"
    assert pfc["held_out_classes"] == "class 1: 16 (0.40); class 2: 24 (0.60)"
    assert pfc["gain_two_over_one_gain"] > 0
    assert pfc["testable_two"] is True and pfc["testable_three"] is False  # 50 training units: three not eligible
    assert (pfc["held_out_reading_1"], pfc["training_rand_index_two"]) == ("two classes", 1.0)
    assert pfc["detect_two_at_4_sd"] == 84 / 300
    assert pfc["verdict"] == "replicated"
    ca3 = rows[("two_feature", "CA3")]
    assert (ca3["held_out_units"], ca3["testable_two"]) == (12, False)
    assert "held_out_reading_1" not in ca3
    assert ca3["verdict"] == "refit not run: two classes are not eligible in the held-out session alone"
    only_reason = ["analysis", "fit", "held_out_session", "training_analysis", "prospective", "verdict"]
    for key, reason in [
        (("two_feature", "OFC"), "not tested: the training analysis has no fit there"),
        (("two_feature", "DG"), "not tested: fewer than 10 main units"),
        (("four_feature", "PFC"), "not tested: the training analysis has no fit there"),
    ]:
        assert rows[key]["verdict"] == reason, key
        assert sorted(rows[key]) == sorted(only_reason), key
    failure = "error: ValueError('a made-up failure')"
    monkeypatch.setattr(replication, "refit", failing_step)
    rows, errors = rows_of_a_fold("blue", "red", red, statements, pooled)
    assert (errors, rows[("two_feature", "PFC")]["verdict"]) == (1, failure)  # only PFC has a refit
    monkeypatch.setattr(replication, "session_classifier", failing_step)
    rows, errors = rows_of_a_fold("blue", "red", red, statements, pooled)
    assert (errors, rows[("two_feature", "CA3")]["verdict"]) == (2, failure)  # CA3 has a classifier and no refit
    blue = made_up_two_feature_model(table, ["blue"], 2)
    rows, errors = rows_of_a_fold("red", "blue", blue, made_up_statements(blue, "two classes", "not run"), pooled)
    assert rows[("two_feature", "OFC")]["verdict"] == "not tested: the area is not analysed in the training sessions"
    assert rows[("two_feature", "CA3")]["verdict"] == "not tested: the training analysis has no fit there"


def test_a_fold_is_testable_where_its_training_analysis_makes_a_claim(tmp_path, monkeypatch):
    """A row is testable where the training reading is not "no claim": for two classes if eligible in
    the held-out session, for three if eligible in training. The refit gets the training setting and
    two-class mixture; the labels' agreement is over training units, the gain over held-out ones."""
    table, red, pooled = made_up_fold_inputs(tmp_path, monkeypatch)
    features = pd.read_csv(tmp_path / "features_blue.csv")
    features.loc[0, "peak_decay_ms"] = np.nan  # one of blue's 40 PFC units lacks a feature
    features.to_csv(tmp_path / "features_blue.csv", index=False)
    saved = red["fits"]["two_feature"]["PFC"]
    pooled_numbers = pooled["fits"]["two_feature"]["PFC"]["numbers"]
    saved["numbers"]["3"] = pooled_numbers["3"]  # any three-class mixture
    pooled_numbers["2"] = pooled_numbers["3"]  # its agreement with red's labels then depends on the units labelled
    saved["eligible"] = [1, 2, 3]
    saved["chosen"] = 3
    saved["unmatched"]["threshold"] = 0.0  # every held-out unit is unmatched
    given = []

    def refit_given(points, counts, seed, level, valley_limit, training_two):
        """Stand in for the refit, keeping the setting and the mixture it is given."""
        given.append((level, valley_limit, training_two))
        return {"held_out_reading_1": "two classes", "rand_index": 1.0}

    monkeypatch.setattr(replication, "refit", refit_given)
    monkeypatch.setattr(replication, "session_classifier", lambda *arguments: {
        "classifier_accuracy": 0.5, "classifier_p": 0.05, "classifier_shuffles": 39, "classifier_repeats": 1,
    })
    for reading, expected in [
        ("no classes shown", (True, True, "not replicated: the training reading 1 is not two classes")),
        ("no claim", (False, False, "not testable: the training analysis makes no claim there")),
    ]:
        statements = made_up_statements(red, reading, "not run")
        statements["valley_limit"] = 0.999
        rows, errors = rows_of_a_fold("blue", "red", red, statements, pooled)
        pfc = rows[("two_feature", "PFC")]
        assert (pfc["testable_two"], pfc["testable_three"], pfc["verdict"]) == expected, reading
        assert (pfc["held_out_units"], pfc["held_out_no_features"], pfc["training_classes"]) == (39, 1, 3)
    assert pfc["sessions_differ"] is True  # a classifier p of 0.05 itself
    assert pfc["unmatched_p"] == replication.unmatched_p(39, 39, saved["unmatched"]["units"], saved["unmatched"]["rank"])
    red_units = classes.load_table(["red"])
    for count, column in [(2, "training_rand_index_two"), (3, "training_rand_index_three")]:
        assert pfc[column] == replication.training_rand_index(red, pooled, "two_feature", "PFC", red_units, count)
    units, points, lacking = replication.fit_points(classes.load_table(["blue"]), "two_feature", "PFC", red["scaling"])
    three = replication.unit_log_densities(points, classes.from_plain(saved["numbers"]["3"]))
    two = replication.unit_log_densities(points, classes.from_plain(saved["numbers"]["2"]))
    assert pfc["gain_three_over_two_gain"] == pytest.approx(np.mean(three - two))
    assert 0 < pfc["gain_three_over_two_p"] <= 1
    assert len(given) == 2
    for level, valley_limit, mixture in given:
        assert (level, valley_limit) == (0.05, 0.999)
        assert np.array_equal(mixture["means"], classes.from_plain(saved["numbers"]["2"])["means"])


def test_the_summary_of_the_folds():
    """One row per analysis and area: the main readings of the pooled and the frozen analysis, the
    counts of folds and the two verdicts, which wait on the pooled analysis's fit not converged."""
    candidate = "more than two classes (candidate)"
    rows = [
        fold_row("red", "replicated", True, "pool_without_red", fit="PFC"),
        fold_row("red", "not tested: the training analysis has no fit there", False, "pool_without_red"),
        fold_row("blue", "replicated", True, "red", prospective=True, fit="PFC"),
        fold_row("blue", "refit not run: two classes are not eligible in the held-out session alone", False, "red", True),
    ]
    pooled = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "PFC", "CA3"], "version": ["strict check", "main", "main"],
        "reading_1": ["no claim", "two classes", "two classes"], "reading_2": ["not run", "no third component shown", candidate],
    })
    frozen = pd.DataFrame({
        "analysis": ["two_feature"], "fit": ["PFC"], "version": ["main"], "reading_1": ["no classes shown"],
        "reading_2": ["not run"],
    })
    pfc, ca3 = replication.summary_rows(rows, "pool", pooled, frozen, set())
    assert (pfc["pooled_reading_1"], pfc["pooled_reading_2"]) == ("two classes", "no third component shown")
    assert (pfc["prospective_session"], pfc["prospective_reading_1"]) == ("blue", "no classes shown")
    assert (pfc["folds"], pfc["testable_folds"], pfc["replicated_folds"]) == (2, 2, 2)
    assert pfc["two_classes"] == "replicated"
    assert pfc["two_classes_folds"] == "2 of 2 testable folds (of 2)"
    assert pfc["more_than_two"] == "no third class to replicate"
    assert (ca3["testable_folds"], ca3["two_classes"]) == (0, "not tested by leaving sessions out")
    assert ca3["more_than_two"] == "not yet held out"
    waiting = "waiting: a fit did not converge (rule 4)"
    assert replication.summary_rows(rows, "pool", pooled, frozen, {("pool", "two_feature", "PFC")})[0]["two_classes"] == waiting
    assert replication.summary_rows(rows, "pool", pooled, frozen, {("pool", "two_feature", "CA3")})[1]["more_than_two"] == waiting
    rows[3].update({"testable_three": True, "gain_three_over_two_p": 0.01, "training_rand_index_three": 0.9})
    assert replication.summary_rows(rows, "pool", pooled, frozen, set())[1]["more_than_two"] == "not yet held out"
    frozen_candidate = frozen.assign(fit="CA3", reading_2=candidate)
    assert replication.summary_rows(rows, "pool", pooled, frozen_candidate, set())[1]["more_than_two"] == "replicated in this animal"
    for row in rows:
        row["prospective"] = False
    without = replication.summary_rows(rows, "pool", pooled.iloc[:1], None, set())  # no prospective fold, no main statement
    assert (without[0]["prospective_session"], without[0]["prospective_reading_1"]) == ("", "")
    assert (without[0]["pooled_reading_1"], without[0]["two_classes"]) == ("", "nothing to replicate")


def test_the_pooled_analysis_is_of_the_pool_and_read_whole(tmp_path, monkeypatch):
    """pooled_analysis stops if the model was fitted to other sessions or to the pool's in another
    order, and if a reading failed in any version."""
    for module in [classes, replication]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    pool = ["red", "green", "yellow", "blue"]
    model_path = tmp_path / "class_model_pooled_red_to_blue.json"
    statements_path = tmp_path / "class_statements_pooled_red_to_blue.csv"
    statements = pd.DataFrame({
        "analysis": "two_feature", "fit": ["PFC", "PFC"], "version": ["main", "strict check"],
        "reading_1": ["two classes", "error"], "reading_2": "not run",
    })
    statements.to_csv(statements_path, index=False)
    model_path.write_text(json.dumps({"sessions": ["red", "yellow", "green", "blue"], "fits": {}}), encoding="utf-8")
    for asked in [pool, ["red", "blue"]]:  # the same sessions in another order, other sessions of the same name
        with pytest.raises(SystemExit, match="fitted to red, yellow, green, blue, not to the pool"):
            replication.pooled_analysis(asked)
    model_path.write_text(json.dumps({"sessions": pool, "fits": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="A reading in the pooled statements failed"):
        replication.pooled_analysis(pool)
    statements.loc[1, "reading_1"] = "no classes shown"
    statements.to_csv(statements_path, index=False)
    model, read = replication.pooled_analysis(pool)
    assert model["sessions"] == pool
    assert list(read.reading_1) == ["two classes", "no classes shown"]


def in_a_made_up_project(folder, monkeypatch):
    """Set the project's folder to folder, with models/ made, and pass every chain check."""
    monkeypatch.setattr(replication, "PROJECT_DIR", folder)
    monkeypatch.setattr(classes, "PROJECT_DIR", folder)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", folder)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
    (folder / "models").mkdir()


def write_frozen(folder, sessions_fitted, plan_lines):
    """Write in folder/models the files of an analysis frozen for these sessions (its model and
    statements, and from two sessions on the two tables of its folds), add to plan_lines each
    file's name with the SHA-256 of its text, and write plan_lines as analysis_plan.md."""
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
    (folder / "analysis_plan.md").write_text("\n".join(plan_lines) + "\n", encoding="utf-8")


def test_a_frozen_analysis_that_is_not_whole_stops_the_run_before_any_fold(tmp_path, monkeypatch):
    """The newest session never gets a refitted fold in place of its prospective fold: the run stops
    where a file of the analysis frozen for the other sessions is missing, changed or without its
    SHA-256 in analysis_plan.md, or where its model was fitted to other sessions."""
    in_a_made_up_project(tmp_path, monkeypatch)
    folds = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: folds.append(name))
    others = ["first", "second", "third", "fourth"]
    model = "class_model_pooled_first_to_fourth.json"
    statements = "class_statements_pooled_first_to_fourth.csv"
    fold_rows = "class_replication_pooled_first_to_fourth.csv"
    fold_summary = "class_replication_summary_pooled_first_to_fourth.csv"
    every_file = [model, statements, fold_rows, fold_summary]
    missing = "is missing: the analysis of these sessions is not frozen"
    no_line = "is not in analysis_plan.md"
    other_sessions = "was fitted to other sessions"
    cases = [
        # (sessions saved in the model, files left in models/, files with their line in the plan, file changed, refusal)
        (others, [statements, fold_rows, fold_summary], every_file, None, missing),
        (others, [model, fold_rows, fold_summary], every_file, None, missing),
        (others, [model, statements, fold_summary], every_file, None, missing),
        (others, [model, statements, fold_rows], every_file, None, missing),
        (others, [], [fold_summary], None, missing),
        (others, [fold_rows], [], None, missing),
        (others, every_file, [], None, no_line),
        (others, every_file, every_file, statements, no_line),
        (others, every_file, every_file, fold_summary, no_line),
        (["first", "third", "fourth"], every_file, every_file, None, other_sessions),
        (["first", "third", "second", "fourth"], every_file, every_file, None, other_sessions),
    ]
    for fitted_to, in_models, in_plan, changed, refusal in cases:
        plan_lines = []
        write_frozen(tmp_path, fitted_to, plan_lines)
        lines_kept = []
        for file_name, line in zip(every_file, plan_lines):
            if file_name not in in_models:
                (tmp_path / "models" / file_name).unlink()
            if file_name in in_plan:
                lines_kept.append(line)
        (tmp_path / "analysis_plan.md").write_text("\n".join(lines_kept) + "\n", encoding="utf-8")
        if changed is not None:
            (tmp_path / "models" / changed).write_text("changed after the freeze\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=refusal):
            replication.main(others + ["newest"])
    assert folds == []


def test_each_session_is_held_out_in_turn(tmp_path, monkeypatch):
    """The newest session of a pool, its last, is held out on the analysis frozen for exactly the
    other sessions where there is one, and every other session on a refitted fold of the sessions
    left. Without such an analysis the newest gets a refitted fold too."""
    in_a_made_up_project(tmp_path, monkeypatch)
    stand_in_for_the_held_out_test(monkeypatch, ["red", "green", "blue"])  # not in alphabetical order
    refitted = []
    monkeypatch.setattr(replication, "run_fold", lambda training, name: refitted.append(name))
    tested = []

    def held_out_rows(held_out, training, training_name, model, statements, prospective, *others):
        """Keep what the fold is tested on: a frozen model names its sessions."""
        assert (training_name in refitted) == (not prospective)
        tested.append((held_out, training, training_name, prospective, model.get("sessions")))
        return [], {}, []

    monkeypatch.setattr(replication, "held_out_rows", held_out_rows)

    def folds_of(pool):
        """What each session of the pool is held out on in a run of replication.main."""
        refitted.clear()
        tested.clear()
        replication.main(pool)
        return list(tested)

    plan_lines = []
    write_frozen(tmp_path, ["red"], plan_lines)
    assert folds_of(["red", "green"]) == [  # an analysis frozen for one session has two files
        ("red", ["green"], "pooled_red_to_green_without_red", False, None),
        ("green", ["red"], "red", True, ["red"]),
    ]
    write_frozen(tmp_path, ["red", "green"], plan_lines)
    assert folds_of(["red", "green", "blue"]) == [
        ("red", ["green", "blue"], "pooled_red_to_blue_without_red", False, None),
        ("green", ["red", "blue"], "pooled_red_to_blue_without_green", False, None),
        ("blue", ["red", "green"], "pooled_red_to_green", True, ["red", "green"]),
    ]
    assert folds_of(["green", "blue"]) == [  # nothing is frozen for green alone
        ("green", ["blue"], "pooled_green_to_blue_without_green", False, None),
        ("blue", ["green"], "pooled_green_to_blue_without_blue", False, None),
    ]


def test_each_refitted_fold_is_the_analysis_of_its_training_sessions(tmp_path, monkeypatch):
    """replication.main, with the real run_fold and classes.main, writes for each refitted fold of a
    pool not in alphabetical order the fits, units, summary and model that classes.main gives on the
    fold's training sessions. The intermediate-class check and the statements are recorded, not run."""
    pool = ["third", "first", "second"]
    parts = []
    for number, session in enumerate(pool):
        part = made_up_table(number + 3, 4, 5)  # 9 PFC units: a fold's 18 are fitted only in the width side check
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
    in_a_made_up_project(tmp_path, monkeypatch)
    (tmp_path / "analysis_plan.md").write_text("", encoding="utf-8")
    monkeypatch.setattr(classes, "OUTPUT_DIR", outputs)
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

