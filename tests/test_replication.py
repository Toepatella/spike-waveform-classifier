"""Tests of the parts of the replication that need no recordings: the comparison of class shares,
the unmatched test, the held-out gain, the session classifier, the refit and the verdict, on
made-up points and labels. The chain check is tested in test_chain_check.py."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import chain_check
import class_calibration
import classes
import replication
import sessions
from mixture import fit_mixture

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


def test_refit_and_verdict(monkeypatch):
    """New units with the same two groups as the frozen mixture read "two classes", rest on the
    stability subsets and agree with its labels: replicated. One group only reads "no classes
    shown", draws no subsets and is not replicated; a frozen fit without two classes has nothing to
    replicate. Would catch subsets written where none were drawn."""
    monkeypatch.setattr(replication, "TEST_REPEATS", 19)
    monkeypatch.setattr(replication, "SUBSETS", 10)
    frozen_two = fit_mixture(two_groups(1, [40, 60], 6.0), 2, 20, 0)
    new = two_groups(2, [25, 35], 6.0)
    result = replication.refit(new, [1, 2, 3], 0, 0.05, 1.0, frozen_two)
    assert result["new_reading_1"] == "two classes"
    assert result["rand_index"] > 0.9
    assert (result["new_drawn_one_two"], result["new_subsets"], result["refit_seed"]) == (19, 10, 0)
    assert replication.verdict("two classes", result["new_reading_1"], result["rand_index"]) == "replicated"
    one_group = two_groups(3, [60, 0], 0.0)
    result = replication.refit(one_group, [1, 2, 3], 0, 0.05, 1.0, frozen_two)
    assert result["new_reading_1"] == "no classes shown"
    assert np.isnan(result["new_subsets"])  # no stability was drawn
    assert replication.verdict("two classes", result["new_reading_1"], result["rand_index"]) == "not replicated"
    assert replication.verdict("two classes", "two classes", 0.79) == "not replicated"
    assert replication.verdict("two classes", "two classes", REPLICATED_RAND) == "replicated"
    assert replication.verdict("no classes shown", "two classes", 1.0) == "nothing to replicate"
    assert replication.verdict("two components, not shown to be separate classes", "two classes", 1.0) == "nothing to replicate"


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


def test_earlier_sessions(monkeypatch):
    """The sessions listed before the new one, without those marked as a different chain; the
    first session, or an unknown one, stops the run."""
    made_up = {"first": {}, "second": {}, "third": {"different_chain": True}, "fourth": {}}
    monkeypatch.setattr(replication, "SESSIONS", made_up)
    monkeypatch.setattr(sessions, "SESSIONS", made_up)
    assert replication.earlier_sessions("third") == ["first", "second"]
    assert replication.earlier_sessions("fourth") == ["first", "second"]
    assert replication.earlier_sessions("second") == ["first"]
    with pytest.raises(SystemExit):
        replication.earlier_sessions("first")
    with pytest.raises(SystemExit):
        replication.earlier_sessions("unknown")


def test_load_frozen_needs_the_model_of_exactly_these_sessions(tmp_path, monkeypatch):
    """A frozen model is read only if the sessions saved in it are exactly those asked for: a model
    of other sessions under the same name is refused, whether it holds fewer sessions or more (as
    when a session of a frozen pool is later marked as a different chain, and the pool without
    it has the frozen record's name), and so is a file whose SHA-256 is not in
    analysis_plan.md."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    name = "pooled_first_to_third"
    model_file = f"models/class_model_{name}.json"
    statements_file = f"models/class_statements_{name}.csv"
    (tmp_path / statements_file).write_text("analysis,fit\n", encoding="utf-8")
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "third"]}), encoding="utf-8")
    plan = class_calibration.file_hash(model_file) + "\n" + class_calibration.file_hash(statements_file) + "\n"
    (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "second", "third"])
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "second", "third"]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.load_frozen(["first", "second", "third"])
    plan = class_calibration.file_hash(model_file) + "\n" + class_calibration.file_hash(statements_file) + "\n"
    (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
    model, statements = replication.load_frozen(["first", "second", "third"])
    assert model["sessions"] == ["first", "second", "third"]
    assert list(statements.columns) == ["analysis", "fit"]
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "third"])


def test_a_new_session_is_tested_only_in_the_pool_with_the_chain_tables(tmp_path, monkeypatch):
    """The test of a new session stops before reading any frozen file if the new session is not in
    the pool, or if it or an earlier session, other than the first of the pool, has no chain table
    against that first session."""
    monkeypatch.setattr(replication, "earlier_sessions", lambda new_session: ["first"])
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first"])
    with pytest.raises(SystemExit, match="not in the pool"):
        replication.main("second")
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "second"])
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="second has no chain table"):
        replication.main("second")
    monkeypatch.setattr(replication, "earlier_sessions", lambda new_session: ["first", "middle"])
    monkeypatch.setattr(classes, "pool_sessions", lambda: ["first", "middle", "second"])
    (tmp_path / "class_chain_second_against_first.csv").write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="middle has no chain table"):
        replication.main("second")
