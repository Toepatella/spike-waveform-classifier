"""Tests of the parts of the replication that need no recordings: which fold holds out each
session of a pool and how a refitted fold is made, the comparison of class shares, the unmatched
test, the held-out gain, the session classifier, the refit and the verdict, on made-up files,
points and labels. The chain check is tested in test_chain_check.py."""

import json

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
from mixture import fit_mixture
from tests.test_classes import made_up_table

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
    """Write in folder/models the model and the statements of an analysis frozen for these
    sessions, and add to plan_lines each file's name with the SHA-256 of its text."""
    name = sessions.dataset_name(sessions_fitted)
    model_file = f"models/class_model_{name}.json"
    statements_file = f"models/class_statements_{name}.csv"
    (folder / model_file).write_text(json.dumps({"sessions": sessions_fitted}), encoding="utf-8")
    (folder / statements_file).write_text("analysis,fit\n", encoding="utf-8")
    plan_lines.append(f"`{model_file}`: {class_calibration.file_hash(model_file)}")
    plan_lines.append(f"`{statements_file}`: {class_calibration.file_hash(statements_file)}")


def write_plan(folder, plan_lines):
    """Write analysis_plan.md in folder as the lines given."""
    (folder / "analysis_plan.md").write_text("\n".join(plan_lines) + "\n", encoding="utf-8")


def test_the_prospective_model_is_the_analysis_frozen_for_the_other_sessions(tmp_path, monkeypatch):
    """The newest session of a pool is held out on the analysis frozen for exactly the pool's
    other sessions. There is none where models/ holds neither of its files and analysis_plan.md
    names neither, even when an analysis of fewer sessions is frozen; where either of its files,
    alone or with the other, is in models/ or named, the run stops if a file is missing or its
    SHA-256 is not in analysis_plan.md."""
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
        replication.prospective_model(["first", "second", "third"])  # both named in analysis_plan.md only
    write_frozen(tmp_path, ["first", "second"], [])
    write_plan(tmp_path, plan_lines[:2])
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.prospective_model(["first", "second", "third"])  # in models/ only
    (tmp_path / "models" / "class_model_pooled_first_to_second.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # its statements alone, in models/ only
    write_frozen(tmp_path, ["first", "second"], [])
    (tmp_path / "models" / "class_statements_pooled_first_to_second.csv").unlink()
    with pytest.raises(SystemExit, match="is not in analysis_plan.md"):
        replication.prospective_model(["first", "second", "third"])  # its model alone, in models/ only
    (tmp_path / "models" / "class_model_pooled_first_to_second.json").unlink()
    write_plan(tmp_path, plan_lines[:2] + plan_lines[3:])
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # its statements alone, named in analysis_plan.md only
    write_plan(tmp_path, plan_lines[:3])
    with pytest.raises(SystemExit, match="is missing"):
        replication.prospective_model(["first", "second", "third"])  # its model alone, named in analysis_plan.md only


def test_load_frozen_needs_the_model_of_exactly_these_sessions(tmp_path, monkeypatch):
    """A frozen model is read only if the sessions saved in it are exactly those asked for: a model
    of other sessions under the same name is refused, whether it holds fewer sessions or more (as
    when a session of a frozen pool is later marked as a different chain, and the pool without
    it has the frozen record's name) or the same sessions in another order, and so is a file
    whose SHA-256 is not in analysis_plan.md."""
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
    name = "pooled_first_to_fourth"
    model_file = f"models/class_model_{name}.json"
    statements_file = f"models/class_statements_{name}.csv"
    (tmp_path / statements_file).write_text("analysis,fit\n", encoding="utf-8")
    (tmp_path / model_file).write_text(json.dumps({"sessions": ["first", "third", "second", "fourth"]}), encoding="utf-8")
    plan = class_calibration.file_hash(model_file) + "\n" + class_calibration.file_hash(statements_file) + "\n"
    (tmp_path / "analysis_plan.md").write_text(plan, encoding="utf-8")
    with pytest.raises(SystemExit, match="fitted to other sessions"):
        replication.load_frozen(["first", "second", "third", "fourth"])  # the same sessions in another order


def test_no_fold_is_made_without_the_pool_and_its_chain_tables(tmp_path, monkeypatch):
    """No fold is made and no frozen file looked for if the pool holds fewer than two sessions, if
    a session is not in the pool (the first given included), or if a session other than the
    first of the pool has no chain table against that first session."""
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
    monkeypatch.setattr(class_calibration, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(classes, "require_same_chain", lambda sessions_listed: None)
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
    files have no SHA-256 lines, a file was changed after the freeze, a file is missing, or the
    model is of other sessions, the run stops before any fold is made: the newest session never
    gets a refitted fold in place of its prospective fold (rule 14)."""
    monkeypatch.setattr(replication, "PROJECT_DIR", tmp_path)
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
