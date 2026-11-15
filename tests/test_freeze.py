"""Tests of freezing an analysis: what is copied to models/, and when an analysis is not frozen."""

import json
import os

import pandas as pd
import pytest

import freeze

MODEL = {"sessions": ["first"], "fits": {
    "two_feature": {"PFC": {}, "CA3": {}, "all_areas": {}},
    "four_feature": {"CA3": {}},
    "nine_feature": {},
    "width": {"PFC": {}, "CA3": {}, "DG": {}, "all_areas": {}},  # the side check gets no statement
}}
PENDING = "more than two classes (candidate), intermediate-class check pending"


def made_up_analysis(tmp_path, monkeypatch, readings, name="first", sessions_fitted=None):
    """Folders for the outputs and the project, with the made-up model file and a statements table
    of its three fits with statements, whose first readings are those given (main versions, with
    no third component shown), under `name`; the model is of `sessions_fitted` (MODEL's own by
    default)."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(freeze, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(freeze, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(freeze, "file_hash", copy_hash)
    model = dict(MODEL)
    if sessions_fitted is not None:
        model["sessions"] = sessions_fitted
    with open(outputs / f"class_model_{name}.json", "w", encoding="utf-8") as f:
        json.dump(model, f)
    statements = pd.DataFrame({
        "analysis": ["two_feature", "two_feature", "four_feature"], "fit": ["PFC", "CA3", "CA3"],
        "version": "main", "reading_1": readings, "reading_2": "no third component shown",
    })
    statements.to_csv(outputs / f"class_statements_{name}.csv", index=False)
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    os.utime(outputs / f"class_model_{name}.json", (written - 60, written - 60))
    return outputs


def made_up_folds(outputs, name, verdicts):
    """The two tables of a made-up pool's folds under its name, written after its statements: rows
    with the verdicts given, and their summary."""
    rows = pd.DataFrame({"analysis": "two_feature", "fit": "CA3", "held_out_session": "first", "verdict": verdicts})
    rows.to_csv(outputs / f"class_replication_{name}.csv", index=False)
    summary = pd.DataFrame({"analysis": ["two_feature"], "fit": ["CA3"], "two_classes": ["replicated"]})
    summary.to_csv(outputs / f"class_replication_summary_{name}.csv", index=False)
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    for file_name in [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]:
        os.utime(outputs / file_name, (written + 60, written + 60))


def copy_hash(relative_path):
    """Stands in for the SHA-256 of a frozen file."""
    return f"hash of {relative_path}"


def nothing_frozen(tmp_path, sessions=None):
    """Whether no file that freezing these sessions' analysis copies (["first"] by default) is in
    models/."""
    if sessions is None:
        sessions = ["first"]
    for file_name in freeze.frozen_file_names(sessions):
        if (tmp_path / "models" / file_name).exists():
            return False
    return True


def test_fits_with_statements():
    """Each area's fit of the analyses with statements; not the fit of all areas, not the side check."""
    assert freeze.fits_with_statements(MODEL) == [("two_feature", "PFC"), ("two_feature", "CA3"), ("four_feature", "CA3")]


def test_the_files_frozen():
    """One session's analysis is its model and its statements; a pool's adds the two tables of its
    folds, under the pool's name."""
    assert freeze.frozen_file_names(["first"]) == ["class_model_first.json", "class_statements_first.csv"]
    assert freeze.frozen_file_names(["second", "first"]) == [
        "class_model_pooled_second_to_first.json", "class_statements_pooled_second_to_first.csv",
        "class_replication_pooled_second_to_first.csv", "class_replication_summary_pooled_second_to_first.csv",
    ]


def test_freeze_copies_the_model_and_the_statements(tmp_path, monkeypatch):
    """Both files are copied to models/; an analysis is frozen once."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "no claim", "two classes"])
    freeze.main(["first"])
    frozen_model = (tmp_path / "models" / "class_model_first.json").read_text(encoding="utf-8")
    assert frozen_model == (outputs / "class_model_first.json").read_text(encoding="utf-8")
    assert (tmp_path / "models" / "class_statements_first.csv").exists()
    with pytest.raises(SystemExit):
        freeze.main(["first"])


def test_a_pool_is_frozen_with_the_two_tables_of_its_folds(tmp_path, monkeypatch, capsys):
    """A pool's model, statements and the two tables of its folds are copied to models/ under the
    pool's name, and the SHA-256 of each is printed."""
    pool = ["second", "first"]
    name = "pooled_second_to_first"
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name, pool)
    made_up_folds(outputs, name, ["replicated", "not tested: fewer than 10 main units"])
    freeze.main(pool)
    printed = capsys.readouterr().out
    for file_name in freeze.frozen_file_names(pool):
        assert (tmp_path / "models" / file_name).read_bytes() == (outputs / file_name).read_bytes()
        assert f"models/{file_name}: SHA-256 hash of models/{file_name}" in printed


def test_a_pool_without_the_tables_of_its_folds_is_not_frozen(tmp_path, monkeypatch):
    """From two sessions on, the rows of the folds and their summary must both be in outputs/
    before anything is copied; the message names the script that writes them."""
    pool = ["second", "first"]
    name = "pooled_second_to_first"
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name, pool)
    for left_out in [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]:
        made_up_folds(outputs, name, ["replicated"])
        (outputs / left_out).unlink()
        with pytest.raises(SystemExit, match=f"outputs/{left_out} is missing: run replication.py first"):
            freeze.main(pool)
        assert nothing_frozen(tmp_path, pool)


def test_a_fold_that_ended_in_an_error_is_not_frozen(tmp_path, monkeypatch):
    """A row of the folds that ended in an error stops the freeze, and nothing is copied."""
    pool = ["second", "first"]
    name = "pooled_second_to_first"
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name, pool)
    made_up_folds(outputs, name, ["replicated", "error: ValueError('a made-up failure')"])
    with pytest.raises(SystemExit, match="ended in an error"):
        freeze.main(pool)
    assert nothing_frozen(tmp_path, pool)


def test_a_table_of_the_folds_written_under_another_name_stops_the_freeze(tmp_path, monkeypatch):
    """If the last rows or summary of the folds went to <name>.unsaved.csv, the table under the
    real name is an earlier one and is not frozen."""
    pool = ["second", "first"]
    name = "pooled_second_to_first"
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name, pool)
    made_up_folds(outputs, name, ["replicated"])
    for unsaved in [f"class_replication_{name}.unsaved.csv", f"class_replication_summary_{name}.unsaved.csv"]:
        (outputs / unsaved).write_text("analysis,fit\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="unsaved"):
            freeze.main(pool)
        assert nothing_frozen(tmp_path, pool)
        (outputs / unsaved).unlink()


def test_statements_written_after_the_folds_stop_the_freeze(tmp_path, monkeypatch):
    """The folds must have been read from the statements that are frozen: a statements table newer
    than either table of the folds, the rows or the summary, is not frozen with them."""
    pool = ["second", "first"]
    name = "pooled_second_to_first"
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name, pool)
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    for older in [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]:
        made_up_folds(outputs, name, ["replicated"])
        os.utime(outputs / older, (written - 30, written - 30))
        with pytest.raises(SystemExit, match=f"after outputs/{older}: run replication.py again"):
            freeze.main(pool)
        assert nothing_frozen(tmp_path, pool)


def test_a_pending_intermediate_check_stops_the_freeze(tmp_path, monkeypatch):
    """A reading 2 whose intermediate-class check is pending stops the freeze: for a main version
    the check is run again; for another version, whose check is not run while the main fit
    claims fewer than three classes, a dated note settles it. With both, the main version's reason
    is given. Nothing is copied."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    statements = pd.read_csv(outputs / "class_statements_first.csv")
    for version, message in [("main", "run intermediate_check.py"), ("strict check", "a dated note settles it")]:
        changed = statements.copy()
        changed.loc[1, "version"] = version
        changed.loc[1, "reading_2"] = PENDING
        changed.to_csv(outputs / "class_statements_first.csv", index=False)
        with pytest.raises(SystemExit, match=message):
            freeze.main(["first"])
        assert nothing_frozen(tmp_path)
    strict_row = statements.loc[[0]].copy()  # two_feature PFC, whose main row claims no third class
    strict_row["version"] = "strict check"
    strict_row["reading_2"] = PENDING
    both = pd.concat([statements.loc[[0]], strict_row, statements.loc[[1, 2]]], ignore_index=True)
    both.loc[2, "reading_2"] = PENDING  # two_feature CA3, main, after the strict row, in class_statements.py's order
    both.to_csv(outputs / "class_statements_first.csv", index=False)
    with pytest.raises(SystemExit, match="CA3: the intermediate-class check is pending: run intermediate_check.py"):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_a_candidate_whose_check_has_run_is_frozen(tmp_path, monkeypatch):
    """Only the exact text of a pending check stops the freeze: a reading 2 of "more than two
    classes (candidate)", whose intermediate-class check has run, is frozen, in a main version
    and in another."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    statements = pd.read_csv(outputs / "class_statements_first.csv")
    statements.loc[1, "reading_2"] = "more than two classes (candidate)"
    statements.loc[2, "version"] = "strict check"
    statements.loc[2, "reading_2"] = "more than two classes (candidate)"
    statements.to_csv(outputs / "class_statements_first.csv", index=False)
    freeze.main(["first"])
    assert (tmp_path / "models" / "class_statements_first.csv").exists()


def test_an_analysis_with_a_failed_reading_is_not_frozen(tmp_path, monkeypatch):
    """A statements table that holds an "error" reading stops the freeze, and nothing is copied."""
    made_up_analysis(tmp_path, monkeypatch, ["two classes", "error", "two classes"])
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_an_analysis_without_statements_is_not_frozen(tmp_path, monkeypatch):
    """Both files must be in outputs/ before anything is copied; for one session, which has no
    folds, the message names the class scripts only."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    (outputs / "class_statements_first.csv").unlink()
    with pytest.raises(SystemExit, match="class_statements_first.csv is missing: run the class scripts first"):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_statements_written_under_another_name_stop_the_freeze(tmp_path, monkeypatch):
    """If the last statements went to class_statements_<name>.unsaved.csv, the table under the
    real name is an earlier one and is not frozen."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    (outputs / "class_statements_first.unsaved.csv").write_text("analysis,fit,reading_1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_a_model_written_after_the_statements_stops_the_freeze(tmp_path, monkeypatch):
    """The statements must have been read from the model that is frozen: a model file newer than
    the statements table is not frozen with it."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    written = (outputs / "class_statements_first.csv").stat().st_mtime
    os.utime(outputs / "class_model_first.json", (written + 60, written + 60))
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_statements_of_other_fits_than_the_model_stop_the_freeze(tmp_path, monkeypatch):
    """The statements table must hold exactly the model's fits with statements: a table read
    before classes.py fitted another analysis is not frozen with the newer model."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    statements = pd.read_csv(outputs / "class_statements_first.csv")
    statements[statements.analysis == "two_feature"].to_csv(outputs / "class_statements_first.csv", index=False)
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_a_model_of_other_sessions_is_not_frozen(tmp_path, monkeypatch):
    """A pool's name holds only its first and its last session, so a model of the pool's sessions
    in another order, or of one session fewer, carries the pool's name: neither is frozen as the
    pool's analysis, and nothing is copied. The model of exactly the pool's sessions is
    frozen."""
    name = "pooled_first_to_fourth"
    pool = ["first", "second", "third", "fourth"]
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"], name)
    made_up_folds(outputs, name, ["replicated"])
    model_path = outputs / f"class_model_{name}.json"
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    for saved in [["first", "third", "second", "fourth"], ["first", "second", "fourth"]]:
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump({"sessions": saved, "fits": MODEL["fits"]}, f)
        os.utime(model_path, (written - 60, written - 60))
        with pytest.raises(SystemExit, match="not to the pool"):
            freeze.main(pool)
        assert nothing_frozen(tmp_path, pool)
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump({"sessions": pool, "fits": MODEL["fits"]}, f)
    os.utime(model_path, (written - 60, written - 60))
    freeze.main(pool)
    for file_name in freeze.frozen_file_names(pool):
        assert (tmp_path / "models" / file_name).exists()
