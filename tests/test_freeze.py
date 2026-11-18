"""Tests of freezing an analysis: what is copied to models/, and when an analysis is not frozen."""

import json
import os

import pandas as pd
import pytest

import freeze
from sessions import dataset_name

FITS = {
    "two_feature": {"PFC": {}, "CA3": {}, "all_areas": {}},
    "four_feature": {"CA3": {}},
    "nine_feature": {},
    "width": {"PFC": {}, "CA3": {}, "DG": {}, "all_areas": {}},  # the side check gets no statement
}
PENDING = "more than two classes (candidate), intermediate-class check pending"

# A made-up pool and its files in outputs/. A pool's name holds only its first and last session.
POOL = ["first", "second", "third", "fourth"]
MODEL_FILE = "class_model_pooled_first_to_fourth.json"
STATEMENTS = "class_statements_pooled_first_to_fourth.csv"
ROWS = "class_replication_pooled_first_to_fourth.csv"
SUMMARY = "class_replication_summary_pooled_first_to_fourth.csv"


def save_model(path, sessions):
    """A model file fitted to these sessions."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"sessions": sessions, "fits": FITS}, f)


def set_written_time(path, time):
    """Set the time at which a file was last written."""
    os.utime(path, (time, time))


def made_up_analysis(tmp_path, monkeypatch, sessions):
    """Folders for the outputs and the project, with a good analysis of `sessions` in outputs/, each
    file written after the one before: its model, its statements (the main versions of the
    model's three fits with statements) and, from two sessions on, the two tables of its folds."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(freeze, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(freeze, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(freeze, "file_hash", lambda relative_path: "a made-up hash")
    name = dataset_name(sessions)
    save_model(outputs / f"class_model_{name}.json", sessions)
    statements = pd.DataFrame({
        "analysis": ["two_feature", "two_feature", "four_feature"], "fit": ["PFC", "CA3", "CA3"],
        "version": "main", "reading_1": "two classes", "reading_2": "no third component shown",
    })
    statements.to_csv(outputs / f"class_statements_{name}.csv", index=False)
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    set_written_time(outputs / f"class_model_{name}.json", written - 60)
    if len(sessions) > 1:
        rows = pd.DataFrame({"analysis": ["two_feature"], "fit": ["CA3"], "held_out_session": ["first"], "verdict": ["replicated"]})
        rows.to_csv(outputs / f"class_replication_{name}.csv", index=False)
        summary = pd.DataFrame({"analysis": ["two_feature"], "fit": ["CA3"], "two_classes": ["replicated"]})
        summary.to_csv(outputs / f"class_replication_summary_{name}.csv", index=False)
        set_written_time(outputs / f"class_replication_{name}.csv", written + 60)
        set_written_time(outputs / f"class_replication_summary_{name}.csv", written + 60)
    return outputs


def remove_file(outputs, file_name):
    """The file is not in outputs/."""
    (outputs / file_name).unlink()


def leave_unsaved_copy(outputs, file_name):
    """The table was last written under <name>.unsaved.csv, so the one under its name is older."""
    (outputs / file_name.replace(".csv", ".unsaved.csv")).write_text("analysis,fit\n", encoding="utf-8")


def change_statement(outputs, changes):
    """New values in some columns of the statements table's row of two_feature, CA3."""
    statements = pd.read_csv(outputs / STATEMENTS)
    for column in changes:
        statements.loc[1, column] = changes[column]
    statements.to_csv(outputs / STATEMENTS, index=False)


def keep_statements_of(outputs, analysis):
    """The statements table holds one analysis, and the model file others too."""
    statements = pd.read_csv(outputs / STATEMENTS)
    statements[statements.analysis == analysis].to_csv(outputs / STATEMENTS, index=False)


def write_relative_to_statements(outputs, file_and_seconds):
    """The file was last written this many seconds after the statements table (before, if negative)."""
    file_name, seconds = file_and_seconds
    set_written_time(outputs / file_name, (outputs / STATEMENTS).stat().st_mtime + seconds)


def set_fold_verdict(outputs, verdict):
    """A row of the folds has this verdict."""
    rows = pd.read_csv(outputs / ROWS)
    rows.loc[0, "verdict"] = verdict
    rows.to_csv(outputs / ROWS, index=False)


def fit_model_to(outputs, sessions):
    """The model file, still older than the statements, is of these sessions."""
    save_model(outputs / MODEL_FILE, sessions)
    write_relative_to_statements(outputs, (MODEL_FILE, -60))


# Each case: what makes the analysis wrong, what that is given, and words of the refusal
REFUSALS = [
    (remove_file, MODEL_FILE, "run the class scripts first"),
    (remove_file, STATEMENTS, "run the class scripts first"),
    (remove_file, ROWS, "run replication.py first"),
    (remove_file, SUMMARY, "run replication.py first"),
    (leave_unsaved_copy, STATEMENTS, "unsaved"),
    (leave_unsaved_copy, ROWS, "unsaved"),
    (leave_unsaved_copy, SUMMARY, "unsaved"),
    (change_statement, {"reading_1": "error"}, "reading in the statements table failed"),
    (change_statement, {"reading_2": PENDING}, "run intermediate_check.py"),
    (change_statement, {"reading_2": PENDING, "version": "strict check"}, "a dated note settles it"),
    (keep_statements_of, "two_feature", "does not hold the fits of the model file"),
    (write_relative_to_statements, (MODEL_FILE, 60), "written after the statements table"),
    (write_relative_to_statements, (ROWS, -30), "run replication.py again"),
    (write_relative_to_statements, (SUMMARY, -30), "run replication.py again"),
    (set_fold_verdict, "error: ValueError('a made-up failure')", "ended in an error"),
    # with the same first and last session, these models carry the pool's name
    (fit_model_to, ["first", "third", "second", "fourth"], "not to the pool"),
    (fit_model_to, ["first", "second", "fourth"], "not to the pool"),
]


def test_an_analysis_with_one_thing_wrong_is_not_frozen(tmp_path, monkeypatch):
    """Each case makes one thing wrong in a good pooled analysis: the freeze stops with that case's
    refusal, and nothing is copied to models/."""
    for number, (make_wrong, detail, refusal) in enumerate(REFUSALS):
        folder = tmp_path / str(number)
        folder.mkdir()
        outputs = made_up_analysis(folder, monkeypatch, POOL)
        make_wrong(outputs, detail)
        with pytest.raises(SystemExit, match=refusal):
            freeze.main(POOL)
        for file_name in freeze.frozen_file_names(POOL):
            assert not (folder / "models" / file_name).exists(), (make_wrong.__name__, detail)


def test_a_good_analysis_is_copied_to_models_once(tmp_path, monkeypatch):
    """The files of one session's analysis and of a pool's are copied to models/ unchanged, and an
    analysis is frozen once."""
    for number, sessions in enumerate([["first"], POOL]):
        folder = tmp_path / str(number)
        folder.mkdir()
        outputs = made_up_analysis(folder, monkeypatch, sessions)
        freeze.main(sessions)
        for file_name in freeze.frozen_file_names(sessions):
            assert (folder / "models" / file_name).read_bytes() == (outputs / file_name).read_bytes()
        with pytest.raises(SystemExit, match="already frozen"):
            freeze.main(sessions)


def test_a_candidate_whose_check_has_run_is_frozen(tmp_path, monkeypatch):
    """Only the exact text of a pending check stops the freeze: a reading 2 of "more than two
    classes (candidate)", whose intermediate-class check has run, is frozen."""
    outputs = made_up_analysis(tmp_path, monkeypatch, POOL)
    change_statement(outputs, {"reading_2": "more than two classes (candidate)"})
    freeze.main(POOL)
    assert (tmp_path / "models" / STATEMENTS).exists()


def test_fits_with_statements():
    """Each area's fit of the analyses with statements; not the fit of all areas, not the side check."""
    pairs = freeze.fits_with_statements({"fits": FITS})
    assert pairs == [("two_feature", "PFC"), ("two_feature", "CA3"), ("four_feature", "CA3")]


def test_the_files_frozen():
    """One session's analysis is its model and its statements; a pool's adds the two tables of its
    folds, under the pool's name."""
    assert freeze.frozen_file_names(["first"]) == ["class_model_first.json", "class_statements_first.csv"]
    assert freeze.frozen_file_names(POOL) == [MODEL_FILE, STATEMENTS, ROWS, SUMMARY]
