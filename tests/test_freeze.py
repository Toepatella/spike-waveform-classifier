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


def made_up_analysis(tmp_path, monkeypatch, readings, name="first"):
    """Folders for the outputs and the project, with the made-up model file and a statements table
    of its three fits with statements, whose first readings are those given, under `name`."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(freeze, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(freeze, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(freeze, "file_hash", copy_hash)
    with open(outputs / f"class_model_{name}.json", "w", encoding="utf-8") as f:
        json.dump(MODEL, f)
    statements = pd.DataFrame({
        "analysis": ["two_feature", "two_feature", "four_feature"], "fit": ["PFC", "CA3", "CA3"],
        "reading_1": readings,
    })
    statements.to_csv(outputs / f"class_statements_{name}.csv", index=False)
    return outputs


def copy_hash(relative_path):
    """Stands in for the SHA-256 of a frozen file."""
    return f"hash of {relative_path}"


def nothing_frozen(tmp_path, name="first"):
    """Whether neither file of the analysis named `name` is in models/."""
    models = tmp_path / "models"
    return not (models / f"class_model_{name}.json").exists() and not (models / f"class_statements_{name}.csv").exists()


def test_fits_with_statements():
    """Each area's fit of the analyses with statements; not the fit of all areas, not the side check."""
    assert freeze.fits_with_statements(MODEL) == [("two_feature", "PFC"), ("two_feature", "CA3"), ("four_feature", "CA3")]


def test_freeze_copies_the_model_and_the_statements(tmp_path, monkeypatch):
    """Both files are copied to models/; an analysis is frozen once."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "no claim", "two classes"])
    freeze.main(["first"])
    frozen_model = (tmp_path / "models" / "class_model_first.json").read_text(encoding="utf-8")
    assert frozen_model == (outputs / "class_model_first.json").read_text(encoding="utf-8")
    assert (tmp_path / "models" / "class_statements_first.csv").exists()
    with pytest.raises(SystemExit):
        freeze.main(["first"])


def test_an_analysis_with_a_failed_reading_is_not_frozen(tmp_path, monkeypatch):
    """A statements table that holds an "error" reading stops the freeze, and nothing is copied."""
    made_up_analysis(tmp_path, monkeypatch, ["two classes", "error", "two classes"])
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert nothing_frozen(tmp_path)


def test_an_analysis_without_statements_is_not_frozen(tmp_path, monkeypatch):
    """Both files must be in outputs/ before anything is copied."""
    outputs = made_up_analysis(tmp_path, monkeypatch, ["two classes", "two classes", "two classes"])
    (outputs / "class_statements_first.csv").unlink()
    with pytest.raises(SystemExit):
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
    model_path = outputs / f"class_model_{name}.json"
    written = (outputs / f"class_statements_{name}.csv").stat().st_mtime
    for saved in [["first", "third", "second", "fourth"], ["first", "second", "fourth"]]:
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump({"sessions": saved, "fits": MODEL["fits"]}, f)
        os.utime(model_path, (written - 60, written - 60))
        with pytest.raises(SystemExit, match="not to the pool"):
            freeze.main(pool)
        assert nothing_frozen(tmp_path, name)
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump({"sessions": pool, "fits": MODEL["fits"]}, f)
    os.utime(model_path, (written - 60, written - 60))
    freeze.main(pool)
    assert (tmp_path / "models" / f"class_model_{name}.json").exists()
    assert (tmp_path / "models" / f"class_statements_{name}.csv").exists()
