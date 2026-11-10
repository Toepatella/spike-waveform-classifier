"""Tests of freezing a round: what is copied to models/, and when a round is not frozen."""

import pandas as pd
import pytest

import freeze


def made_up_round(tmp_path, monkeypatch, readings):
    """Folders for the outputs and the project, with a model file and a statements table whose
    first readings are those given."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(freeze, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(freeze, "PROJECT_DIR", tmp_path)
    (outputs / "class_model_first.json").write_text('{"fits": {}}\n', encoding="utf-8")
    pd.DataFrame({"reading_1": readings}).to_csv(outputs / "class_statements_first.csv", index=False)


def copy_hash(relative_path):
    """Stands in for the SHA-256 of a frozen file."""
    return f"hash of {relative_path}"


def test_freeze_copies_the_model_and_the_statements(tmp_path, monkeypatch):
    """Both files are copied to models/; a round is frozen once."""
    made_up_round(tmp_path, monkeypatch, ["two classes", "no claim"])
    monkeypatch.setattr(freeze, "file_hash", copy_hash)
    freeze.main(["first"])
    assert (tmp_path / "models" / "class_model_first.json").read_text(encoding="utf-8") == '{"fits": {}}\n'
    assert (tmp_path / "models" / "class_statements_first.csv").exists()
    with pytest.raises(SystemExit):
        freeze.main(["first"])


def test_a_round_with_a_failed_reading_is_not_frozen(tmp_path, monkeypatch):
    """A statements table that holds an "error" reading stops the freeze, and nothing is copied."""
    made_up_round(tmp_path, monkeypatch, ["two classes", "error"])
    monkeypatch.setattr(freeze, "file_hash", copy_hash)
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert not (tmp_path / "models" / "class_model_first.json").exists()
    assert not (tmp_path / "models" / "class_statements_first.csv").exists()


def test_a_round_without_statements_is_not_frozen(tmp_path, monkeypatch):
    """Both files must be in outputs/ before anything is copied."""
    made_up_round(tmp_path, monkeypatch, ["two classes"])
    (tmp_path / "outputs" / "class_statements_first.csv").unlink()
    with pytest.raises(SystemExit):
        freeze.main(["first"])
    assert not (tmp_path / "models" / "class_model_first.json").exists()
