"""Tests of the calibration functions that the class steps call: the code hash, the adopted
settings and the planned sizes."""

import pandas as pd
import pytest

import class_calibration as cal

def test_file_hash_ignores_line_endings(tmp_path, monkeypatch):
    """The hash of a file is the same with Windows and with Linux line endings."""
    (tmp_path / "unix.py").write_bytes(b"a = 1\nb = 2\n")
    (tmp_path / "windows.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (tmp_path / "other.py").write_bytes(b"a = 1\nb = 3\n")
    monkeypatch.setattr(cal, "PROJECT_DIR", tmp_path)
    assert cal.file_hash("unix.py") == cal.file_hash("windows.py")
    assert cal.file_hash("unix.py") != cal.file_hash("other.py")


def test_adopted_settings(tmp_path, monkeypatch):
    """The adopted setting of each number of features is read from the summary table; a table
    made with other rule code, or no table, stops the run."""
    monkeypatch.setattr(cal, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit):
        cal.adopted_settings()
    current = cal.rule_code_hashes()
    table = pd.DataFrame({
        "dimensions": [2, 2, 4, 2],
        "level": [0.05, 0.05, 0.02, 0.05],
        "valley_limit": [0.9, 0.9, 0.8, 1.0],
        "adopted": [True, True, True, False],
        "mixture_sha256": [current["mixture_sha256"]] * 3 + ["made with other code"],
        "class_rules_sha256": [current["class_rules_sha256"]] * 4,
    })
    table.to_csv(tmp_path / "class_calibration.csv", index=False)
    settings, adopted = cal.adopted_settings()
    assert settings == {2: (0.05, 0.9), 4: (0.02, 0.8)}
    assert len(adopted) == 3  # the row that is not adopted may have been made with other code
    table.loc[1, "class_rules_sha256"] = "made with other code"
    table.to_csv(tmp_path / "class_calibration.csv", index=False)
    with pytest.raises(SystemExit):
        cal.adopted_settings()
    # a table that does not say which rule code made it (written before it carried the hashes)
    table.drop(columns=["mixture_sha256", "class_rules_sha256"]).to_csv(tmp_path / "class_calibration.csv", index=False)
    with pytest.raises(SystemExit):
        cal.adopted_settings()


def test_planned_sizes():
    """The sizes at which a truth is run, by number of features, as the plan's table lists them."""
    assert cal.planned_sizes("two_classes", 2) == [51, 100, 217, 450]
    assert cal.planned_sizes("two_at_3.0", 2) == [51, 100, 217, 450]
    assert cal.planned_sizes("third_20_at_3", 2) == [51, 100, 217, 450, 900]
    assert cal.planned_sizes("four_class", 2) == [51, 100, 217, 450, 900, 2207]
    assert cal.planned_sizes("two_classes", 4) == [100, 217, 450]
    assert cal.planned_sizes("third_20_at_3", 9) == [350, 500, 900]
    assert cal.planned_sizes("four_class", 4) == []
