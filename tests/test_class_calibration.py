"""Tests of the calibration's simulated truths and of its summary, on large draws and made-up
cells."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import class_calibration as cal

# The rule's numbers as analysis_plan.md states them, written out here rather than imported
GATING_REPEATS = 300
MAX_FALSE_CALLS = 21
SETTINGS = [(0.05, 1.0), (0.05, 0.9), (0.05, 0.8), (0.02, 0.8), (0.01, 0.8)]


def made_up_row(reading):
    """Numbers of a fit that statement reads as "none", "two" or "more" at the loosest setting."""
    row = {
        "units": 100, "bic_classes": 1, "icl_classes": 1, "two_eligible": True, "three_eligible": True,
        "p_one_two": 0.5,
        "two_valley": np.nan, "two_share": np.nan, "two_overlap": np.nan, "p_two_three": np.nan,
        "claimed_classes": np.nan, "many_valley": np.nan, "many_share": np.nan, "many_overlap": np.nan,
    }
    if reading in ["two", "more"]:
        row.update({"bic_classes": 2, "icl_classes": 2, "p_one_two": 0.01, "two_valley": 0.5,
                    "two_share": 1.0, "two_overlap": 0.95, "p_two_three": 0.4})
    if reading == "more":
        row.update({"bic_classes": 3, "icl_classes": 3, "p_two_three": 0.01, "claimed_classes": 3,
                    "many_valley": 0.5, "many_share": 0.9, "many_overlap": 0.9})
    return row


def test_skewed_values():
    """Skewed values have mean 0, SD 1 and a long tail on the side asked for (the skewness of a
    skew-normal distribution of shape 4 is 0.78)."""
    right = cal.skewed_values(100000, +1, np.random.default_rng(0))
    left = cal.skewed_values(100000, -1, np.random.default_rng(0))
    assert np.mean(right) == pytest.approx(0.0, abs=0.01)
    assert np.std(right) == pytest.approx(1.0, abs=0.01)
    assert stats.skew(right) == pytest.approx(0.78, abs=0.05)
    assert stats.skew(left) == pytest.approx(-0.78, abs=0.05)


def test_two_class_truth():
    """Two classes: 35% of units around 0 and 65% around 4 on the first axis, SD 1 on every axis."""
    points = cal.draw_truth("two_classes", 40000, 3, np.random.default_rng(1))
    low = points[points[:, 0] < 2.0]
    high = points[points[:, 0] >= 2.0]
    assert points.shape == (40000, 3)
    assert len(low) / len(points) == pytest.approx(0.35, abs=0.02)
    assert np.mean(low[:, 0]) == pytest.approx(0.0, abs=0.05)
    assert np.mean(high[:, 0]) == pytest.approx(4.0, abs=0.05)
    assert np.std(points[:, 1]) == pytest.approx(1.0, abs=0.02)
    assert np.std(points[:, 2]) == pytest.approx(1.0, abs=0.02)


def test_third_class_truth():
    """The 20% third class sits between the other two, 4 SD from each. Cutting halfway between the
    centres gives the three weights to within the 2.3% of each class that lies beyond 2 SD."""
    points = cal.draw_truth("third_20_at_4", 40000, 2, np.random.default_rng(2))
    first = np.mean(points[:, 0] < 2.0)
    last = np.mean(points[:, 0] >= 6.0)
    assert first == pytest.approx(0.28, abs=0.02)
    assert 1 - first - last == pytest.approx(0.20, abs=0.02)
    assert last == pytest.approx(0.52, abs=0.02)


def test_scatter():
    """With 10% of units scattered at SD 3 around the mean, each axis has variance 0.9 x 1 +
    0.1 x 9 = 1.8."""
    points = cal.draw_truth("one_scatter", 40000, 2, np.random.default_rng(3))
    assert np.var(points[:, 0]) == pytest.approx(1.8, abs=0.08)
    assert np.var(points[:, 1]) == pytest.approx(1.8, abs=0.08)


def test_skewed_class_points_at_the_other_class():
    """In the skewed two-class truth the larger class, around 4, has its long tail towards 0."""
    skewed = cal.draw_truth("two_skewed", 40000, 2, np.random.default_rng(4))[:, 0]
    even = cal.draw_truth("two_classes", 40000, 2, np.random.default_rng(4))[:, 0]
    # fewer units far above the larger class's centre than with a round class...
    assert np.mean(skewed > 6.0) < 0.6 * np.mean(even > 6.0)
    # ...and more between the two centres, where its long tail lies
    assert np.mean((skewed > 1.5) & (skewed < 2.5)) > np.mean((even > 1.5) & (even < 2.5))


def test_four_class_draw():
    """The four-class truth comes out as two z-scored columns."""
    points = cal.draw_four_class(2000, np.random.default_rng(5))
    assert points.shape == (2000, 2)
    assert np.allclose(points.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(points.std(axis=0), 1.0, atol=1e-9)


def test_cells():
    """The cells of each number of features: the gating cells come first with 300 repeats; the
    four-class truth exists with two features only."""
    two = cal.cells(2)
    four = cal.cells(4)
    assert len(two) == 12 + 12 + 8 * 4 + 4 + 1
    assert len(four) == 12 + 6 + 7 * 3
    for truth, units, repeats in two[:12]:
        assert units in [51, 100]
        assert repeats == GATING_REPEATS
    # after the gating cells, the detection truths at the gating sizes
    assert two[12:28] == [cell for cell in two if cell[1] in [51, 100] and cell[2] == 100]
    assert four[12:26] == [cell for cell in four if cell[1] in [100, 217] and cell[2] == 100]
    assert ("four_class", 2207, 20) in two
    assert ("third_20_at_3", 900, 50) in two
    assert [cell for cell in four if cell[0] == "four_class"] == []
    assert len(set(two)) == len(two)


def test_main_lists_the_cells(capsys):
    """`class_calibration.py list <features>` prints the cells of that number of features in the
    order they are run, one "<truth> <units> <features>" per line; arguments of no listed form
    stop the run."""
    cal.main(["list", "2"])
    printed = capsys.readouterr().out.splitlines()
    expected = []
    for truth, units, repeats in cal.cells(2):
        expected.append(f"{truth} {units} 2")
    assert printed == expected
    with pytest.raises(SystemExit):
        cal.main(["list"])


def test_true_valley_ratio():
    """Two classes 4 SD apart have a deep valley; 2 SD apart with unequal weights they have none;
    one class and skewed truths have no Gaussian-mixture density to follow."""
    assert cal.true_valley_ratio("two_classes", 2) < 0.5
    assert cal.true_valley_ratio("two_classes", 4) == pytest.approx(cal.true_valley_ratio("two_classes", 2))
    assert cal.true_valley_ratio("two_at_2.0", 2) == 1.0
    assert cal.true_valley_ratio("third_20_at_3", 2) < 1.0
    assert np.isnan(cal.true_valley_ratio("one_class", 2))
    assert np.isnan(cal.true_valley_ratio("two_skewed", 2))
    assert 0.0 < cal.true_valley_ratio("four_class", 2) <= 1.0


def test_reading_counts():
    """Rows are counted by reading; a row that reads both "two classes" and "more than two
    classes" counts once among the rows with either."""
    rows = pd.DataFrame(
        [made_up_row("none")] * 6 + [made_up_row("two")] * 3 + [made_up_row("more")] * 1
    )
    assert cal.reading_counts(rows, 0.05, 1.0) == (4, 1, 4)
    # at a valley limit below these rows' valley ratio of 0.5 nothing is called
    assert cal.reading_counts(rows, 0.05, 0.4) == (0, 0, 0)


def test_file_hash_ignores_line_endings(tmp_path, monkeypatch):
    """The hash of a file is the same with Windows and with Linux line endings."""
    (tmp_path / "unix.py").write_bytes(b"a = 1\nb = 2\n")
    (tmp_path / "windows.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (tmp_path / "other.py").write_bytes(b"a = 1\nb = 3\n")
    monkeypatch.setattr(cal, "PROJECT_DIR", tmp_path)
    assert cal.file_hash("unix.py") == cal.file_hash("windows.py")
    assert cal.file_hash("unix.py") != cal.file_hash("other.py")


def test_rows_are_added_and_repeats_left(tmp_path, monkeypatch):
    """A cell without a file has every repeat left; each row added takes its repeat off the list;
    a truth and size that is not a cell is an error."""
    monkeypatch.setattr(cal, "CELL_DIR", tmp_path)
    assert cal.repeats_left("one_class", 51, 2) == list(range(GATING_REPEATS))
    for repeat in [0, 2]:
        cal.add_row({"truth": "one_class", "dimensions": 2, "units": 51, "repeat": repeat, "p_one_two": 0.5})
    left = cal.repeats_left("one_class", 51, 2)
    assert left[:3] == [1, 3, 4]
    assert len(left) == GATING_REPEATS - 2
    rows = pd.read_csv(cal.cell_path("one_class", 51, 2))
    assert list(rows.repeat) == [0, 2]
    assert list(rows.columns) == ["truth", "dimensions", "units", "repeat", "p_one_two"]
    with pytest.raises(ValueError):
        cal.repeats_left("one_class", 52, 2)


def test_run_repeat():
    """One repeat gives one row with the cell, the numbers of the rules and the hashes given, and
    the same numbers when it is run again."""
    hashes = {"mixture_sha256": "a", "class_rules_sha256": "b"}
    row = cal.run_repeat("one_class", 51, 2, 0, hashes)
    again = cal.run_repeat("one_class", 51, 2, 0, hashes)
    assert row["truth"] == "one_class"
    assert row["units"] == 51
    assert row["repeat"] == 0
    assert row["two_eligible"] is True
    assert row["three_eligible"] is True
    assert 0 < row["p_one_two"] <= 1
    assert row["mixture_sha256"] == "a"
    for key in row:
        if key == "seconds":
            continue
        same = row[key] == again[key] or (np.isnan(row[key]) and np.isnan(again[key]))
        assert same, key
    other = cal.run_repeat("one_class", 51, 2, 1, hashes)
    assert other["gain_one_two"] != row["gain_one_two"]  # another repeat is another draw


def test_one_hash():
    """A cell made with one version of a file carries that version's hash; otherwise "mixed"."""
    assert cal.one_hash(pd.Series(["abc", "abc", "abc"])) == "abc"
    assert cal.one_hash(pd.Series(["abc", "abd"])) == "mixed"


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


def test_largest_calibrated_size():
    """The largest size at which every truth without an extra class has all its repeats."""
    rows = []
    for units in [51, 100, 217]:
        for truth in ["one_class", "one_skewed", "one_scatter", "two_classes", "two_skewed", "two_scatter"]:
            done = 100
            if units == 217 and truth == "two_scatter":
                done = 60  # still running
            rows.append({"dimensions": 2, "truth": truth, "units": units, "repeats_done": done, "repeats_planned": 100})
    adopted = pd.DataFrame(rows)
    assert cal.largest_calibrated_size(adopted, 2) == 100
    adopted.loc[adopted.index[-1], "repeats_done"] = 100
    assert cal.largest_calibrated_size(adopted, 2) == 217
    assert cal.largest_calibrated_size(adopted, 4) == 0


def test_exact_interval():
    """The exact 95% interval of 21 of 300, against the beta quantiles that define it."""
    low, high = cal.exact_interval(21, 300)
    assert low == pytest.approx(stats.beta.ppf(0.025, 21, 280), abs=1e-9)
    assert high == pytest.approx(stats.beta.ppf(0.975, 22, 279), abs=1e-9)
    assert low < 21 / 300 < high


def test_adopted_setting():
    """The first setting under which every gating cell is complete and passes is adopted; with a
    gating cell missing, none is."""
    rows = []
    for level, valley_limit in SETTINGS:
        for cell in range(12):
            passes = True
            if (level, valley_limit) == SETTINGS[0] and cell == 5:
                passes = False  # one cell fails under the first setting only
            rows.append({"dimensions": 2, "gating": True, "level": level, "valley_limit": valley_limit,
                         "passes": passes})
    table = pd.DataFrame(rows)
    assert cal.adopted_setting(table, 2) == SETTINGS[1]
    assert cal.adopted_setting(table[:-1], 2) == SETTINGS[1]  # the last setting is not needed
    one_missing = table.drop(index=[12])  # a gating cell of the second setting is missing
    assert cal.adopted_setting(one_missing, 2) == SETTINGS[2]
