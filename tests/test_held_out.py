"""Tests of the held-out check on made-up points and made-up sessions."""

import numpy as np
import pandas as pd
import pytest

import classes
import held_out
from mixture import fit_mixture
from tests.made_up import RED_AND_BLUE, write_red_and_blue


def two_groups(seed, sizes, distance):
    """Points in two dimensions from two round groups of SD 1, `distance` apart on the first axis."""
    rng = np.random.default_rng(seed)
    points = rng.normal(0.0, 1.0, size=(sizes[0] + sizes[1], 2))
    points[sizes[0]:, 0] += distance
    return points


def test_held_out_gain(monkeypatch):
    """A second class that is there predicts new units better; a second class that is not there
    does not. The same seed gives the same numbers."""
    monkeypatch.setattr(held_out, "GAIN_RESAMPLES", 999)
    earlier = two_groups(1, [60, 90], 5.0)
    new = two_groups(2, [40, 60], 5.0)
    real = held_out.held_out_gain(fit_mixture(earlier, 1, 5, 0), fit_mixture(earlier, 2, 5, 0), new, 3)
    assert real["gain"] > 0.3
    assert real["gain_low"] > 0
    assert real["gain_low"] < real["gain"] < real["gain_high"]
    assert real == held_out.held_out_gain(fit_mixture(earlier, 1, 5, 0), fit_mixture(earlier, 2, 5, 0), new, 3)
    one_group = two_groups(3, [150, 0], 0.0)
    more_of_it = two_groups(4, [100, 0], 0.0)
    none = held_out.held_out_gain(fit_mixture(one_group, 1, 5, 0), fit_mixture(one_group, 2, 5, 0), more_of_it, 3)
    assert none["gain"] < 0.05


def test_unit_log_densities():
    """One round class of SD 1 at the origin: the log-density at the centre is -ln(2 pi)."""
    numbers = {"weights": np.array([1.0]), "means": np.zeros((1, 2)), "covariances": np.array([np.eye(2)])}
    values = held_out.unit_log_densities(np.array([[0.0, 0.0], [1.0, 0.0]]), numbers)
    assert values[0] == pytest.approx(-np.log(2 * np.pi))
    assert values[1] == pytest.approx(-np.log(2 * np.pi) - 0.5)


def test_class_shares():
    """The shares follow the mixture's order of classes and sum to 1."""
    numbers = {
        "weights": np.array([0.5, 0.5]),
        "means": np.array([[0.0, 0.0], [6.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2)]),
    }
    points = np.array([[0.0, 0.0], [0.5, 0.0], [0.1, 0.1], [6.0, 0.0]])
    assert held_out.class_shares(points, numbers) == (0.75, 0.25)


def run_on_red_and_blue(tmp_path, monkeypatch, sessions):
    """held_out.main on the made-up sessions in tmp_path. Returns its table."""
    monkeypatch.setattr(classes, "SESSIONS", RED_AND_BLUE)
    monkeypatch.setattr(classes, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(held_out, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(held_out, "GAIN_RESAMPLES", 99)
    monkeypatch.setattr(held_out, "N_INIT", 5)
    held_out.main(sessions)
    return pd.read_csv(tmp_path / "held_out.csv")


def test_each_session_is_left_out_where_the_others_can_fit_two_classes(tmp_path, monkeypatch):
    """Two features need 33 units. Fitted on red (PFC 50, CA3 35, DG 35; OFC 15 is too few) three
    areas of blue are scored; fitted on blue only PFC (40) is, and four features need 87 anywhere.
    A row holds the two groups' shares and the gain with its interval, and nothing else."""
    write_red_and_blue(tmp_path)
    table = run_on_red_and_blue(tmp_path, monkeypatch, list(RED_AND_BLUE))
    assert list(table.columns) == held_out.COLUMNS
    rows = list(zip(table.analysis, table.area, table.left_out_session))
    assert rows == [
        ("two_feature", "PFC", "red"), ("two_feature", "PFC", "blue"), ("two_feature", "CA3", "blue"),
        ("two_feature", "DG", "blue"),
    ]
    first = table.iloc[0]
    assert (first.fitted_units, first.left_out_units) == (40, 50)
    assert first.fitted_share_class_1 + first.fitted_share_class_2 == pytest.approx(1.0)
    assert first.left_out_share_class_1 + first.left_out_share_class_2 == pytest.approx(1.0)
    assert first.fitted_share_class_1 == pytest.approx(16 / 40)  # the narrow group comes first
    assert first.left_out_share_class_1 == pytest.approx(20 / 50)
    assert first.gain_low < first.gain < first.gain_high
    assert first.gain > 0  # two real groups in both sessions


def test_a_left_out_session_without_units_in_the_area_has_no_row(tmp_path, monkeypatch):
    """Blue's DG units are taken out of the main analysis: DG has no row with blue left out."""
    write_red_and_blue(tmp_path)
    units = pd.read_csv(tmp_path / "good_cells_blue.csv")
    units.loc[units.area == "DG", "main_analysis"] = False
    units.to_csv(tmp_path / "good_cells_blue.csv", index=False)
    table = run_on_red_and_blue(tmp_path, monkeypatch, list(RED_AND_BLUE))
    assert "DG" not in set(table.area)
    assert "CA3" in set(table.area)


def test_one_listed_session_gives_a_table_without_rows(tmp_path, monkeypatch):
    """With one session there are no other sessions to fit."""
    write_red_and_blue(tmp_path)
    table = run_on_red_and_blue(tmp_path, monkeypatch, ["red"])
    assert len(table) == 0
    assert list(table.columns) == held_out.COLUMNS


def test_other_sessions_without_main_units_are_passed_over(tmp_path, monkeypatch):
    """No unit of blue is in the main analysis: nothing can be fitted with red left out, and with blue
    left out it has no units to score."""
    write_red_and_blue(tmp_path)
    units = pd.read_csv(tmp_path / "good_cells_blue.csv")
    units["main_analysis"] = False
    units.to_csv(tmp_path / "good_cells_blue.csv", index=False)
    table = run_on_red_and_blue(tmp_path, monkeypatch, list(RED_AND_BLUE))
    assert len(table) == 0
