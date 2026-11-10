"""Tests of the split-half reliability table on made-up half-template features."""

import numpy as np
import pandas as pd

import reliability
from features import FEATURES


def made_up_halves(units, noise, seed):
    """The half-template features of `units` made-up units of the area "PFC": each feature's odd
    and even values are one value per unit plus noise of the given SD."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"unit_id": np.arange(units), "area": "PFC", "trough_to_peak_ms": rng.uniform(0.2, 0.8, units)})
    for name in FEATURES:
        true_values = rng.normal(0.0, 1.0, units)
        table[name + "_odd"] = true_values + rng.normal(0.0, noise, units)
        table[name + "_even"] = true_values + rng.normal(0.0, noise, units)
    return table


def test_reliability_rows(monkeypatch):
    """One row per area and feature. Halves that agree give a reliability near 1, noisy halves a
    lower one, and the correction to a full template is 2r / (1 + r)."""
    monkeypatch.setattr(reliability, "SESSIONS", {"made up": {"probes": {"PFC": ["PFC"]}}})
    rows = pd.DataFrame(reliability.reliability_rows("made up", "PFC", made_up_halves(60, 0.05, 0)))
    assert list(rows.feature) == FEATURES
    assert (rows.units == 60).all()
    assert (rows.reliability > 0.98).all()
    noisy = pd.DataFrame(reliability.reliability_rows("made up", "PFC", made_up_halves(60, 1.0, 1)))
    assert (noisy.reliability < 0.9).all()
    corrected = 2 * noisy.halves_correlation / (1 + noisy.halves_correlation)
    assert np.allclose(noisy.reliability, corrected)


def test_an_area_without_units_gives_empty_rows(monkeypatch):
    """A probe without a main unit in its areas, and an area with a single unit, give rows without
    a reliability: there is no correlation to take."""
    monkeypatch.setattr(reliability, "SESSIONS", {"made up": {"probes": {"PFC": ["PFC"], "HPC": ["CA3", "DG"]}}})
    no_units = pd.DataFrame([], columns=list(made_up_halves(1, 0.1, 2).columns))  # as a probe without a main unit gives it
    rows = pd.DataFrame(reliability.reliability_rows("made up", "HPC", no_units))
    assert len(rows) == 2 * len(FEATURES)
    assert (rows.units == 0).all()
    assert rows.reliability.isna().all()
    assert rows.broad_peak_moved_share.isna().all()
    one_unit = made_up_halves(1, 0.1, 3)
    rows = pd.DataFrame(reliability.reliability_rows("made up", "PFC", one_unit))
    assert (rows.units == 1).all()
    assert rows.reliability.isna().all()
