"""Tests of the results table and of the results in words."""

import numpy as np
import pandas as pd

import chain_check
import class_outside
import class_rules
import classes
import held_out
import mixture
import results
from tests.made_up import RED_AND_BLUE, InProcessWorkers, made_up_adopted, write_red_and_blue


def test_a_held_out_row_in_words():
    """The sentence gives the two shares, the unit counts, and the gain and its interval by size and
    direction."""
    row = {
        "analysis": "two_feature", "area": "CA3", "left_out_session": "second", "fitted_units": 101, "left_out_units": 77,
        "fitted_share_class_1": 31 / 101, "left_out_share_class_1": 27 / 77, "gain": -0.0994, "gain_low": -0.3599,
        "gain_high": 0.1391,
    }
    assert results.held_out_sentence(row) == (
        "CA3, two features, leaving out second: the two-class model fitted on 101 neurons put 31% in class 1 (the "
        "narrower class) and put 35% of the 77 left-out neurons there. Per left-out neuron, its log-density was 0.10 "
        "lower than the one-class model's (95% interval 0.36 lower to 0.14 higher)."
    )


def test_the_lowest_reliability_is_that_of_the_analysis_features_in_the_area():
    """Only the analysis's features and the area count, over every session; an empty value does not."""
    reliability = pd.DataFrame({
        "area": ["PFC", "PFC", "PFC", "CA3", "PFC"],
        "feature": ["trough_to_peak_ms", "peak_decay_ms", "half_width_ms", "peak_decay_ms", "peak_decay_ms"],
        "reliability": [0.95, 0.90, 0.10, 0.20, np.nan],
    })
    assert results.lowest_reliability(reliability, "two_feature", "PFC") == 0.90


def test_the_results_of_two_made_up_sessions(tmp_path, monkeypatch):
    """The whole class analysis on two made-up sessions: the table has a row per analysis and area
    holding the main reading of the readings table, and the words describe every held-out row and
    every combination without one, with no pass or fail wording."""
    for module in [classes, class_outside, held_out, results, chain_check]:
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(classes, "SESSIONS", RED_AND_BLUE)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0), 4: (0.05, 1.0)}, made_up_adopted()))
    monkeypatch.setattr(classes, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    monkeypatch.setattr(classes, "TEST_REPEATS", 19)
    monkeypatch.setattr(classes, "SUBSETS", 5)
    monkeypatch.setattr(classes, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "TEST_STARTS", 1)
    monkeypatch.setattr(mixture, "TEST_STARTS", 1)
    monkeypatch.setattr(class_outside, "BOOTSTRAP_RESAMPLES", 20)
    monkeypatch.setattr(class_outside, "footprint_column", lambda table: np.where(table.area == "PFC", 20.0, np.nan))
    monkeypatch.setattr(class_outside, "plot_rate_and_lvr", lambda *arguments: None)
    monkeypatch.setattr(held_out, "GAIN_RESAMPLES", 99)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # classes.main sets it; put back after the test
    write_red_and_blue(tmp_path)
    (tmp_path / "class_chain_blue_against_red.csv").write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    sessions = list(RED_AND_BLUE)
    classes.main(sessions)
    class_outside.main(sessions)
    held_out.main(sessions)
    results.main(sessions)
    table = pd.read_csv(tmp_path / "objective1_results.csv")
    readings = pd.read_csv(tmp_path / "class_readings.csv")
    assert len(table) == 2 * 4  # two analyses in PFC, OFC, CA3 and DG
    pfc = table[(table.analysis == "two_feature") & (table.area == "PFC")].iloc[0]
    main = readings[(readings.analysis == "two_feature") & (readings.area == "PFC") & (readings.version == "main")].iloc[0]
    strict = readings[(readings.analysis == "two_feature") & (readings.area == "PFC") & (readings.version == "strict check")].iloc[0]
    assert pfc.reading_1 == main.reading_1
    assert pfc.two_valley == main.two_valley
    assert pfc.strict_reading_1 == strict.reading_1
    assert pfc.units == 90
    assert pfc.lowest_feature_reliability == 2 * 0.98 / 1.98
    assert pfc.axon_like_shares == "1.000; 1.000"
    text = (tmp_path / "objective1_results.md").read_text(encoding="utf-8")
    assert "### PFC, two features" in text
    assert f"Strict units read: {strict.reading_1}; {strict.reading_2}." in text
    differences = pd.read_csv(tmp_path / "class_differences.csv")
    rate = differences[
        (differences.analysis == "two_feature") & (differences.area == "PFC") & (differences.variable == "rate_hz")
    ].iloc[0]
    assert f"Firing rate (Hz): median {rate.median_1:.2f} in the narrowest class and {rate.median_2:.2f} in the broadest" in text
    assert 'two simulated classes 4 SD apart read "two classes" in 71% of data sets' in text  # 213 of 300 at 100 units
    assert "No later session differs from red" in text
    assert text.count("Per left-out neuron") == 4
    assert "OFC, two features, leaving out blue: no row, because the other sessions have 15 units there and two classes need 33." in text
    assert "PFC, four features, leaving out red: no row, because the other sessions have 40 units there and two classes need 87." in text
    for word in ["replicated", "verdict", "passed", "failed", "significant"]:
        assert word not in text.lower(), word


def test_a_difference_names_the_test_it_comes_from():
    """With three classes the p belongs to the test across all of them; a very small p is written as
    a bound."""
    row = {
        "bic_classes": 3.0, "rate_hz_auc": 0.6, "rate_hz_median_1": 2.0, "rate_hz_median_2": 1.0, "rate_hz_auc_low": 0.5,
        "rate_hz_auc_high": 0.7, "rate_hz_test": "Kruskal-Wallis", "rate_hz_p": 0.0004, "lvr_auc": np.nan,
        "snr_auc": np.nan,
    }
    assert results.difference_sentences(row) == [
        "Firing rate (Hz): median 2.00 in the narrowest class and 1.00 in the broadest; AUC 0.60 (95% interval 0.50 to "
        "0.70); Kruskal-Wallis across the 3 classes, p < 0.001."
    ]


def test_the_note_on_the_processing_chains(tmp_path, monkeypatch):
    """The note says whether a later session is a different chain, and names it if so."""
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    path = tmp_path / "class_chain_second_against_first.csv"
    path.write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    assert results.chain_note(["first", "second"]).startswith("No later session differs from first")
    path.write_text("probe,fact,reference,new,blocking\nPFC,sampling rate (Hz),1,2,True\n", encoding="utf-8")
    assert results.chain_note(["first", "second"]) == (
        "These sessions are a different processing chain from first: second (differences: 1)."
    )
    assert results.chain_note(["only"]) == "One session is listed, so no processing chains are compared."
