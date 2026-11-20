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
        "CA3, two features, leaving out second: the two-class model fitted on 101 units put 31% in class 1 (the "
        "narrower class) and put 35% of the 77 left-out units there. Per left-out unit, its log-density was 0.099 "
        "lower than the one-class model's (95% interval 0.360 lower to 0.139 higher)."
    )


def test_the_calibrated_sizes_around_a_fit():
    """The sizes on either side of the fit's units, or one size at a calibrated size or outside them
    (two features, two classes 4 SD apart: run at 51, 100, 217 and 450 units)."""
    assert results.sizes_around("two_classes", 2, 75) == [51, 100]
    assert results.sizes_around("two_classes", 2, 100) == [100]
    assert results.sizes_around("two_classes", 2, 40) == [51]
    assert results.sizes_around("two_classes", 2, 600) == [450]
    adopted = pd.DataFrame({
        "dimensions": [2, 2], "truth": ["two_classes", "two_classes"], "units": [51, 100],
        "repeats_done": [300, 150], "repeats_planned": [300, 300], "two_classes": [84, 100],
    })
    assert results.rates_text(adopted, "detect_two_at_4_sd", 2, 75) == (
        "28% of data sets at 51 units and an unknown share at 100 units"  # the cell at 100 has not finished
    )


def test_a_simulation_p_at_its_floor_says_so():
    """1 / (1 + the data sets drawn) is the smallest p a test by simulation gives."""
    assert results.simulation_p_text(0.001, 999) == "p 0.001 (none of the 999 simulated data sets reached the observed gain)"
    assert results.simulation_p_text(0.002, 999) == "p 0.002"
    assert results.simulation_p_text(0.0005, 1999) == "p < 0.001 (none of the 1999 simulated data sets reached the observed gain)"


def test_the_sentence_where_bic_decides_against_a_rejecting_test():
    """Only where reading 2 is "no third component shown", the test of two against three rejects at
    the level and BIC chooses fewer than three classes."""
    reading = {"level": 0.05}
    rejecting = {"reading_2": "no third component shown", "p_two_three": 0.02, "bic_classes": 2.0}
    assert results.bic_decided_text(rejecting, reading) == (
        "That test rejects at the 0.05 level, but BIC chooses 2 classes, and the reading follows BIC."
    )
    assert results.bic_decided_text(dict(rejecting, p_two_three=0.2), reading) == ""
    assert results.bic_decided_text(dict(rejecting, reading_2="not run"), reading) == ""
    third = dict(rejecting, reading_2="a third component, not shown to be a class", bic_classes=3.0)
    assert results.bic_decided_text(third, reading) == ""
    assert results.bic_decided_text(dict(rejecting, p_two_three=np.nan), reading) == ""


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
    # 84 and 213 of 300 at 51 and 100 units, the calibrated sizes on either side of PFC's 90 units
    assert 'two simulated classes 4 SD apart read "two classes" in 28% of data sets at 51 units and 71% at 100 units' in text
    # made-up PFC: 20 + 16 narrow units near 0.25 ms and 30 + 24 broad units near 0.70 ms
    assert "Class 1 holds 36 units (40%), 36 of them under 0.40 ms" in text
    assert "Class 2 holds 54 units (60%), 0 of them under 0.40 ms" in text
    assert "No later session differs from red" in text
    assert results.HELD_OUT_NOTE in text
    assert text.count("Per left-out unit") == 4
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
