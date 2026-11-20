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


def test_the_calibrated_sizes_around_a_fit():
    """The sizes on either side of the fit's units, or one size at a calibrated size or outside them
    (two features, two classes 4 SD apart: run at 51, 100, 217 and 450 units)."""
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


def test_the_sentence_where_bic_decides_against_a_rejecting_test():
    """Only where reading 2 is "no third component shown", the test of two against three rejects at
    the level and BIC chooses fewer than three classes."""
    reading = {"level": 0.05}
    rejecting = {"reading_2": "no third component shown", "p_two_three": 0.02, "bic_classes": 2.0}
    third = dict(rejecting, reading_2="a third component, not shown to be a class", bic_classes=3.0)
    assert results.bic_decided_text(third, reading) == ""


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
    # made-up limits: the made-up units' areas are given in their tables, not read from these
    limits = {"PFC": {"OFC": 900.0, "PFC": 2000.0}, "HPC": {"DG": 900.0, "CA3": 2000.0, "Cortex": 12500.0}}
    monkeypatch.setattr(class_outside, "load_area_limits", lambda session, probe: limits[probe])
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
    assert (
        "- PFC: 2 classes with two features and 2 with four features; 90 of the 90 units in both fits get the same "
        "class; adjusted Rand index 1.00." in text
    )
    # PFC is fitted by both analyses here, and each of its two paragraphs gives its own footprint count
    assert text.count("36 of its 36 measured footprints are axon-like.") == 2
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


def test_the_waveform_features_and_depth_in_words():
    """The fitted features come first, in the table's order; the others follow from the AUC farthest
    from 0.5 to the nearest, a feature without an AUC last, with the lowest reliability of those
    others in the area. Each part names its session and probe, the area's stretch and the areas
    the limits put on either side; a session whose broadest class has no unit is not compared."""
    features = pd.DataFrame({
        "analysis": "two_feature", "area": "CA3",
        "feature": ["trough_to_peak_ms", "half_width_ms", "peak_decay_ms", "rise_slope", "fall_slope"],
        "fitted": [True, False, True, False, False], "auc": [0.02, 0.45, 0.1, 0.8, np.nan],
        "auc_low": [0.0, 0.3, 0.05, 0.7, np.nan], "auc_high": [0.05, 0.6, 0.2, 0.9, np.nan],
    })
    depth = pd.DataFrame({
        "analysis": "two_feature", "area": "CA3", "session": ["first", "second"], "probe": "HPC",
        "area_from_um": [1650.0, np.nan], "area_to_um": [3850.0, 3500.0], "area_below": ["DG", np.nan],
        "area_above": ["Cortex", np.nan], "units_1": [30, 6], "units_2": [71, 0], "median_1": [3096.4, 2900.0],
        "median_2": [2350.0, np.nan], "auc": [0.736, np.nan], "auc_low": [0.63, np.nan], "auc_high": [0.83, np.nan],
        "low_quartile_1": [2400.0, 2800.0], "high_quartile_1": [3300.0, 3000.0], "low_quartile_2": [2100.0, np.nan],
        "high_quartile_2": [2600.0, np.nan],
    })
    # only the other features of the area count: not a fitted one (peak decay), another area or an empty value
    reliability = pd.DataFrame({
        "area": ["CA3", "CA3", "CA3", "CA3", "DG", "CA3"],
        "feature": ["half_width_ms", "rise_slope", "fall_slope", "peak_decay_ms", "rise_slope", "fall_slope"],
        "reliability": [0.95, 0.90, 0.70, 0.10, 0.20, np.nan],
    })
    outputs = {"features": features, "depth": depth, "reliability": reliability}
    assert results.feature_sentences(outputs, "two_feature", "CA3") == [
        "Waveform features the fit was made on, narrowest against broadest class (AUC with its 95% interval): "
        "trough-to-peak 0.02 (0.00 to 0.05), peak decay 0.10 (0.05 to 0.20).",
        "The other waveform features, ordered by how far their AUC is from 0.5 (the order is not tested): rise slope "
        "0.80 (0.70 to 0.90), half-width 0.45 (0.30 to 0.60), fall slope not compared (a class has no value); their "
        "lowest split-half reliability in any session: 0.70.",
    ]
    assert results.feature_sentences(outputs, "two_feature", "DG") == []
    assert results.depth_sentence(outputs, "two_feature", "CA3") == (
        "Position along the probe (µm; larger is further from the tip), narrowest against broadest class within each "
        "session and probe, beside the area's estimated stretch there: first, HPC probe, CA3 from 1650 µm (DG below) "
        "to 3850 µm (Cortex above): medians 3096 and 2350, quartiles 2400 to 3300 and 2100 to 2600 (30 and 71 units), "
        "AUC 0.74 (95% interval 0.63 to 0.83); second, HPC probe, CA3 below 3500 µm (no area named above): 6 and 0 "
        "units, not compared."
    )
    assert results.depth_sentence(outputs, "four_feature", "CA3") == ""


def test_the_agreement_in_words():
    """Units matched class by class only where both fits have the same number of classes."""
    agreement = pd.DataFrame({
        "area": ["CA3", "DG"], "analysis_1": "two_feature", "analysis_2": "four_feature", "units": [178, 116],
        "classes_1": [2, 2], "classes_2": [2, 3], "same_class_units": [160.0, np.nan], "adjusted_rand": [0.6512, 0.4],
    })
    assert results.agreement_sentences(agreement) == [
        "CA3: 2 classes with two features and 2 with four features; 160 of the 178 units in both fits get the same "
        "class; adjusted Rand index 0.65.",
        "DG: 2 classes with two features and 3 with four features; the numbers of classes differ, so the units are "
        "not matched class by class; adjusted Rand index 0.40.",
    ]
    assert results.agreement_sentences(agreement.iloc[0:0]) == ["No area has two or more classes in both analyses."]


def test_the_note_on_the_processing_chains(tmp_path, monkeypatch):
    """The note says whether a session listed after the first is a different chain, and names it
    if so."""
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    path = tmp_path / "class_chain_second_against_first.csv"
    path.write_text("probe,fact,reference,new,blocking\n", encoding="utf-8")
    assert results.chain_note(["first", "second"]) == "No session listed after first is a different processing chain from it."
    path.write_text("probe,fact,reference,new,blocking\nPFC,sampling rate (Hz),1,2,True\n", encoding="utf-8")
    assert results.chain_note(["first", "second"]) == (
        "These sessions, listed after first, are a different processing chain from it: second (differences: 1)."
    )
    assert results.chain_note(["only"]) == "One session is listed, so no processing chains are compared."
