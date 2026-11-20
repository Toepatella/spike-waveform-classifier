"""Tests of the class fits on a made-up unit table with a narrow and a broad group."""

import json

import numpy as np
import pandas as pd
import pytest

import class_rules
import classes
import mixture
from load_data import PROJECT_DIR
from mixture import hard_labels, log_likelihood, sample_mixture
from report import versions
from tests.made_up import NARROW, InProcessWorkers, made_up_adopted, made_up_table

# The rule's number, written out here rather than imported
UNCERTAIN_BELOW = 0.9


def quick_fits(monkeypatch):
    """Fewer starts, simulated data sets and subsets: the same computations, sooner."""
    monkeypatch.setattr(classes, "TEST_REPEATS", 19)
    monkeypatch.setattr(classes, "SUBSETS", 5)
    monkeypatch.setattr(classes, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "N_INIT", 5)
    monkeypatch.setattr(class_rules, "TEST_STARTS", 1)
    monkeypatch.setattr(mixture, "TEST_STARTS", 1)


def two_group_numbers():
    """Two round classes of SD 1 in two dimensions, 6 SD apart, weights 0.4 and 0.6."""
    return {
        "weights": np.array([0.4, 0.6]),
        "means": np.array([[0.0, 0.0], [6.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2)]),
    }


def test_log_features():
    """Downward slopes are logged by their size; a zero, a wrong sign or a missing value is NaN."""
    table = pd.DataFrame({
        "trough_to_peak_ms": [0.1, 1.0, 0.0, np.nan],
        "recovery_slope": [-10.0, -1.0, 2.0, -0.1],
    })
    logs = classes.log_features(table, ["trough_to_peak_ms", "recovery_slope"])
    assert logs.trough_to_peak_ms[0] == pytest.approx(-1.0)
    assert logs.trough_to_peak_ms[1] == pytest.approx(0.0)
    assert np.isnan(logs.trough_to_peak_ms[2])
    assert np.isnan(logs.trough_to_peak_ms[3])
    assert logs.recovery_slope[0] == pytest.approx(1.0)
    assert np.isnan(logs.recovery_slope[2])  # an upward value where the feature is a downward slope


def test_scaling_gives_z_scores_on_the_units_it_comes_from():
    """On the units the scaling comes from, every feature of every analysis has mean 0 and SD 1."""
    table = made_up_table(0, 30, 45)
    scaling = classes.fit_scaling(table, table.main_analysis)
    assert list(scaling) == classes.features_used()
    for analysis in classes.ANALYSES:
        points = classes.to_points(table, analysis, scaling)
        assert points.shape == (75, len(classes.ANALYSES[analysis]))
        assert np.allclose(points.mean(axis=0), 0.0, atol=1e-9)
        assert np.allclose(points.std(axis=0), 1.0, atol=1e-9)


def test_the_scaling_is_taken_over_every_session_given():
    """The scaling is the mean and SD (divisor n) of each feature's log10 over the units given of
    every session together, a missing value left out of its feature. Without units there is
    nothing to scale by."""
    first = made_up_table(0, 30, 45)
    second = made_up_table(1, 30, 45)
    second["session"] = "second"
    second["trough_to_peak_ms"] = second["trough_to_peak_ms"] * 2
    table = pd.concat([first, second], ignore_index=True)
    table.loc[3, "peak_decay_ms"] = np.nan
    scaling = classes.fit_scaling(table, table.main_analysis)
    widths = np.log10(table["trough_to_peak_ms"].to_numpy())
    assert scaling["trough_to_peak_ms"]["mean"] == pytest.approx(widths.mean(), abs=1e-12)
    assert scaling["trough_to_peak_ms"]["sd"] == pytest.approx(widths.std(), abs=1e-12)
    decays = np.log10(table["peak_decay_ms"].to_numpy())
    assert scaling["peak_decay_ms"]["mean"] == pytest.approx(np.nanmean(decays), abs=1e-12)
    alone = classes.fit_scaling(first, first.main_analysis)
    assert abs(scaling["trough_to_peak_ms"]["mean"] - alone["trough_to_peak_ms"]["mean"]) > 0.1
    with pytest.raises(ValueError):
        classes.fit_scaling(table, table.session == "third")


def test_number_by_width():
    """Classes are put in order of their members' mean trough-to-peak, whatever order the fit
    returned them in."""
    points = sample_mixture(two_group_numbers(), 200, np.random.default_rng(1))
    width_ms = np.where(points[:, 0] < 3.0, 0.9, 0.2)  # the class around 0 is the broad one here
    numbers = classes.number_by_width(two_group_numbers(), points, width_ms)
    assert numbers["means"][0][0] == 6.0
    assert numbers["weights"][0] == 0.6
    labels = hard_labels(points, numbers)
    assert np.mean(width_ms[labels == 0]) < np.mean(width_ms[labels == 1])


def test_assign():
    """Classes count from 1 in the mixture's order; the probability is that of the class given; a
    unit between the classes is uncertain."""
    points = np.array([[0.0, 0.0], [6.0, 0.5], [3.0, 0.0]])
    assigned = classes.assign(two_group_numbers(), points)
    assert list(assigned["class"]) == [1, 2, 2]  # the point between them goes to the heavier class
    assert assigned.probability[0] > 0.99
    assert assigned.probability[2] == pytest.approx(0.6)
    assert assigned.probability[2] < UNCERTAIN_BELOW
    assert list(assigned.uncertain) == [False, False, True]


def test_a_narrow_and_a_broad_group_read_as_two_classes(monkeypatch):
    """A narrow and a broad group of 30 and 45 units: the two-feature analysis finds two classes,
    numbered narrow first; a unit without a feature is left out and counted; the strict version
    has its own eligible numbers of classes; four features need 87 units."""
    quick_fits(monkeypatch)
    table = made_up_table(1, 30, 45)
    table.loc[74, "peak_decay_ms"] = np.nan
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    entry = classes.version_input(table, masks, "two_feature", "PFC", "main", scaling, ["PFC"])
    assert entry["counts"] == [1, 2, 3, 4]  # 74 units: four classes need 69, five need 87
    assert len(entry["units"]) == 74
    assert entry["no_features"] == 1
    width_ms = entry["units"].trough_to_peak_ms.to_numpy()
    reading, rows, fits = classes.fit_and_read(entry["points"], width_ms, entry["counts"], entry["seed"], 0.05, 1.0)
    assert reading["bic_classes"] == 2
    assert reading["reading_1"] == "two classes"
    assert reading["settings_two_classes"] == 3  # 19 simulated data sets: p is 0.05 at best, so level 0.05 only
    assert reading["dip_p"] < 0.05  # two groups of trough-to-peak, far apart
    assert [row["classes"] for row in rows] == [1, 2, 3, 4]
    assert [row["chosen"] for row in rows] == [False, True, False, False]
    assert [row["chosen_by_icl"] for row in rows] == [False, True, False, False]
    assigned = classes.assign(fits[2], entry["points"])
    truth = np.where(entry["units"].unit_id < 30, 1, 2)
    assert (assigned["class"].to_numpy() == truth).mean() > 0.97
    summary = classes.class_summary("two_feature", "PFC", entry["units"], assigned, ["first"])
    assert [row["by_session"] for row in summary] == [f"first {row['units']}" for row in summary]
    assert [row["class"] for row in summary] == [1, 2]
    assert summary[0]["trough_to_peak_max_ms"] < summary[1]["trough_to_peak_min_ms"]
    assert summary[0]["units"] + summary[1]["units"] == 74
    strict = classes.version_input(table, masks, "two_feature", "PFC", "strict check", scaling, ["PFC"])
    assert strict["counts"] == [1, 2]  # 50 strict units (one lacks a feature): three classes need 51
    four = classes.version_input(table, masks, "four_feature", "PFC", "main", scaling, ["PFC"])
    assert 2 not in four["counts"]


def test_settings_that_give_two_classes():
    """A setting gives two classes if the test rejects at its level and the valley is under its
    limit; the rules' other numbers are the same under every setting."""
    numbers = {
        "two_eligible": True, "three_eligible": False, "bic_classes": 2, "icl_classes": 2, "p_one_two": 0.001,
        "two_valley": 0.5, "two_share": 1.0, "two_overlap": 1.0,
    }
    assert classes.settings_two_classes(numbers) == 5
    assert classes.settings_two_classes(dict(numbers, two_valley=0.85)) == 2  # limits 1.0 and 0.9
    assert classes.settings_two_classes(dict(numbers, two_valley=0.95)) == 1
    assert classes.settings_two_classes(dict(numbers, p_one_two=0.03)) == 3  # the three settings at level 0.05
    assert classes.settings_two_classes(dict(numbers, two_share=0.5)) == 0


def test_a_version_without_two_classes_eligible_reads_not_testable():
    """Its row names the version and its units, reads "not testable" twice and holds no number."""
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    entry = classes.version_input(table, masks, "four_feature", "PFC", "main", scaling, ["PFC"])
    row = classes.reading_row(entry, None, 0.05, 1.0, made_up_adopted())
    assert (row["reading_1"], row["reading_2"], row["failed_condition"]) == ("not testable", "not testable", "")
    assert row["units"] == 75
    assert row["two_eligible"] is False
    assert "bic_classes" not in row
    assert set(row) <= set(classes.READING_COLUMNS)


def test_every_column_of_a_reading_is_written(monkeypatch):
    """A version that was read fills every column of the readings table, and no other."""
    quick_fits(monkeypatch)
    table = made_up_table(1, 30, 45)
    masks = versions(table)
    scaling = classes.fit_scaling(table, masks["main"])
    entry = classes.version_input(table, masks, "two_feature", "PFC", "main", scaling, ["PFC"])
    width_ms = entry["units"].trough_to_peak_ms.to_numpy()
    reading, rows, fits = classes.fit_and_read(entry["points"], width_ms, entry["counts"], entry["seed"], 0.05, 1.0)
    row = classes.reading_row(entry, reading, 0.05, 1.0, made_up_adopted())
    assert set(row) == set(classes.READING_COLUMNS)
    assert row["detect_two_at_4_sd"] == pytest.approx(84 / 300)  # 75 units: the nearest planned size is 51
    assert row["calibrated_units_two"] == 51
    assert row["calibrated_units_third"] == 51
    assert np.isnan(row["detect_20_percent_third_at_4_sd"])  # that cell is not among the made-up rows


def test_the_summary_counts_each_class_by_session_in_the_order_given():
    """A class's members by session are counted over every session fitted, in the order given,
    zeros included, and so are its units under 0.40 ms, with a trough half-width under 0.2 ms and
    with Bombcell's non-somatic shape."""
    table = made_up_table(1, 30, 45)
    table.loc[:29, "session"] = "second"  # the narrow units all come from the second session
    # a narrow unit and unit 48, the one broad unit with a trough half-width under 0.2 ms
    table.loc[[0, 48], "bombcell_non_somatic"] = True
    assigned = pd.DataFrame({"class": [1] * 30 + [2] * 45, "uncertain": False})
    summary = classes.class_summary("two_feature", "PFC", table, assigned, ["first", "second"])
    assert [row["by_session"] for row in summary] == ["first 0; second 30", "first 45; second 0"]
    counts = [(row["narrow_units"], row["narrow_trough_units"], row["non_somatic_units"]) for row in summary]
    assert counts == [(30, 30, 1), (0, 1, 1)]
    assert summary[0]["trough_to_peak_min_ms"] == table.trough_to_peak_ms[:29].min()
    assert summary[0]["trough_to_peak_max_ms"] == table.trough_to_peak_ms[:29].max()
    assert list(summary[0]) == classes.summary_columns()
    summary = classes.class_summary("two_feature", "PFC", table, assigned, ["second", "first"])
    assert [row["by_session"] for row in summary] == ["second 30; first 0", "second 0; first 45"]


def test_the_seed_of_a_fit():
    """The seed follows the places of the analysis, the area and the version in their lists."""
    assert classes.fit_seed("two_feature", "PFC", "main", ["PFC", "CA3"]) == 10_100_000
    assert classes.fit_seed("four_feature", "CA3", "strict check", ["PFC", "CA3"]) == 20_210_000


def test_an_area_holds_the_units_of_the_sessions_that_analyse_it():
    """A unit is in an area only if its own session analyses that area."""
    table = pd.DataFrame({
        "session": ["first", "first", "second", "second"],
        "area": ["PFC", "OFC", "PFC", "OFC"],
        "analysed": [True, False, True, True],  # only the second session analyses OFC
    })
    assert list(classes.in_area(table, "PFC")) == [True, False, True, False]
    assert list(classes.in_area(table, "OFC")) == [False, False, False, True]


def made_up_two_sessions():
    """Two made-up sessions whose values differ, "later" and "first": every feature of "later" is
    drawn 1.6 times as large, and only "later" analyses OFC. Every fifth unit is in OFC, the next
    is an analysed unit outside the main analysis, and the next a main unit near the white-matter
    limit."""
    first = made_up_table(3, 15, 25)
    later = made_up_table(4, 15, 25)
    later["session"] = "later"
    for name in NARROW:
        later[name] = later[name] * 1.6
    table = pd.concat([later, first], ignore_index=True)
    table.loc[table.index % 5 == 0, "area"] = "OFC"
    table.loc[(table.index % 5 == 0) & (table.session == "first"), "analysed"] = False
    table.loc[table.index % 5 == 1, "main_analysis"] = False
    table.loc[table.index % 5 == 2, "near_wm_limit"] = True
    return table


def test_main_fits_every_area_of_the_sessions_given(tmp_path, monkeypatch):
    """classes.main saves the sessions it is given, in that order, and the scaling of the main units
    of their analysed areas, and scales every fit's points with it. The saved mixtures give the fits
    table's likelihoods; the readings hold both analyses in both areas and both versions."""
    quick_fits(monkeypatch)
    table = made_up_two_sessions()
    made_up_sessions = {"first": {"probes": {"PFC": ["PFC"]}}, "later": {"probes": {"PFC": ["PFC", "OFC"]}}}
    monkeypatch.setattr(classes, "SESSIONS", made_up_sessions)
    monkeypatch.setattr(classes, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(classes, "adopted_settings", lambda: ({2: (0.05, 1.0), 4: (0.05, 1.0)}, made_up_adopted()))
    monkeypatch.setattr(classes, "load_table", lambda sessions: table)
    monkeypatch.setattr(classes, "ProcessPoolExecutor", InProcessWorkers)
    monkeypatch.setattr(classes, "load_vectors", lambda sessions, units: (np.zeros((len(units), 10)), np.arange(10)))
    monkeypatch.setattr(classes, "plot_map", lambda *arguments: None)
    monkeypatch.setattr(classes, "plot_waveform_pca", lambda *arguments: None)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # classes.main sets it; put back after the test
    classes.main(["later", "first"])
    with open(tmp_path / "class_model.json", encoding="utf-8") as f:
        model = json.load(f)
    assert list(model["fits"]["two_feature"]) == ["PFC"]
    assert model["sessions"] == ["later", "first"]
    assert model["scaling"] == classes.fit_scaling(table, table.main_analysis & table.analysed)
    later_alone = classes.fit_scaling(table, table.main_analysis & table.analysed & (table.session == "later"))
    assert abs(model["scaling"]["trough_to_peak_ms"]["mean"] - later_alone["trough_to_peak_ms"]["mean"]) > 0.05
    readings = pd.read_csv(tmp_path / "class_readings.csv")
    assert len(readings) == 2 * 2 * 2
    assert list(readings.area[readings.analysis == "four_feature"].unique()) == ["PFC", "OFC"]
    assert set(readings.reading_1[readings.analysis == "four_feature"]) == {"not testable"}
    fits_table = pd.read_csv(tmp_path / "class_fits.csv")
    pfc = table[table.main_analysis & table.analysed & (table.area == "PFC")]
    points = classes.to_points(pfc, "two_feature", model["scaling"])
    saved = model["fits"]["two_feature"]["PFC"]
    for count, numbers in saved["numbers"].items():
        row = fits_table[
            (fits_table.analysis == "two_feature") & (fits_table.area == "PFC") & (fits_table.version == "main")
            & (fits_table["classes"] == int(count))
        ]
        arrays = {key: np.array(value) for key, value in numbers.items()}
        assert log_likelihood(points, arrays) == pytest.approx(row.log_likelihood.iloc[0], abs=1e-9), count
    units = pd.read_csv(tmp_path / "class_units.csv")
    assert len(units) == len(pfc)
    assert list(units.columns) == classes.UNIT_COLUMNS


def test_detection_rates():
    """Rates come from the size nearest to the fit's among those the calibration runs that truth
    at, for its number of features; a truth whose cell at that size has not been run, or has not
    finished its repeats, gives NaN, whatever its other sizes have."""
    adopted = pd.DataFrame({
        "dimensions": [2, 2, 2, 4, 2],
        "truth": ["two_classes", "two_classes", "two_at_5.0", "two_classes", "third_20_at_3"],
        "units": [51, 100, 51, 100, 51],
        "two_classes": [75, 70, 300, 10, 20],
        "more_than_two": [0, 0, 0, 0, 3],
        "repeats_done": [300, 100, 300, 100, 40],
        "repeats_planned": [300, 100, 300, 100, 100],
    })
    rates = classes.detection_rates(adopted, 2, 60)
    assert rates["detect_two_at_4_sd"] == pytest.approx(0.25)
    assert rates["detect_two_at_5_sd"] == pytest.approx(1.0)
    assert np.isnan(rates["detect_two_at_3_sd"])
    assert np.isnan(rates["detect_20_percent_third_at_3_sd"])  # 40 of its 100 repeats done
    assert classes.detection_rates(adopted, 2, 90)["detect_two_at_4_sd"] == pytest.approx(0.70)
    # at 90 units the nearest size is 100: the truth at 5 SD has finished at 51 only, so it has no rate yet
    assert np.isnan(classes.detection_rates(adopted, 2, 90)["detect_two_at_5_sd"])
    assert classes.detection_rates(adopted, 4, 90)["detect_two_at_4_sd"] == pytest.approx(0.10)


def test_write_table(tmp_path):
    """A table is written with its named columns, also without rows; if its file cannot be
    replaced it goes to a file beside it."""
    path = tmp_path / "table.csv"
    assert classes.write_table([], ["a", "b"], path) == path
    assert list(pd.read_csv(path).columns) == ["a", "b"]
    assert classes.write_table([{"a": 1, "b": 2}], ["a", "b"], path) == path
    assert pd.read_csv(path).b[0] == 2
    blocked = tmp_path / "folder.csv"
    blocked.mkdir()  # a folder of that name: the file cannot be written
    written = classes.write_table([{"a": 1, "b": 2}], ["a", "b"], blocked)
    assert written == tmp_path / "folder.unsaved.csv"
    assert pd.read_csv(written).a[0] == 1


def test_the_scripts_that_fit_run_on_one_thread():
    """A fit gives the same numbers in every process only on one thread. Each script that fits
    starts main by limiting its process to one thread, and each script that starts processes sets
    OMP_NUM_THREADS to 1 before it starts them, in the same function."""
    for script in ["classes.py", "held_out.py", "checks.py", "class_calibration.py"]:
        text = (PROJECT_DIR / script).read_text(encoding="utf-8")
        after_docstring = text.split("\ndef main(")[1].split('"""')[2]
        assert after_docstring.startswith("\n    threadpool_limits(1)"), script
    for script in ["class_calibration.py", "classes.py"]:
        text = (PROJECT_DIR / script).read_text(encoding="utf-8")
        before_the_start = text.split("ProcessPoolExecutor(max_workers=")[0].split("\ndef ")[-1]
        assert '\n    os.environ["OMP_NUM_THREADS"] = "1"' in before_the_start, script
