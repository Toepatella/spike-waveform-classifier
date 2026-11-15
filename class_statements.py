"""Objective 1's statements on recorded units. Every analysis that classes.py has fitted is read,
in each area's fit and in the main, strict and SNR-only versions, by the rules of class_rules.py
under the setting the calibration adopted for its number of features. All six versions are
compared with main, and the analyses with each other. The classes are those saved in the model
file of the pooled analysis or of a fold; the rule code behind a reading fits the same mixtures
again from the same seeds, and a reading whose fits choose another number of classes than the
model fails. The rules are in analysis_plan.md under "Objective 1: classes"."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import classes
from class_calibration import adopted_settings, largest_calibrated_size, planned_sizes
from class_rules import BLOCKING_CHECK_READINGS, decide, statement
from load_data import OUTPUT_DIR
from mixture import dip_test, hard_labels
from report import versions
from sessions import dataset_name, pool_from_command_line

TEST_REPEATS = 999  # simulated data sets per test
SUBSETS = 200  # stability subsets
PROCESSES = 6  # versions read at the same time
TESTED_VERSIONS = [classes.MAIN, "strict check", "SNR-only check"]  # the versions that get readings
QUARTER = 0.25  # an intermediate-width class lies at least this share of the gap from both ends
RELIABLE_FROM = 0.8  # an analysis makes no claim in an area where a feature's reliability is below this
MIN_GATED_UNITS = 10  # a session enters an area's reliability with this many main units there, as rule 14 tests it
# The calibration truths whose detection rates are printed beside the readings: column -> (truth,
# the calibration column that counts its detections)
DETECTION_COLUMNS = {
    "detect_two_at_3_sd": ("two_at_3.0", "two_classes"),
    "detect_two_at_4_sd": ("two_classes", "two_classes"),
    "detect_two_at_5_sd": ("two_at_5.0", "two_classes"),
    "detect_20_percent_third_at_3_sd": ("third_20_at_3", "more_than_two"),
}
# The columns of the three tables, named so that a table without rows still has them
STATEMENT_COLUMNS = [
    "analysis", "fit", "version", "level", "valley_limit", "units", "eligible", "reading_1", "reading_2",
    "failed_condition", "fragile_reading_1", "fragile_reading_2", "extra_classes", "bic_classes", "icl_classes",
    "two_eligible", "three_eligible", "gain_one_two", "fits_gain_one_two", "p_one_two", "drawn_one_two",
    "two_valley", "two_share", "two_overlap", "gain_two_three", "fits_gain_two_three", "p_two_three",
    "drawn_two_three", "claimed_classes", "many_valley", "many_share", "many_overlap", "subsets", "dip", "dip_p",
] + list(DETECTION_COLUMNS)
VERSION_COLUMNS = [
    "analysis", "fit", "version", "units", "eligible", "classes", "shares", "units_shared_with_main",
    "rand_index_against_main",
]
AGREEMENT_COLUMNS = ["fit", "analysis", "other_analysis", "units_shared", "classes", "other_classes", "rand_index"]


def load_reliability(sessions):
    """The feature reliability table of every listed session, one under the other. Stops the run
    if a session has none."""
    tables = []
    for session in sessions:
        path = OUTPUT_DIR / f"feature_reliability_{session}.csv"
        if not path.exists():
            raise SystemExit(f"No reliability table for {session}: run reliability.py {session} first")
        tables.append(pd.read_csv(path))
    return pd.concat(tables, ignore_index=True)


def gated_sessions(table, masks, fit, sessions):
    """The sessions that enter an area's reliability (rule 13): those with MIN_GATED_UNITS or
    more main units there. A correlation over fewer units says little, so a session with fewer
    is left out of the reliability; its units stay in the area's fit."""
    in_area = masks[classes.MAIN] & classes.in_fit(table, fit)
    gated = []
    for session in sessions:
        if (in_area & (table.session == session)).sum() >= MIN_GATED_UNITS:
            gated.append(session)
    return gated


def pooled_reliability(reliability, sessions, fit, feature):
    """The reliability of one feature in one area over several sessions together (rule 13): the
    sessions' correlations between the halves, averaged with the units they were measured on as
    weights, then corrected to a full template (2r / (1 + r)). For one session this is its own
    reliability. A session in which fewer than two units have the feature in both halves has no
    correlation and carries no weight; an empty correlation of a session with more units makes
    the result empty. Returns (the reliability, None), or (NaN, the session) for the first
    session that has no row for that feature and area. `reliability` holds the sessions' tables."""
    weighted_sum = 0.0
    units = 0
    for session in sessions:
        rows = reliability[
            (reliability.session == session) & (reliability.area == fit) & (reliability.feature == feature)
        ]
        if len(rows) != 1:
            return np.nan, session
        if rows.units.iloc[0] < 2:
            continue  # too few units measured there for a correlation: no weight
        weighted_sum += rows.units.iloc[0] * rows.halves_correlation.iloc[0]
        units += rows.units.iloc[0]
    if units == 0:
        return np.nan, None
    correlation = weighted_sum / units
    return 2 * correlation / (1 + correlation), None


def no_claim_reason(analysis, fit, units, gated, reliability, adopted):
    """Why an analysis makes no claim in an area in this pooled analysis or fold, or "" if it can
    make one.

    Two gates of analysis_plan.md. Rule 13: every feature of the analysis has a reliability of
    RELIABLE_FROM or more in that area over the sessions listed in `gated` together
    (pooled_reliability). `gated` are the sessions with enough main units there
    (gated_sessions); without any there is no reliability to show, and no claim. Rule 11: the
    fit's main units number at most twice the largest size at which the calibration has run.
    `reliability` holds the sessions' reliability tables and `adopted` the calibration's adopted
    rows.
    """
    if len(gated) == 0:
        return f"no session has {MIN_GATED_UNITS} or more main units in {fit}: no reliability"
    for feature in classes.ANALYSES[analysis]:
        value, without_row = pooled_reliability(reliability, gated, fit, feature)
        if without_row is not None:
            return f"no reliability of {feature} in {without_row}"
        if not value >= RELIABLE_FROM:  # an empty value fails too
            if len(gated) == 1:
                return f"reliability of {feature} is {value:.2f} in {gated[0]}"
            return f"reliability of {feature} is {value:.2f} over {len(gated)} sessions"
    largest = largest_calibrated_size(adopted, len(classes.ANALYSES[analysis]))
    if units > 2 * largest:
        return f"{units} units are more than twice the largest calibrated size ({largest})"
    return ""


def detection_rates(adopted, dimensions, units):
    """The calibration's detection rates for a fit of this many features and units: {column:
    rate}. Each is taken at the size nearest to the fit's among the sizes at which the calibration
    runs that truth (the smaller of two equally near). NaN while that cell has not finished its
    repeats, whatever other sizes have."""
    rates = {}
    for column, (truth, counted) in DETECTION_COLUMNS.items():
        rates[column] = np.nan
        sizes = planned_sizes(truth, dimensions)
        nearest = sizes[int(np.argmin(np.abs(np.array(sizes) - units)))]
        cell = adopted[(adopted.dimensions == dimensions) & (adopted.truth == truth) & (adopted.units == nearest)]
        if len(cell) == 1 and cell.repeats_done.iloc[0] == cell.repeats_planned.iloc[0]:
            rates[column] = float(cell[counted].iloc[0] / cell.repeats_done.iloc[0])
    return rates


def extra_class_name(means, k):
    """What class k (counted from 0 in width order) is called, from the classes' mean
    trough-to-peak (ms): "intermediate-width" if it lies at least a quarter of the gap from both
    the narrowest and the broadest class, otherwise an additional narrow-side or broad-side
    class."""
    gap = means[-1] - means[0]
    from_narrow = means[k] - means[0]
    from_broad = means[-1] - means[k]
    if from_narrow >= QUARTER * gap and from_broad >= QUARTER * gap:
        return "intermediate-width"
    if from_narrow < from_broad:
        return "additional narrow-side class"
    return "additional broad-side class"


def extra_class_names(width_ms, labels):
    """What each class other than the narrowest and the broadest is called (extra_class_name).
    Labels count from 0 in width order. Returns text such as "class 2: intermediate-width"; ""
    with fewer than three classes."""
    count = int(labels.max()) + 1
    if count < 3:
        return ""
    means = []
    for k in range(count):
        means.append(float(np.mean(width_ms[labels == k])))
    names = []
    for k in range(1, count - 1):
        names.append(f"class {k + 1}: {extra_class_name(means, k)}")
    return "; ".join(names)


def check_readings(name):
    """What the intermediate-class check says of each fit it was run on, from its table:
    {(analysis, fit): (the number of classes it checked, its reading)}. A fit's reading is
    "possibly contaminated" or "unstable" if one of its checked classes reads so (the first of
    the two that occurs), and "" otherwise. Empty if the check has not been run under that name."""
    path = OUTPUT_DIR / f"class_intermediate_{name}.csv"
    readings = {}
    if not path.exists():
        return readings
    checked = pd.read_csv(path)
    for (analysis, fit), rows in checked.groupby(["analysis", "fit"]):
        reading = ""
        for blocking in BLOCKING_CHECK_READINGS:
            if reading == "" and (rows.reading == blocking).any():
                reading = blocking
        readings[(analysis, fit)] = (int(rows.classes.iloc[0]), reading)
    return readings


def read_version(fitted_version, level, valley_limit, checked):
    """The readings of one fitted version: the numbers of class_rules.decide, the dip test on its
    units' trough-to-peak, and the statement under the setting. Beside the gain of each test by
    simulation, whose fits are its own (5 starts), stands the gain between the fits that give the
    classes (20 starts): twice their difference in log-likelihood. The test's gain is the smaller
    of the two when its own fit stops at a lower solution.

    `checked` is what the intermediate-class check says of the fit: (the number of classes it
    checked in the main version, its reading), or None if it has not been run there; a fit with
    a third class to check then reads "pending". The strict and SNR-only versions take the main
    version's reading, and are given None as the number of classes. Raises ValueError if the
    fits behind the numbers choose another number of classes than the version's saved fit, or
    if the check was made on another number of classes than the main version now claims."""
    numbers, fits = decide(
        fitted_version["points"], fitted_version["counts"], fitted_version["seed"], TEST_REPEATS, SUBSETS, None
    )
    # the rule code fits the mixtures again, from the seed that classes.py used: the same fits
    if numbers["bic_classes"] != fitted_version["chosen"]:
        raise ValueError("the reading's own fits choose another number of classes than the model file: run classes.py again")
    width_ms = fitted_version["units"].trough_to_peak_ms.to_numpy()
    row = dict(numbers)
    row["subsets"] = np.nan  # the stability subsets the shares are counted over, where any were drawn
    if not (np.isnan(numbers["two_share"]) and np.isnan(numbers["many_share"])):
        row["subsets"] = SUBSETS
    row["fits_gain_one_two"] = 2 * (fits[2]["log_likelihood"] - fits[1]["log_likelihood"])
    row["fits_gain_two_three"] = np.nan
    if not np.isnan(numbers["gain_two_three"]):  # the second test was run
        row["fits_gain_two_three"] = 2 * (fits[3]["log_likelihood"] - fits[2]["log_likelihood"])
    row["dip"], row["dip_p"] = dip_test(width_ms)
    check_reading = ""
    row["extra_classes"] = ""
    if not np.isnan(numbers["claimed_classes"]):
        check_reading = "pending"
        if checked is not None:
            classes_checked, check_reading = checked
            if classes_checked is not None and classes_checked != numbers["claimed_classes"]:
                raise ValueError("the intermediate-class check was made on another number of classes: run intermediate_check.py again")
        claimed = fitted_version["fits"][int(numbers["claimed_classes"])]  # in width order
        row["extra_classes"] = extra_class_names(width_ms, hard_labels(fitted_version["points"], claimed))
    row.update(statement(numbers, level, valley_limit, check_reading))
    return row


def mark_fragile(rows):
    """Mark each reading of the main version as fragile if the strict or SNR-only version reads
    differently although the classes that reading is about are eligible in both versions: two
    classes for the first reading, three for the second. `rows` are one fit's statement rows, the
    main version first; the marks are added to the main row. A version that was not read (too few
    units, or no claim) has no eligible classes."""
    main = rows[0]
    main["fragile_reading_1"] = False
    main["fragile_reading_2"] = False
    for row in rows[1:]:
        two_in_both = main.get("two_eligible", False) and row.get("two_eligible", False)
        if two_in_both and row["reading_1"] != main["reading_1"]:
            main["fragile_reading_1"] = True
        three_in_both = main.get("three_eligible", False) and row.get("three_eligible", False)
        if three_in_both and row["reading_2"] != main["reading_2"]:
            main["fragile_reading_2"] = True


def version_rows(analysis, fit, fitted):
    """One row per fitted version: its units, the classes chosen by BIC, their shares, and the
    adjusted Rand index of its classes against the main version's on the units in both."""
    main = fitted[classes.MAIN]
    main_labels = hard_labels(main["points"], main["fits"][main["chosen"]])
    main_by_position = dict(zip(main["positions"], main_labels))
    rows = []
    for version, version_fit in fitted.items():
        labels = hard_labels(version_fit["points"], version_fit["fits"][version_fit["chosen"]])
        shares = []
        for k in range(version_fit["chosen"]):
            shares.append(f"{np.mean(labels == k):.2f}")
        shared_main = []
        shared_own = []
        for position, label in zip(version_fit["positions"], labels):
            if position in main_by_position:
                shared_main.append(main_by_position[position])
                shared_own.append(label)
        rows.append({
            "analysis": analysis, "fit": fit, "version": version, "units": len(labels),
            "eligible": " ".join(str(count) for count in version_fit["counts"]),
            "classes": version_fit["chosen"], "shares": "; ".join(shares),
            "units_shared_with_main": len(shared_own),
            "rand_index_against_main": adjusted_rand_score(shared_main, shared_own),
        })
    return rows


def agreement_rows(fit, main_fits):
    """One row per pair of analyses fitted in one fit: the adjusted Rand index of their main
    versions' classes on the units in both. `main_fits` is {analysis: its fitted main version}."""
    rows = []
    names = list(main_fits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            first = main_fits[names[i]]
            second = main_fits[names[j]]
            first_labels = dict(zip(first["positions"], hard_labels(first["points"], first["fits"][first["chosen"]])))
            second_labels = dict(zip(second["positions"], hard_labels(second["points"], second["fits"][second["chosen"]])))
            shared = [position for position in first_labels if position in second_labels]
            rows.append({
                "fit": fit, "analysis": names[i], "other_analysis": names[j], "units_shared": len(shared),
                "classes": first["chosen"], "other_classes": second["chosen"],
                "rand_index": adjusted_rand_score(
                    [first_labels[position] for position in shared], [second_labels[position] for position in shared]
                ),
            })
    return rows


def statement_groups(sessions, table, masks, model, settings, adopted, reliability, checked):
    """Lay out the statements of every analysis that the model holds, in every area,
    without reading any yet. Nothing is fitted here: the classes are read from `model`.

    Returns (groups, to_read, version rows, agreement rows). `groups` holds, for each analysis and
    area that gets statements, the rows of its tested versions, main first. `to_read` is
    {(analysis, fit, version): (the fitted version, test level, valley limit, what the
    intermediate-class check says of the fit)} for the versions whose readings are still to be
    computed; `checked` is check_readings' result. A fit that can make no claim gets rows that
    say why.
    Stops the run if the model holds an analysis with statements while no setting is adopted for
    its number of features.
    """
    areas = classes.analysed_areas(sessions)
    fits_listed = classes.fit_names(sessions)
    scaling = model["scaling"]
    groups = []
    to_read = {}
    all_version_rows = []
    all_agreement_rows = []
    for fit in areas:
        main_fits = {}
        for analysis in classes.ANALYSES:
            if fit not in model["fits"][analysis]:
                continue  # not fitted: not yet estimable, stopped, or waiting for the calibration
            dimensions = len(classes.ANALYSES[analysis])
            if analysis in classes.STATEMENT_ANALYSES and dimensions not in settings:
                raise SystemExit(f"No setting adopted for {dimensions} features: the calibration is not complete")
            inputs = classes.version_inputs(table, masks, analysis, fit, scaling, fits_listed)
            fitted = classes.load_fitted(analysis, model["fits"][analysis][fit], inputs)
            main_fits[analysis] = fitted[classes.MAIN]
            all_version_rows = all_version_rows + version_rows(analysis, fit, fitted)
            if analysis not in classes.STATEMENT_ANALYSES:
                continue  # the width side check gets no statement
            level, valley_limit = settings[dimensions]
            main_units = len(fitted[classes.MAIN]["points"])
            gated = gated_sessions(table, masks, fit, sessions)
            reason = no_claim_reason(analysis, fit, main_units, gated, reliability, adopted)
            rows = []
            for version in TESTED_VERSIONS:
                row = {
                    "analysis": analysis, "fit": fit, "version": version, "level": level,
                    "valley_limit": valley_limit, "units": len(inputs[version]["points"]),
                }
                if reason != "":
                    row["reading_1"] = "no claim"
                    row["reading_2"] = "no claim"
                    row["failed_condition"] = reason
                elif version in fitted:
                    row["eligible"] = " ".join(str(count) for count in fitted[version]["counts"])
                    of_fit = checked.get((analysis, fit))
                    if of_fit is not None and version != classes.MAIN:
                        of_fit = (None, of_fit[1])  # the main version's reading, whatever this version claims
                    to_read[(analysis, fit, version)] = (fitted[version], level, valley_limit, of_fit)
                else:
                    row["reading_1"] = "not testable"  # too few units in this version for two classes
                    row["reading_2"] = "not testable"
                rows.append(row)
            groups.append(rows)
        all_agreement_rows = all_agreement_rows + agreement_rows(fit, main_fits)
    return groups, to_read, all_version_rows, all_agreement_rows


def write_table(rows, columns, path):
    """Write rows as a CSV table with the named columns, and return the path written. If the
    file cannot be written (it is open in another program, say), the table goes to a file beside
    it whose name ends in .unsaved.csv, so that the hours behind it are not lost."""
    table = pd.DataFrame(rows, columns=columns)
    try:
        table.to_csv(path, index=False)
    except OSError as error:
        print(f"NOT SAVED {path.name}: {error!r}", flush=True)
        path = path.with_name(path.stem + ".unsaved.csv")
        table.to_csv(path, index=False)
    return path


def main(sessions, name):
    """Write, under `name`, the statements of every analysis that classes.py has fitted for these
    sessions (the pool, or a fold's training sessions; main, strict and SNR-only versions of each
    area's fit), the comparison of all six versions with main, and the agreement between
    analyses. The versions are read PROCESSES at a time, each in a process of its own on one
    thread. A version whose reading fails is written as "error" with the reason. The run ends
    with an error, after the tables are written, if a reading failed or a table had to be
    written under another name."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    classes.refuse_frozen_name(name)
    settings, adopted = adopted_settings()
    reliability = load_reliability(sessions)
    model = classes.load_model(name)
    table = classes.load_table(sessions)
    masks = versions(table)
    groups, to_read, all_version_rows, all_agreement_rows = statement_groups(
        sessions, table, masks, model, settings, adopted, reliability, check_readings(name)
    )
    statement_rows = []
    errors = 0
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    workers = ProcessPoolExecutor(max_workers=PROCESSES)
    try:
        readings = {}
        for key, (fitted_version, level, valley_limit, of_fit) in to_read.items():
            readings[key] = workers.submit(read_version, fitted_version, level, valley_limit, of_fit)
        for rows in groups:
            for row in rows:
                key = (row["analysis"], row["fit"], row["version"])
                if key in readings and readings[key].exception() is None:  # waits until that version has been read
                    row.update(readings[key].result())
                    row.update(detection_rates(adopted, len(classes.ANALYSES[row["analysis"]]), row["units"]))
                elif key in readings:
                    errors += 1
                    row["reading_1"] = "error"
                    row["reading_2"] = "error"
                    row["failed_condition"] = repr(readings[key].exception())
                print(f"{key[0]}, {key[1]}, {key[2]}: {row['reading_1']} / {row['reading_2']}", flush=True)
            mark_fragile(rows)
            statement_rows = statement_rows + rows
    finally:
        workers.shutdown(cancel_futures=True)  # after an interrupt: drops the readings that no process has taken yet
    tables = [
        (statement_rows, STATEMENT_COLUMNS, OUTPUT_DIR / f"class_statements_{name}.csv"),
        (all_version_rows, VERSION_COLUMNS, OUTPUT_DIR / f"class_versions_{name}.csv"),
        (all_agreement_rows, AGREEMENT_COLUMNS, OUTPUT_DIR / f"class_agreement_{name}.csv"),
    ]
    unsaved = []
    for rows, columns, path in tables:
        written = write_table(rows, columns, path)
        if written != path:
            unsaved.append(written.name)
    if errors > 0:
        raise SystemExit(f"{errors} versions could not be read: see failed_condition in the statements table")
    if len(unsaved) > 0:
        raise SystemExit(f"Written under another name, because the file could not be replaced: {', '.join(unsaved)}")


if __name__ == "__main__":
    sessions = pool_from_command_line()
    main(sessions, dataset_name(sessions))
