"""Objective 1's statements on recorded units. Every analysis that has started is read, in each
area's fit and in the main, strict and SNR-only versions, by the rules of class_rules.py under the
setting the calibration adopted for its number of features. All six versions are compared with
main, and the analyses with each other. The rules are in analysis_plan.md under "Objective 1:
classes"."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import classes
from class_rules import decide, statement
from load_data import OUTPUT_DIR
from mixture import dip_test, hard_labels
from report import versions
from sessions import dataset_name, sessions_from_command_line

TEST_REPEATS = 999  # simulated data sets per test
SUBSETS = 200  # stability subsets
PROCESSES = 6  # versions read at the same time
TESTED_VERSIONS = [classes.MAIN, "strict check", "SNR-only check"]  # the versions that get readings
QUARTER = 0.25  # an intermediate-width class lies at least this share of the gap from both ends
# The calibration truths whose detection rates are printed beside the readings: column -> (truth,
# the calibration column that counts its detections)
DETECTION_COLUMNS = {
    "detect_two_at_3_sd": ("two_at_3.0", "two_classes"),
    "detect_two_at_4_sd": ("two_classes", "two_classes"),
    "detect_two_at_5_sd": ("two_at_5.0", "two_classes"),
    "detect_20_percent_third_at_3_sd": ("third_20_at_3", "more_than_two"),
}


def adopted_settings():
    """The setting the calibration adopted for each number of features, as {features: (test level,
    valley limit)}, and the calibration table's adopted rows. Stops the run if the calibration has
    not been summarised, or was run with another version of the rule code."""
    path = OUTPUT_DIR / "class_calibration.csv"
    if not path.exists():
        raise SystemExit("No calibration table: run class_calibration.py summary first")
    adopted = pd.read_csv(path)
    adopted = adopted[adopted.adopted]
    if not adopted.code_matches.all():
        raise SystemExit("The calibration was run with another version of mixture.py or class_rules.py")
    settings = {}
    for dimensions, rows in adopted.groupby("dimensions"):
        settings[int(dimensions)] = (float(rows.level.iloc[0]), float(rows.valley_limit.iloc[0]))
    return settings, adopted


def detection_rates(adopted, dimensions, units):
    """The calibration's detection rates for a fit of this many features and units, each taken at
    the calibrated size nearest to the fit's: {column: rate}, NaN where that cell has not been run
    or has not finished its repeats."""
    rates = {}
    for column, (truth, counted) in DETECTION_COLUMNS.items():
        rates[column] = np.nan
        cells = adopted[(adopted.dimensions == dimensions) & (adopted.truth == truth)]
        if len(cells) == 0:
            continue
        nearest = cells.iloc[int(np.argmin(np.abs(cells.units.to_numpy() - units)))]
        if nearest.repeats_done == nearest.repeats_planned:
            rates[column] = float(nearest[counted] / nearest.repeats_done)
    return rates


def extra_class_names(width_ms, labels):
    """What each class other than the narrowest and the broadest is called, from the classes' mean
    trough-to-peak (ms): "intermediate-width" if it lies at least a quarter of the gap from both
    ends, otherwise an additional narrow-side or broad-side class. Labels count from 0 in width
    order. Returns text such as "class 2: intermediate-width"; "" with fewer than three classes."""
    count = int(labels.max()) + 1
    if count < 3:
        return ""
    means = []
    for k in range(count):
        means.append(float(np.mean(width_ms[labels == k])))
    gap = means[-1] - means[0]
    names = []
    for k in range(1, count - 1):
        from_narrow = means[k] - means[0]
        from_broad = means[-1] - means[k]
        if from_narrow >= QUARTER * gap and from_broad >= QUARTER * gap:
            name = "intermediate-width"
        elif from_narrow < from_broad:
            name = "additional narrow-side class"
        else:
            name = "additional broad-side class"
        names.append(f"class {k + 1}: {name}")
    return "; ".join(names)


def read_version(fitted_version, level, valley_limit):
    """The readings of one fitted version: the numbers of class_rules.decide, the dip test on its
    units' trough-to-peak, and the statement under the setting. While the intermediate-class check
    has not been run, a fit with a third class to check reads "pending"."""
    numbers, fits = decide(
        fitted_version["points"], fitted_version["counts"], fitted_version["seed"], TEST_REPEATS, SUBSETS, None
    )
    width_ms = fitted_version["units"].trough_to_peak_ms.to_numpy()
    row = dict(numbers)
    row["dip"], row["dip_p"] = dip_test(width_ms)
    check_reading = ""
    row["extra_classes"] = ""
    if not np.isnan(numbers["claimed_classes"]):
        check_reading = "pending"
        claimed = fitted_version["fits"][int(numbers["claimed_classes"])]  # in width order
        row["extra_classes"] = extra_class_names(width_ms, hard_labels(fitted_version["points"], claimed))
    row.update(statement(numbers, level, valley_limit, check_reading))
    return row


def mark_fragile(rows):
    """Mark each reading of the main version as fragile if the strict or SNR-only version reads
    differently where the same number of classes is eligible. `rows` are one fit's statement rows,
    the main version first; the marks are added to the main row."""
    main = rows[0]
    main["fragile_reading_1"] = False
    main["fragile_reading_2"] = False
    for row in rows[1:]:
        if row["reading_1"] == "not testable":
            continue  # too few units in this version for two classes
        if row["reading_1"] != main["reading_1"]:
            main["fragile_reading_1"] = True
        both_tested = "not testable" not in [row["reading_2"], main["reading_2"]]
        if both_tested and row["reading_2"] != main["reading_2"]:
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


def main(sessions):
    """Write the statements of every analysis that has started (main, strict and SNR-only
    versions of each area's fit), the comparison of all six versions with main, and the agreement
    between analyses. The versions are read PROCESSES at a time, each in a process of its own on
    one thread."""
    name = dataset_name(sessions)
    settings, adopted = adopted_settings()
    table = classes.load_table(sessions)
    masks = versions(table)
    areas = classes.analysed_areas(sessions)
    fits_listed = classes.fit_names(sessions)
    scaling = classes.fit_scaling(table, masks[classes.MAIN] & table.area.isin(areas))
    all_version_rows = []
    all_agreement_rows = []
    groups = []  # for each analysis and fit with statements: the rows of its tested versions, main first
    readings = {}  # (analysis, fit, version) -> the task that reads that version
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    with ProcessPoolExecutor(max_workers=PROCESSES) as pool:
        for fit in areas:
            main_fits = {}
            for analysis in classes.ANALYSES:
                dimensions = len(classes.ANALYSES[analysis])
                inputs = classes.version_inputs(table, masks, analysis, fit, areas, scaling, fits_listed)
                fit_rows, fitted = classes.fit_versions(analysis, fit, inputs)
                if classes.MAIN not in fitted:
                    continue
                main_fits[analysis] = fitted[classes.MAIN]
                all_version_rows = all_version_rows + version_rows(analysis, fit, fitted)
                if analysis not in classes.STATEMENT_ANALYSES:
                    continue  # the width side check gets no statement
                if dimensions not in settings:
                    raise SystemExit(f"No setting adopted for {dimensions} features: the calibration is not complete")
                level, valley_limit = settings[dimensions]
                rows = []
                for version in TESTED_VERSIONS:
                    row = {
                        "analysis": analysis, "fit": fit, "version": version, "level": level,
                        "valley_limit": valley_limit,
                    }
                    if version in fitted:
                        row["eligible"] = " ".join(str(count) for count in fitted[version]["counts"])
                        readings[(analysis, fit, version)] = pool.submit(
                            read_version, fitted[version], level, valley_limit
                        )
                    else:
                        row["units"] = len(inputs[version]["points"])
                        row["reading_1"] = "not testable"
                        row["reading_2"] = "not testable"
                    rows.append(row)
                groups.append(rows)
            all_agreement_rows = all_agreement_rows + agreement_rows(fit, main_fits)
        statement_rows = []
        for rows in groups:
            for row in rows:
                key = (row["analysis"], row["fit"], row["version"])
                if key in readings:
                    row.update(readings[key].result())  # waits until that version has been read
                    dimensions = len(classes.ANALYSES[row["analysis"]])
                    row.update(detection_rates(adopted, dimensions, row["units"]))
                print(f"{key[0]}, {key[1]}, {key[2]}: {row['reading_1']} / {row['reading_2']}", flush=True)
            mark_fragile(rows)
            statement_rows = statement_rows + rows
    pd.DataFrame(statement_rows).to_csv(OUTPUT_DIR / f"class_statements_{name}.csv", index=False)
    pd.DataFrame(all_version_rows).to_csv(OUTPUT_DIR / f"class_versions_{name}.csv", index=False)
    pd.DataFrame(all_agreement_rows).to_csv(OUTPUT_DIR / f"class_agreement_{name}.csv", index=False)


if __name__ == "__main__":
    main(sessions_from_command_line())
