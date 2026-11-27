"""Objective 1's classes, an exploratory analysis described in methods.md. For the sessions listed
in sessions.py, each analysis is fitted in each analysed area, on the main units and on the strict
units, and each fit is read by the rules of class_rules.py under the setting the calibration
adopted. Writes the fits, the readings, each main unit's class, a summary of the classes, the dip
test of each area's trough-to-peak, the fitted mixtures and the figures."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from class_calibration import adopted_settings, planned_sizes
from class_rules import decide, statement
from features import BOMBCELL_MAX_TROUGH_WIDTH_MS, NARROW_TTP_MS
from load_data import OUTPUT_DIR
from mixture import N_INIT, choose_class_count, dip_test, eligible_class_counts, hard_labels, responsibilities
from report import versions
from sessions import SESSIONS

# The features of each analysis
ANALYSES = {
    "two_feature": ["trough_to_peak_ms", "peak_decay_ms"],
    "four_feature": ["trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope"],
}
NEGATIVE_FEATURES = ["fall_slope", "recovery_slope"]  # downward slopes: the log is taken of their size
MAIN = "main"
STRICT = "strict check"
VERSIONS = [MAIN, STRICT]  # the versions of report.py that are fitted
# The analysis whose classes are compared in firing rate and position along the probe, and fitted
# with each session left out
COMPARED_ANALYSIS = "two_feature"
UNCERTAIN_BELOW = 0.9  # a unit is uncertain if its probability of its class is under this
TEST_REPEATS = 999  # simulated data sets per test
SUBSETS = 200  # stability subsets
PROCESSES = 6  # versions fitted at the same time
MIN_DIP_UNITS = 4  # the dip test is not valid for 3 values or fewer
CLASS_COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
# The calibration truths whose detection rates stand beside the readings: column -> (truth, the
# calibration column that counts its detections)
DETECTION_COLUMNS = {
    "detect_two_at_4_sd": ("two_classes", "two_classes"),
    "detect_20_percent_third_at_4_sd": ("third_20_at_4", "more_than_two"),
}
FIT_COLUMNS = [
    "analysis", "area", "version", "units", "no_features", "classes", "parameters", "log_likelihood", "bic", "icl",
    "smallest_class", "converged", "chosen", "chosen_by_icl",
]
READING_COLUMNS = [
    "analysis", "area", "version", "level", "valley_limit", "units", "no_features", "eligible", "reading_1",
    "reading_2", "failed_condition", "bic_classes", "icl_classes", "two_eligible", "three_eligible",
    "gain_one_two", "p_one_two", "drawn_one_two", "two_valley", "two_share", "two_overlap", "gain_two_three",
    "p_two_three", "drawn_two_three", "claimed_classes", "many_valley", "many_share", "many_overlap",
] + list(DETECTION_COLUMNS) + ["calibrated_units_two", "calibrated_units_third"]
UNIT_COLUMNS = [
    "analysis", "session", "probe", "unit_id", "phy_cluster_id", "area", "class", "probability", "uncertain",
]
DIP_COLUMNS = ["area", "units", "dip", "dip_p"]


def load_table(sessions):
    """One row per unit of the listed sessions: the unit table, the features and the firing
    statistics joined on session, probe and unit, and `analysed`: whether the unit's area is one
    that sessions.py lists as analysed on its probe in its session."""
    tables = []
    for session in sessions:
        units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
        measured = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
        measured = measured.drop(columns=["phy_cluster_id", "area"])  # already in the unit table
        fired = pd.read_csv(OUTPUT_DIR / f"firing_{session}.csv")
        table = units.merge(measured, on=["session", "probe", "unit_id"])
        table = table.merge(fired, on=["session", "probe", "unit_id"])
        analysed = []
        for probe, area in zip(table.probe, table.area):
            analysed.append(area in SESSIONS[session]["probes"].get(probe, []))
        table["analysed"] = analysed
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def analysed_areas(sessions):
    """The analysed areas of the listed sessions, in the order sessions.py lists them."""
    areas = []
    for session in sessions:
        for probe_areas in SESSIONS[session]["probes"].values():
            for area in probe_areas:
                if area not in areas:
                    areas.append(area)
    return areas


def in_area(table, area):
    """True for each unit of an area, where its own session analyses that area."""
    return table.analysed & (table.area == area)


def features_used():
    """The features of the analyses, each once, in the order they first appear."""
    names = []
    for features in ANALYSES.values():
        for name in features:
            if name not in names:
                names.append(name)
    return names


def summary_columns():
    """The columns of the class summary, named so that a table without rows still has them."""
    columns = [
        "analysis", "area", "class", "units", "share", "trough_to_peak_min_ms", "trough_to_peak_max_ms",
        "uncertain_units", "narrow_units", "narrow_trough_units", "non_somatic_units",
    ]
    for name in features_used():
        columns.append(f"median_{name}")
    return columns + ["median_rate_hz", "median_lvr", "median_snr", "by_session"]


def log_features(table, names):
    """log10 of the size of each named feature, one column per feature. A missing value, or one
    that is zero or of the wrong sign for a log, is NaN."""
    logs = pd.DataFrame(index=table.index)
    for name in names:
        values = table[name].astype(float)
        if name in NEGATIVE_FEATURES:
            values = -values
        logs[name] = np.log10(values.where(values > 0))
    return logs


def fit_scaling(table, members):
    """The mean and SD (divisor n) of each feature's log10 over the units marked in `members`, each
    feature's missing values left out: {feature: {"mean": ..., "sd": ...}}. Raises ValueError if no
    unit is marked."""
    chosen = table[members]
    if len(chosen) == 0:
        raise ValueError("no units to take the scaling from")
    logs = log_features(chosen, features_used())
    scaling = {}
    for name in logs.columns:
        scaling[name] = {"mean": float(logs[name].mean()), "sd": float(logs[name].std(ddof=0))}
    return scaling


def to_points(table, analysis, scaling):
    """The scaled points of one analysis: units x features, each feature's log10 as a z-score with
    the means and SDs given. A unit missing a feature has NaN in its row."""
    logs = log_features(table, ANALYSES[analysis])
    columns = []
    for name in ANALYSES[analysis]:
        columns.append((logs[name].to_numpy() - scaling[name]["mean"]) / scaling[name]["sd"])
    return np.column_stack(columns)


def fit_seed(analysis, area, version, areas):
    """The seed of one fit, fixed by the places of its analysis, area and version in their lists
    and far enough from every other fit's for the seeds derived from it."""
    analysis_place = list(ANALYSES).index(analysis)
    area_place = areas.index(area)
    version_place = VERSIONS.index(version)
    return 10_000_000 * (analysis_place + 1) + 100_000 * (area_place + 1) + 10_000 * version_place


def number_by_width(numbers, points, width_ms):
    """The same mixture with its classes in order of their members' mean trough-to-peak (ms),
    narrowest first. A class without members goes last."""
    labels = hard_labels(points, numbers)
    means = []
    for k in range(len(numbers["weights"])):
        members = width_ms[labels == k]
        if len(members) > 0:
            means.append(float(np.mean(members)))
        else:
            means.append(np.inf)
    order = np.argsort(means, kind="stable")
    return {
        "weights": np.asarray(numbers["weights"])[order],
        "means": np.asarray(numbers["means"])[order],
        "covariances": np.asarray(numbers["covariances"])[order],
    }


def version_input(table, masks, analysis, area, version, scaling, areas):
    """What one version of an analysis is fitted to in one area: its name, the rows and scaled
    points of its units that have every feature, the number of its units lacking a feature, its
    eligible numbers of classes and its seed."""
    points = to_points(table, analysis, scaling)
    measured = ~np.isnan(points).any(axis=1)
    members = masks[version].to_numpy() & in_area(table, area).to_numpy()
    positions = np.flatnonzero(members & measured)
    return {
        "analysis": analysis, "area": area, "version": version,
        "units": table.iloc[positions].reset_index(drop=True),
        "points": points[positions],
        "no_features": int(np.sum(members & ~measured)),
        "counts": eligible_class_counts(len(positions), points.shape[1]),
        "seed": fit_seed(analysis, area, version, areas),
    }


def fit_and_read(points, width_ms, counts, seed, level, valley_limit):
    """Fit one version and read it under a setting. Returns (reading, score rows, fits): the
    numbers of class_rules.decide with the two readings and the failed condition; one row per
    number of classes with its scores and whether BIC and ICL choose it; and the fitted mixtures
    by number of classes, their classes in width order (by `width_ms`, each unit's trough-to-peak).
    A claimed third class reads as waiting for the intermediate-class check."""
    chosen, score_rows, fits = choose_class_count(points, counts, N_INIT, seed)
    # the rule code makes the same fits again from the same seed, and adds its tests to them
    numbers = decide(points, counts, seed, TEST_REPEATS, SUBSETS, None)[0]
    reading = dict(numbers)
    reading.update(statement(numbers, level, valley_limit, "pending"))
    rows = []
    for score_row in score_rows:
        row = dict(score_row)
        row["chosen"] = row["classes"] == chosen
        row["chosen_by_icl"] = row["classes"] == numbers["icl_classes"]
        rows.append(row)
    ordered = {}
    for classes, mixture in fits.items():
        ordered[classes] = number_by_width(mixture, points, width_ms)
    return reading, rows, ordered


def fit_every_version(inputs, settings):
    """fit_and_read for every version in which two classes are eligible, PROCESSES at a time, each
    in a process of its own on one thread. Returns one result per input, None where two classes
    are not eligible."""
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    workers = ProcessPoolExecutor(max_workers=PROCESSES)
    try:
        tasks = []
        for entry in inputs:
            task = None
            if 2 in entry["counts"]:
                level, valley_limit = settings[len(ANALYSES[entry["analysis"]])]
                width_ms = entry["units"].trough_to_peak_ms.to_numpy()
                task = workers.submit(
                    fit_and_read, entry["points"], width_ms, entry["counts"], entry["seed"], level, valley_limit
                )
            tasks.append(task)
        results = []
        for task in tasks:
            if task is None:
                results.append(None)
            else:
                results.append(task.result())
    finally:
        workers.shutdown(cancel_futures=True)  # after an interrupt: drops the fits that no process has taken yet
    return results


def nearest_size(truth, dimensions, units):
    """The size nearest to `units` among those at which the calibration runs a truth with this
    number of features (the smaller of two equally near)."""
    sizes = planned_sizes(truth, dimensions)
    return sizes[int(np.argmin(np.abs(np.array(sizes) - units)))]


def detection_rates(adopted, dimensions, units):
    """The calibration's detection rates for a fit of this many features and units: {column: rate}.
    Each is taken at the size nearest to the fit's among the sizes at which the calibration runs
    that truth. NaN while that cell has not finished its repeats, whatever other sizes have."""
    rates = {}
    for column, (truth, counted) in DETECTION_COLUMNS.items():
        rates[column] = np.nan
        nearest = nearest_size(truth, dimensions, units)
        cell = adopted[(adopted.dimensions == dimensions) & (adopted.truth == truth) & (adopted.units == nearest)]
        if len(cell) == 1 and cell.repeats_done.iloc[0] == cell.repeats_planned.iloc[0]:
            rates[column] = float(cell[counted].iloc[0] / cell.repeats_done.iloc[0])
    return rates


def reading_row(entry, reading, level, valley_limit, adopted):
    """One version's row of the readings table. `reading` is None where two classes are not
    eligible: the row then says that the version is not testable, and holds no number."""
    dimensions = len(ANALYSES[entry["analysis"]])
    units = len(entry["points"])
    row = {
        "analysis": entry["analysis"], "area": entry["area"], "version": entry["version"],
        "level": level, "valley_limit": valley_limit, "units": units, "no_features": entry["no_features"],
        "eligible": " ".join(str(count) for count in entry["counts"]),
    }
    if reading is None:
        row["two_eligible"] = False
        row["three_eligible"] = False
        row.update(statement({"two_eligible": False}, level, valley_limit, "pending"))
        return row
    row.update(reading)
    row.update(detection_rates(adopted, dimensions, units))
    row["calibrated_units_two"] = nearest_size("two_classes", dimensions, units)
    row["calibrated_units_third"] = nearest_size("third_20_at_4", dimensions, units)
    return row


def assign(numbers, points):
    """Each point's class under a mixture whose classes are in width order: a table with class (1
    for the narrowest), the probability of that class, and uncertain (that probability is under
    UNCERTAIN_BELOW)."""
    probabilities = responsibilities(points, numbers)
    assigned = pd.DataFrame({
        "class": probabilities.argmax(axis=1) + 1,
        "probability": probabilities.max(axis=1),
    })
    assigned["uncertain"] = assigned.probability < UNCERTAIN_BELOW
    return assigned


def plain(numbers):
    """A mixture's weights, means and covariances as nested lists, for the model file."""
    return {
        "weights": np.asarray(numbers["weights"]).tolist(),
        "means": np.asarray(numbers["means"]).tolist(),
        "covariances": np.asarray(numbers["covariances"]).tolist(),
    }


def saved_version(entry, fits, chosen):
    """What the model file keeps of one fitted version: its units, its eligible numbers of classes,
    the number chosen by BIC, and the mixture of every eligible number of classes."""
    numbers = {}
    for classes, mixture in fits.items():
        numbers[str(classes)] = plain(mixture)
    return {"units": len(entry["points"]), "eligible": entry["counts"], "chosen": chosen, "numbers": numbers}


def session_counts(members, sessions):
    """How many of the members come from each of the sessions, in the sessions' order and with
    zeros, as one text such as "first 30; second 0"."""
    parts = []
    for session in sessions:
        parts.append(f"{session} {int((members.session == session).sum())}")
    return "; ".join(parts)


def class_summary(analysis, area, units, assigned, sessions):
    """One row per class of an area's main fit: its units and share, its members' trough-to-peak
    range, how many of them are uncertain, how many are under NARROW_TTP_MS, how many have a trough
    half-width under BOMBCELL_MAX_TROUGH_WIDTH_MS (the only units Bombcell's rule can flag) and how
    many have its non-somatic shape, the medians of each feature, of rate, LvR and SNR, and its
    members by session (session_counts over the sessions fitted)."""
    rows = []
    for label in sorted(assigned["class"].unique()):
        chosen = (assigned["class"] == label).to_numpy()
        members = units[chosen]
        row = {
            "analysis": analysis, "area": area, "class": int(label), "units": len(members),
            "share": len(members) / len(units),
            "trough_to_peak_min_ms": float(members.trough_to_peak_ms.min()),
            "trough_to_peak_max_ms": float(members.trough_to_peak_ms.max()),
            "uncertain_units": int(assigned["uncertain"][chosen].sum()),
            "narrow_units": int((members.trough_to_peak_ms < NARROW_TTP_MS).sum()),
            "narrow_trough_units": int((members.half_width_ms < BOMBCELL_MAX_TROUGH_WIDTH_MS).sum()),
            "non_somatic_units": int(members.bombcell_non_somatic.sum()),
        }
        for name in features_used():
            row[f"median_{name}"] = float(members[name].median())
        row["median_rate_hz"] = float(members.rate_hz.median())
        row["median_lvr"] = float(members.lvr.median())
        row["median_snr"] = float(members.snr.median())
        row["by_session"] = session_counts(members, sessions)
        rows.append(row)
    return rows


def dip_rows(table, masks, areas):
    """One row per analysed area: its main units with a trough-to-peak, and Hartigan's dip test of
    one peak in their trough-to-peak (ms), whatever analysis fits them. The dip and its p are
    empty where the area has fewer than MIN_DIP_UNITS such units."""
    rows = []
    for area in areas:
        members = masks[MAIN] & in_area(table, area) & table.trough_to_peak_ms.notna()
        widths = table.trough_to_peak_ms[members].to_numpy()
        row = {"area": area, "units": len(widths), "dip": np.nan, "dip_p": np.nan}
        if len(widths) >= MIN_DIP_UNITS:
            row["dip"], row["dip_p"] = dip_test(widths)
        rows.append(row)
    return rows


def write_table(rows, columns, path):
    """Write rows as a CSV table with the named columns, and return the path written. If the file
    cannot be written (it is open in another program, say), the table goes to a file beside it
    whose name ends in .unsaved.csv, so that the fits behind it are not lost."""
    table = pd.DataFrame(rows, columns=columns)
    try:
        table.to_csv(path, index=False)
    except OSError as error:
        print(f"NOT SAVED {path.name}: {error!r}", flush=True)
        path = path.with_name(path.stem + ".unsaved.csv")
        table.to_csv(path, index=False)
    return path


def load_vectors(sessions, units):
    """The stored waveform vector of each unit in `units` (rows in the same order), and the times
    (ms from the trough) of the vector's samples."""
    by_unit = {}
    times_ms = None
    for session in sessions:
        stored = np.load(OUTPUT_DIR / f"waveform_vectors_{session}.npz")
        times_ms = stored["times_ms"]
        for probe, unit_id, vector in zip(stored["probe"], stored["unit_id"], stored["vectors"]):
            by_unit[(session, str(probe), int(unit_id))] = vector
    vectors = []
    for unit in units.itertuples():
        vectors.append(by_unit[(unit.session, unit.probe, int(unit.unit_id))])
    return np.array(vectors), times_ms


def draw_class_ellipse(ax, numbers, k, first, second, scaling, names, colour):
    """Draw class k's 2 SD ellipse on the panel of features `first` against `second`, in log10
    units of the features."""
    sds = np.array([scaling[names[first]]["sd"], scaling[names[second]]["sd"]])
    centre_z = np.array([numbers["means"][k][first], numbers["means"][k][second]])
    centre = centre_z * sds + np.array([scaling[names[first]]["mean"], scaling[names[second]]["mean"]])
    covariance_z = np.array([
        [numbers["covariances"][k][first][first], numbers["covariances"][k][first][second]],
        [numbers["covariances"][k][second][first], numbers["covariances"][k][second][second]],
    ])
    covariance = covariance_z * np.outer(sds, sds)
    values, vectors = np.linalg.eigh(covariance)  # the ellipse's axes: lengths from values, directions from vectors
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    ax.add_patch(Ellipse(
        centre, width=4 * np.sqrt(values[1]), height=4 * np.sqrt(values[0]), angle=angle,
        facecolor="none", edgecolor=colour, linewidth=1.5,
    ))


def plot_map(entry, chosen, numbers, assigned, score_rows, scaling, vectors, times_ms):
    """One figure per analysis and area: trough-to-peak against each other feature with the classes
    of the main fit and their 2 SD ellipses; the trough-to-peak histogram by class with the 0.40 ms
    cut; BIC and ICL against the number of classes; and each class's mean waveform over its units'
    traces."""
    analysis = entry["analysis"]
    area = entry["area"]
    names = ANALYSES[analysis]
    units = entry["units"]
    labels = assigned["class"].to_numpy()
    logs = log_features(units, names)
    others = len(names) - 1
    columns = max(3, min(4, others))
    scatter_rows = int(np.ceil(others / columns))
    fig, axes = plt.subplots(scatter_rows + 1, columns, figsize=(4.5 * columns, 4 * (scatter_rows + 1)), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for other in range(1, len(names)):
        ax = axes[(other - 1) // columns][(other - 1) % columns]
        ax.set_visible(True)
        for label in sorted(np.unique(labels)):
            members = labels == label
            colour = CLASS_COLOURS[label - 1]
            ax.scatter(logs[names[0]][members], logs[names[other]][members], s=14, color=colour, label=f"class {label}")
            draw_class_ellipse(ax, numbers, label - 1, 0, other, scaling, names, colour)
        ax.set_xlabel(f"log10 {names[0]}")
        if names[other] in NEGATIVE_FEATURES:
            ax.set_ylabel(f"log10 size of {names[other]}")  # a downward slope: the log is taken of its size
        else:
            ax.set_ylabel(f"log10 {names[other]}")
        if other == 1:
            ax.legend(fontsize=7)
    bottom = axes[scatter_rows]
    for ax in bottom[:3]:
        ax.set_visible(True)
    bins = np.arange(0, 1.25, 0.04)
    stacked = []
    colours = []
    for label in sorted(np.unique(labels)):
        stacked.append(units.trough_to_peak_ms[labels == label])
        colours.append(CLASS_COLOURS[label - 1])
    bottom[0].hist(stacked, bins=bins, stacked=True, color=colours)
    bottom[0].axvline(NARROW_TTP_MS, color="gray", linestyle="--")
    bottom[0].set_xlabel("trough-to-peak (ms); dashed: the 0.40 ms cut")
    bottom[0].set_ylabel("units")
    counts = [row["classes"] for row in score_rows]
    bottom[1].plot(counts, [row["bic"] for row in score_rows], marker="o", label="BIC")
    bottom[1].plot(counts, [row["icl"] for row in score_rows], marker="s", label="ICL")
    bottom[1].set_xticks(counts)
    bottom[1].set_xlabel("number of classes")
    bottom[1].set_ylabel("BIC and ICL (lower is better)")
    bottom[1].legend(fontsize=7)
    for label in sorted(np.unique(labels)):
        members = labels == label
        colour = CLASS_COLOURS[label - 1]
        for vector in vectors[members]:
            bottom[2].plot(times_ms, vector, color=colour, linewidth=0.3, alpha=0.3)
        bottom[2].plot(times_ms, vectors[members].mean(axis=0), color=colour, linewidth=2.2)
    bottom[2].set_xlabel("time from the trough (ms)")
    bottom[2].set_ylabel("scaled trace")
    fig.suptitle(
        f"{analysis}, {area}: {len(units)} main units, number of classes by BIC: {chosen} "
        f"(eligible: {entry['counts']})"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"class_map_{analysis}_{area}.png", dpi=110)
    plt.close(fig)


def plot_waveform_pca(units, vectors, class_labels):
    """The first two principal components of the main units' waveform vectors, coloured by area, by
    session and by class. `class_labels` names each unit's area and its class in the two-feature
    fit of that area: the class numbers of two areas are not the same classes. A unit without a
    vector (its trough was not found) is left out. A picture only: no fit uses these components."""
    stored = ~np.isnan(vectors).any(axis=1)
    units = units[stored]
    vectors = vectors[stored]
    class_labels = class_labels[stored]
    # the full decomposition: scikit-learn's default switches to a randomized one above 500 units
    components = PCA(n_components=2, svd_solver="full").fit_transform(vectors - vectors.mean(axis=0))
    groupings = [
        ("area", units.area.to_numpy()), ("session", units.session.to_numpy()),
        ("class in the two-feature fit of the unit's own area", class_labels),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (title, groups) in zip(axes, groupings):
        for group in sorted(pd.unique(groups)):
            chosen = groups == group
            ax.scatter(components[chosen, 0], components[chosen, 1], s=12, label=f"{group} ({int(chosen.sum())})")
        ax.set_title(f"by {title}")
        ax.set_xlabel("waveform component 1")
        ax.set_ylabel("waveform component 2")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "waveform_pca.png", dpi=110)
    plt.close(fig)


def pca_labels(main_units, unit_table):
    """What each main unit is called in the waveform figure: its area and its class in the
    two-feature fit of that area, or "not fitted"."""
    two_feature = unit_table[unit_table.analysis == "two_feature"]
    keyed = main_units.merge(two_feature[["session", "probe", "unit_id", "class"]], on=["session", "probe", "unit_id"], how="left")
    labels = []
    for area, class_number in zip(keyed.area, keyed["class"]):
        if pd.isna(class_number):
            labels.append(f"{area}, not fitted")
        else:
            labels.append(f"{area} class {int(class_number)}")
    return np.array(labels)


def main(sessions):
    """Fit and read both analyses in every analysed area of the listed sessions, on the main and
    the strict units, with the scaling taken over the main units of those areas, and take the dip
    test of each area's trough-to-peak. Writes the tables and the model file first and the figures
    after them. Stops, after the figures, if a table had to be written under another name."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    settings, adopted = adopted_settings()
    table = load_table(sessions)
    masks = versions(table)
    areas = analysed_areas(sessions)
    scaling = fit_scaling(table, masks[MAIN] & table.analysed)
    inputs = []
    for analysis in ANALYSES:
        for area in areas:
            for version in VERSIONS:
                inputs.append(version_input(table, masks, analysis, area, version, scaling, areas))
    results = fit_every_version(inputs, settings)
    fit_rows = []
    reading_rows = []
    unit_tables = []
    summary_rows = []
    maps = []
    model = {"sessions": sessions, "scaling": scaling, "fits": {}}
    for analysis in ANALYSES:
        model["fits"][analysis] = {}
    for entry, result in zip(inputs, results):
        analysis = entry["analysis"]
        area = entry["area"]
        version = entry["version"]
        level, valley_limit = settings[len(ANALYSES[analysis])]
        if result is None:
            reading_rows.append(reading_row(entry, None, level, valley_limit, adopted))
            continue
        reading, score_rows, fits = result
        reading_rows.append(reading_row(entry, reading, level, valley_limit, adopted))
        for score_row in score_rows:
            row = {
                "analysis": analysis, "area": area, "version": version, "units": len(entry["points"]),
                "no_features": entry["no_features"],
            }
            row.update(score_row)
            fit_rows.append(row)
        chosen = reading["bic_classes"]
        saved = saved_version(entry, fits, chosen)
        if version == STRICT:
            if area in model["fits"][analysis]:
                model["fits"][analysis][area]["other_versions"][STRICT] = saved
            continue
        model["fits"][analysis][area] = {"features": ANALYSES[analysis], **saved, "other_versions": {}}
        assigned = assign(fits[chosen], entry["points"])
        identity = entry["units"][["session", "probe", "unit_id", "phy_cluster_id", "area"]].copy()
        identity.insert(0, "analysis", analysis)
        unit_tables.append(pd.concat([identity, assigned], axis=1))
        summary_rows = summary_rows + class_summary(analysis, area, entry["units"], assigned, sessions)
        maps.append((entry, chosen, fits[chosen], assigned, score_rows))
    unit_table = pd.DataFrame(columns=UNIT_COLUMNS)
    if len(unit_tables) > 0:
        unit_table = pd.concat(unit_tables, ignore_index=True)
    written = [
        (write_table(fit_rows, FIT_COLUMNS, OUTPUT_DIR / "class_fits.csv"), "class_fits.csv"),
        (write_table(reading_rows, READING_COLUMNS, OUTPUT_DIR / "class_readings.csv"), "class_readings.csv"),
        (write_table(unit_table, UNIT_COLUMNS, OUTPUT_DIR / "class_units.csv"), "class_units.csv"),
        (write_table(summary_rows, summary_columns(), OUTPUT_DIR / "class_summary.csv"), "class_summary.csv"),
        (write_table(dip_rows(table, masks, areas), DIP_COLUMNS, OUTPUT_DIR / "class_dip.csv"), "class_dip.csv"),
    ]
    with open(OUTPUT_DIR / "class_model.json", "w", encoding="utf-8") as f:
        json.dump(model, f, indent=1)
    for entry, chosen, numbers, assigned, score_rows in maps:
        vectors, times_ms = load_vectors(sessions, entry["units"])
        plot_map(entry, chosen, numbers, assigned, score_rows, scaling, vectors, times_ms)
    main_units = table[masks[MAIN] & table.analysed].reset_index(drop=True)
    vectors, times_ms = load_vectors(sessions, main_units)
    plot_waveform_pca(main_units, vectors, pca_labels(main_units, unit_table))
    shown = pd.DataFrame(reading_rows, columns=READING_COLUMNS)
    pd.set_option("display.width", 200)
    print(shown[["analysis", "area", "version", "units", "bic_classes", "reading_1", "reading_2"]].to_string(index=False))
    unsaved = []
    for path, name in written:
        if path.name != name:
            unsaved.append(path.name)
    if len(unsaved) > 0:
        raise SystemExit(f"Written under another name, because the file could not be replaced: {', '.join(unsaved)}")


if __name__ == "__main__":
    main(list(SESSIONS))
