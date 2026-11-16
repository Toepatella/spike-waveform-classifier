"""Objective 1's fits: the analyses and their features, the scaling, the fit of every analysis,
area and version, each unit's class, the saved model and the figures. The rules are in
analysis_plan.md under "Objective 1: classes"."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy import stats
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from chain_check import chain_table_path
from class_calibration import adopted_settings
from features import NARROW_TTP_MS
from load_data import OUTPUT_DIR, PROJECT_DIR
from mixture import (
    N_INIT, choose_class_count, class_distances, dip_test, eligible_class_counts, fit_mixture, hard_labels,
    lowest_score, responsibilities,
)
from report import versions
from sessions import SESSIONS, dataset_name, pool_from_command_line, pool_sessions

# The features of each analysis (rule 2). "width" is the side check: it gets no statement.
ANALYSES = {
    "two_feature": ["trough_to_peak_ms", "peak_decay_ms"],
    "four_feature": ["trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope"],
    "nine_feature": [
        "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope", "peak_decay_ms",
        "falling_phase_ms", "rising_phase_ms", "fall_slope", "rise_slope",
    ],
    "width": ["trough_to_peak_ms"],
}
STATEMENT_ANALYSES = ["two_feature", "four_feature", "nine_feature"]
NEGATIVE_FEATURES = ["fall_slope", "recovery_slope"]  # downward slopes: the log is taken of their size
ALL_AREAS = "all_areas"  # the descriptive fit of every analysed area together
MAIN = "main"
OWN_ELIGIBILITY = ["strict check", "SNR-only check"]  # versions that decide their own eligible class counts
MAX_COLUMNS = 5  # probability_1 .. _5 and distance_1 .. _5 in the unit table
UNCERTAIN_BELOW = 0.9  # a unit is uncertain if its probability of its class is under this
UNMATCHED_SHARE = 0.95  # the unmatched threshold lets this share of the model's own units through
FOLDS = 10
MAX_MISSING_SHARE = 0.05  # stop if more than this share of an area's main units lack a feature
CLASS_COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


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


def fit_names(sessions):
    """The fits: one per analysed area, then all areas together."""
    return analysed_areas(sessions) + [ALL_AREAS]


def in_fit(table, fit):
    """True for each unit in the area of a fit (any area for the all-areas fit), where its own
    session analyses that area. An area that only some sessions analyse is fitted to those
    sessions' units."""
    if fit == ALL_AREAS:
        return table.analysed
    return table.analysed & (table.area == fit)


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
    """The mean and SD (divisor n) of each feature's log10 over the units marked in `members`,
    each feature's missing values left out: {feature: {"mean": ..., "sd": ...}}. Rule 3 takes
    them over the main units of the analysed areas of the sessions fitted together. Raises
    ValueError if no unit is marked."""
    chosen = table[members]
    if len(chosen) == 0:
        raise ValueError("no units to take the scaling from")
    logs = log_features(chosen, ANALYSES["nine_feature"])
    scaling = {}
    for name in logs.columns:
        scaling[name] = {"mean": float(logs[name].mean()), "sd": float(logs[name].std(ddof=0))}
    return scaling


def waits_for_calibration(analysis, settings):
    """Whether an analysis is not fitted yet because it gets statements and the calibration has
    adopted no setting for its number of features (rule 11). `settings` is {features: the adopted
    setting}. The width side check gets no statement and never waits."""
    return analysis in STATEMENT_ANALYSES and len(ANALYSES[analysis]) not in settings


def require_same_chain(sessions):
    """Stop the run unless every session given is in the pool and, other than the first session of
    the pool, has a chain table against that first session (chain_check.py) with no difference
    that makes it a different chain (rule 14). Sessions that leave out some of the pool, as a
    fold's training sessions do, are checked the same way."""
    pool = pool_sessions()
    first = pool[0]
    for session in sessions:
        if session not in pool:
            raise SystemExit(f"{session} is not in the pool: it is marked as a different chain or unknown")
        if session == first:
            continue
        path = chain_table_path(session, first)
        if not path.exists():
            raise SystemExit(f"{session} has no chain table against {first}: run chain_check.py on the pool first")
        if pd.read_csv(path).blocking.any():
            raise SystemExit(f'{session} is a different chain: mark it in sessions.py with "different_chain": True')


def refuse_frozen_name(name):
    """Stop the run before anything is written under the name of an analysis frozen in models/:
    its outputs are records and are not written again."""
    if (PROJECT_DIR / "models" / f"class_model_{name}.json").exists():
        raise SystemExit(f"{name} is frozen in models/: its outputs are not written again")


def to_points(table, analysis, scaling):
    """The scaled points of one analysis: units x features, each feature's log10 as a z-score with
    the saved means and SDs. A unit missing a feature has NaN in its row."""
    logs = log_features(table, ANALYSES[analysis])
    columns = []
    for name in ANALYSES[analysis]:
        columns.append((logs[name].to_numpy() - scaling[name]["mean"]) / scaling[name]["sd"])
    return np.column_stack(columns)


def fit_seed(analysis, fit, version, fits_listed, versions_listed):
    """The seed of one fit, fixed by the places of its analysis, fit and version in their lists and
    far enough from every other fit's for the seeds derived from it."""
    analysis_place = list(ANALYSES).index(analysis)
    fit_place = fits_listed.index(fit)
    version_place = versions_listed.index(version)
    return 10_000_000 * (analysis_place + 1) + 100_000 * (fit_place + 1) + 10_000 * version_place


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


def nearest_distances(points, numbers):
    """Each point's distance to its nearest class."""
    return class_distances(points, numbers).min(axis=1)


def threshold_rank(units):
    """Which of the sorted distances is the unmatched threshold: the smallest whole number at or
    above UNMATCHED_SHARE x (units + 1). None when that is more than the units there are."""
    rank = int(np.ceil(UNMATCHED_SHARE * (units + 1)))
    if rank > units:
        return None
    return rank


def unmatched_threshold(points, numbers, seed):
    """The distance beyond which a unit is unmatched: the k-th smallest of the model's own units'
    distances to their nearest class, each unit scored by a mixture fitted without its fold (10
    folds, the model's number of classes). Returns a dict: threshold, units, rank (k), the same
    rank's distance scored in-sample, for comparison, and the seed. The folds are every tenth
    unit of a seeded shuffle, and fold f is fitted with the seed + 1 + f. The thresholds are None
    with too few units for the rank."""
    units = len(points)
    rank = threshold_rank(units)
    result = {"threshold": None, "units": units, "rank": rank, "in_sample_threshold": None, "seed": seed}
    if rank is None:
        return result
    classes = len(numbers["weights"])
    order = np.random.default_rng(seed).permutation(units)
    scores = np.zeros(units)
    for fold in range(FOLDS):
        held_out = order[fold::FOLDS]
        kept = np.setdiff1d(order, held_out)
        fold_fit = fit_mixture(points[kept], classes, N_INIT, seed + 1 + fold)
        scores[held_out] = nearest_distances(points[held_out], fold_fit)
    result["threshold"] = float(np.sort(scores)[rank - 1])
    result["in_sample_threshold"] = float(np.sort(nearest_distances(points, numbers))[rank - 1])
    return result


def assign(numbers, points, threshold):
    """Each point's class under a mixture whose classes are in width order: a table with class
    (1 for the narrowest), probability_1 .. and distance_1 .. for each class, uncertain (its
    probability of its class is under UNCERTAIN_BELOW) and unmatched (its distance to the nearest
    class is above the threshold; False when there is no threshold)."""
    probabilities = responsibilities(points, numbers)
    distances = class_distances(points, numbers)
    assigned = pd.DataFrame({"class": probabilities.argmax(axis=1) + 1})
    for k in range(MAX_COLUMNS):
        if k < probabilities.shape[1]:
            assigned[f"probability_{k + 1}"] = probabilities[:, k]
            assigned[f"distance_{k + 1}"] = distances[:, k]
        else:
            assigned[f"probability_{k + 1}"] = np.nan
            assigned[f"distance_{k + 1}"] = np.nan
    assigned["uncertain"] = probabilities.max(axis=1) < UNCERTAIN_BELOW
    if threshold is None:
        assigned["unmatched"] = False
    else:
        assigned["unmatched"] = distances.min(axis=1) > threshold
    return assigned


def plain(numbers):
    """A mixture's weights, means and covariances as nested lists, for the model file."""
    return {
        "weights": np.asarray(numbers["weights"]).tolist(),
        "means": np.asarray(numbers["means"]).tolist(),
        "covariances": np.asarray(numbers["covariances"]).tolist(),
    }


def from_plain(saved):
    """The arrays of a mixture read back from the model file."""
    return {
        "weights": np.array(saved["weights"]),
        "means": np.array(saved["means"]),
        "covariances": np.array(saved["covariances"]),
    }


def saved_version(version_fit):
    """What the model file keeps of one fitted version: its units, its eligible numbers of
    classes, the number chosen by BIC, and the mixture of every eligible number of classes."""
    numbers = {}
    for class_count, class_numbers in version_fit["fits"].items():
        numbers[str(class_count)] = plain(class_numbers)
    return {
        "units": len(version_fit["points"]), "eligible": version_fit["counts"],
        "chosen": version_fit["chosen"], "numbers": numbers,
    }


def saved_fit(analysis, fitted, unmatched):
    """The model file's entry for one analysis in one fit: the analysis's features; the main
    version's units, eligible numbers of classes, chosen number and mixtures; its unmatched
    threshold; and the same four things of every other fitted version."""
    saved = {"features": ANALYSES[analysis]}
    saved.update(saved_version(fitted[MAIN]))
    saved["unmatched"] = unmatched
    saved["other_versions"] = {}
    for version, version_fit in fitted.items():
        if version != MAIN:
            saved["other_versions"][version] = saved_version(version_fit)
    return saved


def load_model(name):
    """The model file that classes.py wrote under `name`. Stops the run if there is none."""
    path = OUTPUT_DIR / f"class_model_{name}.json"
    if not path.exists():
        raise SystemExit(f"outputs/{path.name} is missing: run classes.py first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_fitted(analysis, saved, inputs):
    """The fitted versions of one analysis in one fit, read back from the model file: {version:
    its inputs with the chosen class count and the fitted mixtures}, as fit_versions returns them.
    `saved` is the model's entry for that analysis and fit, and `inputs` what version_inputs
    gives now. Stops the run if the model was fitted to other features than the analysis has
    now, or to another number of units in a version than the tables hold now. (checks.py
    compares every saved mixture with the units themselves.)"""
    if saved["features"] != ANALYSES[analysis]:
        raise SystemExit(f"The model file was fitted to other features of {analysis} than it has now: run classes.py again")
    saved_versions = {MAIN: saved}
    saved_versions.update(saved["other_versions"])
    fitted = {}
    for version, entry in saved_versions.items():
        if entry["units"] != len(inputs[version]["points"]):
            raise SystemExit("The model file was fitted to other units than the tables hold now: run classes.py again")
        fitted[version] = dict(inputs[version])
        fitted[version]["chosen"] = entry["chosen"]
        fitted[version]["fits"] = {}
        for class_count, class_numbers in entry["numbers"].items():
            fitted[version]["fits"][int(class_count)] = from_plain(class_numbers)
    return fitted


def version_counts(points_by_version, dimensions):
    """The eligible class counts of each version of one fit (rule 5): decided on the main version
    and reused for the three "main without" versions; the strict and SNR-only versions decide
    their own."""
    main_counts = eligible_class_counts(len(points_by_version[MAIN]), dimensions)
    counts = {}
    for version, points in points_by_version.items():
        if version in OWN_ELIGIBILITY:
            counts[version] = eligible_class_counts(len(points), dimensions)
        else:
            counts[version] = main_counts
    return counts


def version_inputs(table, masks, analysis, fit, scaling, fits_listed):
    """What each version of one analysis in one fit is fitted to: {version: a dict} with the
    table positions of its units that have every feature, their table rows and points, the number
    of its units lacking a feature, its eligible class counts (rule 5) and its seed."""
    points_all = to_points(table, analysis, scaling)
    measured = ~np.isnan(points_all).any(axis=1)
    area_members = in_fit(table, fit).to_numpy()
    versions_listed = list(masks)  # the six reporting versions, in report.py's order
    points_by_version = {}
    inputs = {}
    for version in versions_listed:
        members = masks[version].to_numpy() & area_members
        positions = np.flatnonzero(members & measured)
        points_by_version[version] = points_all[positions]
        inputs[version] = {
            "positions": positions,
            "units": table.iloc[positions].reset_index(drop=True),
            "points": points_all[positions],
            "no_features": int(np.sum(members & ~measured)),
            "seed": fit_seed(analysis, fit, version, fits_listed, versions_listed),
        }
    counts = version_counts(points_by_version, points_all.shape[1])
    for version in versions_listed:
        inputs[version]["counts"] = counts[version]
    return inputs


def has_started(inputs, version):
    """Whether a version of an analysis is fitted in a fit: two classes must be eligible in the
    main version and in the version itself."""
    return 2 in inputs[MAIN]["counts"] and 2 in inputs[version]["counts"]


def too_many_lack_a_feature(inputs):
    """Whether an analysis stops in a fit (rule 1): more than MAX_MISSING_SHARE of the fit's main
    units lack one of its features."""
    main_units = len(inputs[MAIN]["points"]) + inputs[MAIN]["no_features"]
    return main_units > 0 and inputs[MAIN]["no_features"] / main_units > MAX_MISSING_SHARE


def fit_versions(analysis, fit, inputs, waiting):
    """Fit every version of one analysis in one fit that has enough units.

    Returns (rows, fitted): one row per version and class count for the fits table, and for each
    fitted version its inputs with the chosen class count and the fitted mixtures, their classes
    in width order. A version that is not fitted gets a single row whose status says why, the
    first of these that holds: "stopped: units lack a feature" (more than 5% of the fit's main
    units, rule 1), "not yet estimable" (two classes are not eligible, rule 5; or a "main
    without" version, which takes the main version's eligible numbers, is left with fewer units
    than the largest of them), or "waiting: no calibration setting" (`waiting` is True: the
    calibration has adopted no setting for the analysis's number of features, rule 11).
    """
    rows = []
    fitted = {}
    for version, version_input in inputs.items():
        base = {
            "analysis": analysis, "fit": fit, "version": version, "units": len(version_input["points"]),
            "no_features": version_input["no_features"],
        }
        status = "fitted"
        if too_many_lack_a_feature(inputs):
            status = "stopped: units lack a feature"
        elif not has_started(inputs, version) or len(version_input["points"]) < max(version_input["counts"]):
            status = "not yet estimable"
        elif waiting:
            status = "waiting: no calibration setting"
        if status != "fitted":
            row = dict(base)
            row["status"] = status
            rows.append(row)
            continue
        points = version_input["points"]
        width_ms = version_input["units"].trough_to_peak_ms.to_numpy()
        dip, dip_p = dip_test(width_ms)
        chosen, fit_rows, fits = choose_class_count(points, version_input["counts"], N_INIT, version_input["seed"])
        chosen_by_icl = lowest_score(fit_rows, "icl")
        for fit_row in fit_rows:
            row = dict(base)
            row["status"] = "fitted"
            row.update(fit_row)
            row["chosen"] = fit_row["classes"] == chosen
            row["chosen_by_icl"] = fit_row["classes"] == chosen_by_icl
            row["dip"] = dip  # Hartigan's dip test on the version's trough-to-peak (ms)
            row["dip_p"] = dip_p
            rows.append(row)
        ordered = {}
        for classes, numbers in fits.items():
            ordered[classes] = number_by_width(numbers, points, width_ms)
        fitted[version] = dict(version_input)
        fitted[version]["chosen"] = chosen
        fitted[version]["fits"] = ordered
    return rows, fitted


def session_counts(members, sessions):
    """How many of the members come from each of the sessions, in the sessions' order and with
    zeros, as one text such as "first 30; second 0"."""
    parts = []
    for session in sessions:
        parts.append(f"{session} {int((members.session == session).sum())}")
    return "; ".join(parts)


def class_summary(analysis, fit, units, assigned, sessions):
    """One row per class of a fit's main version: its units and share with an exact 95% interval,
    its members' trough-to-peak range and each feature's median, the medians of rate and LvR, and
    its members by area and by session (session_counts over the sessions fitted)."""
    rows = []
    for label in sorted(assigned["class"].unique()):
        members = units[(assigned["class"] == label).to_numpy()]
        interval = stats.binomtest(len(members), len(units)).proportion_ci(method="exact")
        row = {
            "analysis": analysis, "fit": fit, "class": int(label), "units": len(members),
            "share": len(members) / len(units), "share_low": float(interval.low), "share_high": float(interval.high),
            "trough_to_peak_min_ms": float(members.trough_to_peak_ms.min()),
            "trough_to_peak_max_ms": float(members.trough_to_peak_ms.max()),
            "uncertain_units": int(assigned["uncertain"][(assigned["class"] == label).to_numpy()].sum()),
        }
        for name in ANALYSES["nine_feature"]:
            row[f"median_{name}"] = float(members[name].median())
        row["median_rate_hz"] = float(members.rate_hz.median())
        row["median_lvr"] = float(members.lvr.median())
        row["by_area"] = "; ".join(f"{area} {count}" for area, count in members.area.value_counts().items())
        row["by_session"] = session_counts(members, sessions)
        rows.append(row)
    return rows


def width_boundaries(numbers, scaling):
    """For the width side check: the trough-to-peak (ms) at which the most probable class changes,
    scanned from the narrowest class's centre to the broadest's on a fine grid of log10 ms."""
    centres = np.asarray(numbers["means"])[:, 0]
    grid = np.linspace(centres.min(), centres.max(), 2001).reshape(-1, 1)
    labels = hard_labels(grid, numbers)
    boundaries = []
    for i in range(1, len(grid)):
        if labels[i] != labels[i - 1]:
            log_ms = (grid[i, 0] + grid[i - 1, 0]) / 2 * scaling["trough_to_peak_ms"]["sd"]
            boundaries.append(float(10 ** (log_ms + scaling["trough_to_peak_ms"]["mean"])))
    return boundaries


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


def plot_map(name, analysis, fit, main, assigned, fit_rows, scaling, vectors, times_ms, boundaries):
    """One figure per analysis and fit: trough-to-peak against each other feature with the classes
    and their 2 SD ellipses; the trough-to-peak histogram by class with the 0.40 ms cut and,
    beside it, the boundaries that the width side check fitted in the same fit (`boundaries`, in
    ms; none if it chose one class); BIC and ICL against the number of classes; and each class's
    mean waveform over its units' traces."""
    names = ANALYSES[analysis]
    units = main["units"]
    numbers = main["fits"][main["chosen"]]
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
            chosen = labels == label
            colour = CLASS_COLOURS[label - 1]
            ax.scatter(logs[names[0]][chosen], logs[names[other]][chosen], s=14, color=colour, label=f"class {label}")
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
    label = "trough-to-peak (ms); dashed: the 0.40 ms cut"
    if len(boundaries) > 0:
        for boundary in boundaries:
            bottom[0].axvline(boundary, color="black", linestyle=":")
        fitted_at = " and ".join(f"{boundary:.3f}" for boundary in boundaries)
        label = label + f";\ndotted: fitted on trough-to-peak alone ({fitted_at} ms)"
    bottom[0].set_xlabel(label)
    bottom[0].set_ylabel("units")
    main_rows = [row for row in fit_rows if row["version"] == MAIN and row["status"] == "fitted"]
    counts = [row["classes"] for row in main_rows]
    bottom[1].plot(counts, [row["bic"] for row in main_rows], marker="o", label="BIC")
    bottom[1].plot(counts, [row["icl"] for row in main_rows], marker="s", label="ICL")
    bottom[1].set_xticks(counts)
    bottom[1].set_xlabel("number of classes")
    bottom[1].set_ylabel("BIC and ICL (lower is better)")
    bottom[1].legend(fontsize=7)
    for label in sorted(np.unique(labels)):
        chosen = labels == label
        colour = CLASS_COLOURS[label - 1]
        for vector in vectors[chosen]:
            bottom[2].plot(times_ms, vector, color=colour, linewidth=0.3, alpha=0.3)
        bottom[2].plot(times_ms, vectors[chosen].mean(axis=0), color=colour, linewidth=2.2)
    bottom[2].set_xlabel("time from the trough (ms)")
    bottom[2].set_ylabel("scaled trace")
    fig.suptitle(
        f"{analysis}, {fit}: {len(units)} main units, number of classes by BIC: {main['chosen']} "
        f"(eligible: {main['counts']})"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"class_map_{name}_{analysis}_{fit}.png", dpi=110)
    plt.close(fig)


def plot_waveform_pca(name, units, vectors, class_labels):
    """The first two principal components of the main units' waveform vectors, coloured by area,
    by session and by class. `class_labels` names each unit's area and its class in the
    two-feature fit of that area: the class numbers of two areas are not the same classes. A unit
    without a vector (its trough was not found) is left out. A picture only: no fit uses these
    components."""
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
    fig.savefig(OUTPUT_DIR / f"waveform_pca_{name}.png", dpi=110)
    plt.close(fig)


def print_fits(fits_table):
    """Print the classes chosen in the main version, and the fits that were not made, by reason."""
    main_rows = fits_table[fits_table.version == MAIN]
    fitted = main_rows[main_rows.status == "fitted"]
    chosen = fitted[fitted.chosen == True]  # noqa: E712 (the column also holds empty cells)
    chosen = chosen.astype({"classes": int, "smallest_class": int})  # whole numbers, read as decimals beside empty cells
    print("Classes chosen by BIC, main version:")
    print(chosen[["analysis", "fit", "units", "classes", "smallest_class"]].to_string(index=False))
    reasons = {
        "not yet estimable": "Not yet estimable (two classes need 3 units per parameter):",
        "stopped: units lack a feature": "Stopped (more than 5% of the main units lack a feature):",
        "waiting: no calibration setting": "Waiting (the calibration has adopted no setting for the number of features):",
    }
    for status, heading in reasons.items():
        rows = main_rows[main_rows.status == status]
        if len(rows) > 0:
            print(heading)
            print(rows[["analysis", "fit", "units", "no_features"]].to_string(index=False))
    all_fitted = fits_table[fits_table.status == "fitted"]
    unfinished = all_fitted[all_fitted.converged == False]  # noqa: E712
    if len(unfinished) > 0:
        print("Fits that did not converge in the iterations allowed:")
        print(unfinished[["analysis", "fit", "version", "classes"]].to_string(index=False))


def main(sessions, name):
    """Fit every analysis in every fit and version of the listed sessions, and write under `name`
    the fits table, each main unit's class, the class summary, the model file and the figures.
    The sessions are the pool, or some of its sessions, as a fold's training sessions; the
    scaling is taken over the main units of their analysed areas (rule 3). An analysis that gets
    statements is fitted only once the calibration has adopted a setting for its number of
    features; until then its rows in the fits table say that it waits. Nothing is fitted, the
    side check included, before some number of features has an adopted setting."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    refuse_frozen_name(name)
    require_same_chain(sessions)
    settings, calibration_rows = adopted_settings()
    if len(settings) == 0:
        raise SystemExit("The calibration has adopted no setting yet: no class is fitted, the side check included")
    table = load_table(sessions)
    masks = versions(table)
    fits_listed = fit_names(sessions)
    scaling = fit_scaling(table, masks[MAIN] & table.analysed)
    fit_rows = []
    unit_tables = []
    summary_rows = []
    maps = []  # what each class map shows, drawn once the side check's boundaries are known
    side_check_boundaries = {}  # fit -> the boundaries (ms) of the width side check
    model = {"sessions": sessions, "scaling": scaling, "fits": {}}
    for analysis in ANALYSES:
        model["fits"][analysis] = {}
        for fit in fits_listed:
            inputs = version_inputs(table, masks, analysis, fit, scaling, fits_listed)
            rows, fitted = fit_versions(analysis, fit, inputs, waits_for_calibration(analysis, settings))
            fit_rows = fit_rows + rows
            if MAIN not in fitted:
                continue
            main_fit = fitted[MAIN]
            numbers = main_fit["fits"][main_fit["chosen"]]
            unmatched = unmatched_threshold(main_fit["points"], numbers, main_fit["seed"] + 5000)
            assigned = assign(numbers, main_fit["points"], unmatched["threshold"])
            units = main_fit["units"]
            identity = units[["session", "probe", "unit_id", "phy_cluster_id", "area"]].copy()
            identity.insert(0, "fit", fit)
            identity.insert(0, "analysis", analysis)
            unit_tables.append(pd.concat([identity, assigned], axis=1))
            summary = class_summary(analysis, fit, units, assigned, sessions)
            if analysis == "width":
                boundaries = width_boundaries(numbers, scaling)
                side_check_boundaries[fit] = boundaries
                for row in summary:
                    row["width_boundaries_ms"] = "; ".join(f"{value:.3f}" for value in boundaries)
            summary_rows = summary_rows + summary
            model["fits"][analysis][fit] = saved_fit(analysis, fitted, unmatched)
            if analysis in STATEMENT_ANALYSES:
                maps.append((analysis, fit, main_fit, assigned, rows))
    for analysis, fit, main_fit, assigned, rows in maps:
        vectors, times_ms = load_vectors(sessions, main_fit["units"])
        boundaries = side_check_boundaries.get(fit, [])  # the fitted boundary beside the 0.40 ms cut (rule 15)
        plot_map(name, analysis, fit, main_fit, assigned, rows, scaling, vectors, times_ms, boundaries)
    fits_table = pd.DataFrame(fit_rows)
    fits_table.to_csv(OUTPUT_DIR / f"class_fits_{name}.csv", index=False)
    if len(unit_tables) == 0:
        raise SystemExit("No analysis could be fitted in any fit: only the fits table was written")
    unit_table = pd.concat(unit_tables, ignore_index=True)
    unit_table.to_csv(OUTPUT_DIR / f"class_units_{name}.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / f"class_summary_{name}.csv", index=False)
    with open(OUTPUT_DIR / f"class_model_{name}.json", "w", encoding="utf-8") as f:
        json.dump(model, f, indent=1)
    main_units = table[masks[MAIN] & table.analysed].reset_index(drop=True)
    vectors, times_ms = load_vectors(sessions, main_units)
    own_area = unit_table[(unit_table.analysis == "two_feature") & (unit_table.fit == unit_table.area)]
    keyed = main_units.merge(own_area[["session", "probe", "unit_id", "class"]], on=["session", "probe", "unit_id"], how="left")
    class_labels = []
    for area, class_number in zip(keyed.area, keyed["class"]):
        if pd.isna(class_number):
            class_labels.append(f"{area}, not fitted")
        else:
            class_labels.append(f"{area} class {int(class_number)}")
    plot_waveform_pca(name, main_units, vectors, np.array(class_labels))
    print_fits(fits_table)


if __name__ == "__main__":
    sessions = pool_from_command_line()
    main(sessions, dataset_name(sessions))
