"""Objective 1's outside checks (analysis_plan.md, Objective 1, rule 12): how the classes of each
fit differ in things that did not form them. Firing rate and LvR between the classes and inside
each class, the features an analysis did not use, and each class's recording quality, depth and
footprint. The classes are those saved in the model file of the pool; nothing is fitted here, and no
check changes a unit's inclusion or its class."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import classes
from load_data import OUTPUT_DIR, load_analyzer
from mixture import hard_labels, responsibilities
from report import versions
from sessions import dataset_name, pool_from_command_line

BOOTSTRAP_RESAMPLES = 2000  # resamples behind the 95% interval of each AUC
MET_LEVEL = 0.05  # a stated direction is met at a Holm-adjusted one-sided p at or below this
MIN_TREND_UNITS = 3  # a correlation inside a class needs at least this many units
DECAY_LEVEL = np.exp(-1)  # footprint decay length: where the amplitude falls to 1/e of the feature channel's
AXON_LIKE_BELOW_UM = 30.0  # a footprint decay length under this is called axon-like
FOOTPRINT_FITS = ["PFC"]  # the fits, named by their area, in which the footprint is read
FIRING = ["rate_hz", "lvr"]
QUALITY = ["snr", "amplitude_median", "num_spikes", "rp_contamination", "depth_um"]
# The features with a split-half reliability of 0.8 or more in every area: an analysis is checked
# on those it did not use
RELIABLE_FEATURES = classes.ANALYSES["nine_feature"] + ["pre_peak_ratio", "pre_peak_width_ms"]
# The directions stated before any class was fitted: (fit, variable, how the narrowest class
# stands against the broadest)
DIRECTIONS = [("PFC", "rate_hz", "higher"), ("CA3", "rate_hz", "higher"), ("CA3", "lvr", "lower")]
BROADEST_PAIR = ("CA3", "PFC")  # the two fits whose broadest classes are compared, descriptively
DIFFERENCE_COLUMNS = [
    "analysis", "fit", "version", "variable", "kind", "group_1", "group_2", "classes", "test", "p", "units_1",
    "units_2", "median_1", "median_2", "auc", "auc_low", "auc_high", "direction", "p_one_sided", "p_holm", "met",
]
PROFILE_COLUMNS = (
    ["analysis", "fit", "version", "class", "units", "uncertain_units"]
    + [f"median_{variable}" for variable in FIRING + QUALITY]
    + ["bombcell_units", "footprint_units", "median_footprint_um", "axon_like_units", "by_session"]
    + ["rate_hz_trend_rho", "rate_hz_trend_p", "lvr_trend_rho", "lvr_trend_p"]
)


def auc(first, second):
    """The chance that a value from `first` is higher than a value from `second`, a tie counting
    as half: 0.5 means no difference, 1 that every value of `first` is the higher."""
    ranks = stats.rankdata(np.concatenate([first, second]))  # tied values share their mean rank
    pairs_won = ranks[: len(first)].sum() - len(first) * (len(first) + 1) / 2
    return float(pairs_won / (len(first) * len(second)))


def auc_interval(first, second, seed):
    """The 95% interval of auc(first, second): the 2.5th and 97.5th percentiles over
    BOOTSTRAP_RESAMPLES resamples, each group's values drawn with replacement at its own size."""
    rng = np.random.default_rng(seed)
    resampled = []
    for resample in range(BOOTSTRAP_RESAMPLES):
        resampled.append(auc(rng.choice(first, size=len(first)), rng.choice(second, size=len(second))))
    return float(np.percentile(resampled, 2.5)), float(np.percentile(resampled, 97.5))


def one_sided_p(first, second, direction):
    """The one-sided Mann-Whitney p of `first` being "higher" or "lower" than `second`."""
    if direction == "higher":
        return float(stats.mannwhitneyu(first, second, alternative="greater").pvalue)
    return float(stats.mannwhitneyu(first, second, alternative="less").pvalue)


def holm_adjusted(p_values):
    """Holm-adjusted p-values, in the order given: the smallest p is multiplied by the number of
    tests, the next by one fewer, and so on, and no adjusted p is below the one before it. A test
    that could not be run (NaN) counts among the tests, with p = 1."""
    filled = []
    for p in p_values:
        if np.isnan(p):
            filled.append(1.0)
        else:
            filled.append(float(p))
    adjusted = [1.0] * len(filled)
    highest = 0.0
    for place, index in enumerate(np.argsort(filled, kind="stable")):
        highest = max(highest, min(1.0, filled[index] * (len(filled) - place)))
        adjusted[index] = highest
    return adjusted


def end_classes(values, labels):
    """The values of the narrowest and of the broadest class of a fit, whose labels count from 0
    in width order. Units without a value are left out."""
    measured = ~np.isnan(values)
    return values[measured & (labels == 0)], values[measured & (labels == labels.max())]


def class_differences(values, labels, seed):
    """How a variable differs between the classes of a fit, whose labels count from 0 in width
    order. Units without a value are left out.

    Returns a dict: the test across all the classes (Mann-Whitney for two, Kruskal-Wallis for
    more) with its two-sided p, and for the narrowest class against the broadest their units,
    medians and the AUC with its 95% interval. The numbers are NaN if either of those two classes
    has no value.
    """
    narrowest, broadest = end_classes(values, labels)
    classes_fitted = int(labels.max()) + 1
    result = {
        "classes": classes_fitted, "test": "", "p": np.nan,
        "units_1": len(narrowest), "units_2": len(broadest), "median_1": np.nan, "median_2": np.nan,
        "auc": np.nan, "auc_low": np.nan, "auc_high": np.nan,
    }
    if len(narrowest) == 0 or len(broadest) == 0:
        return result
    if classes_fitted == 2:
        result["test"] = "Mann-Whitney"
        result["p"] = float(stats.mannwhitneyu(narrowest, broadest, alternative="two-sided").pvalue)
    else:
        groups = []
        for k in range(classes_fitted):
            group = values[(labels == k) & ~np.isnan(values)]
            if len(group) > 0:
                groups.append(group)
        result["test"] = "Kruskal-Wallis"
        result["p"] = float(stats.kruskal(*groups).pvalue)
    result["median_1"] = float(np.median(narrowest))
    result["median_2"] = float(np.median(broadest))
    result["auc"] = auc(narrowest, broadest)
    result["auc_low"], result["auc_high"] = auc_interval(narrowest, broadest, seed)
    return result


def within_class_trend(values, width_ms, labels):
    """The Spearman correlation of a variable with trough-to-peak inside each class: one (rho, p)
    per class, in class order. Units without a value are left out; a class with fewer than
    MIN_TREND_UNITS of them gets NaN."""
    trends = []
    for k in range(int(labels.max()) + 1):
        chosen = (labels == k) & ~np.isnan(values)
        if chosen.sum() < MIN_TREND_UNITS:
            trends.append((np.nan, np.nan))
            continue
        result = stats.spearmanr(values[chosen], width_ms[chosen])
        trends.append((float(result.statistic), float(result.pvalue)))
    return trends


def decay_distance(distances, amplitudes, level):
    """The distance (um) at which amplitudes listed outwards from the feature channel first fall
    below `level`, on the straight line between the two sites on either side of the crossing. None
    if they never do."""
    for i in range(1, len(distances)):
        if amplitudes[i] < level:
            share = (amplitudes[i - 1] - level) / (amplitudes[i - 1] - amplitudes[i])
            return distances[i - 1] + share * (distances[i] - distances[i - 1])
    return None


def footprint_decay_um(template, sparse_channels, locations, channel):
    """How far a unit's spike reaches along the probe: the distance from the feature channel,
    along its own column of sites, at which the peak-to-peak amplitude first falls below 1/e of the
    feature channel's, averaged over the upward and downward directions that reach that level. NaN
    if neither does within the unit's stored channels.

    template is time x channels, sparse_channels are the positions of the unit's stored channels,
    and locations holds each channel's (x, y) in um.
    """
    level = DECAY_LEVEL * float(np.ptp(template[:, channel]))
    upward = []  # (distance, amplitude) of the column's sites from the feature channel upwards
    downward = []
    for site in sparse_channels:
        if abs(locations[site, 0] - locations[channel, 0]) > 1e-6:
            continue  # a site of another column
        amplitude = float(np.ptp(template[:, site]))
        offset = float(locations[site, 1] - locations[channel, 1])
        if offset >= 0:
            upward.append((offset, amplitude))
        if offset <= 0:
            downward.append((-offset, amplitude))
    lengths = []
    for side in [upward, downward]:
        side.sort()
        distances = [distance for distance, amplitude in side]
        amplitudes = [amplitude for distance, amplitude in side]
        length = decay_distance(distances, amplitudes, level)
        if length is not None:
            lengths.append(length)
    if len(lengths) == 0:
        return np.nan
    return float(np.mean(lengths))


def footprint_column(table):
    """The footprint decay length (um) of every unit in an area where the footprint is read, from
    the stored templates of its probe; NaN for the other units."""
    decay = np.full(len(table), np.nan)
    loaded = {}  # (session, probe) -> what the footprint needs from that probe's files
    for position in np.flatnonzero(table.area.isin(FOOTPRINT_FITS).to_numpy()):
        unit = table.iloc[position]
        key = (unit.session, unit.probe)
        if key not in loaded:
            analyzer = load_analyzer(unit.session, unit.probe)
            loaded[key] = {
                "templates": analyzer.get_extension("templates").get_data(operator="average"),  # units x time x channels
                "locations": analyzer.get_channel_locations(),
                "unit_ids": list(analyzer.unit_ids),
                "stored_channels": analyzer.sparsity.unit_id_to_channel_indices,
            }
        probe = loaded[key]
        k = probe["unit_ids"].index(unit.unit_id)
        decay[position] = footprint_decay_um(
            probe["templates"][k], probe["stored_channels"][unit.unit_id], probe["locations"], int(unit.channel)
        )
    return decay


def difference_rows(base, analysis, fit, units, labels, seed):
    """One row per variable that did not form the classes: rate and LvR with a test across the
    classes, and each reliable feature the analysis did not use with its AUC only. The stated
    directions of this fit get their one-sided p. `base` holds the row's first columns."""
    rows = []
    unused = [name for name in RELIABLE_FEATURES if name not in classes.ANALYSES[analysis]]
    for place, variable in enumerate(FIRING + unused):
        values = units[variable].to_numpy(dtype=float)
        row = dict(base)
        row["variable"] = variable
        row["kind"] = "firing" if variable in FIRING else "feature not used by the analysis"
        row["group_1"] = "narrowest class"
        row["group_2"] = "broadest class"
        row.update(class_differences(values, labels, seed + place))
        if variable not in FIRING:
            row["test"] = ""  # the AUC only: these features are correlated with the ones that formed the classes
            row["p"] = np.nan
        row["direction"] = ""
        row["p_one_sided"] = np.nan
        row["p_holm"] = np.nan
        row["met"] = ""
        for stated_fit, stated_variable, direction in DIRECTIONS:
            if stated_fit == fit and stated_variable == variable and not np.isnan(row["auc"]):
                narrowest, broadest = end_classes(values, labels)
                row["direction"] = f"{direction} in the narrowest class"
                row["p_one_sided"] = one_sided_p(narrowest, broadest, direction)
        rows.append(row)
    return rows


def mark_directions(rows):
    """Holm-adjust the one-sided p-values of the stated directions among `rows` (one analysis in
    one version, every fit) and mark each as "met" or "not met". A stated direction without a
    row, because its fit has fewer than two classes or has not started, counts as a test with
    p = 1."""
    stated_rows = []
    p_values = []
    for stated_fit, stated_variable, direction in DIRECTIONS:
        found = None
        for row in rows:
            if row["fit"] == stated_fit and row["variable"] == stated_variable and row["direction"] != "":
                found = row
        stated_rows.append(found)
        if found is None:
            p_values.append(np.nan)
        else:
            p_values.append(found["p_one_sided"])
    for row, adjusted in zip(stated_rows, holm_adjusted(p_values)):
        if row is not None:
            row["p_holm"] = adjusted
            if adjusted <= MET_LEVEL:
                row["met"] = "met"
            else:
                row["met"] = "not met"


def broadest_rows(base, classes_by_fit, seed):
    """The broadest class of one fit against the broadest class of another (BROADEST_PAIR), in
    rate and LvR: units, medians and the AUC with its interval. Descriptive: no test. Empty unless
    both fits have at least two classes. `classes_by_fit` is {fit: (units, labels)}."""
    first_fit, second_fit = BROADEST_PAIR
    for fit in BROADEST_PAIR:
        if classes_by_fit[fit][1].max() < 1:
            return []  # one class only: it is not a broad class
    rows = []
    for place, variable in enumerate(FIRING):
        groups = []
        for fit in BROADEST_PAIR:
            units, labels = classes_by_fit[fit]
            values = units[variable].to_numpy(dtype=float)
            groups.append(values[(labels == labels.max()) & ~np.isnan(values)])
        row = dict(base)
        row.update({
            "fit": f"{first_fit} against {second_fit}", "variable": variable, "kind": "broadest classes, descriptive",
            "group_1": f"broadest class of {first_fit}", "group_2": f"broadest class of {second_fit}",
            "units_1": len(groups[0]), "units_2": len(groups[1]),
            "median_1": np.nan, "median_2": np.nan, "auc": np.nan, "auc_low": np.nan, "auc_high": np.nan,
        })
        if len(groups[0]) > 0 and len(groups[1]) > 0:  # the numbers stay empty if a class has no value
            row["median_1"] = float(np.median(groups[0]))
            row["median_2"] = float(np.median(groups[1]))
            row["auc"] = auc(groups[0], groups[1])
            row["auc_low"], row["auc_high"] = auc_interval(groups[0], groups[1], seed + place)
        row["direction"] = ""  # no direction was stated for this comparison
        row["met"] = ""
        rows.append(row)
    return rows


def profile_rows(base, fit, units, labels, uncertain, sessions):
    """One row per class: its units, the medians of rate, LvR and the quality measures, the units
    with the Bombcell flag, the footprint (in the fits where it is read), its members by session
    (classes.session_counts over the sessions fitted), and the correlation of rate and of LvR with
    trough-to-peak among its units."""
    width_ms = units.trough_to_peak_ms.to_numpy(dtype=float)
    trends = {}
    for variable in FIRING:
        trends[variable] = within_class_trend(units[variable].to_numpy(dtype=float), width_ms, labels)
    rows = []
    for k in range(int(labels.max()) + 1):
        members = units[labels == k]
        row = dict(base)
        row["class"] = k + 1
        row["units"] = len(members)
        row["uncertain_units"] = int(uncertain[labels == k].sum())
        for variable in FIRING + QUALITY:
            row[f"median_{variable}"] = float(members[variable].median())
        row["bombcell_units"] = int(members.bombcell_non_somatic.sum())
        row["footprint_units"] = np.nan
        row["median_footprint_um"] = np.nan
        row["axon_like_units"] = np.nan
        if fit in FOOTPRINT_FITS:
            reach = members.footprint_decay_um.dropna()
            row["footprint_units"] = len(reach)  # units whose footprint falls to 1/e within their stored channels
            row["median_footprint_um"] = float(reach.median())
            row["axon_like_units"] = int((reach < AXON_LIKE_BELOW_UM).sum())
        row["by_session"] = classes.session_counts(members, sessions)
        for variable in FIRING:
            row[f"{variable}_trend_rho"], row[f"{variable}_trend_p"] = trends[variable][k]
        rows.append(row)
    return rows


def outside_tables(table, masks, model, areas, fits_listed):
    """The outside checks of every analysis with statements that the model holds, in every
    area's fit and every version. Nothing is fitted here: the classes are those saved in `model`.
    `table` needs the footprint_decay_um column.

    Returns (difference rows, profile rows, main classes): the rows of the two tables, and for the
    figure {(analysis, fit): (units, labels)} of the main version.
    """
    all_difference_rows = []
    all_profile_rows = []
    main_classes = {}
    for analysis in classes.STATEMENT_ANALYSES:
        fitted_by_fit = {}
        for fit in areas:
            fitted_by_fit[fit] = {}
            if fit in model["fits"][analysis]:
                inputs = classes.version_inputs(table, masks, analysis, fit, model["scaling"], fits_listed)
                fitted_by_fit[fit] = classes.load_fitted(analysis, model["fits"][analysis][fit], inputs)
        for version in masks:
            version_rows = []
            classes_by_fit = {}
            seeds = {}
            for fit in areas:
                if version not in fitted_by_fit[fit]:
                    continue  # this version was not fitted here
                fitted = fitted_by_fit[fit][version]
                numbers = fitted["fits"][fitted["chosen"]]  # the classes chosen by BIC, in width order
                labels = hard_labels(fitted["points"], numbers)
                uncertain = responsibilities(fitted["points"], numbers).max(axis=1) < classes.UNCERTAIN_BELOW
                units = fitted["units"]
                seeds[fit] = fitted["seed"] + 6000  # apart from the seeds of the fits and the statements
                base = {"analysis": analysis, "fit": fit, "version": version}
                all_profile_rows = all_profile_rows + profile_rows(base, fit, units, labels, uncertain, model["sessions"])
                classes_by_fit[fit] = (units, labels)
                if version == classes.MAIN:
                    main_classes[(analysis, fit)] = (units, labels)
                if fitted["chosen"] >= 2:
                    version_rows = version_rows + difference_rows(base, analysis, fit, units, labels, seeds[fit])
            mark_directions(version_rows)
            if BROADEST_PAIR[0] in classes_by_fit and BROADEST_PAIR[1] in classes_by_fit:
                base = {"analysis": analysis, "version": version}
                version_rows = version_rows + broadest_rows(base, classes_by_fit, seeds[BROADEST_PAIR[0]] + 500)
            all_difference_rows = all_difference_rows + version_rows
    return all_difference_rows, all_profile_rows, main_classes


def plot_rate_and_lvr(name, main_classes):
    """One panel per analysis and fit of the main version: LvR against firing rate, each unit
    coloured by its class."""
    if len(main_classes) == 0:
        return
    columns = min(3, len(main_classes))
    panel_rows = int(np.ceil(len(main_classes) / columns))
    fig, axes = plt.subplots(panel_rows, columns, figsize=(5 * columns, 4.2 * panel_rows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, ((analysis, fit), (units, labels)) in zip(axes.flat, main_classes.items()):
        ax.set_visible(True)
        for k in range(int(labels.max()) + 1):
            members = units[labels == k]
            ax.scatter(
                members.rate_hz, members.lvr, s=14, color=classes.CLASS_COLOURS[k],
                label=f"class {k + 1} ({len(members)})",
            )
        ax.set_xscale("log")
        ax.tick_params(axis="x", which="minor", labelbottom=False)  # the labels between powers of ten overlap
        ax.set_xlabel("firing rate (Hz)")
        ax.set_ylabel("LvR")
        ax.set_title(f"{analysis}, {fit}", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"class_outside_{name}.png", dpi=110)
    plt.close(fig)


def main(sessions):
    """Write the differences between classes, each class's profile and the figure of LvR against
    rate, for every analysis with statements that classes.py has fitted."""
    name = dataset_name(sessions)
    classes.refuse_frozen_name(name)
    model = classes.load_model(name)
    table = classes.load_table(sessions)
    table["footprint_decay_um"] = footprint_column(table)
    masks = versions(table)
    areas = classes.analysed_areas(sessions)
    fits_listed = classes.fit_names(sessions)
    differences, profiles, main_classes = outside_tables(table, masks, model, areas, fits_listed)
    # the columns are named so that each table has them even without rows
    difference_table = pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS)
    difference_table.to_csv(OUTPUT_DIR / f"class_outside_{name}.csv", index=False)
    pd.DataFrame(profiles, columns=PROFILE_COLUMNS).to_csv(OUTPUT_DIR / f"class_outside_by_class_{name}.csv", index=False)
    plot_rate_and_lvr(name, main_classes)
    stated = difference_table[(difference_table.version == classes.MAIN) & (difference_table.direction != "")]
    print(f"Stated directions tested in the main version: {len(stated)}")
    if len(stated) > 0:
        print(stated[["analysis", "fit", "variable", "direction", "auc", "p_one_sided", "p_holm", "met"]].to_string(index=False))


if __name__ == "__main__":
    main(pool_from_command_line())
