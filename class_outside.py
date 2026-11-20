"""How the classes of each area differ, and how far the two analyses agree. Firing rate, LvR and
SNR, which did not form the classes, are tested across the classes of the main fit. These three,
each of the nine waveform features of WAVEFORM_FEATURES (those the fit was made on among them)
and the position along the probe within each session and probe, beside the area's stretch there,
are compared between its narrowest and its broadest class. In PFC, the share of each class that
is axon-like. In each area where both analyses found two or more classes, how far they give the
units the same class. The classes are those of outputs/class_units.csv; nothing is fitted here."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score

import classes
from load_data import OUTPUT_DIR, load_analyzer, load_area_limits
from sessions import SESSIONS

BOOTSTRAP_RESAMPLES = 2000  # resamples behind the 95% interval of each AUC
# Added to a fit's seed for the intervals of this file (rate, LvR and SNR from +0, the waveform
# features from +100, depth from +200): apart from the seeds of the fits and the readings
SEED_OFFSET = 6000
DECAY_LEVEL = np.exp(-1)  # footprint decay length: where the amplitude falls to 1/e of the feature channel's
AXON_LIKE_BELOW_UM = 30.0  # a footprint decay length under this is called axon-like
FOOTPRINT_AREAS = ["PFC"]  # the areas in which the footprint is read
VARIABLES = ["rate_hz", "lvr", "snr"]
WAVEFORM_FEATURES = [  # those of four_feature, then the other five
    "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope", "peak_decay_ms",
    "falling_phase_ms", "rising_phase_ms", "fall_slope", "rise_slope",
]
DIFFERENCE_COLUMNS = [
    "analysis", "area", "variable", "classes", "test", "p", "units_1", "units_2", "median_1", "median_2", "auc",
    "auc_low", "auc_high",
]
FEATURE_COLUMNS = [
    "analysis", "area", "feature", "fitted", "units_1", "units_2", "median_1", "median_2", "auc", "auc_low",
    "auc_high",
]
DEPTH_COLUMNS = [
    "analysis", "area", "session", "probe", "area_from_um", "area_to_um", "area_below", "area_above", "units_1",
    "units_2", "median_1", "median_2", "auc", "auc_low", "auc_high", "low_quartile_1", "high_quartile_1",
    "low_quartile_2", "high_quartile_2",
]
FOOTPRINT_COLUMNS = [
    "analysis", "area", "class", "units", "footprint_units", "median_footprint_um", "axon_like_units",
    "axon_like_share",
]
AGREEMENT_COLUMNS = [
    "area", "analysis_1", "analysis_2", "units", "classes_1", "classes_2", "same_class_units", "adjusted_rand",
]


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


def end_classes(values, labels):
    """The values of the narrowest and of the broadest class of a fit, whose labels count from 0
    in width order. Units without a value are left out."""
    measured = ~np.isnan(values)
    return values[measured & (labels == 0)], values[measured & (labels == labels.max())]


def end_class_comparison(narrowest, broadest, seed):
    """The narrowest class against the broadest for one variable, from the values of each
    (end_classes): their units, their medians, and the AUC with its 95% interval. The medians, the
    AUC and its interval are NaN if either class has no value."""
    result = {
        "units_1": len(narrowest), "units_2": len(broadest), "median_1": np.nan, "median_2": np.nan,
        "auc": np.nan, "auc_low": np.nan, "auc_high": np.nan,
    }
    if len(narrowest) == 0 or len(broadest) == 0:
        return result
    result["median_1"] = float(np.median(narrowest))
    result["median_2"] = float(np.median(broadest))
    result["auc"] = auc(narrowest, broadest)
    result["auc_low"], result["auc_high"] = auc_interval(narrowest, broadest, seed)
    return result


def class_differences(values, labels, seed):
    """How a variable differs between the classes of a fit, whose labels count from 0 in width
    order. Units without a value are left out.

    Returns a dict: the test across all the classes (Mann-Whitney for two, Kruskal-Wallis for
    more) with its two-sided p, then the narrowest class against the broadest
    (end_class_comparison). The test, its p, the medians and the AUC are empty if either of those
    two classes has no value.
    """
    classes_fitted = int(labels.max()) + 1
    result = {"classes": classes_fitted, "test": "", "p": np.nan}
    narrowest, broadest = end_classes(values, labels)
    if len(narrowest) > 0 and len(broadest) > 0:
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
    result.update(end_class_comparison(narrowest, broadest, seed))
    return result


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
    for position in np.flatnonzero(table.area.isin(FOOTPRINT_AREAS).to_numpy()):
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


def classed_units(class_units, table, analysis, area):
    """The main units of one analysis and area, in the order of the class table, with their rows of
    the unit table, and each unit's class counted from 0 in width order."""
    chosen = class_units[(class_units.analysis == analysis) & (class_units.area == area)]
    columns = ["session", "probe", "unit_id", "class"]
    units = chosen[columns].merge(table, on=["session", "probe", "unit_id"], how="left")
    return units, units["class"].to_numpy() - 1


def difference_rows(analysis, area, units, labels, seed):
    """One row per variable: how it differs between the classes of a fit (class_differences)."""
    rows = []
    for place, variable in enumerate(VARIABLES):
        row = {"analysis": analysis, "area": area, "variable": variable}
        row.update(class_differences(units[variable].to_numpy(dtype=float), labels, seed + place))
        rows.append(row)
    return rows


def feature_rows(analysis, area, units, labels, seed):
    """One row per waveform feature: whether the fit was made on it, and the narrowest class
    against the broadest (end_class_comparison)."""
    rows = []
    for place, feature in enumerate(WAVEFORM_FEATURES):
        row = {"analysis": analysis, "area": area, "feature": feature, "fitted": feature in classes.ANALYSES[analysis]}
        narrowest, broadest = end_classes(units[feature].to_numpy(dtype=float), labels)
        row.update(end_class_comparison(narrowest, broadest, seed + place))
        rows.append(row)
    return rows


def area_stretch(limits, area):
    """Where load_data.area_of puts an area on the probe, as (from, to, below, above): a unit is in
    the area if from < depth_um <= to. `to` is the area's own limit (its top) and `from` the highest
    limit below it, NaN for the lowest area; `below` is the area whose limit `from` is and `above`
    the area with the lowest limit above `to`, "" where the limits name none."""
    own = float(limits[area])
    area_from_um = -np.inf
    above_um = np.inf
    below = ""
    above = ""
    for name, top in limits.items():
        if area_from_um < top < own:
            area_from_um = float(top)
            below = name
        if own < top < above_um:
            above_um = float(top)
            above = name
    if below == "":
        area_from_um = np.nan
    return area_from_um, own, below, above


def quartiles(values):
    """The 25th and 75th percentiles of some values; NaN for both if there are none."""
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.percentile(values, 25)), float(np.percentile(values, 75))


def depth_rows(analysis, area, units, labels, sessions, seed):
    """One row per session and probe with units in the fit: the area's stretch on that probe in
    that session and the areas on either side (area_stretch), and the narrowest class against the
    broadest in position along the probe (end_class_comparison) with the quartiles of each, among
    those units only, since each probe has its own frame and, in each session, its own limits."""
    rows = []
    for session in sessions:
        in_session = (units.session == session).to_numpy()
        for probe in units.probe[in_session].unique():
            here = in_session & (units.probe == probe).to_numpy()
            area_from_um, area_to_um, below, above = area_stretch(load_area_limits(session, probe), area)
            # the other units count as having no value, so that the broadest class stays the
            # fit's broadest even where these units hold none of it
            depth = np.where(here, units.depth_um.to_numpy(dtype=float), np.nan)
            narrowest, broadest = end_classes(depth, labels)
            row = {
                "analysis": analysis, "area": area, "session": session, "probe": probe, "area_from_um": area_from_um,
                "area_to_um": area_to_um, "area_below": below, "area_above": above,
            }
            row.update(end_class_comparison(narrowest, broadest, seed + len(rows)))
            row["low_quartile_1"], row["high_quartile_1"] = quartiles(narrowest)
            row["low_quartile_2"], row["high_quartile_2"] = quartiles(broadest)
            rows.append(row)
    return rows


def agreement_rows(class_units, areas):
    """One row per area where both analyses were fitted and both found two or more classes: their
    units in common, each fit's number of classes, how many of those units get the same class where
    both fits have the same number (classes are numbered from the narrowest in each), and the
    adjusted Rand index between the two sets of classes. A fit with one class leaves no classes to
    compare: the index would be 1 or 0 whatever the other fit found."""
    first, second = list(classes.ANALYSES)
    rows = []
    for area in areas:
        in_area = class_units[class_units.area == area]
        one = in_area[in_area.analysis == first]
        other = in_area[in_area.analysis == second]
        both = one.merge(other, on=["session", "probe", "unit_id"], suffixes=("_1", "_2"))
        if len(both) == 0:
            continue  # one of the analyses was not fitted here
        classes_1 = int(one["class"].max())
        classes_2 = int(other["class"].max())
        if classes_1 < 2 or classes_2 < 2:
            continue
        same = np.nan
        if classes_1 == classes_2:
            same = int((both.class_1 == both.class_2).sum())
        rows.append({
            "area": area, "analysis_1": first, "analysis_2": second, "units": len(both), "classes_1": classes_1,
            "classes_2": classes_2, "same_class_units": same,
            "adjusted_rand": float(adjusted_rand_score(both.class_1, both.class_2)),
        })
    return rows


def footprint_rows(analysis, area, units, labels):
    """One row per class: its units, those whose footprint falls to 1/e within their stored
    channels, the median decay length, and how many of those, and what share, are axon-like."""
    rows = []
    for k in range(int(labels.max()) + 1):
        members = units[labels == k]
        reach = members.footprint_decay_um.dropna()
        axon_like = int((reach < AXON_LIKE_BELOW_UM).sum())
        share = np.nan
        if len(reach) > 0:
            share = axon_like / len(reach)
        rows.append({
            "analysis": analysis, "area": area, "class": k + 1, "units": len(members), "footprint_units": len(reach),
            "median_footprint_um": float(reach.median()), "axon_like_units": axon_like, "axon_like_share": share,
        })
    return rows


def plot_rate_and_lvr(main_classes):
    """One panel per analysis and area: LvR against firing rate, each unit coloured by its class."""
    if len(main_classes) == 0:
        return
    columns = min(3, len(main_classes))
    panel_rows = int(np.ceil(len(main_classes) / columns))
    fig, axes = plt.subplots(panel_rows, columns, figsize=(5 * columns, 4.2 * panel_rows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, ((analysis, area), (units, labels)) in zip(axes.flat, main_classes.items()):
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
        ax.set_title(f"{analysis}, {area}", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_firing.png", dpi=110)
    plt.close(fig)


def main(sessions):
    """Write the differences between the classes of every main fit with two or more classes in
    rate, LvR and SNR, in each waveform feature and in position along the probe; the footprints of
    the classes in the areas where they are read; the agreement between the analyses; and the
    figure of LvR against rate."""
    class_units = pd.read_csv(OUTPUT_DIR / "class_units.csv")
    table = classes.load_table(sessions)
    table["footprint_decay_um"] = footprint_column(table)
    areas = classes.analysed_areas(sessions)
    differences = []
    by_feature = []
    by_depth = []
    footprints = []
    main_classes = {}
    for analysis in classes.ANALYSES:
        for area in areas:
            units, labels = classed_units(class_units, table, analysis, area)
            if len(units) == 0:
                continue  # two classes are not eligible here
            main_classes[(analysis, area)] = (units, labels)
            if labels.max() >= 1:
                seed = classes.fit_seed(analysis, area, classes.MAIN, areas) + SEED_OFFSET
                differences = differences + difference_rows(analysis, area, units, labels, seed)
                by_feature = by_feature + feature_rows(analysis, area, units, labels, seed + 100)
                by_depth = by_depth + depth_rows(analysis, area, units, labels, sessions, seed + 200)
            if area in FOOTPRINT_AREAS:
                footprints = footprints + footprint_rows(analysis, area, units, labels)
    pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS).to_csv(OUTPUT_DIR / "class_differences.csv", index=False)
    pd.DataFrame(by_feature, columns=FEATURE_COLUMNS).to_csv(OUTPUT_DIR / "class_features.csv", index=False)
    pd.DataFrame(by_depth, columns=DEPTH_COLUMNS).to_csv(OUTPUT_DIR / "class_depth.csv", index=False)
    pd.DataFrame(footprints, columns=FOOTPRINT_COLUMNS).to_csv(OUTPUT_DIR / "class_footprint.csv", index=False)
    agreement = agreement_rows(class_units, areas)
    pd.DataFrame(agreement, columns=AGREEMENT_COLUMNS).to_csv(OUTPUT_DIR / "class_agreement.csv", index=False)
    plot_rate_and_lvr(main_classes)


if __name__ == "__main__":
    main(list(SESSIONS))
