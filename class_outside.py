"""How the classes of each area differ in things that did not form them: firing rate, LvR and SNR
between the narrowest and the broadest class of the main fit, and, in PFC, the share of each class
that is axon-like. The classes are those of outputs/class_units.csv; nothing is fitted here."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import classes
from load_data import OUTPUT_DIR, load_analyzer
from sessions import SESSIONS

BOOTSTRAP_RESAMPLES = 2000  # resamples behind the 95% interval of each AUC
SEED_OFFSET = 6000  # added to a fit's seed: apart from the seeds of the fits and the readings
DECAY_LEVEL = np.exp(-1)  # footprint decay length: where the amplitude falls to 1/e of the feature channel's
AXON_LIKE_BELOW_UM = 30.0  # a footprint decay length under this is called axon-like
FOOTPRINT_AREAS = ["PFC"]  # the areas in which the footprint is read
VARIABLES = ["rate_hz", "lvr", "snr"]
DIFFERENCE_COLUMNS = [
    "analysis", "area", "variable", "classes", "test", "p", "units_1", "units_2", "median_1", "median_2", "auc",
    "auc_low", "auc_high",
]
FOOTPRINT_COLUMNS = [
    "analysis", "area", "class", "units", "footprint_units", "median_footprint_um", "axon_like_units",
    "axon_like_share",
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
    """Write the differences between the classes of every main fit, the footprints of the classes
    in the areas where they are read, and the figure of LvR against rate."""
    class_units = pd.read_csv(OUTPUT_DIR / "class_units.csv")
    table = classes.load_table(sessions)
    table["footprint_decay_um"] = footprint_column(table)
    areas = classes.analysed_areas(sessions)
    differences = []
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
            if area in FOOTPRINT_AREAS:
                footprints = footprints + footprint_rows(analysis, area, units, labels)
    pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS).to_csv(OUTPUT_DIR / "class_differences.csv", index=False)
    pd.DataFrame(footprints, columns=FOOTPRINT_COLUMNS).to_csv(OUTPUT_DIR / "class_footprint.csv", index=False)
    plot_rate_and_lvr(main_classes)


if __name__ == "__main__":
    main(list(SESSIONS))
