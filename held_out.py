"""The held-out check of Objective 1. Each session listed in sessions.py is left out in turn. In each
analysed area, in the features of classes.COMPARED_ANALYSIS, a one-class and a two-class mixture
are fitted to the main units of the other sessions and applied to the left-out session's main
units. Each row gives the share of units in each of the two classes, fitted and left out, and the
mean difference in log-density between the two-class and the one-class mixture over the left-out
units (the gain), with its 95% interval. A row is left out where the other sessions have too few
units to fit two classes or the left-out session has no such units."""

import numpy as np
import pandas as pd
from scipy import special
from threadpoolctl import threadpool_limits

import classes
from load_data import OUTPUT_DIR
from mixture import N_INIT, class_log_densities, eligible_class_counts, fit_mixture, hard_labels
from report import versions
from sessions import SESSIONS

GAIN_RESAMPLES = 9999  # resamples of the left-out units behind the gain's interval
GAIN_SEED = 500_000_102  # added to a fit's seed: apart from every seed of the fits
COLUMNS = [
    "analysis", "area", "left_out_session", "fitted_units", "left_out_units", "fitted_share_class_1",
    "fitted_share_class_2", "left_out_share_class_1", "left_out_share_class_2", "gain", "gain_low", "gain_high",
]


def other_sessions(sessions, left_out):
    """The listed sessions other than the one left out, in the order listed."""
    others = []
    for session in sessions:
        if session != left_out:
            others.append(session)
    return others


def area_points(table, analysis, area, scaling):
    """The main units of one area that have every feature of an analysis: their rows of the table
    and their scaled points."""
    points = classes.to_points(table, analysis, scaling)
    members = (versions(table)[classes.MAIN] & classes.in_area(table, area)).to_numpy()
    measured = ~np.isnan(points).any(axis=1)
    positions = np.flatnonzero(members & measured)
    return table.iloc[positions].reset_index(drop=True), points[positions]


def unit_log_densities(points, numbers):
    """The log-density of each point under a mixture."""
    return special.logsumexp(class_log_densities(points, numbers), axis=1)


def held_out_gain(one_class, two_classes, points, seed):
    """How the two-class mixture scores the points against the one-class mixture: the mean over the
    points of the difference in log-density, and the 2.5th and 97.5th percentiles of that mean over
    GAIN_RESAMPLES resamples of the points."""
    gains = unit_log_densities(points, two_classes) - unit_log_densities(points, one_class)
    rng = np.random.default_rng(seed)
    means = np.zeros(GAIN_RESAMPLES)
    for resample in range(GAIN_RESAMPLES):
        means[resample] = np.mean(rng.choice(gains, size=len(gains)))
    return {
        "gain": float(np.mean(gains)),
        "gain_low": float(np.percentile(means, 2.5)),
        "gain_high": float(np.percentile(means, 97.5)),
    }


def class_shares(points, numbers):
    """The share of the points in each class of a two-class mixture, in the mixture's order."""
    labels = hard_labels(points, numbers)
    return float(np.mean(labels == 0)), float(np.mean(labels == 1))


def held_out_row(analysis, area, left_out, fitted_table, left_out_table, scaling, seed):
    """The row of one analysis and area with one session left out, or None if two classes are not
    eligible in the other sessions or the left-out session has no main units with every feature
    there. `seed` is the fit's seed. Class 1 is the class with the narrower mean trough-to-peak
    among the fitted units."""
    fitted_units, fitted_points = area_points(fitted_table, analysis, area, scaling)
    left_out_units, left_out_points = area_points(left_out_table, analysis, area, scaling)
    if 2 not in eligible_class_counts(len(fitted_points), len(classes.ANALYSES[analysis])):
        return None
    if len(left_out_points) == 0:
        return None
    one_class = fit_mixture(fitted_points, 1, N_INIT, seed + 1)
    two_classes = fit_mixture(fitted_points, 2, N_INIT, seed + 2)
    two_classes = classes.number_by_width(two_classes, fitted_points, fitted_units.trough_to_peak_ms.to_numpy())
    fitted_shares = class_shares(fitted_points, two_classes)
    left_out_shares = class_shares(left_out_points, two_classes)
    row = {
        "analysis": analysis, "area": area, "left_out_session": left_out, "fitted_units": len(fitted_points),
        "left_out_units": len(left_out_points), "fitted_share_class_1": fitted_shares[0],
        "fitted_share_class_2": fitted_shares[1], "left_out_share_class_1": left_out_shares[0],
        "left_out_share_class_2": left_out_shares[1],
    }
    row.update(held_out_gain(one_class, two_classes, left_out_points, GAIN_SEED + seed))
    return row


def main(sessions):
    """Leave out each listed session in turn and write outputs/held_out.csv. A session is passed over
    if no other session has main units, so with one session listed the table has no rows. The scaling
    is that of the other sessions' main units."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every run
    rows = []
    for left_out in sessions:
        others = other_sessions(sessions, left_out)
        if len(others) == 0:
            continue
        fitted_table = classes.load_table(others)
        members = versions(fitted_table)[classes.MAIN] & fitted_table.analysed
        if not members.any():
            continue
        left_out_table = classes.load_table([left_out])
        scaling = classes.fit_scaling(fitted_table, members)
        fitted_areas = classes.analysed_areas(others)
        analysis = classes.COMPARED_ANALYSIS
        for area in fitted_areas:
            seed = classes.fit_seed(analysis, area, classes.MAIN, fitted_areas)
            row = held_out_row(analysis, area, left_out, fitted_table, left_out_table, scaling, seed)
            if row is not None:
                rows.append(row)
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.to_csv(OUTPUT_DIR / "held_out.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main(list(SESSIONS))
