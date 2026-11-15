"""Each session of the pool held out in turn (analysis_plan.md, Objective 1, rule 14). The newest
session is held out on the analysis frozen for exactly the pool's other sessions (the prospective
fold), read from models/; every other session, and the newest where no such analysis is frozen,
on a refitted fold: the pooled analysis of the other sessions, made by classes.py,
intermediate_check.py and class_statements.py under the fold's name. The functions transfer,
gain_entries, refit and session_classifier test held-out units on a training model: it labels
them, they are fitted on their own, its mixtures are scored on them, and a classifier tries to
tell them from the training units.

`replication.py <first session> <last session>`: the pool."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedStratifiedKFold, permutation_test_score
from threadpoolctl import threadpool_limits

import class_statements
import classes
import intermediate_check
from class_calibration import file_hash
from class_rules import decide, statement
from class_statements import DETECTION_COLUMNS, SUBSETS, TEST_REPEATS, no_claim_reason
from load_data import OUTPUT_DIR, PROJECT_DIR
from mixture import class_log_densities, hard_labels
from report import versions
from sessions import dataset_name, fold_name, pool_from_command_line

MIN_TRANSFER_UNITS = 10  # an area of the new session is tested with at least this many main units
REPLICATED_RAND = 0.8  # replicated: the refit's classes agree with the frozen ones at least this well
SHARE_SHUFFLES = 9999  # shuffles behind the p of class shares with more than two classes
GAIN_RESAMPLES = 9999  # resamples of the new units behind the held-out gain's interval and p
LARGEST_UNITS = 5  # the share of the gain from this many units with the largest gains is reported
CLASSIFIER_FOLDS = 10
CLASSIFIER_REPEATS = 10
CLASSIFIER_SHUFFLES = 1999
DIFFER_LEVEL = 0.05  # sessions differ: the classifier's p is at or below this
REPLICATION_SEED = 500_000_000  # added to a fit's seed: apart from every seed of the rounds' own fits
REPLICATION_COLUMNS = (
    [
        "analysis", "fit", "frozen_round", "new_session", "frozen_classes", "frozen_reading_1", "frozen_reading_2",
        "new_units", "new_no_features", "verdict", "earlier_classes", "new_classes", "class_shares_p",
        "unmatched_units", "unmatched_share", "unmatched_p",
    ]
    + [f"gain_two_over_one_{entry}" for entry in ["gain", "low", "high", "p", "share_of_largest"]]
    + [f"gain_three_over_two_{entry}" for entry in ["gain", "low", "high", "p", "share_of_largest"]]
    + [
        "classifier_accuracy", "classifier_p", "classifier_shuffles", "classifier_repeats", "sessions_differ",
        "new_reading_1", "new_reading_2", "new_bic_classes", "new_p_one_two", "new_drawn_one_two", "new_subsets",
        "refit_seed", "rand_index",
    ]
    + list(DETECTION_COLUMNS)
)


def training_sessions(pool, held_out):
    """The sessions of the pool other than the one held out, in the pool's order."""
    training = []
    for session in pool:
        if session != held_out:
            training.append(session)
    return training


def newest_session(pool):
    """The newest session of the pool: its last, as sessions.py lists sessions in the order they
    entered the analysis."""
    return pool[-1]


def load_frozen(earlier):
    """The model and the statements frozen for the analysis of exactly these sessions. Stops the
    run unless both files are in models/ with their SHA-256 written in analysis_plan.md, and
    unless the model was fitted to exactly those sessions."""
    name = dataset_name(earlier)
    plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    for file_name in [f"class_model_{name}.json", f"class_statements_{name}.csv"]:
        if not (PROJECT_DIR / "models" / file_name).exists():
            raise SystemExit(f"models/{file_name} is missing: the analysis of these sessions is not frozen")
        if file_hash(f"models/{file_name}") not in plan_text:
            raise SystemExit(f"The SHA-256 of models/{file_name} is not in analysis_plan.md")
    with open(PROJECT_DIR / "models" / f"class_model_{name}.json", encoding="utf-8") as f:
        model = json.load(f)
    if model["sessions"] != list(earlier):
        raise SystemExit(f"models/class_model_{name}.json was fitted to other sessions: {', '.join(model['sessions'])}")
    statements = pd.read_csv(PROJECT_DIR / "models" / f"class_statements_{name}.csv")
    return model, statements


def prospective_model(pool):
    """The frozen analysis on which the newest session of the pool is held out (rule 14): the model
    and the statements frozen for exactly the pool's other sessions, as load_frozen reads them.
    None ("no prospective fold") where models/ holds neither file of that analysis and
    analysis_plan.md names neither. Where one of them is there or named, load_frozen stops the run
    if a file is missing, has no SHA-256 in analysis_plan.md, or is of other sessions. Raises
    ValueError for a pool of one session, which has no other sessions to name (dataset_name)."""
    earlier = training_sessions(pool, newest_session(pool))
    name = dataset_name(earlier)
    plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    found = False
    for file_name in [f"class_model_{name}.json", f"class_statements_{name}.csv"]:
        if (PROJECT_DIR / "models" / file_name).exists() or f"models/{file_name}" in plan_text:
            found = True
    if not found:
        return None
    return load_frozen(earlier)


def run_fold(training, name):
    """A refitted fold (rule 14): the fits, the intermediate-class check and the statements of the
    training sessions, made by classes.py, intermediate_check.py and class_statements.py and
    written under the fold's name."""
    classes.main(training, name)
    intermediate_check.main(training, name)
    class_statements.main(training, name)


def class_counts(labels, classes_count):
    """How many units carry each class 1 .. classes_count."""
    counts = []
    for k in range(1, classes_count + 1):
        counts.append(int(np.sum(labels == k)))
    return counts


def class_shares_p(earlier_labels, new_labels, classes_count, seed):
    """p of the class shares differing between the earlier and the new units. Fisher's exact test
    for two classes. For more: the chi-square statistic of the sessions-by-classes table against
    the same statistic after SHARE_SHUFFLES shuffles of which units are new,
    p = (1 + shuffles at least as large) / (1 + shuffles). NaN for one class."""
    if classes_count < 2:
        return np.nan
    table = np.array([class_counts(earlier_labels, classes_count), class_counts(new_labels, classes_count)])
    if classes_count == 2:
        return float(stats.fisher_exact(table).pvalue)
    observed = stats.chi2_contingency(table, correction=False).statistic
    pooled = np.concatenate([earlier_labels, new_labels])
    rng = np.random.default_rng(seed)
    reached = 0
    for shuffle in range(SHARE_SHUFFLES):
        shuffled = rng.permutation(pooled)
        shuffled_table = np.array([
            class_counts(shuffled[: len(earlier_labels)], classes_count),
            class_counts(shuffled[len(earlier_labels):], classes_count),
        ])
        if stats.chi2_contingency(shuffled_table, correction=False).statistic >= observed - 1e-12:
            reached += 1
    return (1 + reached) / (1 + SHARE_SHUFFLES)


def unmatched_p(unmatched_units, new_units, threshold_units, rank):
    """One-sided p of at least this many of the new units being unmatched, if the new units were
    like the frozen model's own. The threshold is the rank-th smallest of threshold_units
    distances, so the share of like units beyond it follows a beta distribution and their number
    among the new units a beta-binomial one. The chances of this many unmatched units and of
    every larger number are added up, which keeps a very small p (one minus the chance of fewer
    would lose it)."""
    counts = np.arange(unmatched_units, new_units + 1)
    chances = stats.betabinom.pmf(counts, new_units, threshold_units - rank + 1, rank)
    return float(min(1.0, chances.sum()))


def unit_log_densities(points, numbers):
    """The log-density of each point under a mixture."""
    return special.logsumexp(class_log_densities(points, numbers), axis=1)


def held_out_gain(smaller, larger, points, seed):
    """How much better the larger of two frozen mixtures predicts new units than the smaller: the
    mean over the units of the difference in log-density. Returns a dict: the gain, its 95%
    interval and one-sided p from GAIN_RESAMPLES resamples of the units (p = (1 + resampled means
    at or below 0) / (1 + resamples)), and the share of the summed gain that the LARGEST_UNITS
    units with the largest gains contribute (NaN if the summed gain is not positive; above 1 when
    the other units together lose)."""
    gains = unit_log_densities(points, larger) - unit_log_densities(points, smaller)
    rng = np.random.default_rng(seed)
    means = np.zeros(GAIN_RESAMPLES)
    for resample in range(GAIN_RESAMPLES):
        means[resample] = np.mean(rng.choice(gains, size=len(gains)))
    share = np.nan
    if gains.sum() > 0:
        share = float(np.sort(gains)[-LARGEST_UNITS:].sum() / gains.sum())
    return {
        "gain": float(np.mean(gains)),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "p": float((1 + np.sum(means <= 0)) / (1 + GAIN_RESAMPLES)),
        "share_of_largest": share,
    }


def session_classifier(earlier_points, new_points, seed):
    """How well the new units can be told from the earlier ones: the balanced accuracy of a
    logistic regression with balanced class weights (stratified CLASSIFIER_FOLDS-fold, repeated
    CLASSIFIER_REPEATS times) and its p against CLASSIFIER_SHUFFLES shuffles of which units are
    new. Returns a dict: the accuracy, its p, and the shuffles and repeats that were run."""
    points = np.vstack([earlier_points, new_points])
    is_new = np.array([0] * len(earlier_points) + [1] * len(new_points))
    folds = RepeatedStratifiedKFold(n_splits=CLASSIFIER_FOLDS, n_repeats=CLASSIFIER_REPEATS, random_state=seed)
    accuracy, shuffled, p = permutation_test_score(
        LogisticRegression(class_weight="balanced", max_iter=1000), points, is_new,
        scoring="balanced_accuracy", cv=folds, n_permutations=CLASSIFIER_SHUFFLES, random_state=seed,
    )
    return {
        "classifier_accuracy": float(accuracy), "classifier_p": float(p),
        "classifier_shuffles": len(shuffled), "classifier_repeats": folds.get_n_splits() // CLASSIFIER_FOLDS,
    }


def refit(points, counts, seed, level, valley_limit, frozen_two):
    """The new units fitted on their own. Returns a dict: their two readings under the setting,
    the number of classes by BIC and the first test's p behind them, how many simulated data sets
    they rest on and how many stability subsets (empty where none were drawn), the seed of the
    fits, and the adjusted Rand index of their own two-class labels against the frozen two-class
    mixture's labels of the same units."""
    numbers, fits = decide(points, counts, seed, TEST_REPEATS, SUBSETS, None)
    check_reading = ""
    if not np.isnan(numbers["claimed_classes"]):
        check_reading = "pending"  # the intermediate-class check is not run on a session alone
    readings = statement(numbers, level, valley_limit, check_reading)
    own_labels = hard_labels(points, fits[2])
    frozen_labels = hard_labels(points, frozen_two)
    subsets = np.nan  # the stability subsets the readings rest on, where any were drawn
    if not (np.isnan(numbers["two_share"]) and np.isnan(numbers["many_share"])):
        subsets = SUBSETS
    return {
        "new_reading_1": readings["reading_1"], "new_reading_2": readings["reading_2"],
        "new_bic_classes": numbers["bic_classes"], "new_p_one_two": numbers["p_one_two"],
        "new_drawn_one_two": numbers["drawn_one_two"], "new_subsets": subsets, "refit_seed": seed,
        "rand_index": float(adjusted_rand_score(frozen_labels, own_labels)),
    }


def verdict(frozen_reading, new_reading, rand_index):
    """Whether the frozen two classes are seen again in the new session."""
    if frozen_reading != "two classes":
        return "nothing to replicate"
    if new_reading == "two classes" and rand_index >= REPLICATED_RAND:
        return "replicated"
    return "not replicated"


def shares_text(counts):
    """Class counts as text, e.g. "class 1: 21 (0.41); class 2: 30 (0.59)"."""
    parts = []
    for k, count in enumerate(counts):
        parts.append(f"class {k + 1}: {count} ({count / sum(counts):.2f})")
    return "; ".join(parts)


def fit_points(table, analysis, fit, scaling):
    """The main units of one area that have every feature of an analysis: (their rows of the
    table, their scaled points, the number of the area's main units that lack a feature)."""
    points = classes.to_points(table, analysis, scaling)
    members = (versions(table)[classes.MAIN] & classes.in_fit(table, fit)).to_numpy()
    measured = ~np.isnan(points).any(axis=1)
    positions = np.flatnonzero(members & measured)
    return table.iloc[positions].reset_index(drop=True), points[positions], int(np.sum(members & ~measured))


def not_tested_reason(analysis, fit, new_session, units, lacking, reliability, adopted):
    """Why an analysis is not tested on the new session in one area, or "" if it is. In this
    order: the area has fewer than MIN_TRANSFER_UNITS main units (rule 14); more than 5% of them
    lack a feature of the analysis (rule 1); or the analysis makes no claim there, because a
    feature's reliability in the new session is below 0.8 or the new units are more than twice
    the largest calibrated size (rules 13 and 11). `units` are the area's main units that have
    every feature and `lacking` those that do not."""
    if units + lacking < MIN_TRANSFER_UNITS:
        return f"not tested: fewer than {MIN_TRANSFER_UNITS} main units"
    if lacking / (units + lacking) > classes.MAX_MISSING_SHARE:
        return f"not tested: {lacking} of {units + lacking} main units lack a feature"
    reason = no_claim_reason(analysis, fit, units, [new_session], reliability, adopted)
    if reason != "":
        return f"no claim: {reason}"
    return ""


def transfer(saved, earlier_points, new_points, seed):
    """The frozen model's classes for the new units, against those of the earlier units.

    `saved` is one fit of the frozen model. Returns (entries for the replication table, each new
    unit's class and marks, the frozen mixture): the class counts of the earlier and the new
    units, the p of their shares differing, and the new units that are unmatched with their p.
    """
    numbers = classes.from_plain(saved["numbers"][str(saved["chosen"])])
    threshold = saved["unmatched"]["threshold"]
    assigned = classes.assign(numbers, new_points, threshold)
    earlier_labels = hard_labels(earlier_points, numbers) + 1
    new_labels = assigned["class"].to_numpy()
    entries = {
        "earlier_classes": shares_text(class_counts(earlier_labels, saved["chosen"])),
        "new_classes": shares_text(class_counts(new_labels, saved["chosen"])),
        "class_shares_p": class_shares_p(earlier_labels, new_labels, saved["chosen"], seed),
        "unmatched_units": int(assigned["unmatched"].sum()),
        "unmatched_share": float(assigned["unmatched"].mean()),
        "unmatched_p": np.nan,
    }
    if threshold is not None:
        entries["unmatched_p"] = unmatched_p(
            entries["unmatched_units"], len(new_points), saved["unmatched"]["units"], saved["unmatched"]["rank"]
        )
    return entries, assigned, numbers


def gain_entries(saved, new_points, seed):
    """The held-out gain of the frozen two-class mixture over the one-class one, and of the
    three-class over the two-class one where three classes were fitted, as entries for the
    replication table."""
    entries = {}
    for smaller, larger, label in [("1", "2", "two_over_one"), ("2", "3", "three_over_two")]:
        if larger not in saved["numbers"]:
            continue
        gain = held_out_gain(
            classes.from_plain(saved["numbers"][smaller]), classes.from_plain(saved["numbers"][larger]),
            new_points, seed + int(larger),
        )
        for key, value in gain.items():
            entries[f"gain_{label}_{key}"] = value
    return entries


def plot_transfer(ax, analysis, fit, numbers, scaling, units, assigned):
    """One panel: the new units by their transferred class over the frozen classes' 2 SD
    ellipses, trough-to-peak against the analysis's second feature. Unmatched units are crosses."""
    names = classes.ANALYSES[analysis]
    logs = classes.log_features(units, names)
    labels = assigned["class"].to_numpy()
    unmatched = assigned["unmatched"].to_numpy()
    for k in range(len(numbers["weights"])):
        colour = classes.CLASS_COLOURS[k]
        matched = (labels == k + 1) & ~unmatched
        beyond = (labels == k + 1) & unmatched
        ax.scatter(logs[names[0]][matched], logs[names[1]][matched], s=14, color=colour, label=f"class {k + 1}")
        ax.scatter(logs[names[0]][beyond], logs[names[1]][beyond], s=30, color=colour, marker="x")
        classes.draw_class_ellipse(ax, numbers, k, 0, 1, scaling, names, colour)
    ax.set_xlabel(f"log10 {names[0]}")
    if names[1] in classes.NEGATIVE_FEATURES:
        ax.set_ylabel(f"log10 size of {names[1]}")  # a downward slope: the log is taken of its size
    else:
        ax.set_ylabel(f"log10 {names[1]}")
    ax.set_title(f"{analysis}, {fit}: {len(units)} new units, {int(unmatched.sum())} unmatched", fontsize=9)
    ax.legend(fontsize=7)


def plot_panels(new_session, panels, scaling):
    """The figure of the transfers: one panel per analysis and area, as plot_transfer draws it."""
    if len(panels) == 0:
        return
    columns = min(3, len(panels))
    panel_rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(panel_rows, columns, figsize=(5 * columns, 4.2 * panel_rows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (analysis, fit, numbers, units, assigned) in zip(axes.flat, panels):
        ax.set_visible(True)
        plot_transfer(ax, analysis, fit, numbers, scaling, units, assigned)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"class_replication_{new_session}.png", dpi=110)
    plt.close(fig)


def main(pool):
    """Hold out each session of the pool in turn (rule 14), in the pool's order. The newest session
    is held out on the analysis frozen for exactly the other sessions, where there is one
    (prospective_model); every other session, and the newest where there is none, on a refitted
    fold made by run_fold under fold_name. The run stops before any fold if the pool has fewer
    than two sessions, if a session is not in the pool, if one other than the first has no chain
    table against the first or one with a blocking row, or if a file of the analysis frozen for
    the other sessions is in models/ or named in analysis_plan.md while one of its files is
    missing or has no SHA-256 there, or its model is of other sessions (prospective_model)."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    if len(pool) < 2:
        raise SystemExit("A session is held out only from a pool of two or more sessions")
    classes.require_same_chain(pool)
    prospective = prospective_model(pool)
    for held_out in pool:
        training = training_sessions(pool, held_out)
        if held_out == newest_session(pool):
            if prospective is not None:
                print(f"{held_out}: the prospective fold, on the analysis frozen for {dataset_name(training)}", flush=True)
                continue
            print(f"{held_out}: no prospective fold", flush=True)
        name = fold_name(pool, held_out)
        print(f"{held_out}: refitted fold {name}", flush=True)
        run_fold(training, name)


if __name__ == "__main__":
    main(pool_from_command_line())
