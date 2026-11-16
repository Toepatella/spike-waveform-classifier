"""Each session of the pool held out in turn (analysis_plan.md, Objective 1, rule 14). The newest
session is held out on the analysis frozen for exactly the pool's other sessions (the prospective
fold), read from models/; every other session, and the newest where no such analysis is frozen,
on a refitted fold: the pooled analysis of the other sessions, made by classes.py,
intermediate_check.py and class_statements.py under the fold's name. In each fold the training
model labels the held-out units, its mixtures are scored on them, a classifier tries to tell them
from the training units, and they are fitted on their own. The rows of every fold go to
outputs/class_replication_<pool>.csv, with a figure, and the verdicts of each analysis and area
to outputs/class_replication_summary_<pool>.csv.

`replication.py <first session> <last session>`: the pool."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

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
from class_calibration import adopted_settings, file_hash
from class_rules import decide, statement
from class_statements import (
    DETECTION_COLUMNS, PROCESSES, SUBSETS, TEST_REPEATS, detection_rates, load_reliability, no_claim_reason,
    write_table,
)
from freeze import frozen_file_names
from load_data import OUTPUT_DIR, PROJECT_DIR
from mixture import class_log_densities, eligible_class_counts, hard_labels
from report import versions
from sessions import dataset_name, fold_name, pool_from_command_line

MIN_TRANSFER_UNITS = 10  # an area of the held-out session is tested with at least this many main units
REPLICATED_RAND = 0.8  # the least adjusted Rand index of a replication: the refit's, and the training and pooled labels'
SHARE_SHUFFLES = 9999  # shuffles behind the p of class shares with more than two classes
GAIN_RESAMPLES = 9999  # resamples of the held-out units behind the held-out gain's interval and p
LARGEST_UNITS = 5  # the share of the gain from this many units with the largest gains is reported
CLASSIFIER_FOLDS = 10
CLASSIFIER_REPEATS = 10
CLASSIFIER_SHUFFLES = 1999
DIFFER_LEVEL = 0.05  # sessions differ: the classifier's p is at or below this
THIRD_CLASS_LEVEL = 0.05  # a third class held out: the gain of three classes over two has a p at or below this
REPLICATION_SEED = 500_000_000  # added to a fit's seed: apart from every seed of the class scripts' own fits
CANDIDATE = "more than two classes (candidate)"  # reading 2 of a third class (rule 10), as class_rules writes it
PENDING = "more than two classes (candidate), intermediate-class check pending"
REPLICATION_COLUMNS = (
    [
        "analysis", "fit", "held_out_session", "training_analysis", "prospective", "training_classes",
        "training_reading_1", "training_reading_2", "held_out_units", "held_out_no_features", "verdict",
        "testable_two", "testable_three", "training_units_classes", "held_out_classes", "class_shares_p",
        "unmatched_units", "unmatched_share", "unmatched_p",
    ]
    + [f"gain_two_over_one_{entry}" for entry in ["gain", "low", "high", "p", "share_of_largest"]]
    + [f"gain_three_over_two_{entry}" for entry in ["gain", "low", "high", "p", "share_of_largest"]]
    + [
        "classifier_accuracy", "classifier_p", "classifier_shuffles", "classifier_repeats", "sessions_differ",
        "held_out_reading_1", "held_out_reading_2", "held_out_failed_condition", "held_out_bic_classes",
        "held_out_icl_classes", "held_out_p_one_two", "held_out_drawn_one_two", "held_out_gain_one_two",
        "held_out_two_valley", "held_out_two_share", "held_out_two_overlap", "held_out_p_two_three",
        "held_out_drawn_two_three", "held_out_gain_two_three", "held_out_fits_gain_two_three",
        "held_out_claimed_classes", "held_out_many_valley", "held_out_many_share", "held_out_many_overlap",
        "held_out_subsets", "refit_seed", "rand_index", "training_rand_index_two", "training_rand_index_three",
    ]
    + list(DETECTION_COLUMNS)
)
SUMMARY_COLUMNS = [
    "analysis", "fit", "pooled_reading_1", "pooled_reading_2", "prospective_session", "prospective_reading_1",
    "prospective_reading_2", "folds", "testable_folds", "replicated_folds", "two_classes", "two_classes_folds",
    "more_than_two", "fold_verdicts", "fold_detection",
]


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
    """The model and the statements frozen for the analysis of exactly these sessions, in this
    order. Stops the run unless every file that freeze.py copies for that analysis (its model and
    its statements, and from two sessions on the two tables of its folds) is in models/ with the
    SHA-256 of its text written in analysis_plan.md, and unless the model was fitted to exactly
    those sessions."""
    name = dataset_name(earlier)
    plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    for file_name in frozen_file_names(earlier):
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
    None ("no prospective fold") where models/ holds none of the files that freeze.py copies for
    that analysis and analysis_plan.md names none. Where one of them is there or named,
    load_frozen stops the run if a file is missing, has no SHA-256 in analysis_plan.md, or is of
    other sessions. Raises ValueError for a pool of one session, which has no other sessions to
    name (dataset_name)."""
    earlier = training_sessions(pool, newest_session(pool))
    plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    found = False
    for file_name in frozen_file_names(earlier):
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


def class_shares_p(training_labels, held_out_labels, classes_count, seed):
    """p of the class shares differing between the training and the held-out units. Fisher's exact
    test for two classes. For more: the chi-square statistic of the sessions-by-classes table
    against the same statistic after SHARE_SHUFFLES shuffles of which units are held out,
    p = (1 + shuffles at least as large) / (1 + shuffles). NaN for one class."""
    if classes_count < 2:
        return np.nan
    table = np.array([class_counts(training_labels, classes_count), class_counts(held_out_labels, classes_count)])
    if classes_count == 2:
        return float(stats.fisher_exact(table).pvalue)
    observed = stats.chi2_contingency(table, correction=False).statistic
    pooled = np.concatenate([training_labels, held_out_labels])
    rng = np.random.default_rng(seed)
    reached = 0
    for shuffle in range(SHARE_SHUFFLES):
        shuffled = rng.permutation(pooled)
        shuffled_table = np.array([
            class_counts(shuffled[: len(training_labels)], classes_count),
            class_counts(shuffled[len(training_labels):], classes_count),
        ])
        if stats.chi2_contingency(shuffled_table, correction=False).statistic >= observed - 1e-12:
            reached += 1
    return (1 + reached) / (1 + SHARE_SHUFFLES)


def unmatched_p(unmatched_units, held_out_units, threshold_units, rank):
    """One-sided p of at least this many of the held-out units being unmatched, if the held-out
    units were like the training model's own. The threshold is the rank-th smallest of
    threshold_units distances, so the share of like units beyond it follows a beta distribution
    and their number among the held-out units a beta-binomial one. The chances of this many
    unmatched units and of every larger number are added up, which keeps a very small p (one
    minus the chance of fewer would lose it)."""
    counts = np.arange(unmatched_units, held_out_units + 1)
    chances = stats.betabinom.pmf(counts, held_out_units, threshold_units - rank + 1, rank)
    return float(min(1.0, chances.sum()))


def unit_log_densities(points, numbers):
    """The log-density of each point under a mixture."""
    return special.logsumexp(class_log_densities(points, numbers), axis=1)


def held_out_gain(smaller, larger, points, seed):
    """How much better the larger of two training mixtures predicts the held-out units than the
    smaller: the mean over the units of the difference in log-density. Returns a dict: the gain,
    its 95% interval and one-sided p from GAIN_RESAMPLES resamples of the units (p = (1 +
    resampled means at or below 0) / (1 + resamples)), and the share of the summed gain that the
    LARGEST_UNITS units with the largest gains contribute (NaN if the summed gain is not
    positive; above 1 when the other units together lose)."""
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


def session_classifier(training_points, held_out_points, seed):
    """How well the held-out units can be told from the training units: the balanced accuracy of a
    logistic regression with balanced class weights (stratified CLASSIFIER_FOLDS-fold, repeated
    CLASSIFIER_REPEATS times) and its p against CLASSIFIER_SHUFFLES shuffles of which units are
    held out. Returns a dict: the accuracy, its p, and the shuffles and repeats that were run."""
    points = np.vstack([training_points, held_out_points])
    is_held_out = np.array([0] * len(training_points) + [1] * len(held_out_points))
    folds = RepeatedStratifiedKFold(n_splits=CLASSIFIER_FOLDS, n_repeats=CLASSIFIER_REPEATS, random_state=seed)
    accuracy, shuffled, p = permutation_test_score(
        LogisticRegression(class_weight="balanced", max_iter=1000), points, is_held_out,
        scoring="balanced_accuracy", cv=folds, n_permutations=CLASSIFIER_SHUFFLES, random_state=seed,
    )
    return {
        "classifier_accuracy": float(accuracy), "classifier_p": float(p),
        "classifier_shuffles": len(shuffled), "classifier_repeats": folds.get_n_splits() // CLASSIFIER_FOLDS,
    }


def refit(points, counts, seed, level, valley_limit, training_two):
    """The held-out units fitted on their own. Returns a dict: their two readings under the
    setting, and the first condition that failed where reading 2 is a third component not shown
    to be a class (rule 10; "" otherwise); the numbers of classes by BIC and by ICL; the first
    test's p, the simulated data sets it rests on and its gain; the valley of the two-class fit
    and its stability (the share of the stability subsets that choose two classes or more, and
    the lowest of its classes' mean Jaccard overlaps over those subsets); the second test's p,
    data sets and gain, with the gain between the fits of two and three classes beside it (empty
    where the second test was not run); the classes claimed (the smaller of the choices by BIC and
    by ICL, where it is three or more and the second test rejects at the loosest level), their
    largest valley ratio and their stability (empty where not computed); how many stability
    subsets the readings rest on (empty where none were drawn); the seed of the fits; and the
    adjusted Rand index of their own two-class labels against the training two-class mixture's
    labels of the same units."""
    numbers, fits = decide(points, counts, seed, TEST_REPEATS, SUBSETS, None)
    check_reading = ""
    if not np.isnan(numbers["claimed_classes"]):
        check_reading = "pending"  # the intermediate-class check is not run on a session alone
    readings = statement(numbers, level, valley_limit, check_reading)
    own_labels = hard_labels(points, fits[2])
    training_labels = hard_labels(points, training_two)
    subsets = np.nan  # the stability subsets the readings rest on, where any were drawn
    if not (np.isnan(numbers["two_share"]) and np.isnan(numbers["many_share"])):
        subsets = SUBSETS
    fits_gain_two_three = np.nan  # the gain between the fits of two and three classes, as the statements give it
    if not np.isnan(numbers["gain_two_three"]):  # the second test was run
        fits_gain_two_three = 2 * (fits[3]["log_likelihood"] - fits[2]["log_likelihood"])
    return {
        "held_out_reading_1": readings["reading_1"], "held_out_reading_2": readings["reading_2"],
        "held_out_failed_condition": readings["failed_condition"],
        "held_out_bic_classes": numbers["bic_classes"], "held_out_icl_classes": numbers["icl_classes"],
        "held_out_p_one_two": numbers["p_one_two"], "held_out_drawn_one_two": numbers["drawn_one_two"],
        "held_out_gain_one_two": numbers["gain_one_two"], "held_out_two_valley": numbers["two_valley"],
        "held_out_two_share": numbers["two_share"], "held_out_two_overlap": numbers["two_overlap"],
        "held_out_p_two_three": numbers["p_two_three"], "held_out_drawn_two_three": numbers["drawn_two_three"],
        "held_out_gain_two_three": numbers["gain_two_three"], "held_out_fits_gain_two_three": fits_gain_two_three,
        "held_out_claimed_classes": numbers["claimed_classes"], "held_out_many_valley": numbers["many_valley"],
        "held_out_many_share": numbers["many_share"], "held_out_many_overlap": numbers["many_overlap"],
        "held_out_subsets": subsets, "refit_seed": seed,
        "rand_index": float(adjusted_rand_score(training_labels, own_labels)),
    }


def fold_verdict(row):
    """A tested row's verdict on the pooled two classes (rule 14). A row that is not a testable
    fold says why: its training analysis makes no claim there, or two classes are not eligible in
    the held-out session alone, so that no refit was run. (A fit that classes.py saves always has
    two classes eligible, so a training analysis with two classes not eligible has no fit there,
    and its row is not tested.) A testable fold replicates them when the training reading 1 is
    "two classes", the refit's reading 1 is "two classes", the refit's adjusted Rand index is
    REPLICATED_RAND or more, and so is that of the training model's and the pooled analysis's
    two-class labels of the training units; otherwise it is "not replicated", with the first of
    these conditions that failed."""
    if row["training_reading_1"] == "no claim":
        return "not testable: the training analysis makes no claim there"
    if "held_out_reading_1" not in row:
        return "refit not run: two classes are not eligible in the held-out session alone"
    if row["training_reading_1"] != "two classes":
        return "not replicated: the training reading 1 is not two classes"
    if row["held_out_reading_1"] != "two classes":
        return "not replicated: the refit's reading 1 is not two classes"
    if not row["rand_index"] >= REPLICATED_RAND:
        return "not replicated: the refit's adjusted Rand index is under 0.8"
    if not row["training_rand_index_two"] >= REPLICATED_RAND:
        return "not replicated: the training and the pooled two-class labels agree under 0.8"
    return "replicated"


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


def not_tested_reason(analysis, fit, held_out_session, units, lacking, reliability, adopted):
    """Why an analysis is not tested on the held-out session in one area, or "" if it is. In this
    order: the area has fewer than MIN_TRANSFER_UNITS main units (rule 14); more than 5% of them
    lack a feature of the analysis (rule 1); or the analysis makes no claim there, because a
    feature's reliability in the held-out session is below 0.8 or its units are more than twice
    the largest calibrated size (rules 13 and 11). `units` are the area's main units that have
    every feature and `lacking` those that do not."""
    if units + lacking < MIN_TRANSFER_UNITS:
        return f"not tested: fewer than {MIN_TRANSFER_UNITS} main units"
    if lacking / (units + lacking) > classes.MAX_MISSING_SHARE:
        return f"not tested: {lacking} of {units + lacking} main units lack a feature"
    reason = no_claim_reason(analysis, fit, units, [held_out_session], reliability, adopted)
    if reason != "":
        return f"no claim: {reason}"
    return ""


def transfer(saved, training_points, held_out_points, seed):
    """The training model's classes for the held-out units, against those of the training units.

    `saved` is one fit of the training model. Returns (entries for the fold's row, each held-out
    unit's class and marks, the training mixture): the class counts of the training and the
    held-out units, the p of their shares differing, and the held-out units that are unmatched
    with their p.
    """
    numbers = classes.from_plain(saved["numbers"][str(saved["chosen"])])
    threshold = saved["unmatched"]["threshold"]
    assigned = classes.assign(numbers, held_out_points, threshold)
    training_labels = hard_labels(training_points, numbers) + 1
    held_out_labels = assigned["class"].to_numpy()
    entries = {
        "training_units_classes": shares_text(class_counts(training_labels, saved["chosen"])),
        "held_out_classes": shares_text(class_counts(held_out_labels, saved["chosen"])),
        "class_shares_p": class_shares_p(training_labels, held_out_labels, saved["chosen"], seed),
        "unmatched_units": int(assigned["unmatched"].sum()),
        "unmatched_share": float(assigned["unmatched"].mean()),
        "unmatched_p": np.nan,
    }
    if threshold is not None:
        entries["unmatched_p"] = unmatched_p(
            entries["unmatched_units"], len(held_out_points), saved["unmatched"]["units"], saved["unmatched"]["rank"]
        )
    return entries, assigned, numbers


def gain_entries(saved, held_out_points, seed):
    """The held-out gain of the training two-class mixture over the one-class one, and of the
    three-class over the two-class one where three classes were fitted, as entries for the fold's
    row."""
    entries = {}
    for smaller, larger, label in [("1", "2", "two_over_one"), ("2", "3", "three_over_two")]:
        if larger not in saved["numbers"]:
            continue
        gain = held_out_gain(
            classes.from_plain(saved["numbers"][smaller]), classes.from_plain(saved["numbers"][larger]),
            held_out_points, seed + int(larger),
        )
        for key, value in gain.items():
            entries[f"gain_{label}_{key}"] = value
    return entries


def training_rand_index(model, pooled_model, analysis, fit, training_table, classes_count):
    """The adjusted Rand index between the training model's and the pooled analysis's
    classes_count-class labels of the training units of one fit (its main units that have every
    feature of the analysis), each model's labels taken from the points scaled with that model's
    own constants. NaN where either model has no mixture of that many classes there."""
    if fit not in pooled_model["fits"][analysis]:
        return np.nan
    own = model["fits"][analysis][fit]["numbers"]
    pooled = pooled_model["fits"][analysis][fit]["numbers"]
    if str(classes_count) not in own or str(classes_count) not in pooled:
        return np.nan
    units, own_points, lacking = fit_points(training_table, analysis, fit, model["scaling"])
    units, pooled_points, lacking = fit_points(training_table, analysis, fit, pooled_model["scaling"])
    own_labels = hard_labels(own_points, classes.from_plain(own[str(classes_count)]))
    pooled_labels = hard_labels(pooled_points, classes.from_plain(pooled[str(classes_count)]))
    return float(adjusted_rand_score(own_labels, pooled_labels))


def read_statements(name):
    """The statements table that class_statements.py wrote under `name`. Stops the run if there is
    none."""
    path = OUTPUT_DIR / f"class_statements_{name}.csv"
    if not path.exists():
        raise SystemExit(f"outputs/{path.name} is missing: run class_statements.py first")
    return pd.read_csv(path)


def main_statement(statements, analysis, fit):
    """The main version's row of one analysis and area in a statements table, or None if it has
    none (the analysis was not fitted there)."""
    chosen = statements[
        (statements.analysis == analysis) & (statements.fit == fit) & (statements.version == classes.MAIN)
    ]
    if len(chosen) == 0:
        return None
    return chosen.iloc[0]


def pooled_analysis(pool):
    """The pooled analysis of the pool, as the class scripts wrote it in outputs/: (its model, its
    statements). Stops the run if either is missing, if the model was fitted to other sessions
    than the pool or to its sessions in another order (a pool's name holds only its first and its
    last session), or if a reading of the statements failed ("error"), as freeze.py does."""
    pool_name = dataset_name(pool)
    model = classes.load_model(pool_name)
    if model["sessions"] != list(pool):
        raise SystemExit(
            f"outputs/class_model_{pool_name}.json was fitted to {', '.join(model['sessions'])}, not to the pool: "
            "run the class scripts again"
        )
    statements = read_statements(pool_name)
    if (statements.reading_1 == "error").any():
        raise SystemExit("A reading in the pooled statements failed: run class_statements.py again before replication.py")
    return model, statements


def held_out_rows(held_out, training, training_name, model, statements, prospective, areas, pooled_model, adopted, workers):
    """Lay out the rows of one fold (rule 14) and start its classifiers and refits: one row per
    analysis with statements and per area of the pool, in that order. A row that is not tested
    holds only its reason: the area is not analysed in the training sessions, the training
    analysis has no fit there, or the held-out session fails a gate (not_tested_reason).
    `model` and `statements` are the training analysis's (the frozen ones for the prospective
    fold); both the held-out and the training units are scaled with the training model's
    constants. Each seed is REPLICATION_SEED plus the training sessions' seed of the fit
    (classes.fit_seed on their list of fits): the transfer's as it is, with 100 and the number of
    classes added for the gains, 200 for the classifier and 1000 for the refit. Returns (rows,
    tasks, panels): `tasks` maps (analysis, fit, "classifier" or "refit") to the task that
    computes it, and `panels` holds what the figure draws of each tested row."""
    reliability = load_reliability([held_out])
    held_out_table = classes.load_table([held_out])
    training_table = classes.load_table(training)
    fits_listed = classes.fit_names(training)
    versions_listed = list(versions(held_out_table))
    training_areas = classes.analysed_areas(training)
    scaling = model["scaling"]
    rows = []
    tasks = {}
    panels = []
    for analysis in classes.STATEMENT_ANALYSES:
        for fit in areas:
            row = {
                "analysis": analysis, "fit": fit, "held_out_session": held_out, "training_analysis": training_name,
                "prospective": prospective,
            }
            rows.append(row)
            reason = ""
            if fit not in training_areas:
                reason = "not tested: the area is not analysed in the training sessions"
            elif fit not in model["fits"][analysis]:
                reason = "not tested: the training analysis has no fit there"
            else:
                held_out_units, held_out_points, lacking = fit_points(held_out_table, analysis, fit, scaling)
                reason = not_tested_reason(analysis, fit, held_out, len(held_out_points), lacking, reliability, adopted)
            if reason != "":
                row["verdict"] = reason
                print(f"{held_out}, {analysis}, {fit}: {reason}", flush=True)
                continue
            saved = model["fits"][analysis][fit]
            training_row = main_statement(statements, analysis, fit)
            row["training_classes"] = saved["chosen"]
            row["training_reading_1"] = training_row.reading_1
            row["training_reading_2"] = training_row.reading_2
            row["held_out_units"] = len(held_out_points)
            row["held_out_no_features"] = lacking
            training_units, training_points, training_lacking = fit_points(training_table, analysis, fit, scaling)
            seed = REPLICATION_SEED + classes.fit_seed(analysis, fit, classes.MAIN, fits_listed, versions_listed)
            entries, assigned, numbers = transfer(saved, training_points, held_out_points, seed)
            row.update(entries)
            row.update(gain_entries(saved, held_out_points, seed + 100))
            row["training_rand_index_two"] = training_rand_index(model, pooled_model, analysis, fit, training_table, 2)
            row["training_rand_index_three"] = training_rand_index(model, pooled_model, analysis, fit, training_table, 3)
            counts = eligible_class_counts(len(held_out_points), len(classes.ANALYSES[analysis]))
            claims = training_row.reading_1 != "no claim"
            row["testable_two"] = bool(claims and 2 in counts)  # a saved fit has two classes eligible
            row["testable_three"] = bool(claims and 3 in saved["eligible"])
            panels.append((held_out, analysis, fit, numbers, scaling, held_out_units, assigned))
            tasks[(analysis, fit, "classifier")] = workers.submit(
                session_classifier, training_points, held_out_points, seed + 200
            )
            if 2 in counts:
                # the held-out session is read under the setting of the training statements
                tasks[(analysis, fit, "refit")] = workers.submit(
                    refit, held_out_points, counts, seed + 1000, float(training_row.level),
                    float(training_row.valley_limit), classes.from_plain(saved["numbers"]["2"]),
                )
    return rows, tasks, panels


def finish_rows(rows, tasks, adopted):
    """Enter in each tested row of one fold its classifier and refit once they have run, the
    detection rates at its size and its verdict (fold_verdict). A row whose classifier or refit
    failed gets "error" and the reason as its verdict. Returns the number of such rows."""
    errors = 0
    for row in rows:
        key = (row["analysis"], row["fit"])
        if key + ("classifier",) not in tasks:
            continue
        failure = tasks[key + ("classifier",)].exception()  # waits for it
        if failure is None and key + ("refit",) in tasks:
            failure = tasks[key + ("refit",)].exception()
        if failure is not None:
            errors += 1
            row["verdict"] = f"error: {failure!r}"
            print(f"{row['held_out_session']}, {key[0]}, {key[1]}: {row['verdict']}", flush=True)
            continue
        row.update(tasks[key + ("classifier",)].result())
        row["sessions_differ"] = bool(row["classifier_p"] <= DIFFER_LEVEL)
        if key + ("refit",) in tasks:
            row.update(tasks[key + ("refit",)].result())
        row.update(detection_rates(adopted, len(classes.ANALYSES[row["analysis"]]), row["held_out_units"]))
        row["verdict"] = fold_verdict(row)
        print(f"{row['held_out_session']}, {key[0]}, {key[1]}: {row['verdict']}", flush=True)
    return errors


def unconverged_fits(names):
    """The (analysis name, analysis, fit) triples of the analyses written under these names whose
    fits table marks a mixture of that analysis and fit, in any version, as not converged (rule
    4)."""
    found = set()
    for name in names:
        fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{name}.csv")
        fitted = fits[fits.status == "fitted"]
        for row in fitted[fitted.converged == False].itertuples():  # noqa: E712
            found.add((name, row.analysis, row.fit))
    return found


def rests_on_unconverged(row, pool_name, unconverged):
    """Whether a fold's row rests on a fit marked as not converged: its training analysis's fit of
    the analysis and area, or the pooled analysis's."""
    if (row["training_analysis"], row["analysis"], row["fit"]) in unconverged:
        return True
    return (pool_name, row["analysis"], row["fit"]) in unconverged


def two_class_verdict(fold_rows, pooled_reading_1, pool_name, unconverged):
    """The verdict of one analysis and area on the pooled two classes (rule 14), from the rows of
    every fold there: nothing to replicate unless the pooled reading 1 is "two classes"; waiting
    while a row ended in an error; "not replicated" once a testable fold that rests on no fit
    marked as not converged has failed; waiting while a row rests on such a fit; "replicated"
    when a fold is testable (and so every testable fold replicates); otherwise not tested by
    leaving sessions out."""
    if pooled_reading_1 != "two classes":
        return "nothing to replicate"
    for row in fold_rows:
        if row["verdict"].startswith("error"):
            return "waiting: a fold ended in an error"
    for row in fold_rows:
        failed = row.get("testable_two") is True and row["verdict"] != "replicated"
        if failed and not rests_on_unconverged(row, pool_name, unconverged):
            return "not replicated"
    for row in fold_rows:
        if rests_on_unconverged(row, pool_name, unconverged):
            return "waiting: a fit did not converge (rule 4)"
    for row in fold_rows:
        if row.get("testable_two") is True:
            return "replicated"
    return "not tested by leaving sessions out"


def third_class_verdict(fold_rows, pooled_reading_2, prospective_reading_2, pool_name, unconverged):
    """The verdict of one analysis and area on more than two classes (rule 14), from the rows of
    every fold there and the prospective fold's frozen reading 2 ("" without a prospective
    fold): waiting while either reading 2 has the intermediate-class check pending; no third
    class to replicate unless one of them reads "more than two classes (candidate)"; waiting
    while a row ended in an error, or while the pooled analysis's fit of the analysis and area is
    marked as not converged; "not yet held out" unless the prospective fold is testable for three
    and its frozen reading 2 is the candidate; then "replicated in this animal" or "not
    replicated". The fits of the prospective fold's training analysis are not read: it is
    frozen, and by rule 4 an analysis holding a fit not converged is frozen only after a dated
    note says what is done with it."""
    if PENDING in [pooled_reading_2, prospective_reading_2]:
        return "waiting: the intermediate-class check is pending"
    if CANDIDATE not in [pooled_reading_2, prospective_reading_2]:
        return "no third class to replicate"
    for row in fold_rows:
        if row["verdict"].startswith("error"):
            return "waiting: a fold ended in an error"
    for row in fold_rows:
        if (pool_name, row["analysis"], row["fit"]) in unconverged:
            return "waiting: a fit did not converge (rule 4)"
    prospective_row = None
    for row in fold_rows:
        if row["prospective"]:
            prospective_row = row
    if prospective_row is None or prospective_reading_2 != CANDIDATE or prospective_row.get("testable_three") is not True:
        return "not yet held out"
    gain_p = prospective_row["gain_three_over_two_p"]
    agree = prospective_row["training_rand_index_three"]
    if pooled_reading_2 == CANDIDATE and gain_p <= THIRD_CLASS_LEVEL and agree >= REPLICATED_RAND:
        return "replicated in this animal"
    return "not replicated"


def detection_text(row):
    """A fold row's rates of calling two classes 3, 4 and 5 SD apart at its held-out session's size
    (rule 10), as text such as "3 SD 0.05, 4 SD 0.28, 5 SD 0.93". A rate that is empty (its
    calibration cell not finished, or the row not tested or ended in an error) is left out; ""
    where none is a number."""
    parts = []
    for sd in [3, 4, 5]:
        rate = row.get(f"detect_two_at_{sd}_sd", np.nan)
        if not pd.isna(rate):
            parts.append(f"{sd} SD {rate:.2f}")
    return ", ".join(parts)


def summary_rows(rows, pool_name, pooled_statements, prospective_statements, unconverged):
    """One row per analysis with statements and area of the pool, in the order of the fold rows:
    the pooled analysis's two main readings; the prospective fold's session and its frozen main
    readings (`prospective_statements` is None without a prospective fold); how many folds there
    are, how many are testable for two classes and how many replicate them; the verdicts on two
    classes (with "m of k testable folds (of n)") and on more than two; each fold's verdict; and
    each tested fold's rates of calling two classes 3, 4 and 5 SD apart at its held-out size
    (rule 10; detection_text). Readings of an analysis that was not fitted in the area are
    empty."""
    pairs = []
    for row in rows:
        if (row["analysis"], row["fit"]) not in pairs:
            pairs.append((row["analysis"], row["fit"]))
    summary = []
    for analysis, fit in pairs:
        fold_rows = []
        for row in rows:
            if (row["analysis"], row["fit"]) == (analysis, fit):
                fold_rows.append(row)
        entry = {
            "analysis": analysis, "fit": fit, "pooled_reading_1": "", "pooled_reading_2": "",
            "prospective_session": "", "prospective_reading_1": "", "prospective_reading_2": "",
            "folds": len(fold_rows),
        }
        pooled = main_statement(pooled_statements, analysis, fit)
        if pooled is not None:
            entry["pooled_reading_1"] = pooled.reading_1
            entry["pooled_reading_2"] = pooled.reading_2
        if prospective_statements is not None:
            for row in fold_rows:
                if row["prospective"]:
                    entry["prospective_session"] = row["held_out_session"]
            frozen = main_statement(prospective_statements, analysis, fit)
            if frozen is not None:
                entry["prospective_reading_1"] = frozen.reading_1
                entry["prospective_reading_2"] = frozen.reading_2
        testable = 0
        replicated = 0
        verdicts = []
        detection = []
        for row in fold_rows:
            if row.get("testable_two") is True:
                testable += 1
                if row["verdict"] == "replicated":
                    replicated += 1
            verdicts.append(f"{row['held_out_session']}: {row['verdict']}")
            rates = detection_text(row)
            if rates != "":
                detection.append(f"{row['held_out_session']}: {rates}")
        entry["testable_folds"] = testable
        entry["replicated_folds"] = replicated
        entry["two_classes"] = two_class_verdict(fold_rows, entry["pooled_reading_1"], pool_name, unconverged)
        entry["two_classes_folds"] = f"{replicated} of {testable} testable folds (of {len(fold_rows)})"
        entry["more_than_two"] = third_class_verdict(
            fold_rows, entry["pooled_reading_2"], entry["prospective_reading_2"], pool_name, unconverged
        )
        entry["fold_verdicts"] = "; ".join(verdicts)
        entry["fold_detection"] = "; ".join(detection)
        summary.append(entry)
    return summary


def plot_transfer(ax, held_out, analysis, fit, numbers, scaling, units, assigned):
    """One panel: the held-out units by their transferred class over the training classes' 2 SD
    ellipses, trough-to-peak against the analysis's second feature, both in log10; the ellipses are
    put into log10 with the training model's constants. Unmatched units are crosses."""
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
    title = f"{held_out} held out, {analysis}, {fit}: {len(units)} units, {int(unmatched.sum())} unmatched"
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)


def plot_panels(pool_name, panels):
    """The figure of the transfers of every fold: one panel per tested row (a held-out session,
    analysis and area), as plot_transfer draws it."""
    if len(panels) == 0:
        return
    columns = min(3, len(panels))
    panel_rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(panel_rows, columns, figsize=(5 * columns, 4.2 * panel_rows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (held_out, analysis, fit, numbers, scaling, units, assigned) in zip(axes.flat, panels):
        ax.set_visible(True)
        plot_transfer(ax, held_out, analysis, fit, numbers, scaling, units, assigned)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"class_replication_{pool_name}.png", dpi=110)
    plt.close(fig)


def fold_line(row):
    """One fold's line under its analysis and area's verdicts: the session held out and its
    verdict; for a row with a transfer also its held-out units, its rates of calling two classes
    3, 4 and 5 SD apart at the calibrated size nearest its own where there are any
    (detection_text), its unmatched units with their p where the training model has a threshold,
    and "sessions differ" with the classifier's p where the row is marked (rule 14, *Freezing*:
    the pooled analysis is frozen only after a dated decision on each such row)."""
    details = []
    if "held_out_units" in row:
        details.append(f"{row['held_out_units']} units")
    rates = detection_text(row)
    if rates != "":
        details.append(f"the calibration's rates of calling two classes this many SD apart at the calibrated size nearest this one: {rates}")
    if "unmatched_units" in row:
        unmatched = f"{row['unmatched_units']} unmatched"
        if not pd.isna(row["unmatched_p"]):
            unmatched = unmatched + f", p {row['unmatched_p']:.3g}"
        details.append(unmatched)
    if row.get("sessions_differ") is True:
        details.append(f"sessions differ: classifier p {row['classifier_p']:.3g}")
    line = f"  {row['held_out_session']} held out: {row['verdict']}"
    if len(details) > 0:
        line = line + " (" + "; ".join(details) + ")"
    return line


def print_verdicts(summary, rows, pool):
    """Print each analysis and area's verdicts with each fold's line (fold_line), and then what rule
    14 prints with every verdict, what the unmatched p of a fold depends on (plan, decision 15),
    rule 14's sentence on one animal and, for a pool of two sessions, that the pooled readings are
    not tested out of sample."""
    for entry in summary:
        print(
            f"{entry['analysis']}, {entry['fit']}: two classes {entry['two_classes']} ({entry['two_classes_folds']});"
            f" more than two: {entry['more_than_two']}",
            flush=True,
        )
        for row in rows:
            if (row["analysis"], row["fit"]) == (entry["analysis"], entry["fit"]):
                print(fold_line(row), flush=True)
    print(
        "The folds share training units and seeds, so their results are not independent, and no correction is made"
        " across them; each added session adds a fold whose own refit must read two classes at one session's size,"
        " so 'not replicated' is weak evidence that the classes are absent.",
        flush=True,
    )
    print(
        "Each fold's unmatched threshold depends on the seeded shuffle that splits its training units into 10 folds,"
        " so its unmatched p moves with that shuffle.",
        flush=True,
    )
    print("Sessions from one animal on one track replicate across units, not across animals.", flush=True)
    if len(pool) == 2:
        print("The pooled readings are not tested out of sample: every fold trains on a single session.", flush=True)


def main(pool):
    """Hold out each session of the pool in turn (rule 14), in the pool's order, and write the rows
    of every fold with their figure and the verdicts of each analysis and area. The newest
    session is held out on the analysis frozen for exactly the other sessions, where there is one
    (prospective_model); every other session, and the newest where there is none, on a refitted
    fold made by run_fold under fold_name. The run stops before any fold if the pool has fewer
    than two sessions, if the pool's own analysis is frozen in models/ (its tables are records and
    are not written again), if a session is not in the pool, if one other than the first has no
    chain table against the first or one with a blocking row, if a file of the analysis frozen for
    the other sessions is in models/ or named in analysis_plan.md while one of its files is
    missing or has no SHA-256 there, or its model is not of those sessions in their order
    (prospective_model), or if the pooled analysis's model or statements are not in outputs/, its
    model is not of the pool's sessions in their order, or a reading of its statements failed
    (pooled_analysis). The classifiers and refits of all folds run PROCESSES at a time, each in a
    process of its own on one thread. A row whose classifier or refit fails is written as "error"
    with the reason. The run ends with an error, after the tables are written, if one failed or a
    table had to be written under another name."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    if len(pool) < 2:
        raise SystemExit("A session is held out only from a pool of two or more sessions")
    pool_name = dataset_name(pool)
    classes.refuse_frozen_name(pool_name)
    classes.require_same_chain(pool)
    prospective = prospective_model(pool)
    pooled_model, pooled_statements = pooled_analysis(pool)
    folds = []
    prospective_statements = None
    for held_out in pool:
        training = training_sessions(pool, held_out)
        if held_out == newest_session(pool):
            if prospective is not None:
                print(f"{held_out}: the prospective fold, on the analysis frozen for {dataset_name(training)}", flush=True)
                model, prospective_statements = prospective
                folds.append((held_out, training, dataset_name(training), model, prospective_statements, True))
                continue
            print(f"{held_out}: no prospective fold", flush=True)
        name = fold_name(pool, held_out)
        print(f"{held_out}: refitted fold {name}", flush=True)
        run_fold(training, name)
        folds.append((held_out, training, name, classes.load_model(name), read_statements(name), False))
    settings, adopted = adopted_settings()
    areas = classes.analysed_areas(pool)
    rows = []
    panels = []
    laid_out = []
    errors = 0
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    workers = ProcessPoolExecutor(max_workers=PROCESSES)
    try:
        for held_out, training, training_name, model, statements, is_prospective in folds:
            fold_rows, tasks, fold_panels = held_out_rows(
                held_out, training, training_name, model, statements, is_prospective, areas, pooled_model, adopted,
                workers,
            )
            laid_out.append((fold_rows, tasks))
            panels = panels + fold_panels
        for fold_rows, tasks in laid_out:
            errors = errors + finish_rows(fold_rows, tasks, adopted)
            rows = rows + fold_rows
    finally:
        workers.shutdown(cancel_futures=True)  # after an interrupt: drops the tasks that no process has taken yet
    refitted = [pool_name]
    for held_out, training, training_name, model, statements, is_prospective in folds:
        if not is_prospective:
            refitted.append(training_name)
    summary = summary_rows(rows, pool_name, pooled_statements, prospective_statements, unconverged_fits(refitted))
    unsaved = []
    for table_rows, columns, file_name in [
        (rows, REPLICATION_COLUMNS, f"class_replication_{pool_name}.csv"),
        (summary, SUMMARY_COLUMNS, f"class_replication_summary_{pool_name}.csv"),
    ]:
        written = write_table(table_rows, columns, OUTPUT_DIR / file_name)
        if written != OUTPUT_DIR / file_name:
            unsaved.append(written.name)
    plot_panels(pool_name, panels)
    print_verdicts(summary, rows, pool)
    if errors > 0:
        raise SystemExit(
            f"{errors} rows of the folds could not be tested: see their verdict in class_replication_{pool_name}.csv"
        )
    if len(unsaved) > 0:
        raise SystemExit(f"Written under another name, because the file could not be replaced: {', '.join(unsaved)}")


if __name__ == "__main__":
    main(pool_from_command_line())
