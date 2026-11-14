"""A new session against the classes frozen before it (analysis_plan.md, Objective 1, rule 14).
The session's processing chain is compared with the reference session's; the frozen model labels
the new units; the new session is fitted on its own; the frozen mixtures are scored on the new
units; and a classifier tries to tell the new session from the earlier ones.

`replication.py <new session>`: the earlier sessions are those listed before it in sessions.py."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedStratifiedKFold, permutation_test_score

import classes
from class_calibration import adopted_settings, file_hash
from class_rules import decide, statement
from class_statements import (
    DETECTION_COLUMNS, PROCESSES, SUBSETS, TEST_REPEATS, detection_rates, load_reliability, no_claim_reason,
    write_table,
)
from load_data import OUTPUT_DIR, PROJECT_DIR, load_analyzer, load_metrics, load_processing_chain
from mixture import class_log_densities, eligible_class_counts, hard_labels
from report import versions
from sessions import REFERENCE_SESSION, SESSIONS, dataset_name, is_different_chain

MIN_TRANSFER_UNITS = 10  # an area of the new session is tested with at least this many main units
REPLICATED_RAND = 0.8  # replicated: the refit's classes agree with the frozen ones at least this well
SHARE_SHUFFLES = 9999  # shuffles behind the p of class shares with more than two classes
GAIN_RESAMPLES = 9999  # resamples of the new units behind the held-out gain's interval and p
LARGEST_UNITS = 5  # the share of the gain from this many units with the largest gains is reported
CLASSIFIER_FOLDS = 10
CLASSIFIER_REPEATS = 10
CLASSIFIER_SHUFFLES = 1999
DIFFER_LEVEL = 0.05  # sessions differ: the classifier's p is at or below this
RATE_TOLERANCE_HZ = 1.0  # two sampling rates are the same within this (each probe's clock is calibrated)
REPLICATION_SEED = 500_000_000  # added to a fit's seed: apart from every seed of the rounds' own fits
# Processing steps and stored settings in which any difference from the reference session makes
# the new session a different chain
BLOCKING_STEPS = ["HighpassFilterRecording", "CommonReferenceRecording"]
RECORDED_ONLY = ["saved results", "gain (uV per bit)", "probe", "artifact events"]  # never a different chain
STORED_SETTINGS = {
    "random_spikes": ["max_spikes_per_unit", "method"],
    "waveforms": ["ms_before", "ms_after"],
    "templates": ["ms_before", "ms_after"],
}
# What the probe's own settings say of its built-in high-pass filter and of its reference, site by
# site: fact -> the name the settings are stored under
PROBE_SETTINGS = {"probe's built-in high-pass filter": "ap_hp_filters", "probe's reference": "references"}
CHAIN_COLUMNS = ["probe", "fact", "reference", "new", "blocking"]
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


def earlier_sessions(new_session):
    """The sessions listed before the new one in sessions.py, without those marked as a different
    chain. Stops the run if there is none."""
    known = list(SESSIONS)
    if new_session not in known or known.index(new_session) == 0:
        raise SystemExit(f"Name a session listed after the first one. Known sessions: {', '.join(known)}")
    return [session for session in known[: known.index(new_session)] if not is_different_chain(session)]


def load_frozen(earlier):
    """The model and the statements frozen for the round of the earlier sessions. Stops the run
    unless both files are in models/ with their SHA-256 written in analysis_plan.md."""
    name = dataset_name(earlier)
    plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    for file_name in [f"class_model_{name}.json", f"class_statements_{name}.csv"]:
        if not (PROJECT_DIR / "models" / file_name).exists():
            raise SystemExit(f"models/{file_name} is missing: the round before this session is not frozen")
        if file_hash(f"models/{file_name}") not in plan_text:
            raise SystemExit(f"The SHA-256 of models/{file_name} is not in analysis_plan.md")
    with open(PROJECT_DIR / "models" / f"class_model_{name}.json", encoding="utf-8") as f:
        model = json.load(f)
    statements = pd.read_csv(PROJECT_DIR / "models" / f"class_statements_{name}.csv")
    return model, statements


def sorting_properties(property_keys, metric_columns):
    """The properties saved with a sorting that are compared between sessions (rule 14), in
    alphabetical order: those not named like a column of the session's metrics table. A property
    named like a metric column holds that metric's values as saved with the sorting at its
    curation, which may carry more or fewer of them (their values need not equal the table's);
    the analysis reads the metrics from the table, whose columns are compared in their own
    right."""
    kept = []
    for name in sorted(property_keys):
        if name not in metric_columns:
            kept.append(name)
    return kept


def chain_facts(session, probe):
    """What is compared between sessions for one probe, as {fact: value}: the sampling rate, the
    list of processing steps, the settings of the high-pass filter and of the reference, the
    probe's own built-in filter and reference, how the stored waveforms and templates were cut,
    what the sorted files hold (the kind of sorting, its properties other than copies of the
    session's metrics, the saved results and the metrics table's columns), and three facts that
    are recorded only: the gain, the probe and the number of artifact events."""
    analyzer = load_analyzer(session, probe)
    steps = load_processing_chain(session, probe, analyzer)
    facts = {"sampling rate (Hz)": float(analyzer.sampling_frequency)}
    facts["processing steps"] = " > ".join(name for name, settings in steps)
    for name, settings in steps:
        if name in BLOCKING_STEPS:
            for key, value in settings.items():
                facts[f"{name} {key}"] = str(value)
        if name == "RemoveArtifactsRecording":
            facts["artifact events"] = str(len(settings["list_triggers"][0]))
    for result, keys in STORED_SETTINGS.items():
        settings = analyzer.get_extension(result).params
        for key in keys:
            facts[f"{result} {key}"] = str(settings[key])
    metric_columns = sorted(load_metrics(session, probe).columns)
    facts["kind of sorting"] = type(analyzer.sorting).__name__
    facts["sorting properties"] = ", ".join(sorting_properties(analyzer.sorting.get_property_keys(), metric_columns))
    facts["saved results"] = ", ".join(sorted(analyzer.get_saved_extension_names()))
    facts["metric columns"] = ", ".join(metric_columns)
    gains = np.unique(np.round(analyzer.recording.get_channel_gains(), 4))
    facts["gain (uV per bit)"] = ", ".join(str(gain) for gain in gains)
    probe_notes = analyzer.get_probe().annotations
    facts["probe"] = f"{probe_notes.get('model_name', 'unknown')}, serial {probe_notes.get('serial_number', 'unknown')}"
    site_settings = analyzer.get_probe().contact_annotations
    for fact, stored_name in PROBE_SETTINGS.items():
        if stored_name in site_settings:
            values = np.unique(site_settings[stored_name])  # one value if every site is set alike
            facts[fact] = ", ".join(str(value) for value in values)
    return facts


def filter_and_reference_steps(steps):
    """The steps of a processing chain, written as "a > b > c", that filter or re-reference the
    signal."""
    kept = []
    for name in steps.split(" > "):
        if "Filter" in name or "Reference" in name:
            kept.append(name)
    return kept


def is_blocking(fact, reference_value, new_value):
    """Whether a difference in one fact makes the new session a different chain."""
    if fact == "sampling rate (Hz)":
        return abs(new_value - reference_value) > RATE_TOLERANCE_HZ
    if fact == "processing steps":
        # a filtering or re-referencing step that only one session has; other steps are recorded only
        return filter_and_reference_steps(reference_value) != filter_and_reference_steps(new_value)
    if fact in RECORDED_ONLY:
        return False
    if fact in ["sorting properties", "metric columns"]:
        for item in reference_value.split(", "):
            if item not in new_value.split(", "):
                return True  # something the reference session has is missing
        return False
    return reference_value != new_value


def chain_differences(new_session, reference_session):
    """One row per fact that differs between the new session and the reference session, probe by
    probe, with whether it makes the new session a different chain. A fact that only one session
    has counts as a difference. A probe that the new session lacks is recorded only: it adds no
    units. A probe that only the new session has cannot be compared, so it is a different chain."""
    rows = []
    for probe in SESSIONS[new_session]["probes"]:
        if probe not in SESSIONS[reference_session]["probes"]:
            rows.append({"probe": probe, "fact": "probe recorded", "reference": "no", "new": "yes", "blocking": True})
    for probe in SESSIONS[reference_session]["probes"]:
        if probe not in SESSIONS[new_session]["probes"]:
            rows.append({"probe": probe, "fact": "probe recorded", "reference": "yes", "new": "no", "blocking": False})
            continue
        reference_facts = chain_facts(reference_session, probe)
        new_facts = chain_facts(new_session, probe)
        for fact in list(reference_facts) + [fact for fact in new_facts if fact not in reference_facts]:
            if fact not in reference_facts or fact not in new_facts:
                rows.append({
                    "probe": probe, "fact": fact, "reference": reference_facts.get(fact, "missing"),
                    "new": new_facts.get(fact, "missing"), "blocking": fact not in RECORDED_ONLY,
                })
            elif reference_facts[fact] != new_facts[fact]:
                rows.append({
                    "probe": probe, "fact": fact, "reference": reference_facts[fact], "new": new_facts[fact],
                    "blocking": is_blocking(fact, reference_facts[fact], new_facts[fact]),
                })
    return rows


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


def main(new_session):
    """Test one new session against the round frozen before it. Writes the differences in the
    processing chain and, unless the chain differs, the replication table and figure. The refits
    and the classifiers run PROCESSES at a time, each in a process of its own on one thread. A
    fit whose refit or classifier fails is written as "error" with the reason. The run ends with
    an error, after the table is written, if one failed or the table had to be written under
    another name."""
    earlier = earlier_sessions(new_session)
    model, frozen_statements = load_frozen(earlier)
    differences = pd.DataFrame(chain_differences(new_session, REFERENCE_SESSION), columns=CHAIN_COLUMNS)
    differences.to_csv(OUTPUT_DIR / f"class_replication_chain_{new_session}.csv", index=False)
    if differences.blocking.any():
        print(differences[differences.blocking].to_string(index=False))
        raise SystemExit(
            f"{new_session} is a different chain: it is neither a replication nor pooled. "
            f'Mark it in sessions.py with "different_chain": True'
        )
    settings, adopted = adopted_settings()
    reliability = load_reliability([new_session])
    scaling = model["scaling"]
    new_table = classes.load_table([new_session])
    earlier_table = classes.load_table(earlier)
    fits_listed = classes.fit_names(earlier)
    versions_listed = list(versions(new_table))
    rows = []
    panels = []
    errors = 0
    tasks = {}  # (analysis, fit, "classifier" or "refit") -> the task that computes it
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    pool = ProcessPoolExecutor(max_workers=PROCESSES)
    try:
        for analysis in classes.STATEMENT_ANALYSES:
            for fit in classes.analysed_areas(earlier):
                if fit not in model["fits"][analysis]:
                    continue  # the analysis had not been fitted in this area when the round was frozen
                saved = model["fits"][analysis][fit]
                frozen = frozen_statements[
                    (frozen_statements.analysis == analysis) & (frozen_statements.fit == fit)
                    & (frozen_statements.version == classes.MAIN)
                ].iloc[0]
                new_units, new_points, lacking = fit_points(new_table, analysis, fit, scaling)
                row = {
                    "analysis": analysis, "fit": fit, "frozen_round": dataset_name(earlier), "new_session": new_session,
                    "frozen_classes": saved["chosen"], "frozen_reading_1": frozen.reading_1,
                    "frozen_reading_2": frozen.reading_2, "new_units": len(new_points), "new_no_features": lacking,
                }
                rows.append(row)
                reason = not_tested_reason(analysis, fit, new_session, len(new_points), lacking, reliability, adopted)
                if reason != "":
                    row["verdict"] = reason
                    print(f"{analysis}, {fit}: {reason}", flush=True)
                    continue
                earlier_units, earlier_points, earlier_lacking = fit_points(earlier_table, analysis, fit, scaling)
                seed = REPLICATION_SEED + classes.fit_seed(analysis, fit, classes.MAIN, fits_listed, versions_listed)
                entries, assigned, numbers = transfer(saved, earlier_points, new_points, seed)
                row.update(entries)
                row.update(gain_entries(saved, new_points, seed + 100))
                panels.append((analysis, fit, numbers, new_units, assigned))
                tasks[(analysis, fit, "classifier")] = pool.submit(session_classifier, earlier_points, new_points, seed + 200)
                counts = eligible_class_counts(len(new_points), len(classes.ANALYSES[analysis]))
                if 2 in counts:
                    # the new session is read under the setting of the frozen round
                    tasks[(analysis, fit, "refit")] = pool.submit(
                        refit, new_points, counts, seed + 1000, float(frozen.level), float(frozen.valley_limit),
                        classes.from_plain(saved["numbers"]["2"]),
                    )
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
                print(f"{key[0]}, {key[1]}: {row['verdict']}", flush=True)
                continue
            row.update(tasks[key + ("classifier",)].result())
            row["sessions_differ"] = bool(row["classifier_p"] <= DIFFER_LEVEL)
            if key + ("refit",) in tasks:
                row.update(tasks[key + ("refit",)].result())
                row["verdict"] = verdict(row["frozen_reading_1"], row["new_reading_1"], row["rand_index"])
            else:
                row["verdict"] = "refit not run: two classes are not eligible in the new session alone"
            row.update(detection_rates(adopted, len(classes.ANALYSES[row["analysis"]]), row["new_units"]))
            print(f"{key[0]}, {key[1]}: {row['verdict']}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # after an interrupt: drops the tasks that no process has taken yet
    path = OUTPUT_DIR / f"class_replication_{new_session}.csv"
    written = write_table(rows, REPLICATION_COLUMNS, path)
    plot_panels(new_session, panels, scaling)
    if errors > 0:
        raise SystemExit(f"{errors} fits could not be tested: see verdict in the replication table")
    if written != path:
        raise SystemExit(f"Written under another name, because the file could not be replaced: {written.name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Name the new session")
    main(sys.argv[1])
