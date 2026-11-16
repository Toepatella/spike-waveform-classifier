"""Checks on the outputs: a regression against reference copies of the tables, and independent
recounts of the tables the pipeline and the class scripts write. Each check prints PASS, FAIL or
SKIP with what it found. Tests of the measurement code itself are in tests/.

`checks.py <session>` checks one session and its own class tables, if any; `checks.py <first>
<last>` checks every session of the pool, its chain tables, the class tables of the pooled
analysis and of each refitted fold, the frozen analysis of the prospective fold, and the rows
of every fold with their summary."""

import hashlib
import json
import sys

import diptest
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from features import FEATURES, waveform_features
from good_cells import contamination_from_pairs
from load_data import OUTPUT_DIR, PROJECT_DIR, chain_steps, load_analyzer, load_broadband_provenance
from sessions import SESSIONS, dataset_name, fold_name, sessions_from_command_line

# Copies of the unit table and metric histograms made with commit 0cb6002, before the session
# input, the new columns and Task 2 were added
REFERENCE_DIR = PROJECT_DIR / "reference" / "0cb6002"
# Copies of the tables and the processing record made with commit 05a67d1, before the class code
EARLIER_DIR = PROJECT_DIR / "reference" / "05a67d1"
FORMULA_TOLERANCE = 1e-12
BOUND_TOLERANCE = 1e-9
CLASS_TOLERANCE = 1e-8  # for probabilities, distances and scores recomputed from the saved model

# The rules' numbers as the README states them, written out here rather than imported, so that a
# change to them in the code under test makes a check fail
NARROW_CUT_MS = 0.40
LIKELY_CONTAMINATED_CUT = 0.20
LVR_R_MS = 5.0

# Objective 1's numbers and names as analysis_plan.md states them, written out for the same reason
ANALYSIS_FEATURES = {
    "two_feature": ["trough_to_peak_ms", "peak_decay_ms"],
    "four_feature": ["trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope"],
    "nine_feature": [
        "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope", "peak_decay_ms",
        "falling_phase_ms", "rising_phase_ms", "fall_slope", "rise_slope",
    ],
    "width": ["trough_to_peak_ms"],
}
DOWNWARD_SLOPES = ["fall_slope", "recovery_slope"]  # their log is taken of their size
ALL_AREAS_FIT = "all_areas"
OWN_ELIGIBILITY_VERSIONS = ["strict check", "SNR-only check"]
TESTED_VERSIONS = ["main", "strict check", "SNR-only check"]
UNITS_PER_PARAMETER = 3
MAX_CLASSES = 5
MIN_CLASS_UNITS = 5
UNCERTAIN_BELOW = 0.9
STABLE_SHARE = 0.8
STABLE_OVERLAP = 0.75
SETTINGS = [(0.05, 1.0), (0.05, 0.9), (0.05, 0.8), (0.02, 0.8), (0.01, 0.8)]
GATING_SIZES = {2: [51, 100], 4: [100, 217], 9: [350, 500]}
ONE_CLASS_TRUTHS = ["one_class", "one_skewed", "one_scatter"]
TWO_CLASS_TRUTHS = ["two_classes", "two_skewed", "two_scatter"]
GATING_REPEATS = 300
MAX_FALSE_CALLS = 21
# (fit, variable, how the narrowest class stands against the broadest), as stated before any fit
STATED_DIRECTIONS = [("PFC", "rate_hz", "higher"), ("CA3", "rate_hz", "higher"), ("CA3", "lvr", "lower")]
STATEMENT_ANALYSES = ["two_feature", "four_feature", "nine_feature"]  # the side check gets no statement
MAX_MISSING_SHARE = 0.05  # an analysis stops in a fit where more of the main units lack a feature
UNMATCHED_SHARE = 0.95
RELIABLE_FROM = 0.8
QUARTER = 0.25  # an intermediate-width class lies at least this share of the gap from both ends
# The intermediate-class check's numbers as analysis_plan.md states them
MAIN_CONTAMINATION_CUT = 0.5  # the good-cell rule's cut on rp_contamination
REFIT_VERSION = "main without likely contaminated"  # step 1's refit
RANDOM_REFITS = 200
MOVED_MS = 0.033
SHARE_CHANGED = 0.10
FEW_RANDOM_BREAKS = 0.05
MIN_TESTABLE_MEMBERS = 3
ENRICHED_BELOW = 0.05
TOO_MANY_BELOW = 0.05
BLOCKING_CHECK_READINGS = ["possibly contaminated", "unstable"]  # they stop a third class being claimed
RELIABLE_FEATURES = ANALYSIS_FEATURES["nine_feature"] + ["pre_peak_ratio", "pre_peak_width_ms"]
BROADEST_PAIR = ("CA3", "PFC")
FOOTPRINT_FITS = ["PFC"]
AXON_LIKE_BELOW_UM = 30.0
# statement column -> (calibration truth, the calibration column that counts its detections)
DETECTION_TRUTHS = {
    "detect_two_at_3_sd": ("two_at_3.0", "two_classes"),
    "detect_two_at_4_sd": ("two_classes", "two_classes"),
    "detect_two_at_5_sd": ("two_at_5.0", "two_classes"),
    "detect_20_percent_third_at_3_sd": ("third_20_at_3", "more_than_two"),
}
TEST_DATA_SETS = 999  # simulated data sets of each test (rule 7)
STABILITY_SUBSETS = 200  # subsets behind each stability (rule 9)
RIDGELINE_POINTS = 201  # points of the ridgeline at which a valley ratio is taken (Terms)
MODEL_STARTS = 20  # starts of every fit that gives classes (rule 4)
ADDED_VARIANCE = 0.001  # added to each variance of a fitted class (rule 4)
FIT_TOLERANCE = 1e-5
MAX_ITERATIONS = 1000
FOLDS = 10  # the unmatched threshold scores each unit by a model fitted without its fold (rule 14)
MIN_GATED_UNITS = 10  # a session enters an area's reliability with 10 main units there (rule 13)
# The rest of the calibration's plan (rule 11's tables): the other sizes and repeats, the truths
# with an extra class, and the classes of the truths whose density is a Gaussian mixture
OTHER_SIZES = {2: [217, 450], 4: [450], 9: [900]}
OTHER_REPEATS = 100
LARGE_SIZE = 900  # two features only: the third-class and four-class truths, 50 repeats
LARGE_REPEATS = 50
FOUR_CLASS_FULL_SIZE = 2207  # two features only: the four-class truth, 20 repeats
FOUR_CLASS_FULL_REPEATS = 20
CLOSER_TRUTHS = ["two_at_2.0", "two_at_2.5", "two_at_3.0", "two_at_5.0"]
THIRD_TRUTHS = ["third_20_at_3", "third_20_at_4", "third_10_at_4"]
FOUR_CLASS_TRUTH = "four_class"
ROUND_TRUTHS = {  # truth -> (weights, centres on the first axis) of its round classes of SD 1
    "two_classes": ([0.35, 0.65], [0.0, 4.0]),
    "two_at_2.0": ([0.35, 0.65], [0.0, 2.0]),
    "two_at_2.5": ([0.35, 0.65], [0.0, 2.5]),
    "two_at_3.0": ([0.35, 0.65], [0.0, 3.0]),
    "two_at_5.0": ([0.35, 0.65], [0.0, 5.0]),
    "third_20_at_3": ([0.28, 0.20, 0.52], [0.0, 3.0, 6.0]),
    "third_20_at_4": ([0.28, 0.20, 0.52], [0.0, 4.0, 8.0]),
    "third_10_at_4": ([0.315, 0.10, 0.585], [0.0, 4.0, 8.0]),
}
FOUR_CLASS_WEIGHTS = [0.078, 0.108, 0.123, 0.691]
FOUR_CLASS_CENTRES_MS = [(0.18, 0.05), (0.27, 0.08), (0.39, 0.17), (0.63, 0.21)]
FOUR_CLASS_SDS_MS = [(0.02, 0.01), (0.025, 0.015), (0.035, 0.03), (0.085, 0.035)]
FOUR_CLASS_CORRELATIONS = [0.4, 0.0, 0.5, 0.45]
BOUNDARY_TOLERANCE_MS = 0.001  # the width side check's boundaries are written to three decimals
FOOTPRINT_TOLERANCE_UM = 0.001  # a class's median footprint decay length is compared within this
P_RELATIVE_TOLERANCE = 1e-6  # p-values are compared to six significant digits
P_COLUMNS = ["p", "p_one_sided", "p_holm", "rate_hz_trend_p", "lvr_trend_p"]
OWN_RESAMPLES = 20000  # this file's own resamples behind the brackets of an AUC's or a gain's interval
# The folds of a pool (rule 14)
REPLICATION_MIN_UNITS = 10  # an area of the held-out session is tested with at least this many main units
REPLICATED_RAND = 0.8  # the least adjusted Rand index of a replication: the refit's, and the training and pooled labels'
DIFFER_LEVEL = 0.05  # sessions differ: the classifier's p is at or below this
THIRD_CLASS_LEVEL = 0.05  # a third class held out: the gain of three classes over two has a p at or below this
REPLICATION_SHUFFLES = 9999  # shuffles behind the p of class shares with more than two classes
GAIN_RESAMPLES = 9999  # resamples of the held-out units behind a held-out gain's interval and p
LARGEST_GAINS = 5  # the share of the summed gain from this many units with the largest gains
CLASSIFIER_SHUFFLES = 1999  # shuffles of the session labels behind the classifier's p
CLASSIFIER_REPEATS = 10  # repeats of its stratified 10-fold cross-validation
CLASSIFIER_FOLDS = 10  # the folds of that cross-validation
REPLICATION_SEED = 500_000_000  # replication.py's base of a fold's seeds: added to the training sessions' seed of the fit
CLASSIFIER_SEED_OFFSET = 200  # added to a fold's seed for its classifier
REFIT_SEED_OFFSET = 1000  # added to a fold's seed for the held-out session fitted alone
UNMATCHED_SEED_OFFSET = 5000  # added to a fit's seed for the ten folds behind its unmatched threshold
# The columns of the fold table that say what a tested row's classifier and refit rest on
REPLICATION_COUNTS = ["classifier_shuffles", "classifier_repeats", "held_out_drawn_one_two", "held_out_subsets", "refit_seed"]
# The cells of a tested row that come from the held-out session fitted alone: empty where it was not
REFIT_COLUMNS = [
    "held_out_reading_1", "held_out_reading_2", "held_out_failed_condition", "held_out_bic_classes",
    "held_out_icl_classes", "held_out_p_one_two", "held_out_drawn_one_two", "held_out_gain_one_two",
    "held_out_two_valley", "held_out_two_share", "held_out_two_overlap", "held_out_p_two_three",
    "held_out_drawn_two_three", "held_out_gain_two_three", "held_out_fits_gain_two_three", "held_out_claimed_classes",
    "held_out_many_valley", "held_out_many_share", "held_out_many_overlap", "held_out_subsets", "refit_seed",
    "rand_index",
]
TWO_COMPONENTS = "two components, not shown to be separate classes"
THIRD_COMPONENT = "a third component, not shown to be a class"
CANDIDATE = "more than two classes (candidate)"  # reading 2 of a third class (rule 10)
PENDING = "more than two classes (candidate), intermediate-class check pending"
# The tables of a refitted fold, written by classes.py, intermediate_check.py and class_statements.py
FOLD_TABLES = [
    "class_fits_{}.csv", "class_units_{}.csv", "class_summary_{}.csv", "class_model_{}.json", "class_intermediate_{}.csv",
    "class_statements_{}.csv", "class_versions_{}.csv", "class_agreement_{}.csv",
]
# The cells of a row of the fold table that say which fold and which fit it is
FOLD_IDENTITY = ["analysis", "fit", "held_out_session", "training_analysis", "prospective"]
# The chain check of the pool (rule 14)
RATE_TOLERANCE_HZ = 1.0  # two sampling rates count as the same within this
CHAIN_RECORDED_ONLY = ["saved results", "gain (uV per bit)", "probe", "artifact events"]  # never a different chain
# The "Peak time" re-check (analysis_plan.md, "Re-checks on the next session")
PEAK_MOVE_MS = 0.1  # a broad unit's peak time has moved if its trough-to-peak differs by this between the halves
# The columns of the fits table that hold nothing in a row of a version that was not fitted
FIT_NUMBERS = [
    "classes", "parameters", "log_likelihood", "bic", "icl", "smallest_class", "converged", "chosen",
    "chosen_by_icl", "dip", "dip_p",
]
# The columns of the statements table that hold nothing in a row that was not read
STATEMENT_NUMBERS = [
    "eligible", "bic_classes", "icl_classes", "two_eligible", "three_eligible", "gain_one_two", "fits_gain_one_two",
    "p_one_two", "drawn_one_two", "two_valley", "two_share", "two_overlap", "gain_two_three", "fits_gain_two_three",
    "p_two_three", "drawn_two_three", "claimed_classes", "many_valley", "many_share", "many_overlap", "subsets",
    "dip", "dip_p",
] + list(DETECTION_TRUTHS)
GAIN_TOLERANCE = 1e-6  # for a gain recomputed from the saved mixtures' likelihoods


def print_result(name, passed, detail):
    """Print one check's result and return whether it passed."""
    if passed:
        word = "PASS"
    else:
        word = "FAIL"
    print(f"{word}  {name}: {detail}")
    return passed


def load_analyzers(session):
    """Each probe's analyzer, by probe name."""
    analyzers = {}
    for probe in SESSIONS[session]["probes"]:
        analyzers[probe] = load_analyzer(session, probe)
    return analyzers


def check_regression(session):
    """Every column of the 0cb6002 reference unit table is unchanged, row by row, in the current
    table. Skipped for a session with no reference copy."""
    name = "unit table matches the 0cb6002 reference"
    reference_path = REFERENCE_DIR / f"good_cells_{session}.csv"
    if not reference_path.exists():
        print(f"SKIP  {name}: no reference copy for {session}")
        return True
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    if len(reference) != len(current):
        return print_result(name, False, f"{len(reference)} rows in the reference, {len(current)} now")
    changed = []
    for column in reference.columns:
        if column not in current.columns or not reference[column].equals(current[column]):
            changed.append(column)
    if changed:
        return print_result(name, False, "changed or missing columns: " + ", ".join(changed))
    added = len(current.columns) - len(reference.columns)  # every reference column is present here
    return print_result(name, True, f"{len(reference.columns)} columns identical; {added} added")


def chance_above_count(mean, count):
    """P(X >= count) for a Poisson count X with this mean, minus 2.5%."""
    return stats.poisson.sf(count - 1, mean) - 0.025


def garwood_lower_mean(count):
    """The lowest Poisson mean consistent with a count at 95%: the mean at which a count this large
    or larger has a 2.5% chance, found by root-finding rather than the chi-square formula used in
    good_cells.py. 0 for a count of 0."""
    if count == 0:
        return 0.0
    return optimize.brentq(chance_above_count, 1e-12, count, args=(count,))


def check_lower_bound(session, analyzers):
    """The rp_contamination formula reproduces the stored rp_contamination from each unit's pair
    count, and rp_contamination_lower equals the formula applied to an independently found lower
    end of the pair count's 95% interval."""
    name = "contamination formula and lower bound"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    # np.maximum carries a NaN through, so a missing value makes the check fail
    formula_difference = 0.0
    bound_difference = 0.0
    for unit in units.itertuples():
        analyzer = analyzers[unit.probe]
        total_samples = analyzer.get_total_samples()
        fs = analyzer.sampling_frequency
        estimate = contamination_from_pairs(unit.rp_violations, unit.num_spikes, total_samples, fs)
        formula_difference = np.maximum(formula_difference, abs(estimate - unit.rp_contamination))
        lowest_mean = garwood_lower_mean(int(unit.rp_violations))
        bound = contamination_from_pairs(lowest_mean, unit.num_spikes, total_samples, fs)
        bound_difference = np.maximum(bound_difference, abs(bound - unit.rp_contamination_lower))
    passed = formula_difference <= FORMULA_TOLERANCE and bound_difference <= BOUND_TOLERANCE
    detail = (
        f"largest difference from rp_contamination {formula_difference:.1e}; "
        f"from the recomputed lower bound {bound_difference:.1e}"
    )
    return print_result(name, passed, detail)


def check_features_table(session, analyzers):
    """The feature table has one row per unit, in the unit table's order. Every downward unit has a
    trough-to-peak or a code saying why not, every upward unit has the code positive_spike, each
    unit was measured on its channel with the largest |value|, and the decay and repolarization
    times, measured after the peak, are positive."""
    name = "feature table"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    features = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    features["missing"] = features.missing.fillna("")  # an empty code reads back from the CSV as NaN
    if len(units) != len(features):
        return print_result(name, False, f"{len(units)} units but {len(features)} feature rows")
    same_probes = (units.probe.values == features.probe.values).all()
    same_units = (units.unit_id.values == features.unit_id.values).all()
    if not (same_probes and same_units):
        return print_result(name, False, "rows are not in the unit table's order")
    templates = {}
    unit_positions = {}
    for probe, analyzer in analyzers.items():
        templates[probe] = analyzer.get_extension("templates").get_data(operator="average")
        unit_positions[probe] = list(analyzer.unit_ids)
    unexplained = 0
    upward_wrong = 0
    wrong_channel = 0
    not_positive = 0
    for unit, row in zip(units.itertuples(), features.itertuples()):
        if unit.polarity == "positive":
            if row.missing != "positive_spike":
                upward_wrong += 1
        elif np.isnan(row.trough_to_peak_ms) and row.missing == "":
            unexplained += 1
        template = templates[unit.probe][unit_positions[unit.probe].index(unit.unit_id)]
        if row.channel != int(np.abs(template).max(axis=0).argmax()):
            wrong_channel += 1
        if row.peak_decay_ms <= 0 or row.repolarization_ms <= 0:  # NaN compares as False
            not_positive += 1
    passed = unexplained == 0 and upward_wrong == 0 and wrong_channel == 0 and not_positive == 0
    detail = (
        f"{len(features)} rows; downward units with no value and no code: {unexplained}; "
        f"upward units without positive_spike: {upward_wrong}; wrong channel: {wrong_channel}; "
        f"decay or repolarization not positive: {not_positive}"
    )
    return print_result(name, passed, detail)


def covered_samples(session, probe, total_samples, fs):
    """True for each sample of the recording inside a stretch replaced around an artifact event,
    rebuilt from the recording's provenance without using firing.py or load_artifact_windows."""
    covered = np.zeros(total_samples, dtype=bool)
    for name, settings in chain_steps(load_broadband_provenance(session, probe)):
        if name == "RemoveArtifactsRecording":
            before = int(settings["ms_before"] * fs / 1000)
            after = int(settings["ms_after"] * fs / 1000)
            for event in settings["list_triggers"][0]:
                first = max(event - before, 0)
                last = min(event + after, total_samples - 1)
                covered[first:last + 1] = True
    return covered


def lvr_from_labels(kept, labels, fs):
    """LvR and its number of interval pairs, using only the pairs of consecutive intervals whose
    three spikes share a label (no replaced stretch between them). Written separately from
    firing.lvr and firing.split_at_windows."""
    intervals = np.diff(kept) * 1000 / fs
    a = intervals[:-1]
    b = intervals[1:]
    same_stretch = labels[:-2] == labels[2:]  # the first and third spike of each pair of intervals
    terms = (1 - 4 * a * b / (a + b) ** 2) * (1 + 4 * LVR_R_MS / (a + b))
    pairs = int(same_stretch.sum())
    if pairs == 0:
        return np.nan, 0
    return 3 * float(terms[same_stretch].sum()) / pairs, pairs


def check_firing(session, analyzers):
    """The firing table, recounted from the provenance and the spike trains: its rows follow the
    unit table, each probe's time outside the artifact windows is right, and each unit's spikes
    inside the windows, its rate and its LvR are right."""
    name = "firing table"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    firing = pd.read_csv(OUTPUT_DIR / f"firing_{session}.csv")
    if len(units) != len(firing):
        return print_result(name, False, f"{len(units)} units but {len(firing)} firing rows")
    same_probes = (units.probe.values == firing.probe.values).all()
    same_units = (units.unit_id.values == firing.unit_id.values).all()
    if not (same_probes and same_units):
        return print_result(name, False, "rows are not in the unit table's order")
    problems = []
    for probe, analyzer in analyzers.items():
        fs = analyzer.sampling_frequency
        total_samples = analyzer.get_total_samples()
        covered = covered_samples(session, probe, total_samples, fs)
        covered_so_far = np.cumsum(covered)  # covered samples up to each sample
        time_outside_s = (total_samples - covered.sum()) / fs
        probe_firing = firing[firing.probe == probe]
        probe_units = units[units.probe == probe]
        if not np.allclose(probe_firing.time_outside_windows_s, time_outside_s, rtol=0, atol=1e-9):
            problems.append(f"{probe}: time outside the windows")
        for row, unit in zip(probe_firing.itertuples(), probe_units.itertuples()):
            spikes = analyzer.sorting.get_unit_spike_train(row.unit_id)
            spike_covered = covered[spikes]  # whether each spike's sample is covered
            kept = spikes[~spike_covered]
            # two kept spikes have no replaced stretch between them exactly when the count of
            # covered samples is the same at both
            value, pairs = lvr_from_labels(kept, covered_so_far[kept], fs)
            if len(spikes) != unit.num_spikes:
                problems.append(f"{probe} unit {row.unit_id}: spike count")
            if int(spike_covered.sum()) != row.spikes_in_windows:
                problems.append(f"{probe} unit {row.unit_id}: spikes inside the windows")
            if not np.isclose(row.rate_hz * time_outside_s, len(kept), rtol=0, atol=1e-6):
                problems.append(f"{probe} unit {row.unit_id}: rate")
            if pairs != row.lvr_pairs:
                problems.append(f"{probe} unit {row.unit_id}: LvR interval pairs")
            elif pairs > 0 and not np.isclose(value, row.lvr, rtol=0, atol=1e-9):
                problems.append(f"{probe} unit {row.unit_id}: LvR")
    if problems:
        return print_result(name, False, f"{len(problems)} problems, first: {problems[0]}")
    return print_result(name, True, f"{len(firing)} rows; windows, spikes inside them, rates and LvR recounted")


def half_features(analyzer, unit_id, channel):
    """The features of one unit measured twice, on the average of its odd-numbered and of its
    even-numbered stored spikes on the given channel: (odd, even), each a dict by feature name.
    The first stored spike counts as odd. The measuring itself is features.py's, which tests/
    covers."""
    fs = analyzer.sampling_frequency
    sorted_ms = analyzer.get_extension("templates").nbefore * 1000 / fs
    spikes = analyzer.get_extension("waveforms").get_waveforms_one_unit(unit_id, force_dense=False)
    stored = list(analyzer.sparsity.unit_id_to_channel_indices[unit_id])
    on_channel = np.asarray(spikes[:, :, stored.index(channel)], dtype=float)
    is_odd = np.arange(len(on_channel)) % 2 == 0
    odd, landmarks = waveform_features(on_channel[is_odd].mean(axis=0), fs, sorted_ms)
    even, landmarks = waveform_features(on_channel[~is_odd].mean(axis=0), fs, sorted_ms)
    return odd, even


def check_reliability(session, analyzers):
    """The split-half reliability table of one session (rule 13), recounted from the stored
    spikes: one row per analysed area and feature, with the main units measured in both halves,
    the Spearman correlation between the halves, that correlation corrected to a full template
    (2r / (1 + r)), the area's broad units and the share of them whose trough-to-peak differs by
    0.1 ms or more between the halves. Skipped if there is no table."""
    name = "feature reliability"
    path = OUTPUT_DIR / f"feature_reliability_{session}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no reliability table for {session}")
        return True
    table = pd.read_csv(path)
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    features = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    problems = []
    rows_expected = 0
    for probe, areas in SESSIONS[session]["probes"].items():
        halves = {}  # area -> one (odd, even, trough-to-peak of the full template) per main unit
        for area in areas:
            halves[area] = []
        chosen = units.main_analysis & (units.probe == probe) & units.area.isin(areas)
        for position in np.flatnonzero(chosen.to_numpy()):
            unit = units.iloc[position]
            measured = features.iloc[position]  # the feature table's rows match the unit table's
            odd, even = half_features(analyzers[probe], unit.unit_id, int(measured.channel))
            halves[unit.area].append((odd, even, measured.trough_to_peak_ms))
        for area in areas:
            broad = [(odd, even) for odd, even, width in halves[area] if width >= NARROW_CUT_MS]
            moved = np.nan
            if len(broad) > 0:
                moved = float(np.mean([
                    abs(odd["trough_to_peak_ms"] - even["trough_to_peak_ms"]) >= PEAK_MOVE_MS for odd, even in broad
                ]))
            for feature in FEATURES:
                rows_expected += 1
                label = f"{probe} {area} {feature}"
                found = table[(table.probe == probe) & (table.area == area) & (table.feature == feature)]
                if len(found) != 1:
                    problems.append(f"{label}: {len(found)} rows")
                    continue
                pairs = [(odd[feature], even[feature]) for odd, even, width in halves[area]]
                pairs = [pair for pair in pairs if not (pd.isna(pair[0]) or pd.isna(pair[1]))]
                correlation = np.nan
                if len(pairs) >= 2:
                    correlation = stats.spearmanr([pair[0] for pair in pairs], [pair[1] for pair in pairs]).statistic
                expected = {
                    "units": len(pairs), "halves_correlation": correlation,
                    "reliability": 2 * correlation / (1 + correlation), "broad_units": len(broad),
                    "broad_peak_moved_share": moved,
                }
                for column in differing_cells(found.iloc[0].to_dict(), expected, 1e-9):
                    problems.append(f"{label}: {column}")
    if len(table) != rows_expected or (table.session != session).any():
        problems.append(f"{len(table)} rows, expected {rows_expected} of this session")
    return problems_result(name, problems, f"{rows_expected} rows recounted from the stored spikes")


def version_masks(units, features):
    """The units of each reporting version, as name -> True/False per row of the unit table, whose
    rows match the feature table's."""
    in_main = units.main_analysis
    return {
        "main": in_main,
        "strict check": units.main_analysis_strict,
        "SNR-only check": units.main_analysis_snr_only,
        # a unit without a lower bound is not above the cut, so it stays
        "main without likely contaminated": in_main & ~(units.rp_contamination_lower > LIKELY_CONTAMINATED_CUT),
        "main without near white matter": in_main & ~units.near_wm_limit,
        "main without Bombcell non-somatic": in_main & ~features.bombcell_non_somatic,
    }


def check_report(session):
    """Every row of the narrow-share report, recomputed from the unit and feature tables (whose
    rows match, as the feature-table check confirms)."""
    name = "narrow-share report"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    features = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    shares = pd.read_csv(OUTPUT_DIR / f"narrow_shares_{session}.csv")
    masks = version_masks(units, features)
    rows_expected = 0
    mismatches = []
    for version, members in masks.items():
        for probe, areas in SESSIONS[session]["probes"].items():
            for area in areas:
                rows_expected += 1
                in_group = members & (units.probe == probe) & (units.area == area)
                ttp = features.trough_to_peak_ms[in_group]
                measured = int(ttp.notna().sum())
                narrow = int((ttp < NARROW_CUT_MS).sum())
                found = shares[(shares.version == version) & (shares.probe == probe) & (shares.area == area)]
                if len(found) != 1:
                    mismatches.append(f"{version} {probe} {area}: {len(found)} rows")
                    continue
                row = found.iloc[0]
                count = int(in_group.sum())
                same_counts = row.units == count and row.no_ttp == count - measured and row.narrow == narrow
                if measured > 0:
                    same_share = np.isclose(row.narrow_share, round(narrow / measured, 3), rtol=0, atol=1e-9)
                else:
                    same_share = np.isnan(row.narrow_share)
                if not (same_counts and same_share):
                    mismatches.append(f"{version} {probe} {area}")
    if len(shares) != rows_expected:
        mismatches.append(f"{len(shares)} rows, expected {rows_expected}")
    if mismatches:
        return print_result(name, False, "; ".join(mismatches))
    return print_result(name, True, f"all {rows_expected} rows recomputed")


def check_earlier_tables(session):
    """The unit, feature, firing and narrow-share tables and the processing record are the same,
    byte for byte, as the copies made with commit 05a67d1, before the class code was added.
    Skipped for a session with no copies."""
    name = "tables unchanged since the 05a67d1 copies"
    file_names = [
        f"good_cells_{session}.csv", f"features_{session}.csv", f"firing_{session}.csv",
        f"narrow_shares_{session}.csv", f"processing_{session}.txt",
    ]
    if not (EARLIER_DIR / file_names[0]).exists():
        print(f"SKIP  {name}: no copies for {session}")
        return True
    changed = []
    for file_name in file_names:
        if (EARLIER_DIR / file_name).read_bytes() != (OUTPUT_DIR / file_name).read_bytes():
            changed.append(file_name)
    if changed:
        return print_result(name, False, "changed: " + ", ".join(changed))
    return print_result(name, True, f"{len(file_names)} files identical")


def text_sha256(path):
    """SHA-256 of a file's text, read so that Windows and Linux line endings give one value."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def unit_keys(table):
    """Each row's session, probe and unit ID as one text."""
    return table.session.astype(str) + " " + table.probe.astype(str) + " " + table.unit_id.astype(str)


def mark(value):
    """A table cell that holds a mark, read strictly: True for True or the text "True", False for
    False or the text "False", and None for anything else, an empty cell included."""
    if str(value) == "True":
        return True
    if str(value) == "False":
        return False
    return None


def marks(column):
    """The marks of a table column, each read with mark()."""
    return [mark(value) for value in column]


def empty_text(table, columns):
    """Make the named text columns of a table hold "" where a cell is empty: an empty text reads
    back from a CSV file as a missing number, and a column with no text at all as numbers."""
    for column in columns:
        texts = []
        for value in table[column]:
            if pd.isna(value):
                texts.append("")
            else:
                texts.append(str(value))
        table[column] = texts


def analysed_units(units):
    """True for each unit whose area is one that sessions.py lists as analysed on its probe in its
    own session."""
    listed = []
    for session, probe, area in zip(units.session, units.probe, units.area):
        listed.append(area in SESSIONS[session]["probes"].get(probe, []))
    return pd.Series(listed, index=units.index)


def load_round(sessions):
    """The unit, feature and firing tables of the listed sessions, each one under the other with
    matching rows and with every unit's key (session, probe and unit ID as one text) as its index,
    and the reporting versions' masks. The unit table gets the column `analysed` (analysed_units)."""
    unit_tables = []
    feature_tables = []
    firing_tables = []
    for session in sessions:
        unit_tables.append(pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv"))
        feature_tables.append(pd.read_csv(OUTPUT_DIR / f"features_{session}.csv"))
        firing_tables.append(pd.read_csv(OUTPUT_DIR / f"firing_{session}.csv"))
    units = pd.concat(unit_tables, ignore_index=True)
    features = pd.concat(feature_tables, ignore_index=True)
    firing = pd.concat(firing_tables, ignore_index=True)
    masks = version_masks(units, features)
    keys = unit_keys(units)
    units.index = keys
    features.index = keys
    firing.index = unit_keys(firing)
    for version in masks:
        masks[version].index = keys
    units["analysed"] = analysed_units(units)
    return units, features, firing, masks


def analysed_areas(sessions):
    """The analysed areas of the listed sessions."""
    areas = []
    for session in sessions:
        for probe_areas in SESSIONS[session]["probes"].values():
            for area in probe_areas:
                if area not in areas:
                    areas.append(area)
    return areas


def main_fit_seed(analysis, fit, sessions):
    """The seed of the main version of one fit of these sessions, as classes.fit_seed gives it,
    written out here: 10,000,000 x (the analysis's place in ANALYSIS_FEATURES + 1) + 100,000 x (the
    fit's place among the sessions' fits, their analysed areas and then all areas, + 1). The main
    version, the first of the six, adds nothing."""
    analysis_place = list(ANALYSIS_FEATURES).index(analysis)
    fits_listed = analysed_areas(sessions) + [ALL_AREAS_FIT]
    fit_place = fits_listed.index(fit)
    return 10_000_000 * (analysis_place + 1) + 100_000 * (fit_place + 1)


def fit_members(units, fit):
    """True for each unit in a fit: a unit of the fit's area (of any area, for the fit of all
    areas) whose own session analyses that area on its probe. `units` is load_round's unit table."""
    if fit == ALL_AREAS_FIT:
        return units.analysed
    return units.analysed & (units.area == fit)


def log_points(features, names):
    """log10 of the size of each named feature, units x features. NaN where a value is missing,
    zero, or of the wrong sign for its log."""
    columns = []
    for feature in names:
        values = features[feature].to_numpy(dtype=float)
        if feature in DOWNWARD_SLOPES:
            values = -values
        logs = np.full(len(values), np.nan)
        positive = values > 0  # NaN compares as False
        logs[positive] = np.log10(values[positive])
        columns.append(logs)
    return np.column_stack(columns)


def scaled_points(features, names, scaling):
    """Each named feature's log10 as a z-score with a model's saved means and SDs."""
    points = log_points(features, names)
    for place, feature in enumerate(names):
        points[:, place] = (points[:, place] - scaling[feature]["mean"]) / scaling[feature]["sd"]
    return points


def free_parameters(classes, features):
    """Free parameters of a mixture of this many classes, each with a full covariance, in this
    many features."""
    return (classes - 1) + classes * features + classes * features * (features + 1) // 2


def eligible_counts(units, features):
    """The numbers of classes, from 1 to 5, with at least 3 units per free parameter."""
    counts = []
    for classes in range(1, MAX_CLASSES + 1):
        if units >= UNITS_PER_PARAMETER * free_parameters(classes, features):
            counts.append(classes)
    return counts


def problems_result(name, problems, checked):
    """Print a check's result from the list of problems it found."""
    if problems:
        return print_result(name, False, f"{len(problems)} problems, first: {problems[0]}")
    return print_result(name, True, checked)


def same_number(first, second, tolerance):
    """Whether two numbers agree within a tolerance, or are both missing."""
    if pd.isna(first) and pd.isna(second):
        return True
    return bool(abs(first - second) <= tolerance)  # False if only one is missing


def same_p(first, second):
    """Whether two p-values agree to six significant digits, or are both missing."""
    if pd.isna(first) and pd.isna(second):
        return True
    return bool(abs(first - second) <= P_RELATIVE_TOLERANCE * max(abs(first), abs(second)))  # False if only one is missing


def same_cell(written, expected, tolerance):
    """Whether a table cell holds an expected value: a text exactly, a number within the tolerance,
    an empty cell where no number is expected."""
    if isinstance(expected, str):
        return written == expected
    return same_number(written, expected, tolerance)


def fitted_rows(fits, analysis, fit, version):
    """The fits table's rows of one fitted version, one per number of classes; no rows if that
    version was not fitted."""
    return fits[
        (fits.analysis == analysis) & (fits.fit == fit) & (fits.version == version) & (fits.status == "fitted")
    ]


def marked_classes(rows, column):
    """The number of classes of the fitted row that carries the mark in `column`. None unless every
    row's cell is True or False and exactly one is True."""
    written = marks(rows[column])
    if None in written or written.count(True) != 1:
        return None
    return int(rows.classes.iloc[written.index(True)])


def lowest_classes(rows, column):
    """The number of classes with the lowest value in a score column, among the fitted rows whose
    smallest class has 5 units or more; None if there is none."""
    best = None
    for row in rows.to_dict("records"):
        if row["smallest_class"] >= MIN_CLASS_UNITS and (best is None or row[column] < best[column]):
            best = row
    if best is None:
        return None
    return int(best["classes"])


def expected_fits(fits, areas, analyses):
    """The (analysis, fit) pairs whose main version was fitted, in the order of the lists given."""
    pairs = []
    for analysis in analyses:
        for fit in areas:
            if len(fitted_rows(fits, analysis, fit, "main")) > 0:
                pairs.append((analysis, fit))
    return pairs


def counted(values):
    """How many times each value occurs, as sorted texts such as "PFC 51"."""
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(f"{value} {count}" for value, count in counts.items())


def counted_by_session(values, sessions):
    """How many of the values are each of the sessions, in the sessions' order and with zeros, as
    one text such as "first 30; second 0"."""
    listed = list(values)
    parts = []
    for session in sessions:
        parts.append(f"{session} {listed.count(session)}")
    return "; ".join(parts)


def adopted_rows():
    """The calibration summary's rows under the settings it adopted; no rows if the calibration
    has not been summarised."""
    path = OUTPUT_DIR / "class_calibration.csv"
    if not path.exists():
        return pd.DataFrame(columns=["dimensions", "truth", "units", "level", "valley_limit"])
    summary = pd.read_csv(path)
    return summary[[mark(value) is True for value in summary.adopted]]


def version_keys(units, features, masks, analysis, fit, version):
    """The keys of the units that one version of an analysis is fitted to in one fit, in the
    tables' order: the version's units of the fit that have every feature of the analysis."""
    measured = pd.Series(~np.isnan(log_points(features, ANALYSIS_FEATURES[analysis])).any(axis=1), index=units.index)
    return list(units.index[masks[version] & fit_members(units, fit) & measured])


def saved_version(model, analysis, fit, version):
    """What the model file holds of one fitted version of an analysis in a fit: its units, its
    eligible numbers of classes, the chosen number and the mixture of each. None if it holds none."""
    saved = model["fits"].get(analysis, {}).get(fit)
    if saved is None or version == "main":
        return saved
    return saved.get("other_versions", {}).get(version)


def check_class_fits(sessions, run_name):
    """The table of class fits, recounted. Every analysis has rows for every fit and each of the
    six versions, and the table holds no other row. Each version's units; which numbers of
    classes are eligible (3 units per free parameter, decided on the main version except in the
    strict and SNR-only versions); why a version was not fitted, the first of these that holds:
    more than 5% of the fit's main units lack a feature, or two classes are not eligible (or a
    version that takes the main version's numbers is left with fewer units than the largest of
    them). An analysis with statements may then wait for a calibration setting, in all its fits
    or in none (the table may be older than the calibration, so whether it had to wait is not
    recounted); a fitted one needs a setting adopted for its number of features; the side check
    never waits, and nothing is fitted while no setting is adopted at all. Each BIC from its
    log-likelihood; every fit converged; the numbers chosen by BIC and
    by ICL (the lowest score among the fits whose smallest class has 5 units or more); and the
    dip test of each version's trough-to-peak. Skipped if there is no table."""
    name = "class fits"
    path = OUTPUT_DIR / f"class_fits_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {run_name}")
        return True
    fits = pd.read_csv(path)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    with_setting = set(int(value) for value in adopted_rows().dimensions)
    problems = []
    checked = 0
    waiting = {}  # analysis -> its versions that wait for a calibration setting
    fitted = {}  # analysis -> its versions that were fitted
    for analysis in ANALYSIS_FEATURES:
        waiting[analysis] = 0
        fitted[analysis] = 0
    expected = []
    for analysis in ANALYSIS_FEATURES:
        for fit in areas + [ALL_AREAS_FIT]:
            expected.append((analysis, fit))
    for pair in sorted(set(zip(fits.analysis, fits.fit)) - set(expected)):
        problems.append(f"{pair[0]} {pair[1]}: not an analysis and fit of these tables")
    for analysis, fit in expected:
        names = ANALYSIS_FEATURES[analysis]
        group = fits[(fits.analysis == analysis) & (fits.fit == fit)]
        other_versions = int((~group.version.isin(list(masks))).sum())
        if other_versions > 0:
            problems.append(f"{analysis} {fit}: {other_versions} rows of a version that is not one of the six")
        measured = pd.Series(~np.isnan(log_points(features, names)).any(axis=1), index=units.index)
        in_fit = fit_members(units, fit)
        counts = {}
        for version, members in masks.items():
            counts[version] = int((members & in_fit & measured).sum())
        main_eligible = eligible_counts(counts["main"], len(names))
        main_lacking = int((masks["main"] & in_fit & ~measured).sum())
        stopped = main_lacking > MAX_MISSING_SHARE * (counts["main"] + main_lacking)
        for version, members in masks.items():
            checked += 1
            label = f"{analysis} {fit} {version}"
            rows = group[group.version == version]
            lacking = int((members & in_fit & ~measured).sum())
            if len(rows) == 0 or (rows.units != counts[version]).any() or (rows.no_features != lacking).any():
                problems.append(f"{label}: units")
                continue
            if version in OWN_ELIGIBILITY_VERSIONS:
                eligible = eligible_counts(counts[version], len(names))
            else:
                eligible = main_eligible
            not_fitted = ""  # why this version cannot be fitted: the first reason that holds
            if stopped:
                not_fitted = "stopped: units lack a feature"
            elif 2 not in main_eligible or 2 not in eligible or counts[version] < max(eligible):
                not_fitted = "not yet estimable"  # also a version left with fewer units than classes to fit
            numbers_there = [column for column in FIT_NUMBERS if column in rows.columns]  # a table without a fit lacks them
            if list(rows.status) != ["fitted"] * len(rows) and rows[numbers_there].notna().any().any():
                problems.append(f"{label}: a number in a row that was not fitted")
            if not_fitted != "":
                if list(rows.status) != [not_fitted]:
                    problems.append(f"{label}: should be {not_fitted}")
                continue
            if list(rows.status) == ["waiting: no calibration setting"]:
                waiting[analysis] += 1
                if analysis not in STATEMENT_ANALYSES:
                    problems.append(f"{label}: the side check does not wait for a calibration setting")
                continue
            fitted[analysis] += 1
            if analysis in STATEMENT_ANALYSES and len(names) not in with_setting:
                problems.append(f"{label}: fitted although no setting is adopted for {len(names)} features")
                continue
            if list(rows.status) != ["fitted"] * len(eligible) or list(rows.classes) != eligible:
                problems.append(f"{label}: numbers of classes fitted")
                continue
            for row in rows.itertuples():
                parameters = free_parameters(int(row.classes), len(names))
                bic = -2 * row.log_likelihood + parameters * np.log(row.units)
                if row.parameters != parameters or not abs(bic - row.bic) <= CLASS_TOLERANCE:
                    problems.append(f"{label}: BIC with {int(row.classes)} classes")
                if mark(row.converged) is not True:
                    problems.append(f"{label}: the fit with {int(row.classes)} classes did not converge")
            for column, score in [("chosen", "bic"), ("chosen_by_icl", "icl")]:
                lowest = lowest_classes(rows, score)
                if lowest is None or marked_classes(rows, column) != lowest:
                    problems.append(f"{label}: number of classes by {score.upper()}")
            width = features.trough_to_peak_ms[members & in_fit & measured].to_numpy(dtype=float)
            dip, dip_p = diptest.diptest(width)
            if not (np.allclose(rows.dip, dip, rtol=0, atol=1e-9) and np.allclose(rows.dip_p, dip_p, rtol=0, atol=1e-9)):
                problems.append(f"{label}: dip test")
    for analysis in ANALYSIS_FEATURES:
        if waiting[analysis] > 0 and fitted[analysis] > 0:
            problems.append(f"{analysis}: waits for a calibration setting in some versions and is fitted in others")
    if len(with_setting) == 0 and sum(fitted.values()) > 0:
        problems.append("classes were fitted although the calibration has adopted no setting")
    detail = (
        f"{checked} versions of {len(expected)} fits recounted; "
        f"{sum(waiting.values())} of them wait for a calibration setting"
    )
    return problems_result(name, problems, detail)


def mixture_probabilities(points, numbers):
    """Each point's probability of each class of a saved mixture, its distance to each class in
    units of the class's own spread, and its log-density under the mixture. Written from the
    formulas, separately from mixture.py."""
    log_terms = []
    distances = []
    for weight, mean, covariance in zip(numbers["weights"], numbers["means"], numbers["covariances"]):
        offsets = points - np.array(mean)
        inverse = np.linalg.inv(np.array(covariance))
        squared = np.sum((offsets @ inverse) * offsets, axis=1)  # each point's squared distance
        log_volume = np.log(np.linalg.det(np.array(covariance))) + points.shape[1] * np.log(2 * np.pi)
        log_terms.append(np.log(weight) - 0.5 * (squared + log_volume))
        distances.append(np.sqrt(squared))
    log_terms = np.column_stack(log_terms)
    largest = log_terms.max(axis=1, keepdims=True)
    shares = np.exp(log_terms - largest)
    log_density = largest[:, 0] + np.log(shares.sum(axis=1))
    return shares / shares.sum(axis=1, keepdims=True), np.column_stack(distances), log_density


def written_boundaries(text):
    """The boundaries written in a summary cell ("0.385; 0.512") as numbers; none for an empty
    cell."""
    if pd.isna(text) or str(text) == "":
        return []
    return [float(part) for part in str(text).split("; ")]


def most_probable_class(value, numbers):
    """The most probable class of a one-feature mixture at one scaled value."""
    return int(mixture_probabilities(np.array([[value]]), numbers)[0].argmax(axis=1)[0])


def boundaries_recount(numbers, scaling):
    """The trough-to-peak values (ms) at which the most probable class of a saved width mixture
    changes, between its narrowest and its broadest centre. The changes are looked for between
    2,001 evenly spaced values of the scaled log10, and each is then narrowed down by halving the
    interval that holds it."""
    centres = [mean[0] for mean in numbers["means"]]
    grid = np.linspace(min(centres), max(centres), 2001)
    on_grid_classes = mixture_probabilities(grid.reshape(-1, 1), numbers)[0].argmax(axis=1)
    boundaries = []
    for place in range(1, len(grid)):
        if on_grid_classes[place] != on_grid_classes[place - 1]:
            low = grid[place - 1]
            high = grid[place]
            for step in range(50):
                middle = (low + high) / 2
                if most_probable_class(middle, numbers) == on_grid_classes[place - 1]:
                    low = middle
                else:
                    high = middle
            log_ms = (low + high) / 2 * scaling["trough_to_peak_ms"]["sd"] + scaling["trough_to_peak_ms"]["mean"]
            boundaries.append(10 ** log_ms)
    return boundaries


def check_class_units(sessions, run_name):
    """Each main unit's class in each fit, and the class summary. The unit table and the summary
    hold exactly the fits whose main version was fitted. In each: the units are the fit's main
    units that have every feature, with the unit table's area and cluster ID; the class is the
    most probable one; the probabilities sum to 1 and the columns of classes the fit does not
    have are empty; a unit is uncertain below 0.9; the classes are in order of mean
    trough-to-peak; every number of the summary is recounted (units, share and its interval,
    range of trough-to-peak, medians, areas and sessions); and the boundaries in ms of the width
    side check are found again from its saved mixture. Skipped if there is no table."""
    name = "class of each unit"
    path = OUTPUT_DIR / f"class_units_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {run_name}")
        return True
    class_units = pd.read_csv(path)
    summary = pd.read_csv(OUTPUT_DIR / f"class_summary_{run_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    expected = expected_fits(fits, areas + [ALL_AREAS_FIT], list(ANALYSIS_FEATURES))
    problems = []
    if set(zip(class_units.analysis, class_units.fit)) != set(expected):
        problems.append("the unit table does not hold exactly the fits whose main version was fitted")
    if set(zip(summary.analysis, summary.fit)) != set(expected):
        problems.append("the summary does not hold exactly the fits whose main version was fitted")
    for analysis, fit in expected:
        label = f"{analysis} {fit}"
        group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
        found = list(unit_keys(group))
        if sorted(found) != sorted(version_keys(units, features, masks, analysis, fit, "main")):
            problems.append(f"{label}: not the fit's main units")
            continue
        same_area = (group.area.to_numpy() == units.area[found].to_numpy()).all()
        same_cluster = (group.phy_cluster_id.to_numpy() == units.phy_cluster_id[found].to_numpy()).all()
        if not (same_area and same_cluster):
            problems.append(f"{label}: a unit's area or cluster ID")
        classes = marked_classes(fitted_rows(fits, analysis, fit, "main"), "chosen")
        if classes is None:
            problems.append(f"{label}: no chosen fit in the fits table")
            continue
        probabilities = group[[f"probability_{k}" for k in range(1, classes + 1)]].to_numpy()
        unused = group[[f"probability_{k}" for k in range(classes + 1, MAX_CLASSES + 1)]]
        unused_distances = group[[f"distance_{k}" for k in range(classes + 1, MAX_CLASSES + 1)]]
        labels = group["class"].to_numpy()
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=CLASS_TOLERANCE) or unused.notna().any().any():
            problems.append(f"{label}: probabilities")
            continue
        if unused_distances.notna().any().any():
            problems.append(f"{label}: a distance to a class the fit does not have")
        if (labels != probabilities.argmax(axis=1) + 1).any():
            problems.append(f"{label}: a class is not the most probable one")
        uncertain = probabilities.max(axis=1) < UNCERTAIN_BELOW
        if marks(group.uncertain) != [bool(value) for value in uncertain]:
            problems.append(f"{label}: uncertain marks")
        summary_rows = summary[(summary.analysis == analysis) & (summary.fit == fit)]
        if sorted(summary_rows["class"]) != list(range(1, classes + 1)):
            problems.append(f"{label}: classes in the summary")
            continue
        boundaries = []
        if analysis == "width":
            saved = saved_version(model, analysis, fit, "main")
            if saved is None or str(classes) not in saved["numbers"]:
                problems.append(f"{label}: no saved mixture for the boundaries")
                continue
            boundaries = boundaries_recount(saved["numbers"][str(classes)], model["scaling"])
        previous_mean = -np.inf
        for row in summary_rows.sort_values("class").to_dict("records"):
            k = row["class"]
            member_keys = [key for key, class_label in zip(found, labels) if class_label == k]
            width = features.trough_to_peak_ms[member_keys]
            if not width.mean() > previous_mean:
                problems.append(f"{label}: classes not in order of trough-to-peak")
            previous_mean = width.mean()
            interval = stats.binomtest(len(member_keys), len(found)).proportion_ci(method="exact")
            recounted = {
                "units": len(member_keys), "share": len(member_keys) / len(found),
                "share_low": interval.low, "share_high": interval.high,
                "trough_to_peak_min_ms": width.min(), "trough_to_peak_max_ms": width.max(),
                "uncertain_units": int(uncertain[labels == k].sum()),
                "median_rate_hz": firing.rate_hz[member_keys].median(), "median_lvr": firing.lvr[member_keys].median(),
            }
            for feature in ANALYSIS_FEATURES["nine_feature"]:
                recounted[f"median_{feature}"] = features[feature][member_keys].median()
            for column, value in recounted.items():
                if not same_number(row[column], value, 1e-9):
                    problems.append(f"{label} class {k}: {column} in the summary")
            if sorted(row["by_area"].split("; ")) != counted(units.area[member_keys]):
                problems.append(f"{label} class {k}: areas in the summary")
            if row["by_session"] != counted_by_session(units.session[member_keys], sessions):
                problems.append(f"{label} class {k}: sessions in the summary")
            written = written_boundaries(row.get("width_boundaries_ms", np.nan))
            same_boundaries = len(written) == len(boundaries)
            for one, other in zip(written, boundaries):
                if not abs(one - other) <= BOUNDARY_TOLERANCE_MS:
                    same_boundaries = False
            if not same_boundaries:
                problems.append(f"{label} class {k}: boundaries of the width side check")
    detail = f"{len(class_units)} rows and {len(summary)} classes of {len(expected)} fits recounted"
    return problems_result(name, problems, detail)


def scaling_recount(units, features, masks):
    """The scaling a model must hold (rule 3), recounted here: the mean and SD (divisor n) of each
    feature's log10 over the main units of the analysed areas of the sessions fitted together,
    each feature's missing values left out."""
    members = masks["main"] & units.analysed
    logs = log_points(features[members.to_numpy()], ANALYSIS_FEATURES["nine_feature"])
    scaling = {}
    for place, feature in enumerate(ANALYSIS_FEATURES["nine_feature"]):
        scaling[feature] = {"mean": float(np.nanmean(logs[:, place])), "sd": float(np.nanstd(logs[:, place]))}
    return scaling


def fit_by_rule_4(points, classes, seed):
    """A mixture fitted as rule 4 of analysis_plan.md says, written out here separately from
    mixture.py: a full covariance per class, 20 starts, 0.001 added to each variance, tolerance
    1e-5, at most 1,000 iterations; one class by formula (the mean, and the covariance with
    divisor n plus the 0.001)."""
    if classes == 1:
        centred = points - points.mean(axis=0)
        covariance = centred.T @ centred / len(points) + ADDED_VARIANCE * np.eye(points.shape[1])
        return {"weights": [1.0], "means": [points.mean(axis=0)], "covariances": [covariance]}
    fitted = GaussianMixture(
        n_components=classes, covariance_type="full", n_init=MODEL_STARTS, reg_covar=ADDED_VARIANCE,
        tol=FIT_TOLERANCE, max_iter=MAX_ITERATIONS, random_state=seed,
    )
    fitted.fit(points)
    return {"weights": fitted.weights_, "means": fitted.means_, "covariances": fitted.covariances_}


def threshold_recount(points, classes, seed, rank):
    """The unmatched threshold of a model's own units (rule 14), found again: each unit's distance
    to its nearest class under a mixture fitted without its fold, and the rank-th smallest of
    those. The 10 folds are every tenth unit of the shuffle that the seed gives, and fold f is
    fitted with the seed + 1 + f, as the model file's code documents; the fits and the distances
    are this file's own."""
    order = np.random.default_rng(seed).permutation(len(points))
    scores = np.zeros(len(points))
    for fold in range(FOLDS):
        held_out = np.zeros(len(points), dtype=bool)
        held_out[order[fold::FOLDS]] = True
        numbers = fit_by_rule_4(points[~held_out], classes, seed + 1 + fold)
        scores[held_out] = mixture_probabilities(points[held_out], numbers)[1].min(axis=1)
    return float(np.sort(scores)[rank - 1])


def in_width_order(probabilities, width):
    """Whether a mixture's classes are in order of their members' mean trough-to-peak, narrowest
    first, a class without members last. `probabilities` are the units' probabilities of each
    class and `width` their trough-to-peak."""
    labels = probabilities.argmax(axis=1)
    means = []
    for k in range(probabilities.shape[1]):
        if (labels == k).any():
            means.append(width[labels == k].mean())
        else:
            means.append(np.inf)
    for k in range(1, len(means)):
        if means[k] < means[k - 1]:
            return False
    return True


def check_class_model(sessions, run_name):
    """The saved model reproduces the class tables. It names the sessions fitted, and holds
    exactly the fits whose main version was fitted, each with exactly its other fitted versions.
    Its scaling is the mean and SD of each feature's log10 over the main units of the analysed
    areas of those sessions (rule 3), and a number for every feature: a feature that none of
    those units has fails. Every saved mixture of every version gives the log-likelihood, ICL
    and smallest class of its row in the fits table, and has its classes in order of
    trough-to-peak. The main version's chosen mixture gives each unit's probabilities, class,
    distances and unmatched mark; the unmatched threshold is found again by fitting the ten
    folds, with its rank and in-sample value. Frozen copies in models/, if there are any, are the
    whole frozen analysis (the model, the statements and, from two sessions on, the two tables of
    its folds: rule 14), have their SHA-256 written in analysis_plan.md and the same content as
    the outputs. Skipped if there is no model file."""
    name = "class model"
    path = OUTPUT_DIR / f"class_model_{run_name}.json"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {run_name}")
        return True
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{run_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    if model.get("sessions") != list(sessions):
        problems.append("the model does not name the sessions fitted")
    expected = expected_fits(fits, areas + [ALL_AREAS_FIT], list(ANALYSIS_FEATURES))
    saved_pairs = []
    for analysis, saved_fits in model["fits"].items():
        for fit in saved_fits:
            saved_pairs.append((analysis, fit))
    if sorted(saved_pairs) != sorted(expected):
        problems.append("the model does not hold exactly the fits whose main version was fitted")
    expected_scaling = scaling_recount(units, features, masks)
    for feature in ANALYSIS_FEATURES["nine_feature"]:
        saved = model["scaling"].get(feature, {"mean": np.nan, "sd": np.nan})
        same_mean = same_number(saved["mean"], expected_scaling[feature]["mean"], 1e-12)
        same_sd = same_number(saved["sd"], expected_scaling[feature]["sd"], 1e-12)
        if not (same_mean and same_sd) or np.isnan(saved["mean"]):
            problems.append(f"scaling of {feature}")
    checked = 0
    mixtures = 0
    for analysis, fit in saved_pairs:
        if (analysis, fit) not in expected:
            continue  # reported above
        checked += 1
        label = f"{analysis} {fit}"
        saved = model["fits"][analysis][fit]
        names = ANALYSIS_FEATURES[analysis]
        fitted_versions = [version for version in masks if len(fitted_rows(fits, analysis, fit, version)) > 0]
        others = [version for version in fitted_versions if version != "main"]
        if saved["features"] != names or sorted(saved.get("other_versions", {})) != sorted(others):
            problems.append(f"{label}: features, or not exactly the other fitted versions")
            continue
        version_problem = False
        for version in fitted_versions:
            entry = saved_version(model, analysis, fit, version)
            rows = fitted_rows(fits, analysis, fit, version)
            keys = version_keys(units, features, masks, analysis, fit, version)
            eligible = [int(classes) for classes in rows.classes]
            same_units = entry["units"] == len(keys) and entry["units"] == int(rows.units.iloc[0])
            same_counts = entry["eligible"] == eligible and entry["chosen"] == marked_classes(rows, "chosen")
            if not (same_units and same_counts) or sorted(entry["numbers"]) != sorted(str(classes) for classes in eligible):
                problems.append(f"{label} {version}: units, eligible or chosen numbers of classes, or a mixture is missing")
                version_problem = True
                continue
            points = scaled_points(features.loc[keys], names, model["scaling"])
            width = features.trough_to_peak_ms[keys].to_numpy(dtype=float)
            for row in rows.itertuples():
                mixtures += 1
                which = f"{label} {version}: the mixture with {int(row.classes)} classes"
                probabilities, distances, log_density = mixture_probabilities(points, entry["numbers"][str(int(row.classes))])
                log_likelihood = float(log_density.sum())
                bic = -2 * log_likelihood + free_parameters(int(row.classes), len(names)) * np.log(len(points))
                icl = bic - 2 * float(np.log(probabilities.max(axis=1)).sum())
                smallest = min(int((probabilities.argmax(axis=1) == k).sum()) for k in range(int(row.classes)))
                if not abs(row.log_likelihood - log_likelihood) <= 1e-6 or not abs(row.icl - icl) <= 1e-6:
                    problems.append(f"{which}: likelihood or ICL")
                if row.smallest_class != smallest:
                    problems.append(f"{which}: smallest class")
                if not in_width_order(probabilities, width):
                    problems.append(f"{which}: classes not in order of trough-to-peak")
        if version_problem:
            continue
        # the main version's chosen mixture against the unit table, in the unit table's order
        group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
        main_keys = version_keys(units, features, masks, analysis, fit, "main")
        if sorted(unit_keys(group)) != sorted(main_keys):
            problems.append(f"{label}: the unit table does not hold the fit's main units")
            continue
        classes = saved["chosen"]
        points = scaled_points(features.loc[list(unit_keys(group))], names, model["scaling"])
        probabilities, distances, log_density = mixture_probabilities(points, saved["numbers"][str(classes)])
        saved_probabilities = group[[f"probability_{k}" for k in range(1, classes + 1)]].to_numpy()
        saved_distances = group[[f"distance_{k}" for k in range(1, classes + 1)]].to_numpy()
        if not np.allclose(probabilities, saved_probabilities, rtol=0, atol=CLASS_TOLERANCE):
            problems.append(f"{label}: probabilities")
        if not np.allclose(distances, saved_distances, rtol=0, atol=CLASS_TOLERANCE):
            problems.append(f"{label}: distances")
        if (group["class"].to_numpy() != probabilities.argmax(axis=1) + 1).any():
            problems.append(f"{label}: classes")
        threshold = saved["unmatched"]["threshold"]
        rank = int(np.ceil(UNMATCHED_SHARE * (len(group) + 1)))
        if rank > len(group):
            rank = None  # too few units for a threshold
        if saved["unmatched"]["units"] != len(group) or saved["unmatched"]["rank"] != rank:
            problems.append(f"{label}: units or rank of the unmatched threshold")
        if rank is None:
            unmatched = np.zeros(len(group), dtype=bool)
            if threshold is not None:
                problems.append(f"{label}: a threshold with too few units for one")
        else:
            in_sample = np.sort(distances.min(axis=1))[rank - 1]
            if threshold is None or not same_number(saved["unmatched"]["in_sample_threshold"], in_sample, CLASS_TOLERANCE):
                problems.append(f"{label}: unmatched threshold scored in-sample")
                continue
            if "seed" not in saved["unmatched"]:
                problems.append(f"{label}: the model does not give the seed of the unmatched threshold")
                continue
            if saved["unmatched"]["seed"] != main_fit_seed(analysis, fit, sessions) + UNMATCHED_SEED_OFFSET:
                problems.append(f"{label}: the seed of the unmatched threshold is not the fit's seed plus {UNMATCHED_SEED_OFFSET}")
                continue
            # the folds are of the units in the tables' order, in which the model was fitted
            fold_points = scaled_points(features.loc[main_keys], names, model["scaling"])
            recounted = threshold_recount(fold_points, classes, saved["unmatched"]["seed"], rank)
            if not same_number(threshold, recounted, CLASS_TOLERANCE):
                problems.append(f"{label}: unmatched threshold")
                continue
            unmatched = distances.min(axis=1) > threshold
        if marks(group.unmatched) != [bool(value) for value in unmatched]:
            problems.append(f"{label}: unmatched marks")
    frozen_note = "no frozen copy yet"
    plan_text = ""
    if (PROJECT_DIR / "analysis_plan.md").exists():
        plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    frozen_model = PROJECT_DIR / "models" / f"class_model_{run_name}.json"
    frozen_statements = PROJECT_DIR / "models" / f"class_statements_{run_name}.csv"
    fold_tables = []  # from two sessions on, the two tables of the folds are frozen with the model
    if len(sessions) > 1:
        fold_tables = [f"class_replication_{run_name}.csv", f"class_replication_summary_{run_name}.csv"]
    frozen = frozen_model.exists() or frozen_statements.exists()
    for file_name in fold_tables:
        if (PROJECT_DIR / "models" / file_name).exists():
            frozen = True
    if frozen:
        frozen_note = "the frozen copies have the recorded SHA-256 and the same content"
        current_statements = OUTPUT_DIR / f"class_statements_{run_name}.csv"
        if not frozen_model.exists():
            problems.append("the model is not frozen with the rest of its analysis")
        elif text_sha256(frozen_model) not in plan_text:
            problems.append("the frozen model's SHA-256 is not in analysis_plan.md")
        else:
            with open(frozen_model, encoding="utf-8") as f:
                if json.load(f) != model:
                    problems.append("the frozen model differs from the current model")
        if not frozen_statements.exists():
            problems.append("the statements are not frozen with the rest of their analysis")
        elif text_sha256(frozen_statements) not in plan_text:
            problems.append("the frozen statements' SHA-256 is not in analysis_plan.md")
        elif not current_statements.exists() or text_sha256(frozen_statements) != text_sha256(current_statements):
            problems.append("the frozen statements differ from the current statements")
        for file_name in fold_tables:
            frozen_table = PROJECT_DIR / "models" / file_name
            if not frozen_table.exists():
                problems.append(f"models/{file_name} is not frozen with the rest of its analysis")
            elif text_sha256(frozen_table) not in plan_text:
                problems.append(f"the SHA-256 of models/{file_name} is not in analysis_plan.md")
            elif not (OUTPUT_DIR / file_name).exists() or text_sha256(frozen_table) != text_sha256(OUTPUT_DIR / file_name):
                problems.append(f"models/{file_name} differs from outputs/{file_name}")
    detail = f"{mixtures} mixtures of {checked} fits reproduced from the saved model; {frozen_note}"
    return problems_result(name, problems, detail)


def expected_readings(row, level, valley_limit, check_reading):
    """The two readings and the failed condition that rule 10 of analysis_plan.md gives for one
    row of numbers under a setting. `check_reading` is the intermediate-class check's reading, or
    "pending" before it has run. Written from the rule, separately from class_rules.statement. A
    number that was not computed (NaN) fails every comparison."""
    if row.two_eligible != True:  # noqa: E712 (an empty cell must count as not eligible)
        return "not testable", "not testable", ""
    if not (row.bic_classes >= 2 and row.p_one_two <= level):
        return "no classes shown", "not run", ""
    two_stable = row.two_share >= STABLE_SHARE and row.two_overlap >= STABLE_OVERLAP
    if row.two_valley < valley_limit and two_stable:
        reading_1 = "two classes"
    else:
        reading_1 = "two components, not shown to be separate classes"
    if row.three_eligible != True:  # noqa: E712
        return reading_1, "not testable", ""
    if not (row.bic_classes >= 3 and row.p_two_three <= level):
        return reading_1, "no third component shown", ""
    third = "a third component, not shown to be a class"
    if not row.icl_classes >= 3:
        return reading_1, third, "ICL chooses fewer than three"
    if not row.many_valley < valley_limit:
        return reading_1, third, "a pair of classes has no valley"
    if not (row.many_share >= STABLE_SHARE and row.many_overlap >= STABLE_OVERLAP):
        return reading_1, third, "not stable over subsets"
    if check_reading in ["possibly contaminated", "unstable"]:
        return reading_1, third, f"intermediate-class check: {check_reading}"
    if check_reading == "pending":
        return reading_1, "more than two classes (candidate), intermediate-class check pending", ""
    return reading_1, "more than two classes (candidate)", ""


def largest_calibrated(calibration, features):
    """The largest number of units at which every truth without an extra class has all its
    repeats, among the calibration's adopted rows for one number of features; 0 if none."""
    largest = 0
    rows = calibration[calibration.dimensions == features]
    for units in sorted(rows.units.unique()):
        finished = 0
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            cell = rows[(rows.truth == truth) & (rows.units == units)]
            if len(cell) == 1 and cell.repeats_done.iloc[0] == cell.repeats_planned.iloc[0]:
                finished += 1
        if finished == len(ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS):
            largest = int(units)
    return largest


def planned_cells(features):
    """Every cell of the calibration that rule 11's table plans for one number of features, as
    (truth, units, repeats)."""
    detection_truths = CLOSER_TRUTHS + THIRD_TRUTHS
    if features == 2:
        detection_truths = detection_truths + [FOUR_CLASS_TRUTH]
    cells = []
    for units in GATING_SIZES[features]:
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            cells.append((truth, units, GATING_REPEATS))
        for truth in detection_truths:
            cells.append((truth, units, OTHER_REPEATS))
    for units in OTHER_SIZES[features]:
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS + detection_truths:
            cells.append((truth, units, OTHER_REPEATS))
    if features == 2:
        for truth in THIRD_TRUTHS + [FOUR_CLASS_TRUTH]:
            cells.append((truth, LARGE_SIZE, LARGE_REPEATS))
        cells.append((FOUR_CLASS_TRUTH, FOUR_CLASS_FULL_SIZE, FOUR_CLASS_FULL_REPEATS))
    return cells


def empty_rate_accepted(written, at_nearest_size, frozen):
    """Whether a detection rate is rightly left empty in a table: its calibration cell is
    unfinished now (this file's own rate at the nearest size is empty too), or `frozen` is true:
    the analysis is frozen, or it is a refitted fold of a frozen pool, whose tables replication.py
    writes no more. Rule 11 keeps an empty rate only in an analysis frozen before its cell
    finished; freeze.py reads no rate, and step 6 runs checks.py, which fails an empty rate whose
    cell has finished, before freeze.py. A written rate is never accepted here."""
    return bool(pd.isna(written) and (pd.isna(at_nearest_size) or frozen))


def detection_rate(calibration, features, truth, column, units):
    """A truth's detection rate for a fit of this many units: its count in `column` over its
    repeats, in the cell of the size nearest to the fit's among the sizes at which the calibration
    plans that truth (the smaller size on a tie). NaN if that cell has not finished its repeats."""
    nearest = None
    for listed_truth, size, repeats in sorted(planned_cells(features), key=lambda cell: cell[1]):
        if listed_truth == truth and (nearest is None or abs(size - units) < abs(nearest - units)):
            nearest = size
    cell = calibration[(calibration.dimensions == features) & (calibration.truth == truth) & (calibration.units == nearest)]
    if len(cell) != 1 or cell.repeats_done.iloc[0] != cell.repeats_planned.iloc[0]:
        return np.nan
    return cell[column].iloc[0] / cell.repeats_done.iloc[0]


def gated_sessions_recount(units, masks, fit, sessions):
    """The sessions that have 10 or more main units in a fit's area: the sessions that enter the
    area's reliability (rule 13)."""
    in_area = masks["main"] & fit_members(units, fit)
    gated = []
    for session in sessions:
        if int((in_area & (units.session == session)).sum()) >= MIN_GATED_UNITS:
            gated.append(session)
    return gated


def load_reliability_tables(sessions):
    """Each listed session's reliability table, by session; None for a session without one."""
    tables = {}
    for session in sessions:
        path = OUTPUT_DIR / f"feature_reliability_{session}.csv"
        tables[session] = None
        if path.exists():
            tables[session] = pd.read_csv(path)
    return tables


def no_claim_reason_recount(analysis, fit, main_units, gated, reliability, calibration):
    """Why an analysis makes no claim in an area, as the statements table words it, or "" if it
    makes one. Written from rules 13 and 11 of analysis_plan.md. The first of these that
    holds: no session is gated; then, feature by feature: a gated session has no reliability row
    of the feature in the area; the gated sessions' correlations between the halves, averaged
    with their units as weights and corrected to a full template (2r / (1 + r)), are below 0.8
    (or empty); and last, the fit's main units are more than twice the largest calibrated size.
    A session in which fewer than two units have the feature in both halves has no correlation
    and no weight in the average. `reliability` is {session: its reliability table or None} and
    `calibration` the calibration's adopted rows."""
    if len(gated) == 0:
        return f"no session has {MIN_GATED_UNITS} or more main units in {fit}: no reliability"
    for feature in ANALYSIS_FEATURES[analysis]:
        weighted_sum = 0.0
        units = 0
        for session in gated:
            found = []
            table = reliability.get(session)
            if table is not None:
                found = table[(table.session == session) & (table.area == fit) & (table.feature == feature)]
            if len(found) != 1:
                return f"no reliability of {feature} in {session}"
            if found.units.iloc[0] < 2:
                continue
            weighted_sum += found.units.iloc[0] * found.halves_correlation.iloc[0]
            units += found.units.iloc[0]
        value = np.nan
        if units > 0:
            value = 2 * (weighted_sum / units) / (1 + weighted_sum / units)
        if not value >= RELIABLE_FROM:
            if len(gated) == 1:
                return f"reliability of {feature} is {value:.2f} in {gated[0]}"
            return f"reliability of {feature} is {value:.2f} over {len(gated)} sessions"
    largest = largest_calibrated(calibration, len(ANALYSIS_FEATURES[analysis]))
    if main_units > 2 * largest:
        return f"{main_units} units are more than twice the largest calibrated size ({largest})"
    return ""


def waited_at_an_earlier_size(written, reason, main_units, features, calibration):
    """Whether the reason a table gives is rule 11's wait as an earlier state of the calibration
    gave it, where the calibration as it is now gives `reason`. The calibration goes on after a
    table is written, and a frozen analysis keeps its wait, as it keeps an empty detection rate.
    The wait names the fit's main units and a size that was the largest calibrated one before:
    the larger gating size or a later size of rule 11's table, smaller than the largest
    calibrated now, with the units more than twice it. A reason from a reliability stands: no
    reliability changes with the calibration."""
    if "reliability" in reason:
        return False
    largest = largest_calibrated(calibration, features)
    for size in [max(GATING_SIZES[features])] + OTHER_SIZES[features]:
        if size < largest and main_units > 2 * size:
            if written == f"{main_units} units are more than twice the largest calibrated size ({size})":
                return True
    return False


def extra_class_names(width_ms, labels):
    """What the classes between the narrowest and the broadest are called (labels count from 1 in
    width order): intermediate-width if the class's mean trough-to-peak lies at least a quarter of
    the gap from both ends, otherwise an additional class on the side it is nearer to."""
    classes = int(labels.max())
    means = []
    for k in range(1, classes + 1):
        means.append(width_ms[labels == k].mean())
    names = []
    for k in range(2, classes):
        from_narrowest = means[k - 1] - means[0]
        from_broadest = means[-1] - means[k - 1]
        if min(from_narrowest, from_broadest) >= QUARTER * (means[-1] - means[0]):
            names.append(f"class {k}: intermediate-width")
        elif from_narrowest < from_broadest:
            names.append(f"class {k}: additional narrow-side class")
        else:
            names.append(f"class {k}: additional broad-side class")
    return "; ".join(names)


def class_density(point, weight, mean, covariance):
    """The density of one Gaussian class, times its weight, at one point."""
    offset = point - mean
    squared = float(offset @ np.linalg.inv(covariance) @ offset)
    volume = np.sqrt((2 * np.pi) ** len(mean) * np.linalg.det(covariance))
    return weight * np.exp(-0.5 * squared) / volume


def valley_between(numbers, first, second):
    """The valley ratio of two classes of a saved mixture, written from the Terms of
    analysis_plan.md, separately from mixture.py. The density of the two classes alone, their
    weights rescaled to sum to 1, is taken at 201 evenly spaced points of the ridgeline between
    their centres, x(a) = [(1 - a) P1 + a P2]^-1 [(1 - a) P1 m1 + a P2 m2] for a from 0 to 1, with
    P the inverse covariances and m the centres. A peak is a point higher than the point before
    it and not lower than the point after it; the two ends count. The ratio is the lowest density
    between the first and the last peak over the lower of those two peaks; 1 with a single peak."""
    total = numbers["weights"][first] + numbers["weights"][second]
    weights = [numbers["weights"][first] / total, numbers["weights"][second] / total]
    means = [np.array(numbers["means"][first], dtype=float), np.array(numbers["means"][second], dtype=float)]
    covariances = [
        np.array(numbers["covariances"][first], dtype=float), np.array(numbers["covariances"][second], dtype=float),
    ]
    inverses = [np.linalg.inv(covariances[0]), np.linalg.inv(covariances[1])]
    heights = []
    for step in range(RIDGELINE_POINTS):
        a = step / (RIDGELINE_POINTS - 1)
        point = np.linalg.solve(
            (1 - a) * inverses[0] + a * inverses[1], (1 - a) * inverses[0] @ means[0] + a * inverses[1] @ means[1]
        )
        height = 0.0
        for k in range(2):
            height += class_density(point, weights[k], means[k], covariances[k])
        heights.append(height)
    peaks = []
    for place in range(len(heights)):
        higher_than_before = place == 0 or heights[place] > heights[place - 1]
        not_lower_than_after = place == len(heights) - 1 or heights[place] >= heights[place + 1]
        if higher_than_before and not_lower_than_after:
            peaks.append(place)
    if len(peaks) < 2:
        return 1.0
    lower_peak = min(heights[peaks[0]], heights[peaks[-1]])
    return min(heights[peaks[0]:peaks[-1] + 1]) / lower_peak


def largest_valley(numbers):
    """The largest valley ratio over every pair of classes of a saved mixture: every pair has a
    valley only if this is below the valley limit."""
    largest = 0.0
    for first in range(len(numbers["weights"])):
        for second in range(first + 1, len(numbers["weights"])):
            largest = max(largest, valley_between(numbers, first, second))
    return largest


def on_grid(value, steps):
    """Whether a share is a whole number of `steps`-ths, from 0 to 1."""
    return bool(abs(value * steps - round(value * steps)) <= 1e-6 and 0 <= value <= 1)


def simulation_test_problems(p, drawn):
    """What is wrong with the p and the number of data sets of one test by simulation that was
    run with rule 7's 999 data sets: p is (1 + the gains reached) / 1,000."""
    problems = []
    if not drawn == TEST_DATA_SETS:
        problems.append(f"not {TEST_DATA_SETS} simulated data sets")
    if pd.isna(p) or not on_grid(p, TEST_DATA_SETS + 1) or p <= 0:
        problems.append("p is not a count over the data sets drawn plus one")
    return problems


def saved_gain(model_entry, points, classes):
    """The gain of one more class between a version's saved mixtures: twice the difference in
    log-likelihood between the mixture with `classes` + 1 classes and the one with `classes`."""
    larger = mixture_probabilities(points, model_entry["numbers"][str(classes + 1)])[2].sum()
    smaller = mixture_probabilities(points, model_entry["numbers"][str(classes)])[2].sum()
    return 2 * (larger - smaller)


def statement_number_problems(row, model_entry, points, width):
    """What is wrong with the numbers of one statement row of a version that was read, other than
    its readings. Which numbers are there follows rule 7 and the Terms: the test of 1 against 2
    always; the stability of two classes if that test rejects at the first level tried, BIC
    chooses two or more and the two classes have a valley under the first limit tried; the test
    of 2 against 3 if the first rejects and three classes are eligible; the claimed number of
    classes (the smaller of the numbers by BIC and ICL) if it is three or more and the second
    test rejects, with the largest valley ratio of its mixture, and its stability if every pair
    has a valley. Beside the gain of each test that was run stands the gain between the saved
    mixtures. The valleys, those gains and the names of the extra classes are recounted from the
    version's saved mixtures. `row` is the statements table's row, `model_entry` the model's
    entry for the version, and `points` and `width` its units' scaled points and trough-to-peak."""
    problems = []
    first_level, first_limit = SETTINGS[0]
    for text in simulation_test_problems(row.p_one_two, row.drawn_one_two):
        problems.append(f"test of 1 against 2: {text}")
    if pd.isna(row.gain_one_two):
        problems.append("no gain of the test of 1 against 2")
    if not same_number(row.fits_gain_one_two, saved_gain(model_entry, points, 1), GAIN_TOLERANCE):
        problems.append("fits_gain_one_two")
    two_valley = valley_between(model_entry["numbers"]["2"], 0, 1)
    if not same_number(row.two_valley, two_valley, CLASS_TOLERANCE):
        problems.append("two_valley")
    first_rejects = bool(row.bic_classes >= 2 and row.p_one_two <= first_level)
    stability = {"two": first_rejects and two_valley < first_limit}
    second_ran = first_rejects and mark(row.three_eligible) is True
    if second_ran:
        for text in simulation_test_problems(row.p_two_three, row.drawn_two_three):
            problems.append(f"test of 2 against 3: {text}")
        if pd.isna(row.gain_two_three):
            problems.append("no gain of the test of 2 against 3")
        if not same_number(row.fits_gain_two_three, saved_gain(model_entry, points, 2), GAIN_TOLERANCE):
            problems.append("fits_gain_two_three")
    elif not (
        pd.isna(row.p_two_three) and pd.isna(row.drawn_two_three) and pd.isna(row.gain_two_three)
        and pd.isna(row.fits_gain_two_three)
    ):
        problems.append("a test of 2 against 3 that the rule does not run")
    claimed = np.nan
    many_valley = np.nan
    names = ""
    smaller = min(row.bic_classes, row.icl_classes)
    if second_ran and smaller >= 3 and row.p_two_three <= first_level:
        claimed = smaller
        claimed_mixture = model_entry["numbers"][str(int(claimed))]
        many_valley = largest_valley(claimed_mixture)
        labels = mixture_probabilities(points, claimed_mixture)[0].argmax(axis=1) + 1
        names = extra_class_names(width, labels)
    if not same_number(row.claimed_classes, claimed, 0):
        problems.append("claimed_classes")
    if not same_number(row.many_valley, many_valley, CLASS_TOLERANCE):
        problems.append("many_valley")
    if row.extra_classes != names:
        problems.append("names of the extra classes")
    stability["many"] = bool(many_valley < first_limit)  # False without a claimed number of classes
    for which, expected in stability.items():
        share = getattr(row, f"{which}_share")
        overlap = getattr(row, f"{which}_overlap")
        if not expected:
            if not (pd.isna(share) and pd.isna(overlap)):
                problems.append(f"a stability of {which} classes that the rule does not compute")
        elif pd.isna(share) or pd.isna(overlap) or not on_grid(share, STABILITY_SUBSETS) or not 0 <= overlap <= 1:
            problems.append(f"stability of {which} classes: not a share of {STABILITY_SUBSETS} subsets, or no overlap")
    if stability["two"] or stability["many"]:
        if not row.subsets == STABILITY_SUBSETS:
            problems.append(f"not {STABILITY_SUBSETS} stability subsets")
    elif not pd.isna(row.subsets):
        problems.append("a number of stability subsets where none was drawn")
    return problems


def intermediate_readings(run_name):
    """What the intermediate-class check's table says of each fit: {(analysis, fit): reading},
    where a fit reads "possibly contaminated" or "unstable" if one of its checked classes does
    (the first of the two that occurs) and "" otherwise. Empty without the table: a fit with a
    third class to check then reads "pending"."""
    path = OUTPUT_DIR / f"class_intermediate_{run_name}.csv"
    readings = {}
    if not path.exists():
        return readings
    table = pd.read_csv(path)
    for row in table.to_dict("records"):
        key = (row["analysis"], row["fit"])
        if key not in readings:
            readings[key] = ""
    for blocking in reversed(BLOCKING_CHECK_READINGS):  # so that the first listed is written last and stands
        for row in table.to_dict("records"):
            if row["reading"] == blocking:
                readings[(row["analysis"], row["fit"])] = blocking
    return readings


def check_class_statements(sessions, run_name, frozen):
    """The statements, re-derived. The table holds the three tested versions of every analysis
    with statements in every area whose main version was fitted, and no other row. A fit that the
    reliability of a gated session or the calibrated size excludes reads "no claim" with that
    reason and no number, and no other does; a version that was not fitted reads "not testable"
    with no number. For each version that was read: its units, eligible numbers of classes,
    numbers of classes by BIC and by ICL and dip test are those of the fits table; its tests drew
    999 data sets and its stability 200 subsets; the numbers that rule 7 computes are there and
    no others; its valley ratios and the names of its extra classes follow from its saved
    mixtures; its readings follow from its numbers by rule 10 under the adopted setting, with the
    intermediate-class check's reading of its fit if that check's table exists; and each
    detection rate that is written is the calibration's at the nearest planned size (a rate may
    be empty only while its calibration cell is unfinished, this file's own rate being empty too,
    counted as pending, or where `frozen` is true, counted as kept empty by the freeze:
    empty_rate_accepted; a wait for a larger calibrated size is accepted if the calibration has
    reached that size since). The fragile marks follow from the three
    versions' readings and eligible classes. The p-values, the tests' own gains and the stability
    numbers are not recounted: that needs the simulations run again. The gain between the saved
    mixtures, written beside each test's gain, is. Skipped if there is no statements table."""
    name = "class statements"
    path = OUTPUT_DIR / f"class_statements_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no statements for {run_name}")
        return True
    statements = pd.read_csv(path)
    absent = [column for column in STATEMENT_NUMBERS + ["extra_classes", "failed_condition"] if column not in statements.columns]
    if len(absent) > 0:
        return print_result(name, False, f"the statements table has no column {absent[0]}: write it again")
    empty_text(statements, ["failed_condition", "extra_classes"])
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    calibration = adopted_rows()
    reliability = load_reliability_tables(sessions)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    expected = expected_fits(fits, areas, STATEMENT_ANALYSES)
    checked = intermediate_readings(run_name)
    problems = []
    pending = 0
    kept = 0  # left empty when the analysis was frozen; their calibration cell has finished since
    waited = 0
    same_fits = set(zip(statements.analysis, statements.fit)) == set(expected)
    if not same_fits or len(statements) != len(TESTED_VERSIONS) * len(expected):
        problems.append("the statements are not exactly the three versions of the fits whose main version was fitted")
    for analysis, fit in expected:
        names = ANALYSIS_FEATURES[analysis]
        group = statements[(statements.analysis == analysis) & (statements.fit == fit)]
        if list(group.version) != TESTED_VERSIONS:
            problems.append(f"{analysis} {fit}: not the three tested versions")
            continue
        main_keys = version_keys(units, features, masks, analysis, fit, "main")
        gated = gated_sessions_recount(units, masks, fit, sessions)
        reason = no_claim_reason_recount(analysis, fit, len(main_keys), gated, reliability, calibration)
        written = group.failed_condition.iloc[0]
        if waited_at_an_earlier_size(written, reason, len(main_keys), len(names), calibration):
            reason = written  # right when the statements were written: the calibration has gone on since
            waited += 1
        adopted = calibration[calibration.dimensions == len(names)]
        flags = {}  # version -> (two classes eligible, three classes eligible)
        for row in group.itertuples():
            label = f"{analysis} {fit} {row.version}"
            flags[row.version] = (False, False)
            if len(adopted) == 0 or adopted.level.iloc[0] != row.level or adopted.valley_limit.iloc[0] != row.valley_limit:
                problems.append(f"{label}: not the adopted setting")
            keys = version_keys(units, features, masks, analysis, fit, row.version)
            numbers_written = [column for column in STATEMENT_NUMBERS if not pd.isna(getattr(row, column))]
            version_fits = fitted_rows(fits, analysis, fit, row.version)
            if reason != "" or len(version_fits) == 0:
                reading = "not testable"
                failed = ""
                if reason != "":
                    reading = "no claim"
                    failed = reason
                if [row.reading_1, row.reading_2, row.failed_condition] != [reading, reading, failed]:
                    problems.append(f"{label}: should read {reading}, with the reason if there is one")
                if row.units != len(keys) or len(numbers_written) > 0 or row.extra_classes != "":
                    problems.append(f"{label}: units, or a number in a row that was not read")
                continue
            entry = saved_version(model, analysis, fit, row.version)
            if entry is None or "2" not in entry["numbers"]:
                problems.append(f"{label}: no saved mixtures to recount from")
                continue
            eligible = [int(classes) for classes in version_fits.classes]
            flags[row.version] = (2 in eligible, 3 in eligible)
            from_fits = {
                "units": int(version_fits.units.iloc[0]),
                "bic_classes": lowest_classes(version_fits, "bic"), "icl_classes": lowest_classes(version_fits, "icl"),
                "dip": version_fits.dip.iloc[0], "dip_p": version_fits.dip_p.iloc[0],
            }
            for column, value in from_fits.items():
                if value is None:
                    value = np.nan
                if not same_number(getattr(row, column), value, 1e-9):
                    problems.append(f"{label}: {column}")
            for truth_column, (truth, counted_column) in DETECTION_TRUTHS.items():
                written = getattr(row, truth_column)
                at_nearest_size = detection_rate(calibration, len(names), truth, counted_column, len(keys))
                if empty_rate_accepted(written, at_nearest_size, frozen):
                    if pd.isna(at_nearest_size):
                        pending += 1
                    else:
                        kept += 1
                elif not same_number(written, at_nearest_size, 1e-9):
                    problems.append(f"{label}: {truth_column}")
            if [mark(row.two_eligible), mark(row.three_eligible)] != list(flags[row.version]):
                problems.append(f"{label}: eligible classes")
            if str(row.eligible) != " ".join(str(classes) for classes in eligible):
                problems.append(f"{label}: eligible numbers of classes")
            points = scaled_points(features.loc[keys], names, model["scaling"])
            width = features.trough_to_peak_ms[keys].to_numpy(dtype=float)
            for text in statement_number_problems(row, entry, points, width):
                problems.append(f"{label}: {text}")
            check_reading = checked.get((analysis, fit), "pending")
            reading_1, reading_2, failed = expected_readings(row, row.level, row.valley_limit, check_reading)
            if [row.reading_1, row.reading_2, row.failed_condition] != [reading_1, reading_2, failed]:
                problems.append(f"{label}: readings")
        main = group.iloc[0]
        fragile_1 = False
        fragile_2 = False
        for other in group.iloc[1:].itertuples():
            if flags["main"][0] and flags[other.version][0] and other.reading_1 != main.reading_1:
                fragile_1 = True
            if flags["main"][1] and flags[other.version][1] and other.reading_2 != main.reading_2:
                fragile_2 = True
            if not (pd.isna(other.fragile_reading_1) and pd.isna(other.fragile_reading_2)):
                problems.append(f"{analysis} {fit} {other.version}: a fragile mark outside the main version")
        if [mark(main.fragile_reading_1), mark(main.fragile_reading_2)] != [fragile_1, fragile_2]:
            problems.append(f"{analysis} {fit}: fragile marks")
    detail = (
        f"{len(statements)} statements of {len(expected)} fits re-derived; {pending} detection rates pending; "
        f"{kept} kept empty by the freeze; {waited} fits waited for a size calibrated since"
    )
    return problems_result(name, problems, detail)


def pair_share(first, second):
    """The share of pairs, one value from each list, in which the first value is the higher, a tie
    counting as half. Counted pair by pair, separately from class_outside.auc."""
    won = 0.0
    for a in first:
        for b in second:
            if a > b:
                won += 1.0
            elif a == b:
                won += 0.5
    return won / (len(first) * len(second))


def resample_counts(size, which, drawn):
    """How many times each value of a group of `size` values is drawn in each of this file's own
    resamples of the group, as resamples x values: a resample draws `size` values with
    replacement. `which` is 0 for a row's first group and 1 for its second, which are resampled
    apart. The counts are kept in `drawn`, so that rows whose groups have the same sizes share
    them: drawing them is what takes the time."""
    if (size, which) not in drawn:
        rng = np.random.default_rng([20261110, which, size])
        counts = rng.multinomial(size, np.full(size, 1 / size), size=OWN_RESAMPLES)
        drawn[(size, which)] = counts.astype(np.int16)
    return drawn[(size, which)]


def interval_brackets(first, second, drawn):
    """Where the two ends of a 95% interval of pair_share must lie, when the interval is the 2.5th
    to 97.5th percentile over 2,000 resamples of each group: (lowest and highest value of the low
    end, lowest and highest value of the high end). `drawn` keeps this file's own resamples
    (resample_counts).

    A percentile taken from 2,000 resamples is itself uncertain. The 2.5th lies between the 1.1th
    and the 4.6th percentile of all possible resamples, except about once in a million interval
    ends; the brackets are those two percentiles as estimated from this check's own 20,000
    resamples, widened to its 0.75th and 5.4th so that its own error is as rare. The high end
    mirrors this. An interval of a level between about 89% and 98.5% therefore passes as 95%.
    A resample draws each group's values with replacement at its own size, so it is given by how
    many times each value is drawn, and its share is those counts applied to the table of which
    value of the first group beats which of the second.
    """
    beats = (first[:, None] > second[None, :]) + 0.5 * (first[:, None] == second[None, :])
    won = (resample_counts(len(first), 0, drawn) @ beats) * resample_counts(len(second), 1, drawn)
    shares = won.sum(axis=1) / (len(first) * len(second))
    return (
        float(np.percentile(shares, 0.75, method="lower")), float(np.percentile(shares, 5.4, method="higher")),
        float(np.percentile(shares, 94.6, method="lower")), float(np.percentile(shares, 99.25, method="higher")),
    )


def holm_three(p_values):
    """Holm-adjusted p-values of the three stated directions, in the order given; a direction
    that was not tested (None) counts with p = 1 and gets None back."""
    filled = []
    for p in p_values:
        if p is None:
            filled.append(1.0)
        else:
            filled.append(p)
    adjusted = [None] * 3
    for i in range(3):
        if p_values[i] is None:
            continue
        largest = 0.0
        for j in range(3):
            # every p at or below this one, times the number of p-values at or above it
            if filled[j] <= filled[i]:
                at_or_above = 0
                for other in filled:
                    if other >= filled[j]:
                        at_or_above += 1
                largest = max(largest, min(1.0, filled[j] * at_or_above))
        adjusted[i] = largest
    return adjusted


def decay_length_recount(template, stored_channels, locations, channel):
    """A unit's footprint decay length (um), recounted separately from class_outside.py: walking
    up and then down the feature channel's column of stored sites, the distance at which the
    peak-to-peak amplitude first falls below 1/e of the feature channel's (on the straight line
    between the last site above that level and the first below it); the mean of the directions
    that get there, NaN if neither does. The template is read as 64-bit numbers whatever its
    stored type."""
    template = np.asarray(template, dtype=float)
    locations = np.asarray(locations, dtype=float)
    level = (template[:, channel].max() - template[:, channel].min()) / np.e
    reached = []
    for direction in [1, -1]:
        column = []  # (distance from the feature channel, amplitude), nearest first
        for site in stored_channels:
            offset = direction * (locations[site, 1] - locations[channel, 1])
            if locations[site, 0] == locations[channel, 0] and offset >= 0:
                column.append((offset, template[:, site].max() - template[:, site].min()))
        column.sort()
        for place in range(1, len(column)):
            if column[place][1] < level:
                (near, near_amplitude), (far, far_amplitude) = column[place - 1], column[place]
                reached.append(near + (far - near) * (near_amplitude - level) / (near_amplitude - far_amplitude))
                break
    if len(reached) == 0:
        return np.nan
    return sum(reached) / len(reached)


def footprints_of(keys, features, analyzers_by_session, stored, lengths):
    """The recounted footprint decay length of each listed unit. `stored` keeps what was read
    from each probe's files and `lengths` every unit's length found so far, so that each probe is
    read once and each unit recounted once."""
    for key in keys:
        if key in lengths:
            continue
        row = features.loc[key]
        place = (row.session, row.probe)
        if place not in stored:
            analyzer = analyzers_by_session[row.session][row.probe]
            stored[place] = (
                analyzer.get_extension("templates").get_data(operator="average"), analyzer.get_channel_locations(),
                list(analyzer.unit_ids), analyzer.sparsity.unit_id_to_channel_indices,
            )
        templates, locations, unit_ids, channels = stored[place]
        template = templates[unit_ids.index(row.unit_id)]
        lengths[key] = decay_length_recount(template, channels[row.unit_id], locations, int(row.channel))
    return np.array([lengths[key] for key in keys])


def spearman(values, width):
    """The Spearman correlation of a variable with trough-to-peak and its p, over the units that
    have a value; (NaN, NaN) with fewer than 3 of them."""
    measured = ~np.isnan(values)
    if measured.sum() < 3:
        return np.nan, np.nan
    result = stats.spearmanr(values[measured], width[measured])
    return result.statistic, result.pvalue


def values_of(variable, keys, tables):
    """A variable's values for the listed units, from the first of the tables that has it."""
    for table in tables:
        if variable in table.columns:
            return table[variable][keys].to_numpy(dtype=float)
    raise KeyError(variable)


def narrowest_and_broadest(values, labels):
    """The values of the narrowest and of the broadest class (labels count from 1 in width
    order), without the units that have no value."""
    measured = ~np.isnan(values)
    return values[measured & (labels == 1)], values[measured & (labels == labels.max())]


def version_classes(model, fits, units, features, masks, analysis, fit, version):
    """The classes of one fitted version, from its mixture in the model file with the number of
    classes that the fits table marks as chosen. Returns a dict: the units' keys, each unit's
    class (from 1, in width order), whether it is uncertain (its probability of its class is
    under 0.9) and the chosen number of classes. None if the version was not fitted, or the model
    does not hold that mixture."""
    rows = fitted_rows(fits, analysis, fit, version)
    if len(rows) == 0:
        return None
    chosen = marked_classes(rows, "chosen")
    entry = saved_version(model, analysis, fit, version)
    if chosen is None or entry is None or str(chosen) not in entry["numbers"]:
        return None
    keys = version_keys(units, features, masks, analysis, fit, version)
    points = scaled_points(features.loc[keys], ANALYSIS_FEATURES[analysis], model["scaling"])
    probabilities, distances, log_density = mixture_probabilities(points, entry["numbers"][str(chosen)])
    return {
        "keys": keys, "labels": probabilities.argmax(axis=1) + 1,
        "uncertain": probabilities.max(axis=1) < UNCERTAIN_BELOW, "chosen": chosen,
    }


def differing_cells(row, expected, tolerance):
    """The columns in which a table row (a dict) differs from the expected values: texts exactly,
    numbers within the tolerance, p-values to six digits, an empty cell where none is expected."""
    names = []
    for column, value in expected.items():
        if column in P_COLUMNS:
            same = same_p(row[column], value)
        else:
            same = same_cell(row[column], value, tolerance)
        if not same:
            names.append(column)
    return names


def interval_problem(row, first, second, drawn):
    """Whether the interval of a row's AUC is wrong: an end outside the bracket in which a
    2,000-resample estimate of it lies (interval_brackets), or written although a group has no
    value. `drawn` keeps this file's own resamples (resample_counts)."""
    if len(first) == 0 or len(second) == 0:
        return not (pd.isna(row["auc_low"]) and pd.isna(row["auc_high"]))
    low_from, low_to, high_from, high_to = interval_brackets(first, second, drawn)
    low_fits = low_from - 1e-9 <= row["auc_low"] <= low_to + 1e-9
    high_fits = high_from - 1e-9 <= row["auc_high"] <= high_to + 1e-9
    return not (low_fits and high_fits)  # an empty end fits neither bracket


def class_row_expected(row, analysis, found, tables, direction):
    """What one row of the outside table about a fit's narrowest and broadest class must hold,
    recounted from each unit's class: its kind, groups, number of classes, units, medians, AUC,
    the test across the classes (rate and LvR only), and the stated direction with its one-sided
    p, if `direction` ("higher" or "lower") is stated for this fit and variable. The numbers are
    empty if either class has no value. Returns (expected values by column, the two groups'
    values)."""
    values = values_of(row["variable"], found["keys"], tables)
    labels = found["labels"]
    first, second = narrowest_and_broadest(values, labels)
    is_firing = row["variable"] in ["rate_hz", "lvr"]
    expected = {
        "kind": "firing" if is_firing else "feature not used by the analysis",
        "group_1": "narrowest class", "group_2": "broadest class", "classes": int(labels.max()),
        "units_1": len(first), "units_2": len(second), "median_1": np.nan, "median_2": np.nan, "auc": np.nan,
        "test": "", "p": np.nan, "direction": "", "p_one_sided": np.nan,
    }
    if len(first) == 0 or len(second) == 0:
        return expected, first, second
    expected["median_1"] = np.median(first)
    expected["median_2"] = np.median(second)
    expected["auc"] = pair_share(first, second)
    if is_firing and labels.max() == 2:
        expected["test"] = "Mann-Whitney"
        expected["p"] = stats.mannwhitneyu(first, second, alternative="two-sided").pvalue
    elif is_firing:
        groups = []
        for k in range(1, labels.max() + 1):
            group = values[~np.isnan(values) & (labels == k)]
            if len(group) > 0:
                groups.append(group)
        expected["test"] = "Kruskal-Wallis"
        expected["p"] = stats.kruskal(*groups).pvalue
    if direction == "higher":
        expected["direction"] = "higher in the narrowest class"
        expected["p_one_sided"] = stats.mannwhitneyu(first, second, alternative="greater").pvalue
    if direction == "lower":
        expected["direction"] = "lower in the narrowest class"
        expected["p_one_sided"] = stats.mannwhitneyu(first, second, alternative="less").pvalue
    return expected, first, second


def broadest_row_expected(row, found_by_fit, tables):
    """What one descriptive row about the broadest classes of the two fits of BROADEST_PAIR must
    hold: units, medians and the AUC, and no test, direction or mark. Returns (expected values by
    column, the two groups' values)."""
    groups = []
    for fit in BROADEST_PAIR:
        values = values_of(row["variable"], found_by_fit[fit]["keys"], tables)
        groups.append(narrowest_and_broadest(values, found_by_fit[fit]["labels"])[1])
    first, second = groups
    expected = {
        "kind": "broadest classes, descriptive", "group_1": f"broadest class of {BROADEST_PAIR[0]}",
        "group_2": f"broadest class of {BROADEST_PAIR[1]}", "classes": np.nan,
        "units_1": len(first), "units_2": len(second), "median_1": np.nan, "median_2": np.nan, "auc": np.nan,
        "test": "", "p": np.nan, "direction": "", "p_one_sided": np.nan, "p_holm": np.nan, "met": "",
    }
    if len(first) > 0 and len(second) > 0:  # the numbers are empty if a class has no value
        expected["median_1"] = np.median(first)
        expected["median_2"] = np.median(second)
        expected["auc"] = pair_share(first, second)
    return expected, first, second


def profile_expected(row, fit, found, tables, units, features):
    """What one row of the by-class table must hold, recounted from each unit's class: the class's
    units and uncertain units, its medians of rate, LvR and the quality measures, its units with
    the Bombcell flag, and the correlation of rate and of LvR with trough-to-peak among its
    units. Returns (expected values by column, the class's unit keys)."""
    members = found["labels"] == row["class"]
    member_keys = [key for key, is_member in zip(found["keys"], members) if is_member]
    width = features.trough_to_peak_ms[member_keys].to_numpy(dtype=float)
    expected = {
        "units": len(member_keys), "uncertain_units": int(found["uncertain"][members].sum()),
        "bombcell_units": int(features.bombcell_non_somatic[member_keys].sum()),
    }
    for variable in ["rate_hz", "lvr", "snr", "amplitude_median", "num_spikes", "rp_contamination", "depth_um"]:
        values = values_of(variable, member_keys, tables)
        expected[f"median_{variable}"] = np.nan
        if (~np.isnan(values)).any():
            expected[f"median_{variable}"] = np.median(values[~np.isnan(values)])
    for variable in ["rate_hz", "lvr"]:
        rho, p = spearman(values_of(variable, member_keys, tables), width)
        expected[f"{variable}_trend_rho"] = rho
        expected[f"{variable}_trend_p"] = p
    if fit not in FOOTPRINT_FITS:
        expected.update({"footprint_units": np.nan, "median_footprint_um": np.nan, "axon_like_units": np.nan})
    return expected, member_keys


def check_class_outside(sessions, run_name, analyzers_by_session):
    """The outside checks, recounted in all six versions from each unit's class under the saved
    mixtures. The differences table holds exactly the rows of the fits with two classes or more
    and of the variables that did not form the classes, and the comparison of the two fits'
    broadest classes; the by-class table one row per class of every fitted version. Every row's
    kind, groups, number of classes, units, medians and AUC (counted pair by pair); the ends of
    its interval (each within the bracket that 2,000 resamples allow); the test across the
    classes, for rate and LvR only; no test on a feature, and none about a feature that formed
    the classes; the stated directions, tested wherever their fit has two classes with values,
    their Holm correction over the three and their marks, and no direction, one-sided p or mark
    elsewhere. Every number of the by-class table, with the footprint recounted from the stored
    templates when the analyzers are given. Skipped if there is no table."""
    name = "outside checks"
    path = OUTPUT_DIR / f"class_outside_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no outside checks for {run_name}")
        return True
    differences = pd.read_csv(path)
    empty_text(differences, ["kind", "group_1", "group_2", "test", "direction", "met"])
    by_class = pd.read_csv(OUTPUT_DIR / f"class_outside_by_class_{run_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    tables = [firing, features, units]
    pair_name = f"{BROADEST_PAIR[0]} against {BROADEST_PAIR[1]}"
    problems = []
    rows_expected = 0
    profiles_expected = 0
    footprint_classes = 0
    stored = {}
    lengths = {}
    for analysis in STATEMENT_ANALYSES:
        unused = [feature for feature in RELIABLE_FEATURES if feature not in ANALYSIS_FEATURES[analysis]]
        for version in masks:
            drawn = {}  # this version's own resamples, by group size
            found_by_fit = {}  # fit -> the classes of this version, for the fits that were made
            for fit in areas:
                found = version_classes(model, fits, units, features, masks, analysis, fit, version)
                if found is not None:
                    found_by_fit[fit] = found
                elif len(fitted_rows(fits, analysis, fit, version)) > 0:
                    problems.append(f"{analysis} {fit} {version}: no saved mixture to recount from")
            rows = differences[(differences.analysis == analysis) & (differences.version == version)]
            # which rows there must be
            expected_rows = []
            for fit, found in found_by_fit.items():
                if found["chosen"] >= 2:
                    for variable in ["rate_hz", "lvr"] + unused:
                        expected_rows.append((fit, variable))
            has_pair = True
            for fit in BROADEST_PAIR:
                if fit not in found_by_fit or found_by_fit[fit]["chosen"] < 2:
                    has_pair = False
            if has_pair:
                expected_rows = expected_rows + [(pair_name, "rate_hz"), (pair_name, "lvr")]
            rows_expected += len(expected_rows)
            if sorted(zip(rows.fit, rows.variable)) != sorted(expected_rows):
                problems.append(f"{analysis} {version}: not the rows of the fits with two classes or more")
                continue
            # every row, and the one-sided p of each stated direction that is tested
            tested = {}  # (fit, variable) -> the row of a stated direction that is tested
            for row in rows.to_dict("records"):
                label = f"{analysis} {row['fit']} {version} {row['variable']}"
                if row["fit"] == pair_name:
                    expected, first, second = broadest_row_expected(row, found_by_fit, tables)
                else:
                    if row["variable"] in ANALYSIS_FEATURES[analysis]:
                        problems.append(f"{label}: a feature that formed the classes")
                        continue
                    direction = None
                    for stated_fit, stated_variable, stated_direction in STATED_DIRECTIONS:
                        if stated_fit == row["fit"] and stated_variable == row["variable"]:
                            direction = stated_direction
                    expected, first, second = class_row_expected(row, analysis, found_by_fit[row["fit"]], tables, direction)
                    if expected["direction"] != "":
                        tested[(row["fit"], row["variable"])] = row
                    else:
                        expected["p_holm"] = np.nan
                        expected["met"] = ""
                for column in differing_cells(row, expected, CLASS_TOLERANCE):
                    problems.append(f"{label}: {column}")
                if interval_problem(row, first, second, drawn):
                    problems.append(f"{label}: interval of the AUC")
            # the Holm correction over the three stated directions, and their marks
            p_values = []
            for fit, variable, direction in STATED_DIRECTIONS:
                if (fit, variable) in tested:
                    p_values.append(float(tested[(fit, variable)]["p_one_sided"]))
                else:
                    p_values.append(None)
            for (fit, variable, direction), adjusted in zip(STATED_DIRECTIONS, holm_three(p_values)):
                if adjusted is None:
                    continue
                row = tested[(fit, variable)]
                expected_mark = "not met"
                if adjusted <= 0.05:
                    expected_mark = "met"
                if not same_p(row["p_holm"], adjusted) or row["met"] != expected_mark:
                    problems.append(f"{analysis} {fit} {version} {variable}: Holm correction or mark")
            # the by-class table: one row per class of every fit that was made in this version
            for fit, found in found_by_fit.items():
                profile = by_class[(by_class.analysis == analysis) & (by_class.fit == fit) & (by_class.version == version)]
                classes = int(found["labels"].max())
                profiles_expected += classes
                if list(profile["class"]) != list(range(1, classes + 1)):
                    problems.append(f"{analysis} {fit} {version}: classes in the by-class table")
                    continue
                for row in profile.to_dict("records"):
                    label = f"{analysis} {fit} {version} class {row['class']}"
                    expected, member_keys = profile_expected(row, fit, found, tables, units, features)
                    if fit in FOOTPRINT_FITS and analyzers_by_session is not None:
                        footprint_classes += 1
                        reach = footprints_of(member_keys, features, analyzers_by_session, stored, lengths)
                        reach = reach[~np.isnan(reach)]
                        expected["footprint_units"] = len(reach)
                        expected["axon_like_units"] = int((reach < AXON_LIKE_BELOW_UM).sum())
                        median_reach = np.nan
                        if len(reach) > 0:
                            median_reach = np.median(reach)
                        # templates stored in single precision give amplitudes whose last digits
                        # depend on how they are subtracted, so the length is compared more loosely
                        if not same_number(row["median_footprint_um"], median_reach, FOOTPRINT_TOLERANCE_UM):
                            problems.append(f"{label}: median_footprint_um in the by-class table")
                    for column in differing_cells(row, expected, 1e-6):
                        problems.append(f"{label}: {column} in the by-class table")
                    if row["by_session"] != counted_by_session(units.session[member_keys], sessions):
                        problems.append(f"{label}: sessions in the by-class table")
    if len(differences) != rows_expected:
        problems.append(f"{len(differences)} rows in the outside table, expected {rows_expected}")
    if len(by_class) != profiles_expected:
        problems.append(f"{len(by_class)} rows in the by-class table, expected {profiles_expected}")
    detail = (
        f"{rows_expected} rows and {profiles_expected} classes of the six versions recounted; "
        f"{footprint_classes} classes' footprints recounted from the templates"
    )
    return problems_result(name, problems, detail)


def check_class_versions(sessions, run_name):
    """The comparison of versions and the agreement between analyses, recounted from each unit's
    class under the saved mixtures. Every fitted version of every analysis and area has its row,
    with the units, eligible numbers of classes and chosen number of the fits table, its class
    shares, the units it shares with the main version and the adjusted Rand index of the two on
    those units. Every pair of analyses fitted in an area has its row, with their numbers of
    classes, the units in both and the adjusted Rand index of their main classes. Skipped if
    there is no table."""
    name = "versions and agreement"
    path = OUTPUT_DIR / f"class_versions_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no versions table for {run_name}")
        return True
    version_table = pd.read_csv(path)
    agreement = pd.read_csv(OUTPUT_DIR / f"class_agreement_{run_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    expected_rows = 0
    main_classes = {}  # (analysis, fit) -> the main version's classes
    for analysis, fit in expected_fits(fits, areas, list(ANALYSIS_FEATURES)):
        main = version_classes(model, fits, units, features, masks, analysis, fit, "main")
        if main is None:
            problems.append(f"{analysis} {fit}: no saved mixture of the main version to recount from")
            continue
        main_classes[(analysis, fit)] = main
        main_label_of = dict(zip(main["keys"], main["labels"]))
        for version in masks:
            version_fits = fitted_rows(fits, analysis, fit, version)
            row = version_table[
                (version_table.analysis == analysis) & (version_table.fit == fit) & (version_table.version == version)
            ]
            if len(version_fits) == 0:
                if len(row) > 0:
                    problems.append(f"{analysis} {fit} {version}: a row for a version that was not fitted")
                continue
            expected_rows += 1
            found = version_classes(model, fits, units, features, masks, analysis, fit, version)
            if len(row) != 1 or found is None:
                problems.append(f"{analysis} {fit} {version}: no row, or no saved mixture to recount from")
                continue
            row = row.iloc[0]
            eligible = " ".join(str(int(classes)) for classes in version_fits.classes)
            if row.units != version_fits.units.iloc[0] or str(row.eligible) != eligible or row.classes != found["chosen"]:
                problems.append(f"{analysis} {fit} {version}: units, eligible or chosen numbers of classes")
                continue
            written = [float(share) for share in str(row.shares).split("; ")]
            same_shares = len(written) == found["chosen"]
            for k, share in enumerate(written):
                if not abs(share - np.mean(found["labels"] == k + 1)) <= 0.005 + 1e-9:  # written to two decimals
                    same_shares = False
            if not same_shares:
                problems.append(f"{analysis} {fit} {version}: class shares")
            shared_main = []
            shared_own = []
            for key, own_label in zip(found["keys"], found["labels"]):
                if key in main_label_of:
                    shared_main.append(main_label_of[key])
                    shared_own.append(own_label)
            index = adjusted_rand_score(shared_main, shared_own)
            if row.units_shared_with_main != len(shared_own) or not same_number(row.rand_index_against_main, index, 1e-9):
                problems.append(f"{analysis} {fit} {version}: units shared with main, or the Rand index against main")
    if len(version_table) != expected_rows:
        problems.append(f"{len(version_table)} version rows, expected {expected_rows}")
    expected_pairs = 0
    analyses = list(ANALYSIS_FEATURES)
    for fit in areas:
        for i in range(len(analyses)):
            for j in range(i + 1, len(analyses)):
                if (analyses[i], fit) not in main_classes or (analyses[j], fit) not in main_classes:
                    continue
                expected_pairs += 1
                first = main_classes[(analyses[i], fit)]
                second = main_classes[(analyses[j], fit)]
                first_label_of = dict(zip(first["keys"], first["labels"]))
                second_label_of = dict(zip(second["keys"], second["labels"]))
                shared = [key for key in first_label_of if key in second_label_of]
                row = agreement[
                    (agreement.fit == fit) & (agreement.analysis == analyses[i]) & (agreement.other_analysis == analyses[j])
                ]
                index = adjusted_rand_score([first_label_of[key] for key in shared], [second_label_of[key] for key in shared])
                if len(row) != 1:
                    problems.append(f"{fit} {analyses[i]} and {analyses[j]}: no row")
                    continue
                row = row.iloc[0]
                same_classes = row.classes == first["chosen"] and row.other_classes == second["chosen"]
                if not same_classes or row.units_shared != len(shared) or not same_number(row.rand_index, index, 1e-9):
                    problems.append(f"{fit} {analyses[i]} and {analyses[j]}: agreement")
    if len(agreement) != expected_pairs:
        problems.append(f"{len(agreement)} agreement rows, expected {expected_pairs}")
    return problems_result(name, problems, f"{expected_rows} versions and {expected_pairs} pairs of analyses recounted")


def testable_recount(num_spikes, total_samples, fs):
    """Whether a unit with this many spikes could be flagged as likely contaminated while still
    passing the main cut (analysis_plan.md, "Intermediate-class check"): with the largest whole
    number of refractory pairs that keeps rp_contamination below 0.5, the lower bound is above
    0.20. The lower bound is the checks' own (garwood_lower_mean)."""
    pairs = 0
    while contamination_from_pairs(pairs + 1, num_spikes, total_samples, fs) < MAIN_CONTAMINATION_CUT:
        pairs += 1
    lower = contamination_from_pairs(garwood_lower_mean(pairs), num_spikes, total_samples, fs)
    return bool(lower > LIKELY_CONTAMINATED_CUT)


def claimed_recount(rows):
    """The number of classes that a claim of more than two classes would be about in one fitted
    version: the smaller of the numbers by BIC and by ICL among its rows of the fits table."""
    return min(lowest_classes(rows, "bic"), lowest_classes(rows, "icl"))


def means_and_shares_recount(width, labels):
    """Each class's mean trough-to-peak and its share of the units, in class order; labels count
    from 1."""
    means = []
    shares = []
    for k in range(1, int(labels.max()) + 1):
        means.append(float(width[labels == k].mean()))
        shares.append(float((labels == k).mean()))
    return means, shares


def break_recount(mean_ms, share, refit_means, refit_shares):
    """Whether a refit breaks a class, with the shift of its mean trough-to-peak (ms) and the
    change of its share: broken if the refit has fewer than three classes, or if its class
    nearest in mean trough-to-peak among those between its narrowest and broadest has moved by
    0.033 ms or more or changed its share by 10 points or more."""
    if len(refit_means) < 3:
        return True, np.nan, np.nan
    nearest = 1
    for k in range(2, len(refit_means) - 1):
        if abs(refit_means[k] - mean_ms) < abs(refit_means[nearest] - mean_ms):
            nearest = k
    moved = refit_means[nearest] - mean_ms
    changed = refit_shares[nearest] - share
    return bool(abs(moved) >= MOVED_MS or abs(changed) >= SHARE_CHANGED), moved, changed


def intermediate_reading(row):
    """The reading that the intermediate-class check's rule gives for the numbers of one row of
    its table (a dict)."""
    broken = mark(row["broken"]) is True
    enriched = mark(row["enriched"]) is True
    if (broken and row["break_rate"] < FEW_RANDOM_BREAKS) or enriched:  # an empty break rate is not under the limit
        return "possibly contaminated"
    if broken:
        return "unstable"
    if row["slow_members"] == 0 or mark(row["too_many"]) is True:
        return "passes"
    return "partly checked"


def check_class_intermediate(sessions, run_name, analyzers_by_session):
    """The intermediate-class check's table, recounted from the unit, feature and firing tables,
    the fits table and the saved mixtures. The table holds one row for every class other than
    the narrowest and the broadest of each area's main fit of an analysis with statements whose
    smaller number of classes by BIC and by ICL is three or more, and no other row. For each
    row: the class's members, mean trough-to-peak, share and name; the likely contaminated units
    and members; step 1 from the saved version without the likely contaminated units (its units
    and classes, whether it breaks the class, the shift, the change of share, the Rand index);
    that the random refits number 200, or every possible set, or none, and that the break rate
    is their breaks over their number; the testable and slow members and the enrichment test;
    that blends were made exactly where step 5 calls for them, with the p of the slow members
    from the written share; rate and LvR between the refit's classes; and the reading from the
    row's own numbers. Not recounted: the random refits and the blends themselves. Which units
    are testable needs each recording's length; without the recordings (`analyzers_by_session`
    is None) the numbers that rest on it are left alone. Skipped if there is no table."""
    name = "intermediate-class check"
    path = OUTPUT_DIR / f"class_intermediate_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no table for {run_name}")
        return True
    written_table = pd.read_csv(path)
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, firing, masks = load_round(sessions)
    problems = []
    rows_expected = 0
    for analysis in STATEMENT_ANALYSES:
        for fit in analysed_areas(sessions):
            label = f"{analysis} {fit}"
            written = written_table[(written_table.analysis == analysis) & (written_table.fit == fit)]
            main_rows = fitted_rows(fits, analysis, fit, "main")
            if len(main_rows) == 0 or claimed_recount(main_rows) < 3:
                if len(written) > 0:
                    problems.append(f"{label}: rows of a fit that has no class to check")
                continue
            claimed = claimed_recount(main_rows)
            rows_expected += claimed - 2
            if list(written["class"]) != list(range(2, claimed)):
                problems.append(f"{label}: not one row for each class between the narrowest and the broadest")
                continue
            names = ANALYSIS_FEATURES[analysis]
            keys = version_keys(units, features, masks, analysis, fit, "main")
            points = scaled_points(features.loc[keys], names, model["scaling"])
            width = features.trough_to_peak_ms[keys].to_numpy(dtype=float)
            entry = saved_version(model, analysis, fit, "main")
            labels = mixture_probabilities(points, entry["numbers"][str(claimed)])[0].argmax(axis=1) + 1
            means, shares = means_and_shares_recount(width, labels)
            called = extra_class_names(width, labels).split("; ")
            likely = (units.rp_contamination_lower[keys] > LIKELY_CONTAMINATED_CUT).to_numpy()
            contamination = units.rp_contamination[keys].to_numpy(dtype=float)
            # step 1: the saved version without the likely contaminated units
            refit_rows = fitted_rows(fits, analysis, fit, REFIT_VERSION)
            refit_claimed = claimed_recount(refit_rows)
            refit_keys = version_keys(units, features, masks, analysis, fit, REFIT_VERSION)
            refit_points = scaled_points(features.loc[refit_keys], names, model["scaling"])
            refit_entry = saved_version(model, analysis, fit, REFIT_VERSION)
            refit_labels = mixture_probabilities(refit_points, refit_entry["numbers"][str(refit_claimed)])[0].argmax(axis=1) + 1
            refit_width = features.trough_to_peak_ms[refit_keys].to_numpy(dtype=float)
            refit_means, refit_shares = means_and_shares_recount(refit_width, refit_labels)
            main_class = dict(zip(keys, labels))
            rand_index = adjusted_rand_score([main_class[key] for key in refit_keys], refit_labels)
            firing_expected = {}
            for variable in ["rate_hz", "lvr"]:
                firing_expected[variable] = (np.nan, np.nan)
                if refit_claimed >= 2:
                    values = values_of(variable, refit_keys, [firing, features])
                    first, second = narrowest_and_broadest(values, refit_labels)
                    if refit_claimed == 2:
                        p = stats.mannwhitneyu(first, second, alternative="two-sided").pvalue
                    else:
                        groups = []
                        for k in range(1, refit_claimed + 1):
                            groups.append(values[(refit_labels == k) & ~np.isnan(values)])
                        p = stats.kruskal(*groups).pvalue
                    firing_expected[variable] = (p, pair_share(first, second))
            testable = None
            if analyzers_by_session is not None:
                testable = []
                for key in keys:
                    unit = units.loc[key]
                    analyzer = analyzers_by_session[unit.session][unit.probe]
                    testable.append(testable_recount(unit.num_spikes, analyzer.get_total_samples(), analyzer.sampling_frequency))
                testable = np.array(testable)
            for row in written.to_dict("records"):
                k = int(row["class"])
                members = labels == k
                broken, moved, changed = break_recount(means[k - 1], shares[k - 1], refit_means, refit_shares)
                expected = {
                    "classes": claimed, "units": len(keys), "members": int(members.sum()),
                    "mean_trough_to_peak_ms": means[k - 1], "share": shares[k - 1],
                    "likely_contaminated_units": int(likely.sum()),
                    "likely_contaminated_members": int((members & likely).sum()),
                    "refit_units": len(refit_keys), "refit_classes": refit_claimed,
                    "moved_us": 1000 * moved, "share_change_points": 100 * changed, "rand_index": rand_index,
                    "refit_rate_p": firing_expected["rate_hz"][0], "refit_rate_auc": firing_expected["rate_hz"][1],
                    "refit_lvr_p": firing_expected["lvr"][0], "refit_lvr_auc": firing_expected["lvr"][1],
                }
                if testable is not None:
                    inside = contamination[members & testable]
                    outside = contamination[~members & testable]
                    enriched_p = np.nan
                    if len(inside) >= MIN_TESTABLE_MEMBERS and len(outside) > 0:
                        enriched_p = stats.mannwhitneyu(inside, outside, alternative="greater").pvalue
                    median_inside = np.nan
                    if len(inside) > 0:
                        median_inside = float(np.median(inside))
                    expected.update({
                        "testable_members": int((members & testable).sum()),
                        "slow_members": int((members & ~testable).sum()),
                        "slow_share": float((members & ~testable).sum() / members.sum()),
                        "slow_units": int((~testable).sum()), "enriched_p": enriched_p,
                        "median_contamination_testable": median_inside,
                    })
                    if mark(row["enriched"]) != bool(enriched_p < ENRICHED_BELOW):
                        problems.append(f"{label} class {k}: enriched")
                    pool = int((testable & ~likely).sum())
                    left_out = int(likely.sum())
                    refits = 0
                    if left_out <= pool:
                        refits = min(RANDOM_REFITS, special.comb(pool, left_out, exact=True))
                    if row["random_refits"] != refits:
                        problems.append(f"{label} class {k}: the number of random refits")
                for column, value in expected.items():
                    if not same_number(row[column], value, 1e-6):
                        problems.append(f"{label} class {k}: {column}")
                if mark(row["broken"]) != broken:
                    problems.append(f"{label} class {k}: broken")
                if row["called"] != called[k - 2].split(": ")[1]:
                    problems.append(f"{label} class {k}: what the class is called")
                rate = np.nan
                if row["random_refits"] > 0:
                    rate = row["random_breaks"] / row["random_refits"]
                if not 0 <= row["random_breaks"] <= row["random_refits"] or not same_number(row["break_rate"], rate, 1e-9):
                    problems.append(f"{label} class {k}: the break rate")
                blends_called_for = not broken and mark(row["enriched"]) is False and row["slow_members"] > 0
                if blends_called_for != (not pd.isna(row["blends"])):
                    problems.append(f"{label} class {k}: blends where step 5 does not call for them, or none where it does")
                too_many_p = np.nan
                if not pd.isna(row["blend_share"]):
                    too_many_p = stats.binom.sf(row["slow_members"] - 1, row["slow_units"], row["blend_share"])
                    if not on_grid(row["blend_share"], int(row["blends"])):
                        problems.append(f"{label} class {k}: the blends' share is not a count over the blends")
                if not same_number(row["too_many_p"], too_many_p, 1e-9) or mark(row["too_many"]) != bool(too_many_p < TOO_MANY_BELOW):
                    problems.append(f"{label} class {k}: whether the slow members are too many to be blends")
                if row["reading"] != intermediate_reading(row):
                    problems.append(f"{label} class {k}: reading")
    if len(written_table) != rows_expected:
        problems.append("the table does not hold exactly the classes to check")
    return problems_result(name, problems, f"{rows_expected} classes of the claimed fits recounted")


def class_counts_text(labels, classes):
    """The units of each class as the fold table words them, with their shares: "class 1:
    21 (0.41); class 2: 30 (0.59)". Labels count from 1."""
    parts = []
    for k in range(1, classes + 1):
        count = int((labels == k).sum())
        parts.append(f"class {k}: {count} ({count / len(labels):.2f})")
    return "; ".join(parts)


def fisher_two_sided(table):
    """Fisher's exact test of a 2 x 2 table of counts, two-sided: the total probability of the
    tables with the same margins that are no more probable than the one observed."""
    (first, second), (third, fourth) = table
    total = first + second + third + fourth
    row_total = first + second
    column_total = first + third
    possible = np.arange(max(0, row_total + column_total - total), min(row_total, column_total) + 1)
    probabilities = stats.hypergeom.pmf(possible, total, column_total, row_total)
    observed = stats.hypergeom.pmf(first, total, column_total, row_total)
    return float(probabilities[probabilities <= observed * (1 + 1e-7)].sum())


def chi_square(table):
    """The chi-square statistic of a table of counts: over its cells, (count - expected)^2 /
    expected, where expected is the row total times the column total over the grand total."""
    table = np.asarray(table, dtype=float)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    filled = expected > 0
    return float(((table[filled] - expected[filled]) ** 2 / expected[filled]).sum())


def shuffled_p_tolerance(written, recounted):
    """How far apart two p-values may lie when each comes from REPLICATION_SHUFFLES shuffles of
    its own: 5 SD of their difference, taken at the larger of the two, plus five counts. Two such
    estimates of one p differ by more than this less than about once in a million."""
    if pd.isna(written) or pd.isna(recounted):
        return 0.0
    p = max(written, recounted)
    return 5 * np.sqrt(2 * p * (1 - p) / REPLICATION_SHUFFLES) + 5 / REPLICATION_SHUFFLES


def shares_p_recount(training_labels, held_out_labels, classes):
    """The p of the class shares differing between the training and the held-out units (rule 14):
    Fisher's exact test for two classes; for more, the share of this file's own shuffles of which
    units are held out whose chi-square statistic is at least the observed one (compared within
    shuffled_p_tolerance). NaN for one class."""
    if classes < 2:
        return np.nan
    counts = []
    for labels in [training_labels, held_out_labels]:
        counts.append([int((labels == k).sum()) for k in range(1, classes + 1)])
    if classes == 2:
        return fisher_two_sided(counts)
    observed = chi_square(counts)
    pooled = np.concatenate([training_labels, held_out_labels])
    rng = np.random.default_rng(20261110)
    reached = 0
    for shuffle in range(REPLICATION_SHUFFLES):
        shuffled = rng.permutation(pooled)
        shuffled_counts = []
        for labels in [shuffled[: len(training_labels)], shuffled[len(training_labels):]]:
            shuffled_counts.append([int((labels == k).sum()) for k in range(1, classes + 1)])
        if chi_square(shuffled_counts) >= observed - 1e-12:
            reached += 1
    return (1 + reached) / (1 + REPLICATION_SHUFFLES)


def unmatched_p_recount(unmatched, held_out_units, model_units, rank):
    """The chance of at least `unmatched` of `held_out_units` units lying beyond a threshold that
    is the rank-th smallest of `model_units` distances, if the held-out units are like the model's
    own: the share of like units beyond such a threshold follows a beta distribution with
    parameters model_units - rank + 1 and rank, so their number is beta-binomial. Summed term by
    term."""
    a = model_units - rank + 1
    b = rank
    total = 0.0
    for count in range(int(unmatched), int(held_out_units) + 1):
        log_ways = (
            special.gammaln(held_out_units + 1) - special.gammaln(count + 1) - special.gammaln(held_out_units - count + 1)
        )
        total += np.exp(log_ways + special.betaln(count + a, held_out_units - count + b) - special.betaln(a, b))
    return float(total)


def percentile_bracket(level, resamples):
    """Between which two levels of all possible resamples a percentile lies when it is taken from
    `resamples` of them: `level` (a share between 0 and 1) give or take 6 SD of its own error,
    widened by 5 SD of the error with which this file's own OWN_RESAMPLES estimate those two
    levels. Returns (from, to) as shares. With 9,999 resamples the 2.5th percentile lies between
    the 1.1th and the 4.1th."""
    spread = 6 * np.sqrt(level * (1 - level) / resamples)
    low = max(0.0, level - spread)
    high = min(1.0, level + spread)
    low = max(0.0, low - 5 * np.sqrt(low * (1 - low) / OWN_RESAMPLES))
    high = min(1.0, high + 5 * np.sqrt(high * (1 - high) / OWN_RESAMPLES))
    return low, high


def gain_recount(smaller, larger, points):
    """The held-out gain of one saved mixture over a smaller one on held-out units (rule 14): the
    mean over the units of the difference in log-density; the share of the summed gain from the
    five units with the largest gains (NaN if the sum is not positive); and, from this file's own
    resamples of the units, the brackets in which the two ends of a 95% interval from
    GAIN_RESAMPLES resamples lie (percentile_bracket) and the one-sided p with the tolerance that
    two such estimates differ by less than about once in a million. Returns a dict."""
    gains = mixture_probabilities(points, larger)[2] - mixture_probabilities(points, smaller)[2]
    rng = np.random.default_rng(20261110)
    means = np.zeros(OWN_RESAMPLES)
    for resample in range(OWN_RESAMPLES):
        means[resample] = rng.choice(gains, size=len(gains)).mean()
    share = np.nan
    if gains.sum() > 0:
        share = float(np.sort(gains)[-LARGEST_GAINS:].sum() / gains.sum())
    p = (1 + int((means <= 0).sum())) / (1 + OWN_RESAMPLES)
    low_from, low_to = percentile_bracket(0.025, GAIN_RESAMPLES)
    high_from, high_to = percentile_bracket(0.975, GAIN_RESAMPLES)
    return {
        "gain": float(gains.mean()), "share_of_largest": share,
        "low_from": float(np.percentile(means, 100 * low_from, method="lower")),
        "low_to": float(np.percentile(means, 100 * low_to, method="higher")),
        "high_from": float(np.percentile(means, 100 * high_from, method="lower")),
        "high_to": float(np.percentile(means, 100 * high_to, method="higher")),
        "p": p,
        "p_tolerance": 6 * np.sqrt(p * (1 - p) * (1 / GAIN_RESAMPLES + 1 / OWN_RESAMPLES)) + 5 / GAIN_RESAMPLES,
    }


def is_empty(value):
    """Whether a table cell holds nothing: no text, or no number."""
    if isinstance(value, str):
        return value == ""
    return bool(pd.isna(value))


def refit_recount(points, features, seed, training_two):
    """What a held-out session's own fits give without the simulations (rule 14): the numbers of
    classes by BIC and by ICL among the eligible ones (each the lowest score among the fits whose
    smallest class has 5 units), whether three classes are eligible, the adjusted Rand index of
    its own two-class labels against the training two-class mixture's labels of the same units,
    the valley ratio of its two classes, the largest valley ratio of the fit of the smaller of
    the two choices where that is three classes or more (NaN otherwise), and the gain between its
    fits of two and three classes, twice their difference in log-likelihood (NaN where three are
    not eligible). The fit of K classes starts from the seed + K, as the rule code documents; the
    fits and the scores are this file's own. Returns a dict."""
    best_bic = None  # (classes, score) of the lowest BIC among the fits whose smallest class has 5 units
    best_icl = None  # the same for ICL
    fits = {}
    log_likelihoods = {}
    counts = eligible_counts(len(points), features)
    for classes in counts:
        numbers = fit_by_rule_4(points, classes, seed + classes)
        fits[classes] = numbers
        probabilities, distances, log_density = mixture_probabilities(points, numbers)
        log_likelihoods[classes] = float(log_density.sum())
        labels = probabilities.argmax(axis=1)
        smallest = min(int((labels == k).sum()) for k in range(classes))
        bic = -2 * float(log_density.sum()) + free_parameters(classes, features) * np.log(len(points))
        icl = bic - 2 * float(np.log(probabilities.max(axis=1)).sum())
        if smallest >= MIN_CLASS_UNITS:
            if best_bic is None or bic < best_bic[1]:
                best_bic = (classes, bic)
            if best_icl is None or icl < best_icl[1]:
                best_icl = (classes, icl)
    bic_classes = 1
    icl_classes = 1
    if best_bic is not None:
        bic_classes = best_bic[0]
        icl_classes = best_icl[0]
    two = fits[2]
    claimed = min(bic_classes, icl_classes)  # the classes a third-class claim is about (rule 10)
    claimed_valley = np.nan
    if claimed >= 3:
        claimed_valley = largest_valley(fits[claimed])
    own_labels = mixture_probabilities(points, two)[0].argmax(axis=1)
    training_labels = mixture_probabilities(points, training_two)[0].argmax(axis=1)
    fits_gain_two_three = np.nan
    if 3 in counts:
        fits_gain_two_three = 2 * (log_likelihoods[3] - log_likelihoods[2])
    return {
        "bic_classes": bic_classes, "icl_classes": icl_classes, "three_eligible": 3 in counts,
        "rand_index": float(adjusted_rand_score(training_labels, own_labels)), "two_valley": valley_between(two, 0, 1),
        "claimed_valley": claimed_valley, "fits_gain_two_three": fits_gain_two_three,
    }


def held_out_refit_problems(row, recount, level, valley_limit):
    """What is wrong in the cells of a tested row that come from the held-out session fitted
    alone: its numbers of classes by BIC and by ICL, its Rand index and its two-class valley
    (recounted from the fits); that its first test drew 999 data sets, with its p on their grid
    and its gain there; that its second test was run exactly where the rules run it (BIC
    choosing two or more classes and the first test rejecting at the loosest setting's level,
    with three classes eligible), with 999 data sets, its p on their grid, its gain there and the
    gain between the fits of two and three classes recounted, and none of these anywhere else;
    that the classes claimed (the smaller of the choices by BIC and by ICL, where it is three or
    more and the second test rejects at the loosest level) and their largest valley ratio
    (recounted from the fits) are there exactly where a claim is made; that its stability rests
    on 200 subsets wherever the rules draw either stability (that of two classes: BIC choosing
    two or more and the first test rejecting at the loosest setting's level, with a two-class
    valley below the loosest setting's valley limit; that of the claimed classes: a claim, with
    a valley between every pair of the claimed fit's classes, its largest valley ratio below that
    limit) and on none anywhere else; that the share and the overlap of each stability are there
    exactly where its subsets were drawn, the share a count over 200 subsets and the overlap
    between 0 and 1; and that its two readings, and the first condition that failed where
    reading 2 is a third component not shown to be a class (rule 10; "" otherwise), are those
    rule 10 gives under the training statements' `level` and `valley_limit`, from its p, its
    recounted numbers of classes and valleys, and its own shares and overlaps. A claim that meets
    every condition reads the candidate pending the intermediate-class check, which is not run
    on a session alone."""
    wrong = []
    if row["held_out_bic_classes"] != recount["bic_classes"]:
        wrong.append("held_out_bic_classes")
    if row["held_out_icl_classes"] != recount["icl_classes"]:
        wrong.append("held_out_icl_classes")
    if not same_number(row["rand_index"], recount["rand_index"], CLASS_TOLERANCE):
        wrong.append("rand_index")
    if not same_number(row["held_out_two_valley"], recount["two_valley"], CLASS_TOLERANCE):
        wrong.append("held_out_two_valley")
    for text in simulation_test_problems(row["held_out_p_one_two"], row["held_out_drawn_one_two"]):
        wrong.append(f"the held-out session's test of 1 against 2: {text}")
    if pd.isna(row["held_out_gain_one_two"]):
        wrong.append("held_out_gain_one_two")
    first_level, first_limit = SETTINGS[0]
    rejects_loosest = bool(recount["bic_classes"] >= 2 and row["held_out_p_one_two"] <= first_level)
    second = row["held_out_p_two_three"]
    second_ran = bool(rejects_loosest and recount["three_eligible"])  # where the rules run the test of 2 against 3
    second_numbers = [row["held_out_drawn_two_three"], row["held_out_gain_two_three"], row["held_out_fits_gain_two_three"]]
    if pd.isna(second) == second_ran:
        wrong.append("the held-out session's test of 2 against 3: run where the rules do not run it, or not run where they do")
    elif second_ran:
        for text in simulation_test_problems(second, row["held_out_drawn_two_three"]):
            wrong.append(f"the held-out session's test of 2 against 3: {text}")
        if pd.isna(row["held_out_gain_two_three"]):
            wrong.append("held_out_gain_two_three")
        if not same_number(row["held_out_fits_gain_two_three"], recount["fits_gain_two_three"], GAIN_TOLERANCE):
            wrong.append("held_out_fits_gain_two_three")
    elif not all(pd.isna(value) for value in second_numbers):
        wrong.append("the held-out session's test of 2 against 3: numbers of a test that was not run")
    drawn = bool(rejects_loosest and recount["two_valley"] < first_limit)  # the two-class stability
    claimed = min(recount["bic_classes"], recount["icl_classes"])
    claimed_there = bool(second_ran and claimed >= 3 and second <= first_level)  # the classes a third-class claim is about
    expected_claimed = np.nan
    expected_many_valley = np.nan
    if claimed_there:
        expected_claimed = claimed
        expected_many_valley = recount["claimed_valley"]
    if not same_number(row["held_out_claimed_classes"], expected_claimed, 0):
        wrong.append("held_out_claimed_classes")
    if not same_number(row["held_out_many_valley"], expected_many_valley, CLASS_TOLERANCE):
        wrong.append("held_out_many_valley")
    many_drawn = bool(claimed_there and recount["claimed_valley"] < first_limit)  # the stability of the claimed classes
    if (drawn or many_drawn) and not row["held_out_subsets"] == STABILITY_SUBSETS:
        wrong.append(f"the held-out session's readings: not {STABILITY_SUBSETS} stability subsets")
    if not (drawn or many_drawn) and not is_empty(row["held_out_subsets"]):
        wrong.append("the held-out session's readings: a number of stability subsets where none was drawn")
    for which, expected in [("two", drawn), ("many", many_drawn)]:
        share = row[f"held_out_{which}_share"]
        overlap = row[f"held_out_{which}_overlap"]
        if not expected:
            if not (pd.isna(share) and pd.isna(overlap)):
                wrong.append(f"the held-out session's {which}-class stability where its subsets were not drawn")
        elif pd.isna(share) or pd.isna(overlap) or not on_grid(share, STABILITY_SUBSETS) or not 0 <= overlap <= 1:
            wrong.append(f"the held-out session's {which}-class stability: not a share of {STABILITY_SUBSETS} subsets, or no overlap")
    first_rejects = bool(recount["bic_classes"] >= 2 and row["held_out_p_one_two"] <= level)
    stable = bool(row["held_out_two_share"] >= STABLE_SHARE and row["held_out_two_overlap"] >= STABLE_OVERLAP)
    if not first_rejects:
        reading_1 = "no classes shown"
    elif recount["two_valley"] < valley_limit and stable:
        reading_1 = "two classes"
    else:
        reading_1 = TWO_COMPONENTS
    failed = ""  # the first condition of a class that the third component does not meet (rule 10)
    if not first_rejects:
        reading_2 = "not run"
    elif not recount["three_eligible"]:
        reading_2 = "not testable"
    elif not (recount["bic_classes"] >= 3 and second <= level):
        reading_2 = "no third component shown"
    elif recount["icl_classes"] < 3:
        reading_2 = THIRD_COMPONENT
        failed = "ICL chooses fewer than three"
    elif not recount["claimed_valley"] < valley_limit:
        reading_2 = THIRD_COMPONENT
        failed = "a pair of classes has no valley"
    elif not (row["held_out_many_share"] >= STABLE_SHARE and row["held_out_many_overlap"] >= STABLE_OVERLAP):
        reading_2 = THIRD_COMPONENT
        failed = "not stable over subsets"
    else:
        reading_2 = PENDING  # the intermediate-class check is not run on a session alone
    written_failed = row["held_out_failed_condition"]
    if is_empty(written_failed):
        written_failed = ""
    if row["held_out_reading_1"] != reading_1 or row["held_out_reading_2"] != reading_2 or written_failed != failed:
        wrong.append("the held-out session's readings do not follow from its fits, its p and its stability")
    return wrong


def fold_verdict_recount(row):
    """A tested row's verdict on the pooled two classes (rule 14), from the row's own cells: not
    testable where the training reading 1 is "no claim", "refit not run" where the row holds no
    refit, and otherwise "not replicated" with the first of rule 14's four conditions that fails,
    or "replicated"."""
    reading = row["training_reading_1"]
    if reading == "no claim":
        return "not testable: the training analysis makes no claim there"
    if is_empty(row["held_out_reading_1"]):
        return "refit not run: two classes are not eligible in the held-out session alone"
    if reading != "two classes":
        return "not replicated: the training reading 1 is not two classes"
    if row["held_out_reading_1"] != "two classes":
        return "not replicated: the refit's reading 1 is not two classes"
    if not row["rand_index"] >= REPLICATED_RAND:
        return "not replicated: the refit's adjusted Rand index is under 0.8"
    if not row["training_rand_index_two"] >= REPLICATED_RAND:
        return "not replicated: the training and the pooled two-class labels agree under 0.8"
    return "replicated"


def training_agreement_recount(model, pooled_model, analysis, fit, features_of_units, classes_count):
    """The adjusted Rand index between the training model's and the pooled analysis's
    classes_count-class labels of the training units of one fit (rule 14), each model's labels
    taken from the units scaled with its own constants; NaN where either model has no mixture of
    that many classes there. `features_of_units` holds the training units' features."""
    if fit not in pooled_model["fits"][analysis]:
        return np.nan
    own = model["fits"][analysis][fit]["numbers"].get(str(classes_count))
    pooled = pooled_model["fits"][analysis][fit]["numbers"].get(str(classes_count))
    if own is None or pooled is None:
        return np.nan
    names = ANALYSIS_FEATURES[analysis]
    own_points = scaled_points(features_of_units, names, model["scaling"])
    pooled_points = scaled_points(features_of_units, names, pooled_model["scaling"])
    own_labels = mixture_probabilities(own_points, own)[0].argmax(axis=1)
    pooled_labels = mixture_probabilities(pooled_points, pooled)[0].argmax(axis=1)
    return float(adjusted_rand_score(own_labels, pooled_labels))


def filter_and_reference_steps(steps):
    """The steps of a processing chain written as "a > b > c" that filter or re-reference."""
    kept = []
    for name in str(steps).split(" > "):
        if "Filter" in name or "Reference" in name:
            kept.append(name)
    return kept


def chain_row_blocks(fact, reference, new):
    """Whether one row of a chain table is a difference that makes the later session a different
    chain (rule 14), from the row's own fact and its two values as texts: `reference` is the
    first session's, `new` the later session's ("missing" where a session lacks the fact). A
    probe that only the later session has cannot be compared; one that it lacks is recorded only,
    as are the saved results, the gain, the probe and the number of artifact events. Sampling
    rates count as the same within 1 Hz. In the list of steps only the filtering and
    re-referencing steps count. Of the sorting properties and the metric columns only something
    the first session has and the later one lacks counts. Any other fact that differs, or that
    one session lacks, counts."""
    reference = str(reference)
    new = str(new)
    if fact == "probe recorded":
        return reference == "no"
    if fact in CHAIN_RECORDED_ONLY:
        return False
    if reference == "missing" or new == "missing":
        return True
    if fact == "sampling rate (Hz)":
        return abs(float(new) - float(reference)) > RATE_TOLERANCE_HZ
    if fact == "processing steps":
        return filter_and_reference_steps(reference) != filter_and_reference_steps(new)
    if fact in ["sorting properties", "metric columns"]:
        for item in reference.split(", "):
            if item not in new.split(", "):
                return True
        return False
    return reference != new


def classifier_accuracy_recount(training_points, held_out_points, seed):
    """The balanced accuracy of rule 14's classifier, run again on the same units in the same
    order, the training units first: a logistic regression with balanced class weights fitted
    on each fold of a stratified CLASSIFIER_FOLDS-fold cross-validation repeated
    CLASSIFIER_REPEATS times from this seed, and the mean over the folds of the mean of its two
    recalls. Its p is not recounted: that needs the shuffles run again."""
    points = np.vstack([training_points, held_out_points])
    labels = np.array([0] * len(training_points) + [1] * len(held_out_points))
    folds = RepeatedStratifiedKFold(n_splits=CLASSIFIER_FOLDS, n_repeats=CLASSIFIER_REPEATS, random_state=seed)
    scores = []
    for train, test in folds.split(points, labels):
        model = LogisticRegression(class_weight="balanced", max_iter=1000)
        model.fit(points[train], labels[train])
        predicted = model.predict(points[test])
        recalls = []
        for k in [0, 1]:
            recalls.append(np.mean(predicted[labels[test] == k] == k))
        scores.append(np.mean(recalls))
    return float(np.mean(scores))


def held_out_row_problems(row, saved, analysis, training_points, held_out_points, calibration, level, valley_limit, seed, frozen):
    """What is wrong in one tested row of the fold table, as a list of column names: the training
    classes' counts among the training and the held-out units, the p of their shares, the
    unmatched units and their p, the held-out gains, the classifier's accuracy (run again from the
    fold's `seed` plus CLASSIFIER_SEED_OFFSET), its shuffles and repeats and the mark that follows
    from its p, the seed of the held-out session fitted alone (the fold's seed plus
    REFIT_SEED_OFFSET) and the cells of that fit (held_out_refit_problems, under the training
    statements' `level` and `valley_limit`), and the detection rates. A detection rate may be
    empty only where its calibration cell is unfinished now (this file's own rate is then empty
    too), or where the pool is `frozen` (empty_rate_accepted). Not recounted: the classifier's p
    and the p and the stability behind the held-out session's readings, which need the shuffles
    and the simulations run again, and its tests' own gains; the mark of sessions that differ is
    checked only against the written p."""
    wrong = []
    classes = saved["chosen"]
    numbers = saved["numbers"][str(classes)]
    training_labels = mixture_probabilities(training_points, numbers)[0].argmax(axis=1) + 1
    held_out_probabilities, held_out_distances, held_out_density = mixture_probabilities(held_out_points, numbers)
    held_out_labels = held_out_probabilities.argmax(axis=1) + 1
    if row["training_units_classes"] != class_counts_text(training_labels, classes):
        wrong.append("training_units_classes")
    if row["held_out_classes"] != class_counts_text(held_out_labels, classes):
        wrong.append("held_out_classes")
    shares_p = shares_p_recount(training_labels, held_out_labels, classes)
    if classes == 2 and not same_p(row["class_shares_p"], shares_p):
        wrong.append("class_shares_p")
    if classes != 2 and not same_number(row["class_shares_p"], shares_p, shuffled_p_tolerance(row["class_shares_p"], shares_p)):
        wrong.append("class_shares_p")
    threshold = saved["unmatched"]["threshold"]
    unmatched = 0
    unmatched_p = np.nan
    if threshold is not None:
        unmatched = int((held_out_distances.min(axis=1) > threshold).sum())
        unmatched_p = unmatched_p_recount(unmatched, len(held_out_points), saved["unmatched"]["units"], saved["unmatched"]["rank"])
    if row["unmatched_units"] != unmatched or not same_number(row["unmatched_share"], unmatched / len(held_out_points), 1e-9):
        wrong.append("unmatched_units or unmatched_share")
    if not same_p(row["unmatched_p"], unmatched_p):
        wrong.append("unmatched_p")
    for smaller, larger, name in [("1", "2", "gain_two_over_one"), ("2", "3", "gain_three_over_two")]:
        columns = [f"{name}_{entry}" for entry in ["gain", "low", "high", "p", "share_of_largest"]]
        if larger not in saved["numbers"]:
            if not all(pd.isna(row[column]) for column in columns):
                wrong.append(name)
            continue
        gain = gain_recount(saved["numbers"][smaller], saved["numbers"][larger], held_out_points)
        same_gain = same_number(row[f"{name}_gain"], gain["gain"], CLASS_TOLERANCE)
        same_share = same_number(row[f"{name}_share_of_largest"], gain["share_of_largest"], CLASS_TOLERANCE)
        in_brackets = (
            gain["low_from"] <= row[f"{name}_low"] <= gain["low_to"]
            and gain["high_from"] <= row[f"{name}_high"] <= gain["high_to"]
        )
        if not (same_gain and same_share and in_brackets and same_number(row[f"{name}_p"], gain["p"], gain["p_tolerance"])):
            wrong.append(name)
    if not 0 < row["classifier_p"] <= 1:
        wrong.append("classifier_p")
    elif not on_grid(row["classifier_p"], CLASSIFIER_SHUFFLES + 1):
        wrong.append("classifier_p is not a count over the shuffles plus one")
    accuracy = classifier_accuracy_recount(training_points, held_out_points, seed + CLASSIFIER_SEED_OFFSET)
    if not same_number(row["classifier_accuracy"], accuracy, CLASS_TOLERANCE):
        wrong.append("classifier_accuracy")
    if not (row["classifier_shuffles"] == CLASSIFIER_SHUFFLES and row["classifier_repeats"] == CLASSIFIER_REPEATS):
        wrong.append(f"not {CLASSIFIER_SHUFFLES} shuffles and {CLASSIFIER_REPEATS} repeats of the classifier")
    if mark(row["sessions_differ"]) != bool(row["classifier_p"] <= DIFFER_LEVEL):
        wrong.append("sessions_differ")
    features = len(ANALYSIS_FEATURES[analysis])
    if 2 in eligible_counts(len(held_out_points), features):
        if is_empty(row["refit_seed"]) or "2" not in saved["numbers"]:
            wrong.append("no seed, or no training two-class mixture, to recount the held-out session's fits from")
        elif row["refit_seed"] != seed + REFIT_SEED_OFFSET:
            wrong.append(f"refit_seed is not {seed + REFIT_SEED_OFFSET}, the fold's seed plus {REFIT_SEED_OFFSET}")
        else:
            recount = refit_recount(held_out_points, features, int(row["refit_seed"]), saved["numbers"]["2"])
            wrong = wrong + held_out_refit_problems(row, recount, level, valley_limit)
    elif not all(is_empty(row[column]) for column in REFIT_COLUMNS):
        wrong.append("a reading of a refit that was not run")
    for column, (truth, counted_column) in DETECTION_TRUTHS.items():
        at_nearest_size = detection_rate(calibration, features, truth, counted_column, len(held_out_points))
        if not empty_rate_accepted(row[column], at_nearest_size, frozen) and not same_number(row[column], at_nearest_size, 1e-9):
            wrong.append(column)
    return wrong


def chain_table_problems(chain_path):
    """What is wrong in a later session's chain table: it is missing; a mark is neither True nor
    False, or is not the one that rule 14 gives the row's fact and values (chain_row_blocks); or a
    row makes the session a different chain, which is then neither tested nor pooled. The table
    is read as texts: chain_check compared every value but the sampling rate as a text (300 and
    300.0 differ), and chain_row_blocks reads the rate back as a number. The facts themselves
    come from the recording files and are not recounted."""
    if not chain_path.exists():
        return ["no chain table"]
    problems = []
    different = False
    for row in pd.read_csv(chain_path, dtype=str, keep_default_na=False).itertuples():
        blocks = chain_row_blocks(row.fact, row.reference, row.new)
        if mark(row.blocking) != blocks:
            problems.append(f"chain table, {row.probe} {row.fact}: the blocking mark")
        if blocks:
            different = True
    if different:
        problems.append("the chain table holds a difference that makes the session a different chain")
    return problems


def check_chain_tables(sessions):
    """The chain table of every later session of the pool against the first session of the pool
    (chain_check.py; rule 14): it exists, every mark is the one rule 14 gives the row's fact and
    values, and no row makes the later session a different chain (chain_table_problems).
    Skipped for a single session, which has nothing to be compared with."""
    name = "chain tables"
    if len(sessions) == 1:
        print(f"SKIP  {name}: one session")
        return True
    first = sessions[0]
    problems = []
    for session in sessions[1:]:
        path = OUTPUT_DIR / f"class_chain_{session}_against_{first}.csv"
        for problem in chain_table_problems(path):
            problems.append(f"{session}: {problem}")
    return problems_result(name, problems, f"{len(sessions) - 1} later sessions compared with {first}")


def frozen_files(sessions):
    """The files that freezing the analysis of these sessions copies to models/ (rule 14): its
    model and its statements, and from two sessions on the two tables of its folds."""
    name = dataset_name(sessions)
    file_names = [f"class_model_{name}.json", f"class_statements_{name}.csv"]
    if len(sessions) > 1:
        file_names = file_names + [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]
    return file_names


def frozen_analysis_named(sessions):
    """Whether an analysis under these sessions' name (dataset_name) is frozen or named as frozen:
    models/ holds one of its files (frozen_files), or analysis_plan.md names one. The sessions
    saved in the model are not read here: a model of other sessions under that name counts, and
    check_prospective_fold fails it."""
    plan_text = ""
    if (PROJECT_DIR / "analysis_plan.md").exists():
        plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    for file_name in frozen_files(sessions):
        if (PROJECT_DIR / "models" / file_name).exists() or f"models/{file_name}" in plan_text:
            return True
    return False


def fold_training_analysis(sessions, held_out):
    """The training analysis of the fold that holds out one session of a pool (rule 14): (its
    sessions, its name, whether it is the prospective fold). The newest session's training
    analysis is the one frozen for the other sessions where one is frozen or named
    (frozen_analysis_named); every other fold's is the refitted fold under its own name."""
    training = []
    for session in sessions:
        if session != held_out:
            training.append(session)
    if held_out == sessions[-1] and frozen_analysis_named(training):
        return training, dataset_name(training), True
    return training, fold_name(sessions, held_out), False


def refitted_folds(sessions):
    """The refitted folds of a pool (rule 14), as (training sessions, the fold's name), in the
    pool's order of the sessions held out: the folds that fold_training_analysis does not call
    prospective, one for every session except the newest where an analysis under the other
    sessions' name is frozen or named. No fold (an empty list) for one session."""
    folds = []
    if len(sessions) < 2:
        return folds
    for held_out in sessions:
        training, name, prospective = fold_training_analysis(sessions, held_out)
        if not prospective:
            folds.append((training, name))
    return folds


def check_prospective_fold(sessions):
    """The frozen analysis on which the newest session of a pool is held out (rule 14), where one
    is frozen or named (frozen_analysis_named): each of its files (frozen_files: the model, the
    statements and, from two sessions on, the two tables of its folds) is in models/, the
    SHA-256 of each file's text is in analysis_plan.md, and the model was fitted to exactly the
    pool's other sessions. Skipped for one session, and where nothing under the other sessions'
    name is frozen or named (frozen_analysis_named)."""
    name = "prospective fold"
    if len(sessions) < 2:
        print(f"SKIP  {name}: one session")
        return True
    earlier = sessions[:-1]
    frozen_name = dataset_name(earlier)
    if not frozen_analysis_named(earlier):
        print(f"SKIP  {name}: no analysis of {', '.join(earlier)} is frozen")
        return True
    plan_text = ""
    if (PROJECT_DIR / "analysis_plan.md").exists():
        plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
    problems = []
    for file_name in frozen_files(earlier):
        path = PROJECT_DIR / "models" / file_name
        if not path.exists():
            problems.append(f"models/{file_name} is missing")
        elif text_sha256(path) not in plan_text:
            problems.append(f"the SHA-256 of models/{file_name} is not in analysis_plan.md")
    model_path = PROJECT_DIR / "models" / f"class_model_{frozen_name}.json"
    if model_path.exists():
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)
        if model.get("sessions") != list(earlier):
            problems.append(f"models/{model_path.name} was fitted to other sessions")
    return problems_result(name, problems, f"{sessions[-1]} is held out on the analysis frozen for {frozen_name}")


def main_readings(statements, analysis, fit):
    """The two readings of the main version of one analysis and area in a statements table, or two
    empty texts where it has none."""
    found = statements[(statements.analysis == analysis) & (statements.fit == fit) & (statements.version == "main")]
    if len(found) == 0:
        return "", ""
    return found.reading_1.iloc[0], found.reading_2.iloc[0]


def check_leave_out(sessions):
    """The folds of a pool (rule 14), recounted from each fold's training model and statements, the
    pooled analysis and the unit tables. The fold table has one row per held-out session,
    analysis with statements and analysed area of the pool, in that order (the held-out sessions
    in the pool's order, then the analyses, then the areas), each naming the training analysis
    that rule 14 gives the fold: the prospective fold's frozen one in models/, or the refitted
    fold, all eight of whose tables must be in outputs/, as must every table of the pooled
    analysis (those eight and the two of the outside checks, which rule 14's order writes before
    the folds) and the summary of the folds. A row not tested holds
    its reason and nothing else: the area not analysed in the training sessions, no training fit
    there, fewer than 10 main units, more than 5% of them lacking a feature, or no claim. A tested
    row holds the training classes and readings and the held-out units; its transfer, gains,
    classifier, refit with its seed and detection rates (held_out_row_problems, with the fold's
    seed of the fit: REPLICATION_SEED plus the training sessions' main_fit_seed); its marks of a testable
    fold for two classes and for three; the adjusted Rand indices of the training and the pooled
    labels of the training units, each model on its own constants; and its verdict
    (fold_verdict_recount). A row that ended in an error fails. The summary has one row per
    analysis and area (summary_problems). Skipped for one session, and where the pool has no fold
    table."""
    name = "folds"
    if len(sessions) < 2:
        print(f"SKIP  {name}: one session")
        return True
    pool_name = dataset_name(sessions)
    rows_path = OUTPUT_DIR / f"class_replication_{pool_name}.csv"
    if not rows_path.exists():
        print(f"SKIP  {name}: no fold table for {pool_name}")
        return True
    table = pd.read_csv(rows_path)
    absent = [column for column in REPLICATION_COUNTS + REFIT_COLUMNS if column not in table.columns]
    if len(absent) > 0:
        return print_result(name, False, f"the fold table has no column {absent[0]}: write it again")
    empty_text(table, [
        "verdict", "training_units_classes", "held_out_classes", "held_out_reading_1", "held_out_reading_2",
        "held_out_failed_condition",
    ])
    others = []  # the cells of a row that holds only its reason
    for column in table.columns:
        if column not in FOLD_IDENTITY + ["verdict"]:
            others.append(column)
    needed = []  # every table of the pooled analysis, which rule 14's order writes before the folds, and their summary
    for pattern in FOLD_TABLES + ["class_outside_{}.csv", "class_outside_by_class_{}.csv", "class_replication_summary_{}.csv"]:
        needed.append(pattern.format(pool_name))
    for file_name in needed:
        if not (OUTPUT_DIR / file_name).exists():
            return print_result(name, False, f"outputs/{file_name} is missing")
    frozen = frozen_analysis_named(sessions)  # a frozen pool keeps a detection rate that was empty when it was frozen
    with open(OUTPUT_DIR / f"class_model_{pool_name}.json", encoding="utf-8") as f:
        pooled_model = json.load(f)
    pooled_statements = pd.read_csv(OUTPUT_DIR / f"class_statements_{pool_name}.csv")
    calibration = adopted_rows()
    areas = analysed_areas(sessions)
    problems = []
    refitted = [pool_name]
    prospective_statements = None
    order = []  # (held-out session, analysis, area) of each row, in the order replication.py writes them
    for held_out in sessions:
        for analysis in STATEMENT_ANALYSES:
            for fit in areas:
                order.append((held_out, analysis, fit))
    tested = 0
    for held_out in sessions:
        training, training_name, prospective = fold_training_analysis(sessions, held_out)
        if prospective:
            folder = PROJECT_DIR / "models"
        else:
            folder = OUTPUT_DIR
            missing = []
            for pattern in FOLD_TABLES:
                if not (OUTPUT_DIR / pattern.format(training_name)).exists():
                    missing.append(pattern.format(training_name))
            if len(missing) > 0:
                problems.append(f"{training_name}: no {', '.join(missing)}")
                continue
            refitted.append(training_name)
        model_path = folder / f"class_model_{training_name}.json"
        statements_path = folder / f"class_statements_{training_name}.csv"
        if not model_path.exists() or not statements_path.exists():
            problems.append(f"{training_name}: no model or statements")  # check_prospective_fold says which
            continue
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)
        training_statements = pd.read_csv(statements_path)
        if prospective:
            prospective_statements = training_statements
        reliability = load_reliability_tables([held_out])
        training_units, training_features, training_firing, training_masks = load_round(training)
        held_out_units, held_out_features, held_out_firing, held_out_masks = load_round([held_out])
        training_areas = analysed_areas(training)
        for analysis in STATEMENT_ANALYSES:
            names = ANALYSIS_FEATURES[analysis]
            for fit in areas:
                label = f"{held_out} {analysis} {fit}"
                rows = table[(table.held_out_session == held_out) & (table.analysis == analysis) & (table.fit == fit)]
                if len(rows) != 1:
                    problems.append(f"{label}: {len(rows)} rows")
                    continue
                row = rows.iloc[0].to_dict()
                if row["training_analysis"] != training_name or mark(row["prospective"]) is not prospective:
                    problems.append(f"{label}: training_analysis or prospective")
                reason = ""  # why the fit is not tested: the first that holds
                saved = model["fits"].get(analysis, {}).get(fit)
                if fit not in training_areas:
                    reason = "not tested: the area is not analysed in the training sessions"
                elif saved is None:
                    reason = "not tested: the training analysis has no fit there"
                else:
                    keys = version_keys(held_out_units, held_out_features, held_out_masks, analysis, fit, "main")
                    in_area = int((held_out_masks["main"] & fit_members(held_out_units, fit)).sum())
                    if in_area < REPLICATION_MIN_UNITS:
                        reason = f"not tested: fewer than {REPLICATION_MIN_UNITS} main units"
                    elif in_area - len(keys) > MAX_MISSING_SHARE * in_area:
                        reason = f"not tested: {in_area - len(keys)} of {in_area} main units lack a feature"
                    else:
                        no_claim = no_claim_reason_recount(analysis, fit, len(keys), [held_out], reliability, calibration)
                        written = row["verdict"].removeprefix("no claim: ")
                        if waited_at_an_earlier_size(written, no_claim, len(keys), len(names), calibration):
                            no_claim = written  # right when the table was written: the calibration has gone on since
                        if no_claim != "":
                            reason = f"no claim: {no_claim}"
                if reason != "":
                    if row["verdict"] != reason or not all(is_empty(row[column]) for column in others):
                        problems.append(f"{label}: should read '{reason}' and hold nothing else")
                    continue
                if row["verdict"].startswith("error"):
                    problems.append(f"{label}: {row['verdict']}: run replication.py again")
                    continue
                tested += 1
                training_main = training_statements[
                    (training_statements.analysis == analysis) & (training_statements.fit == fit)
                    & (training_statements.version == "main")
                ]
                if len(training_main) != 1:
                    problems.append(f"{label}: the training statements do not hold its main version once")
                    continue
                expected = {
                    "training_classes": saved["chosen"], "training_reading_1": training_main.reading_1.iloc[0],
                    "training_reading_2": training_main.reading_2.iloc[0], "held_out_units": len(keys),
                    "held_out_no_features": in_area - len(keys),
                }
                for column in differing_cells(row, expected, 0):
                    problems.append(f"{label}: {column}")
                training_keys = version_keys(training_units, training_features, training_masks, analysis, fit, "main")
                training_points = scaled_points(training_features.loc[training_keys], names, model["scaling"])
                held_out_points = scaled_points(held_out_features.loc[keys], names, model["scaling"])
                level = float(training_main.level.iloc[0])  # the held-out session is read under the training setting
                valley_limit = float(training_main.valley_limit.iloc[0])
                seed = REPLICATION_SEED + main_fit_seed(analysis, fit, training)  # the fold's seed of this fit
                wrong = held_out_row_problems(
                    row, saved, analysis, training_points, held_out_points, calibration, level, valley_limit, seed, frozen
                )
                for column in wrong:
                    problems.append(f"{label}: {column}")
                claims = training_main.reading_1.iloc[0] != "no claim"
                two_alone = 2 in eligible_counts(len(keys), len(names))
                if mark(row["testable_two"]) is not bool(claims and two_alone):  # a saved fit has two classes eligible
                    problems.append(f"{label}: testable_two")
                if mark(row["testable_three"]) is not bool(claims and 3 in saved["eligible"]):
                    problems.append(f"{label}: testable_three")
                for classes_count, column in [(2, "training_rand_index_two"), (3, "training_rand_index_three")]:
                    agreement = training_agreement_recount(
                        model, pooled_model, analysis, fit, training_features.loc[training_keys], classes_count
                    )
                    if not same_number(row[column], agreement, CLASS_TOLERANCE):
                        problems.append(f"{label}: {column}")
                if row["verdict"] != fold_verdict_recount(row):
                    problems.append(f"{label}: verdict")
    if len(table) != len(order):
        problems.append(f"{len(table)} rows, expected {len(order)}")
    elif list(zip(table.held_out_session, table.analysis, table.fit)) != order:
        problems.append("the rows are not in the order of the held-out sessions, the analyses and the areas")
    problems = problems + summary_problems(table, pool_name, pooled_statements, prospective_statements, unconverged_recount(refitted))
    return problems_result(name, problems, f"{len(order)} rows of {len(sessions)} folds recounted; {tested} of them tested")


def unconverged_recount(names):
    """The (analysis name, analysis, fit) triples whose fits table, of the analysis written under
    each of these names, holds a fitted mixture of that analysis and fit, in any version, that is
    not marked as converged (rule 4)."""
    found = set()
    for name in names:
        fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{name}.csv")
        for row in fits.itertuples():
            if row.status == "fitted" and mark(row.converged) is not True:
                found.add((name, row.analysis, row.fit))
    return found


def rests_on_unconverged_recount(row, pool_name, unconverged):
    """Whether a row of the fold table rests on a fit marked as not converged: its training
    analysis's fit of the analysis and area, or the pooled analysis's."""
    if (row.training_analysis, row.analysis, row.fit) in unconverged:
        return True
    return (pool_name, row.analysis, row.fit) in unconverged


def two_class_verdict_recount(rows, pooled_reading_1, pool_name, unconverged):
    """The verdict on the pooled two classes of one analysis and area (rule 14), from its rows of
    every fold: nothing to replicate unless the pooled reading 1 is "two classes"; waiting while
    a row ended in an error; not replicated once a testable fold that rests on no fit marked as
    not converged has failed; waiting while a row rests on such a fit; replicated when a fold is
    testable (and so every testable fold replicates); and otherwise not tested by leaving
    sessions out."""
    if pooled_reading_1 != "two classes":
        return "nothing to replicate"
    for row in rows.itertuples():
        if row.verdict.startswith("error"):
            return "waiting: a fold ended in an error"
    for row in rows.itertuples():
        failed = mark(row.testable_two) is True and row.verdict != "replicated"
        if failed and not rests_on_unconverged_recount(row, pool_name, unconverged):
            return "not replicated"
    for row in rows.itertuples():
        if rests_on_unconverged_recount(row, pool_name, unconverged):
            return "waiting: a fit did not converge (rule 4)"
    for row in rows.itertuples():
        if mark(row.testable_two) is True:
            return "replicated"
    return "not tested by leaving sessions out"


def third_class_verdict_recount(rows, pooled_reading_2, prospective_reading_2, pool_name, unconverged):
    """The verdict on more than two classes of one analysis and area (rule 14), from its rows of
    every fold and the prospective fold's frozen reading 2 (empty without a prospective fold):
    waiting while either reading 2 has the intermediate-class check pending; no third class to
    replicate unless one of them reads "more than two classes (candidate)"; waiting while a row
    ended in an error, or while the pooled analysis's fit of the analysis and area is marked as
    not converged; "not yet held out" unless the prospective fold is testable for three and its
    frozen reading 2 is the candidate; then "replicated in this animal" or "not replicated". The
    fits of the prospective fold's training analysis are not read: it is frozen (rule 4)."""
    if PENDING in [pooled_reading_2, prospective_reading_2]:
        return "waiting: the intermediate-class check is pending"
    if CANDIDATE not in [pooled_reading_2, prospective_reading_2]:
        return "no third class to replicate"
    for row in rows.itertuples():
        if row.verdict.startswith("error"):
            return "waiting: a fold ended in an error"
    for row in rows.itertuples():
        if (pool_name, row.analysis, row.fit) in unconverged:
            return "waiting: a fit did not converge (rule 4)"
    prospective_row = None
    for row in rows.itertuples():
        if mark(row.prospective) is True:
            prospective_row = row
    if prospective_row is None or prospective_reading_2 != CANDIDATE or mark(prospective_row.testable_three) is not True:
        return "not yet held out"
    gain_p = prospective_row.gain_three_over_two_p
    agree = prospective_row.training_rand_index_three
    if pooled_reading_2 == CANDIDATE and gain_p <= THIRD_CLASS_LEVEL and agree >= REPLICATED_RAND:
        return "replicated in this animal"
    return "not replicated"


def summary_problems(table, pool_name, pooled_statements, prospective_statements, unconverged):
    """What is wrong in the summary of the folds (rule 14): one row per analysis and area of the
    fold table, in its order, with the pooled analysis's main readings, the prospective fold's
    session and frozen main readings (`prospective_statements` is None without a prospective
    fold), the counts of folds, of testable folds and of replicated ones, "m of k testable folds
    (of n)", each fold's verdict, each tested fold's rates of calling two classes 3, 4 and 5 SD
    apart (an empty rate left out), and the two verdicts."""
    summary = pd.read_csv(OUTPUT_DIR / f"class_replication_summary_{pool_name}.csv")
    empty_text(summary, [
        "pooled_reading_1", "pooled_reading_2", "prospective_session", "prospective_reading_1", "prospective_reading_2",
        "fold_detection",
    ])
    pairs = []
    for row in table.itertuples():
        if (row.analysis, row.fit) not in pairs:
            pairs.append((row.analysis, row.fit))
    if list(zip(summary.analysis, summary.fit)) != pairs:
        return ["the summary does not hold one row per analysis and area of the fold table, in its order"]
    problems = []
    for entry in summary.itertuples():
        label = f"summary {entry.analysis} {entry.fit}"
        rows = table[(table.analysis == entry.analysis) & (table.fit == entry.fit)]
        reading_1, reading_2 = main_readings(pooled_statements, entry.analysis, entry.fit)
        session = ""
        frozen_1 = ""
        frozen_2 = ""
        if prospective_statements is not None:
            for row in rows.itertuples():
                if mark(row.prospective) is True:
                    session = row.held_out_session
            frozen_1, frozen_2 = main_readings(prospective_statements, entry.analysis, entry.fit)
        testable = 0
        replicated = 0
        verdicts = []
        detection = []
        for row in rows.itertuples():
            if mark(row.testable_two) is True:
                testable += 1
                if row.verdict == "replicated":
                    replicated += 1
            verdicts.append(f"{row.held_out_session}: {row.verdict}")
            rates = []
            for sd in [3, 4, 5]:
                rate = getattr(row, f"detect_two_at_{sd}_sd")
                if not pd.isna(rate):
                    rates.append(f"{sd} SD {rate:.2f}")
            if len(rates) > 0:
                detection.append(f"{row.held_out_session}: {', '.join(rates)}")
        expected = {
            "pooled_reading_1": reading_1, "pooled_reading_2": reading_2, "prospective_session": session,
            "prospective_reading_1": frozen_1, "prospective_reading_2": frozen_2, "folds": len(rows),
            "testable_folds": testable, "replicated_folds": replicated,
            "two_classes": two_class_verdict_recount(rows, reading_1, pool_name, unconverged),
            "two_classes_folds": f"{replicated} of {testable} testable folds (of {len(rows)})",
            "more_than_two": third_class_verdict_recount(rows, reading_2, frozen_2, pool_name, unconverged),
            "fold_verdicts": "; ".join(verdicts), "fold_detection": "; ".join(detection),
        }
        for column in differing_cells(entry._asdict(), expected, 0):
            problems.append(f"{label}: {column}")
    return problems


def count_readings(rows, level, valley_limit):
    """How many of a calibration cell's rows give each reading under a setting: (rows with reading
    1 "two classes", rows with reading 2 "more than two classes", rows with either)."""
    two = 0
    more = 0
    either = 0
    for row in rows.itertuples():
        reading_1, reading_2, failed = expected_readings(row, level, valley_limit, "")
        is_two = reading_1 == "two classes"
        is_more = reading_2 == "more than two classes (candidate)"
        if is_two:
            two += 1
        if is_more:
            more += 1
        if is_two or is_more:
            either += 1
    return two, more, either


def exact_interval_recount(count, total):
    """The exact 95% interval of a share of `count` in `total`, from the beta distribution:
    (low, high)."""
    low = 0.0
    if count > 0:
        low = stats.beta.ppf(0.025, count, total - count + 1)
    high = 1.0
    if count < total:
        high = stats.beta.ppf(0.975, count + 1, total - count)
    return low, high


def true_valley_recount(truth, features):
    """The largest valley ratio over the pairs of classes of a truth's own density, as rule 11's
    table defines the truths: round classes of SD 1 with their centres on the first axis, or the
    four classes in ms. NaN for a truth with one class, a skewed class or scatter, whose density
    is not such a mixture."""
    if truth == FOUR_CLASS_TRUTH:
        covariances = []
        for (sd_first, sd_second), correlation in zip(FOUR_CLASS_SDS_MS, FOUR_CLASS_CORRELATIONS):
            shared = correlation * sd_first * sd_second
            covariances.append([[sd_first ** 2, shared], [shared, sd_second ** 2]])
        return largest_valley({"weights": FOUR_CLASS_WEIGHTS, "means": FOUR_CLASS_CENTRES_MS, "covariances": covariances})
    if truth not in ROUND_TRUTHS:
        return np.nan
    weights, centres = ROUND_TRUTHS[truth]
    means = []
    covariances = []
    for centre in centres:
        mean = [0.0] * features
        mean[0] = centre
        means.append(mean)
        covariances.append(np.eye(features))
    return largest_valley({"weights": weights, "means": means, "covariances": covariances})


def check_calibration():
    """The calibration, recounted from its rows: every row was made with the current rule code
    (the SHA-256 of mixture.py and class_rules.py); the summary table counts the rows that each
    finished cell holds (a cell that is still running may have gained rows since: nothing reads
    its counts, and it is only counted). For every cell under an adopted setting that the
    summary is up to date with: the repeats the plan gives it, the runs
    read "two classes" and "more than two classes", the valley ratio of the truth's own density,
    and for a truth without an extra class its false calls, their rate and exact interval, and
    whether a gating cell passes. For each number of features with a setting adopted, every
    gating cell has its 300 repeats and at most 21 false calls under that setting, and some
    gating cell does not pass under each setting tried before it. Skipped if the calibration has
    not been summarised."""
    name = "calibration"
    path = OUTPUT_DIR / "class_calibration.csv"
    if not path.exists():
        print(f"SKIP  {name}: no calibration table")
        return True
    summary = pd.read_csv(path)
    if "mixture_sha256" not in summary.columns or "class_rules_sha256" not in summary.columns:
        return print_result(name, False, "the summary does not say which rule code made it: write it again")
    mixture_code = text_sha256(PROJECT_DIR / "mixture.py")
    rules_code = text_sha256(PROJECT_DIR / "class_rules.py")
    problems = []
    cells = {}
    for cell_path in sorted((OUTPUT_DIR / "class_calibration").glob("*.csv")):
        rows = pd.read_csv(cell_path)
        if (rows.mixture_sha256 != mixture_code).any() or (rows.class_rules_sha256 != rules_code).any():
            problems.append(f"{cell_path.name}: rows made with other rule code")
        if rows.repeat.duplicated().any():
            problems.append(f"{cell_path.name}: a repeat is there twice")
        cells[(rows.truth.iloc[0], int(rows.dimensions.iloc[0]), int(rows.units.iloc[0]))] = rows
    adopted = adopted_rows()
    cells_recounted = 0
    run_on = 0  # unfinished cells that have gained rows, or started, since the summary was written
    for row in adopted.to_dict("records"):
        label = f"{row['truth']} {row['units']} units, {row['dimensions']} features"
        rows = cells.get((row["truth"], int(row["dimensions"]), int(row["units"])))
        finished = row["repeats_done"] == row["repeats_planned"]
        if rows is None or len(rows) < row["repeats_done"] or (finished and len(rows) != row["repeats_done"]):
            problems.append(f"{label}: the summary does not match the cell's rows")
            continue
        if len(rows) != row["repeats_done"]:
            run_on += 1  # still running: nothing reads an unfinished cell's counts
            continue
        if row["mixture_sha256"] != mixture_code or row["class_rules_sha256"] != rules_code:
            problems.append(f"{label}: summarised with other rule code")
        cells_recounted += 1
        planned = []  # the repeats the plan gives this cell
        for planned_truth, planned_units, repeats in planned_cells(int(row["dimensions"])):
            if planned_truth == row["truth"] and planned_units == row["units"]:
                planned.append(repeats)
        two, more, either = count_readings(rows, row["level"], row["valley_limit"])
        expected = {
            "two_classes": two, "more_than_two": more, "false_calls": np.nan, "false_call_rate": np.nan,
            "interval_low": np.nan, "interval_high": np.nan,
            "true_valley_ratio": true_valley_recount(row["truth"], int(row["dimensions"])),
        }
        gating = False
        passes = None
        if row["truth"] in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            false_calls = more  # two classes: "more than two classes" is a false call
            if row["truth"] in ONE_CLASS_TRUTHS:
                false_calls = either  # one class: "two classes" or more is a false call
            expected["false_calls"] = false_calls
            expected["false_call_rate"] = false_calls / len(rows)
            expected["interval_low"], expected["interval_high"] = exact_interval_recount(false_calls, len(rows))
            gating = row["units"] in GATING_SIZES[int(row["dimensions"])]
            if gating:
                passes = len(rows) == GATING_REPEATS and false_calls <= MAX_FALSE_CALLS
        for column in differing_cells(row, expected, 1e-9):
            problems.append(f"{label}: {column} differs from the table")
        if planned != [row["repeats_planned"]] or mark(row["gating"]) != gating or mark(row["passes"]) != passes:
            problems.append(f"{label}: planned repeats, or the gating or passing mark")
    gating_recounted = 0
    for dimensions in sorted(adopted.dimensions.unique()):
        adopted_cells = adopted[adopted.dimensions == dimensions]
        setting = (float(adopted_cells.level.iloc[0]), float(adopted_cells.valley_limit.iloc[0]))
        if setting not in SETTINGS:
            problems.append(f"{dimensions} features: the adopted setting {setting} is not one of the five")
        if (adopted_cells.level != setting[0]).any() or (adopted_cells.valley_limit != setting[1]).any():
            problems.append(f"{dimensions} features: adopted rows under more than one setting")
        for truth, cell_dimensions, units in cells:
            listed = adopted_cells[(adopted_cells.truth == truth) & (adopted_cells.units == units)]
            if cell_dimensions == dimensions and len(listed) == 0:
                run_on += 1  # a cell that started after the summary was written
            elif cell_dimensions == dimensions and len(listed) != 1:
                problems.append(f"{truth} {units} units, {dimensions} features: {len(listed)} adopted rows for one cell")
        for level, valley_limit in SETTINGS:
            not_passing = 0
            for units in GATING_SIZES[int(dimensions)]:
                for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
                    rows = cells.get((truth, int(dimensions), units))
                    if rows is None or len(rows) != GATING_REPEATS:
                        not_passing += 1
                        continue
                    two, more, either = count_readings(rows, level, valley_limit)
                    false_calls = more
                    if truth in ONE_CLASS_TRUTHS:
                        false_calls = either
                    if false_calls > MAX_FALSE_CALLS:
                        not_passing += 1
                    if (level, valley_limit) == setting:
                        gating_recounted += 1
                        listed = adopted_cells[(adopted_cells.truth == truth) & (adopted_cells.units == units)]
                        if len(listed) != 1:
                            problems.append(f"{truth} {units} units, {dimensions} features: not in the table once")
            if (level, valley_limit) == setting:
                if not_passing > 0:
                    problems.append(f"{dimensions} features: {not_passing} gating cells do not pass under its setting")
                break
            if not_passing == 0:
                problems.append(f"{dimensions} features: the earlier setting ({level}, {valley_limit}) passes too")
    detail = (
        f"{len(cells)} cells made with the current rule code; a setting adopted for "
        f"{adopted.dimensions.nunique()} numbers of features; {cells_recounted} cells under an adopted setting "
        f"recounted, {gating_recounted} of them gating; {run_on} unfinished cells have run on since the summary"
    )
    return problems_result(name, problems, detail)


def main(sessions):
    """Run the checks on each listed session's outputs and on the class tables fitted to those
    sessions together; for a pool, also on the chain table of each later session against the
    first, on the class tables of each refitted fold, on the frozen analysis of the prospective
    fold, and on the rows of the folds and their summary; then on the calibration. Exit with
    status 1 if any fails."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    results = []
    analyzers_by_session = {}
    for session in sessions:
        analyzers = load_analyzers(session)
        analyzers_by_session[session] = analyzers
        results.append(check_regression(session))
        results.append(check_earlier_tables(session))
        results.append(check_lower_bound(session, analyzers))
        results.append(check_features_table(session, analyzers))
        results.append(check_firing(session, analyzers))
        results.append(check_report(session))
        results.append(check_reliability(session, analyzers))
    run_name = dataset_name(sessions)
    frozen = frozen_analysis_named(sessions)  # a frozen analysis keeps a detection rate that was empty when it was frozen
    results.append(check_chain_tables(sessions))
    print(f"Class tables of {run_name}:")
    results.append(check_class_fits(sessions, run_name))
    results.append(check_class_units(sessions, run_name))
    results.append(check_class_model(sessions, run_name))
    results.append(check_class_statements(sessions, run_name, frozen))
    results.append(check_class_versions(sessions, run_name))
    results.append(check_class_outside(sessions, run_name, analyzers_by_session))
    results.append(check_class_intermediate(sessions, run_name, analyzers_by_session))
    if len(sessions) == 1:
        print("SKIP  refitted folds: one session")
        results.append(True)
    for training, fold in refitted_folds(sessions):
        print(f"Class tables of {fold}, fitted to {', '.join(training)}:")
        results.append(check_class_fits(training, fold))
        results.append(check_class_units(training, fold))
        results.append(check_class_model(training, fold))
        results.append(check_class_statements(training, fold, frozen))  # a fold's tables are written no more once the pool is frozen
        results.append(check_class_versions(training, fold))
        results.append(check_class_intermediate(training, fold, analyzers_by_session))
    print("The prospective fold, the folds of the pool and the calibration:")
    results.append(check_prospective_fold(sessions))
    results.append(check_leave_out(sessions))
    results.append(check_calibration())
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(sessions_from_command_line())
