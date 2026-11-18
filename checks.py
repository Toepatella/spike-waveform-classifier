"""Checks on the outputs: a comparison with the reviewed copies of the tables, and independent
recounts of what decides the results: which units are analysed, their firing, the fits and
classes, the readings and the verdicts of the folds. Each check prints PASS, FAIL or SKIP with what
it found. Tests of the measurement code itself are in tests/.

`checks.py <session>` checks one session and its own class tables, if any; `checks.py <first>
<last>` checks every session of the pool, its chain tables, the class tables of the pooled
analysis and of each refitted fold, the frozen analyses, and the rows of every fold with their
summary."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from class_calibration import cells as planned_cells
from features import FEATURES, waveform_features
from freeze import frozen_file_names
from good_cells import contamination_from_pairs
from load_data import OUTPUT_DIR, PROJECT_DIR, chain_steps, load_analyzer, load_broadband_provenance
from sessions import SESSIONS, dataset_name, fold_name, sessions_from_command_line

# Copies of the tables as they were when the pooled analysis was reviewed (commit 42758ba)
REVIEWED_DIR = PROJECT_DIR / "reference" / "reviewed_42758ba"
FORMULA_TOLERANCE = 1e-12
BOUND_TOLERANCE = 1e-9
CLASS_TOLERANCE = 1e-8  # for probabilities, distances and scores recomputed from the saved model
GAIN_TOLERANCE = 1e-6  # for a gain recomputed from the saved mixtures' likelihoods
P_RELATIVE_TOLERANCE = 1e-6  # p-values are compared to six significant digits
P_COLUMNS = ["p", "p_one_sided", "p_holm"]

# The rules' numbers as the README and analysis_plan.md state them, written out here rather than
# imported, so that a change to them in the code under test makes a check fail
MAIN_CONTAMINATION_CUT = 0.5  # the good-cell rule's cut on rp_contamination
STRICT_CONTAMINATION_CUT = 0.1
MIN_SPIKES = 500
MIN_SNR = 3
MIN_AMPLITUDE_UV = 30
NARROW_CUT_MS = 0.40
LIKELY_CONTAMINATED_CUT = 0.20
LVR_R_MS = 5.0
PEAK_MOVE_MS = 0.1  # a broad unit's peak time has moved if its trough-to-peak differs by this between the halves

ANALYSIS_FEATURES = {
    "two_feature": ["trough_to_peak_ms", "peak_decay_ms"],
    "four_feature": ["trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope"],
    "nine_feature": [
        "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio", "recovery_slope", "peak_decay_ms",
        "falling_phase_ms", "rising_phase_ms", "fall_slope", "rise_slope",
    ],
    "width": ["trough_to_peak_ms"],
}
STATEMENT_ANALYSES = ["two_feature", "four_feature", "nine_feature"]  # the side check gets no statement
DOWNWARD_SLOPES = ["fall_slope", "recovery_slope"]  # their log is taken of their size
ALL_AREAS_FIT = "all_areas"
OWN_ELIGIBILITY_VERSIONS = ["strict check", "SNR-only check"]
TESTED_VERSIONS = ["main", "strict check", "SNR-only check"]
UNITS_PER_PARAMETER = 3
MAX_CLASSES = 5
MIN_CLASS_UNITS = 5
MAX_MISSING_SHARE = 0.05  # an analysis stops in a fit where more of the main units lack a feature
STABLE_SHARE = 0.8
STABLE_OVERLAP = 0.75
RELIABLE_FROM = 0.8
MIN_GATED_UNITS = 10  # a session enters an area's reliability with 10 main units there (rule 13)
QUARTER = 0.25  # an intermediate-width class lies at least this share of the gap from both ends
RIDGELINE_POINTS = 201  # points of the ridgeline at which a valley ratio is taken (Terms)
MODEL_STARTS = 20  # starts of every fit that gives classes (rule 4)
ADDED_VARIANCE = 0.001  # added to each variance of a fitted class (rule 4)
FIT_TOLERANCE = 1e-5
MAX_ITERATIONS = 1000

# The calibration (rule 11)
SETTINGS = [(0.05, 1.0), (0.05, 0.9), (0.05, 0.8), (0.02, 0.8), (0.01, 0.8)]
GATING_SIZES = {2: [51, 100], 4: [100, 217], 9: [350, 500]}
ONE_CLASS_TRUTHS = ["one_class", "one_skewed", "one_scatter"]
TWO_CLASS_TRUTHS = ["two_classes", "two_skewed", "two_scatter"]
GATING_REPEATS = 300
MAX_FALSE_CALLS = 21
# statement column -> (calibration truth, the calibration column that counts its detections)
DETECTION_TRUTHS = {
    "detect_two_at_3_sd": ("two_at_3.0", "two_classes"),
    "detect_two_at_4_sd": ("two_classes", "two_classes"),
    "detect_two_at_5_sd": ("two_at_5.0", "two_classes"),
    "detect_20_percent_third_at_3_sd": ("third_20_at_3", "more_than_two"),
}

# (fit, variable, how the narrowest class stands against the broadest), as stated before any fit
STATED_DIRECTIONS = [("PFC", "rate_hz", "higher"), ("CA3", "rate_hz", "higher"), ("CA3", "lvr", "lower")]

# The intermediate-class check
REFIT_VERSION = "main without likely contaminated"  # step 1's refit
MOVED_MS = 0.033
SHARE_CHANGED = 0.10
FEW_RANDOM_BREAKS = 0.05
MIN_TESTABLE_MEMBERS = 3
ENRICHED_BELOW = 0.05
BLOCKING_CHECK_READINGS = ["possibly contaminated", "unstable"]  # they stop a third class being claimed

# The folds of a pool (rule 14)
REPLICATION_MIN_UNITS = 10  # an area of the held-out session is tested with at least this many main units
REPLICATED_RAND = 0.8  # the least adjusted Rand index of a replication: the refit's, and the training and pooled labels'
DIFFER_LEVEL = 0.05  # sessions differ: the classifier's p is at or below this
THIRD_CLASS_LEVEL = 0.05  # a third class held out: the gain of three classes over two has a p at or below this
GAIN_RESAMPLES = 9999  # resamples of the held-out units behind a held-out gain's p
OWN_RESAMPLES = 20000  # this file's own resamples behind its recount of that p
CANDIDATE = "more than two classes (candidate)"  # reading 2 of a third class (rule 10)
PENDING = "more than two classes (candidate), intermediate-class check pending"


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


def kept_piece(members, passes, preferred, num_spikes):
    """The piece of a split neuron that a version keeps: among the pieces that pass the version
    (among all of them if none does), those that are also preferred, if any are, and of those the
    one with the most spikes."""
    candidates = [k for k in members if passes[k]]
    if len(candidates) == 0:
        candidates = list(members)
    better = [k for k in candidates if preferred[k]]
    if len(better) > 0:
        candidates = better
    return max(candidates, key=lambda k: num_spikes[k])


def one_piece_each(passes, preferred, num_spikes, neurons):
    """True for each unit that passes a version, except that each split neuron keeps one piece."""
    kept = passes.copy()
    for members in neurons:
        keeper = kept_piece(members, passes, preferred, num_spikes)
        for k in members:
            if k != keeper:
                kept[k] = False
    return kept


def split_neurons(table):
    """The split neurons in one probe's rows of the unit table, each a list of row positions: the
    piece that same_neuron_as names and the pieces that name it."""
    position_of = {}
    for position, unit_id in enumerate(table.unit_id):
        position_of[unit_id] = position
    neurons = {}
    for position, keeper_id in enumerate(table.same_neuron_as):
        if pd.isna(keeper_id):
            continue
        keeper = position_of[int(keeper_id)]
        if keeper not in neurons:
            neurons[keeper] = [keeper]
        neurons[keeper].append(position)
    return [sorted(members) for members in neurons.values()]


def check_good_cells(session):
    """The good-cell decision and the three versions of the main analysis, recounted from the
    measures in the unit table. A unit passes with rp_contamination below 0.5 (at most 0.1 in the
    strict check), more than 500 spikes, SNR at least 3 or median amplitude above 30 uV (SNR alone
    in the SNR-only check), and no "exclude" verdict; each split neuron keeps one piece; the main
    analysis is the good units that go downward."""
    name = "good cells"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    problems = []
    for probe, table in units.groupby("probe", sort=False):
        common = (table.num_spikes > MIN_SPIKES) & (table.review_verdict != "exclude")
        high_snr = table.snr >= MIN_SNR
        snr_or_amplitude = high_snr | (table.amplitude_median > MIN_AMPLITUDE_UV)
        below_cut = table.rp_contamination < MAIN_CONTAMINATION_CUT
        passes = (below_cut & common & snr_or_amplitude).to_numpy()
        passes_strict = ((table.rp_contamination <= STRICT_CONTAMINATION_CUT) & common & snr_or_amplitude).to_numpy()
        passes_snr_only = (below_cut & common & high_snr).to_numpy()
        neurons = split_neurons(table)
        spikes = table.num_spikes.to_numpy()
        downward = (table.polarity == "negative").to_numpy()
        good = one_piece_each(passes, passes_strict, spikes, neurons)
        good_strict = one_piece_each(passes_strict, passes_strict, spikes, neurons)
        good_snr_only = one_piece_each(passes_snr_only, passes_strict & passes_snr_only, spikes, neurons)
        expected = {
            "good": good, "good_strict": good_strict, "good_snr_only": good_snr_only,
            "main_analysis": good & downward, "main_analysis_strict": good_strict & downward,
            "main_analysis_snr_only": good_snr_only & downward,
        }
        for column, values in expected.items():
            if marks(table[column]) != [bool(value) for value in values]:
                problems.append(f"{probe}: {column}")
    return problems_result(name, problems, f"{len(units)} units recounted")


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


def check_reviewed_tables():
    """Every table in the reviewed copy is the same, byte for byte, in outputs/. A table that is
    meant to change gets a new copy there. Skipped if there is no reviewed copy."""
    name = "tables unchanged since the review"
    if not REVIEWED_DIR.exists():
        print(f"SKIP  {name}: no reviewed copy")
        return True
    changed = []
    compared = 0
    for path in sorted(REVIEWED_DIR.iterdir()):
        compared += 1
        current = OUTPUT_DIR / path.name
        if not current.exists() or current.read_bytes() != path.read_bytes():
            changed.append(path.name)
    if changed:
        return print_result(name, False, "changed or missing: " + ", ".join(changed))
    return print_result(name, True, f"{compared} files identical")


def text_sha256(path):
    """SHA-256 of a file's text, read so that Windows and Linux line endings give one value."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def plan_text():
    """The text of analysis_plan.md; empty if there is none."""
    path = PROJECT_DIR / "analysis_plan.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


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


def load_tables(sessions):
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


def fit_members(units, fit):
    """True for each unit in a fit: a unit of the fit's area (of any area, for the fit of all
    areas) whose own session analyses that area on its probe. `units` is load_tables's unit table."""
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
    six versions. Each version's units; which numbers of classes are eligible (3 units per free
    parameter, decided on the main version except in the strict and SNR-only versions); why a
    version was not fitted, the first of these that holds: more than 5% of the fit's main units
    lack a feature, or two classes are not eligible (or a version that takes the main version's
    numbers is left with fewer units than the largest of them). An analysis with statements that
    has no fitted version may wait for a calibration setting. Each BIC from its log-likelihood;
    every fit converged; and the numbers chosen by BIC and by ICL (the lowest score among the fits
    whose smallest class has 5 units or more). Skipped if there is no table."""
    name = "class fits"
    path = OUTPUT_DIR / f"class_fits_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {run_name}")
        return True
    fits = pd.read_csv(path)
    units, features, _, masks = load_tables(sessions)
    problems = []
    checked = 0
    for analysis, names in ANALYSIS_FEATURES.items():
        measured = pd.Series(~np.isnan(log_points(features, names)).any(axis=1), index=units.index)
        for fit in analysed_areas(sessions) + [ALL_AREAS_FIT]:
            group = fits[(fits.analysis == analysis) & (fits.fit == fit)]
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
                if not_fitted != "":
                    if list(rows.status) != [not_fitted]:
                        problems.append(f"{label}: should be {not_fitted}")
                    continue
                if list(rows.status) == ["waiting: no calibration setting"]:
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
        statuses = set(group_status for group_status in fits.status[fits.analysis == analysis])
        if "waiting: no calibration setting" in statuses:
            if "fitted" in statuses or analysis not in STATEMENT_ANALYSES:
                problems.append(f"{analysis}: waits for a calibration setting, but is fitted or has no statements")
    return problems_result(name, problems, f"{checked} versions recounted")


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
    """The saved model reproduces the class tables. It names the sessions fitted and holds exactly
    the fits whose main version was fitted, each with exactly its other fitted versions. Its
    scaling is the mean and SD of each feature's log10 over the main units of the analysed areas
    of those sessions (rule 3). Every saved mixture of every version gives the log-likelihood, ICL
    and smallest class of its row in the fits table, and has its classes in order of
    trough-to-peak. The main version's chosen mixture gives each unit's probabilities, distances,
    class and unmatched mark, and the class sizes of the summary. Skipped if there is no model
    file."""
    name = "class model"
    path = OUTPUT_DIR / f"class_model_{run_name}.json"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {run_name}")
        return True
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{run_name}.csv")
    summary = pd.read_csv(OUTPUT_DIR / f"class_summary_{run_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    units, features, _, masks = load_tables(sessions)
    problems = []
    if model.get("sessions") != list(sessions):
        problems.append("the model does not name the sessions fitted")
    expected = expected_fits(fits, analysed_areas(sessions) + [ALL_AREAS_FIT], list(ANALYSIS_FEATURES))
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
    mixtures = 0
    for analysis, fit in expected:
        if (analysis, fit) not in saved_pairs:
            continue  # reported above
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
        if sorted(unit_keys(group)) != sorted(version_keys(units, features, masks, analysis, fit, "main")):
            problems.append(f"{label}: the unit table does not hold the fit's main units")
            continue
        classes = saved["chosen"]
        group_keys = list(unit_keys(group))
        points = scaled_points(features.loc[group_keys], names, model["scaling"])
        probabilities, distances, log_density = mixture_probabilities(points, saved["numbers"][str(classes)])
        labels = probabilities.argmax(axis=1) + 1
        saved_probabilities = group[[f"probability_{k}" for k in range(1, classes + 1)]].to_numpy()
        saved_distances = group[[f"distance_{k}" for k in range(1, classes + 1)]].to_numpy()
        if not np.allclose(probabilities, saved_probabilities, rtol=0, atol=CLASS_TOLERANCE):
            problems.append(f"{label}: probabilities")
        if not np.allclose(distances, saved_distances, rtol=0, atol=CLASS_TOLERANCE):
            problems.append(f"{label}: distances")
        if (group["class"].to_numpy() != labels).any():
            problems.append(f"{label}: classes")
        unmatched = np.zeros(len(group), dtype=bool)
        if saved["unmatched"]["threshold"] is not None:
            unmatched = distances.min(axis=1) > saved["unmatched"]["threshold"]
        if marks(group.unmatched) != [bool(value) for value in unmatched]:
            problems.append(f"{label}: unmatched marks")
        sizes = []
        for k in range(1, classes + 1):
            sizes.append(int((labels == k).sum()))
        written = summary[(summary.analysis == analysis) & (summary.fit == fit)].sort_values("class")
        if list(written.units) != sizes:
            problems.append(f"{label}: class sizes in the summary")
    return problems_result(name, problems, f"{mixtures} mixtures of {len(expected)} fits reproduced from the saved model")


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


def saved_gain(model_entry, points, classes):
    """The gain of one more class between a version's saved mixtures: twice the difference in
    log-likelihood between the mixture with `classes` + 1 classes and the one with `classes`."""
    larger = mixture_probabilities(points, model_entry["numbers"][str(classes + 1)])[2].sum()
    smaller = mixture_probabilities(points, model_entry["numbers"][str(classes)])[2].sum()
    return 2 * (larger - smaller)


def blank_numbers(row):
    """The columns that rule 7 fills for one fit and that are blank: the p of the test of 1 against
    2; that of 2 against 3 where the first rejects at the first level tried and three classes are
    eligible; the stability of two classes where the first rejects and they have a valley under
    the first limit tried; and the stability of the classes claimed where they have one. `row`
    has the columns of the statements table."""
    first_level, first_limit = SETTINGS[0]
    first_rejects = bool(row.bic_classes >= 2 and row.p_one_two <= first_level)
    second_ran = first_rejects and mark(row.three_eligible) is True
    two_stability = first_rejects and bool(row.two_valley < first_limit)
    claimed = second_ran and bool(min(row.bic_classes, row.icl_classes) >= 3 and row.p_two_three <= first_level)
    many_stability = claimed and bool(row.many_valley < first_limit)
    required = {
        "p_one_two": True, "p_two_three": second_ran, "two_share": two_stability, "two_overlap": two_stability,
        "many_share": many_stability, "many_overlap": many_stability,
    }
    blank = []
    for column, needed in required.items():
        if needed and pd.isna(getattr(row, column)):
            blank.append(column)
    return blank


def statement_number_problems(row, model_entry, points, width):
    """What is wrong with the numbers of one statement row of a version that was read, other than
    its readings: a number that rule 7 fills and that is blank (blank_numbers), and, recounted from
    the version's saved mixtures, the gain between the mixtures of one and two classes and, where
    the test of 2 against 3 was run, of two and three; the two-class valley; and the number of
    classes claimed (the smaller of the numbers by BIC and ICL, if it is three or more and the
    second test rejects at the first level tried), with the largest valley ratio of its mixture
    and the names of its extra classes. `row` is the statements table's row, `model_entry` the
    model's entry for the version, and `points` and `width` its units' scaled points and
    trough-to-peak."""
    problems = []
    for column in blank_numbers(row):
        problems.append(f"{column} is blank")
    first_level = SETTINGS[0][0]
    if not same_number(row.fits_gain_one_two, saved_gain(model_entry, points, 1), GAIN_TOLERANCE):
        problems.append("fits_gain_one_two")
    if not same_number(row.two_valley, valley_between(model_entry["numbers"]["2"], 0, 1), CLASS_TOLERANCE):
        problems.append("two_valley")
    first_rejects = bool(row.bic_classes >= 2 and row.p_one_two <= first_level)
    second_ran = first_rejects and mark(row.three_eligible) is True
    if second_ran and not same_number(row.fits_gain_two_three, saved_gain(model_entry, points, 2), GAIN_TOLERANCE):
        problems.append("fits_gain_two_three")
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


def check_class_statements(sessions, run_name, frozen=False):
    """The statements, re-derived. The table holds the three tested versions of every analysis
    with statements in every area whose main version was fitted. A fit that the reliability of a
    gated session or the calibrated size excludes reads "no claim" with that reason, and no other
    does; a version that was not fitted reads "not testable". For each version that was read: its
    units and its numbers of classes by BIC and by ICL are those of the fits table; its gains
    between saved mixtures, valley ratios and extra classes follow from those mixtures; its
    readings follow from its numbers by rule 10 under the adopted setting, with the
    intermediate-class check's reading of its fit; and each detection rate is the calibration's at
    the nearest planned size (where `frozen` is true a rate may be empty: rule 11). The fragile
    marks follow from the three versions' readings and eligible classes. The p-values and the stability numbers are not recounted: that needs the
    simulations run again. Skipped if there is no statements table."""
    name = "class statements"
    path = OUTPUT_DIR / f"class_statements_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no statements for {run_name}")
        return True
    statements = pd.read_csv(path)
    empty_text(statements, ["failed_condition", "extra_classes"])
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    calibration = adopted_rows()
    reliability = load_reliability_tables(sessions)
    units, features, _, masks = load_tables(sessions)
    expected = expected_fits(fits, analysed_areas(sessions), STATEMENT_ANALYSES)
    checked = intermediate_readings(run_name)
    problems = []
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
        adopted = calibration[calibration.dimensions == len(names)]
        flags = {}  # version -> (two classes eligible, three classes eligible)
        for row in group.itertuples():
            label = f"{analysis} {fit} {row.version}"
            flags[row.version] = (False, False)
            if len(adopted) == 0 or adopted.level.iloc[0] != row.level or adopted.valley_limit.iloc[0] != row.valley_limit:
                problems.append(f"{label}: not the adopted setting")
            keys = version_keys(units, features, masks, analysis, fit, row.version)
            version_fits = fitted_rows(fits, analysis, fit, row.version)
            if reason != "" or len(version_fits) == 0:
                reading = "not testable"
                failed = ""
                if reason != "":
                    reading = "no claim"
                    failed = reason
                if [row.reading_1, row.reading_2, row.failed_condition] != [reading, reading, failed]:
                    problems.append(f"{label}: should read {reading}, with the reason if there is one")
                if row.units != len(keys):
                    problems.append(f"{label}: units")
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
            }
            for column, value in from_fits.items():
                if value is None:
                    value = np.nan
                if not same_number(getattr(row, column), value, 1e-9):
                    problems.append(f"{label}: {column}")
            for truth_column, (truth, counted_column) in DETECTION_TRUTHS.items():
                written = getattr(row, truth_column)
                at_nearest_size = detection_rate(calibration, len(names), truth, counted_column, len(keys))
                if not (frozen and pd.isna(written)) and not same_number(written, at_nearest_size, 1e-9):
                    problems.append(f"{label}: {truth_column}")
            if [mark(row.two_eligible), mark(row.three_eligible)] != list(flags[row.version]):
                problems.append(f"{label}: eligible classes")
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
        if [mark(main.fragile_reading_1), mark(main.fragile_reading_2)] != [fragile_1, fragile_2]:
            problems.append(f"{analysis} {fit}: fragile marks")
    return problems_result(name, problems, f"{len(statements)} statements of {len(expected)} fits re-derived")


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


def narrowest_and_broadest(values, labels):
    """The values of the narrowest and of the broadest class (labels count from 1 in width
    order), without the units that have no value."""
    measured = ~np.isnan(values)
    return values[measured & (labels == 1)], values[measured & (labels == labels.max())]


def version_classes(model, fits, units, features, masks, analysis, fit, version):
    """The classes of one fitted version, from its mixture in the model file with the number of
    classes that the fits table marks as chosen. Returns a dict: the units' keys, each unit's
    class (from 1, in width order) and the chosen number of classes. None if the version was not
    fitted, or the model does not hold that mixture."""
    rows = fitted_rows(fits, analysis, fit, version)
    if len(rows) == 0:
        return None
    chosen = marked_classes(rows, "chosen")
    entry = saved_version(model, analysis, fit, version)
    if chosen is None or entry is None or str(chosen) not in entry["numbers"]:
        return None
    keys = version_keys(units, features, masks, analysis, fit, version)
    points = scaled_points(features.loc[keys], ANALYSIS_FEATURES[analysis], model["scaling"])
    probabilities = mixture_probabilities(points, entry["numbers"][str(chosen)])[0]
    return {"keys": keys, "labels": probabilities.argmax(axis=1) + 1, "chosen": chosen}


def firing_row_expected(variable, found, firing, direction):
    """What the outside table's row of one firing variable in one fit must hold, recounted from
    each unit's class: the groups, the number of classes, units, medians, the AUC, the test across
    the classes, and the stated direction with its one-sided p, if `direction` ("higher" or
    "lower") is stated for this fit and variable. The numbers are empty if either class has no
    value."""
    values = firing[variable][found["keys"]].to_numpy(dtype=float)
    labels = found["labels"]
    first, second = narrowest_and_broadest(values, labels)
    expected = {
        "kind": "firing", "group_1": "narrowest class", "group_2": "broadest class", "classes": int(labels.max()),
        "units_1": len(first), "units_2": len(second), "median_1": np.nan, "median_2": np.nan, "auc": np.nan,
        "test": "", "p": np.nan, "direction": "", "p_one_sided": np.nan,
    }
    if len(first) == 0 or len(second) == 0:
        return expected
    expected["median_1"] = np.median(first)
    expected["median_2"] = np.median(second)
    expected["auc"] = pair_share(first, second)
    if labels.max() == 2:
        expected["test"] = "Mann-Whitney"
        expected["p"] = stats.mannwhitneyu(first, second, alternative="two-sided").pvalue
    else:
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
    return expected


def check_class_outside(sessions, run_name):
    """The rate and LvR rows of the outside checks, recounted in all six versions from each unit's
    class under the saved mixtures: groups, number of classes, units, medians, AUC (counted pair by
    pair) and the test across the classes; the stated directions with their one-sided p, their
    Holm correction over the three and their marks. Skipped if there is no table."""
    name = "outside checks"
    path = OUTPUT_DIR / f"class_outside_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no outside checks for {run_name}")
        return True
    differences = pd.read_csv(path)
    empty_text(differences, ["kind", "group_1", "group_2", "test", "direction", "met"])
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, firing, masks = load_tables(sessions)
    problems = []
    checked = 0
    for analysis in STATEMENT_ANALYSES:
        for version in masks:
            tested = {}  # (fit, variable) -> the row of a stated direction that is tested
            for fit in analysed_areas(sessions):
                found = version_classes(model, fits, units, features, masks, analysis, fit, version)
                if found is None or found["chosen"] < 2:
                    continue
                for variable in ["rate_hz", "lvr"]:
                    label = f"{analysis} {fit} {version} {variable}"
                    rows = differences[
                        (differences.analysis == analysis) & (differences.version == version)
                        & (differences.fit == fit) & (differences.variable == variable)
                    ]
                    if len(rows) != 1:
                        problems.append(f"{label}: {len(rows)} rows")
                        continue
                    checked += 1
                    row = rows.iloc[0].to_dict()
                    direction = None
                    for stated_fit, stated_variable, stated_direction in STATED_DIRECTIONS:
                        if stated_fit == fit and stated_variable == variable:
                            direction = stated_direction
                    expected = firing_row_expected(variable, found, firing, direction)
                    if expected["direction"] != "":
                        tested[(fit, variable)] = row
                    else:
                        expected["p_holm"] = np.nan
                        expected["met"] = ""
                    for column in differing_cells(row, expected, CLASS_TOLERANCE):
                        problems.append(f"{label}: {column}")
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
    return problems_result(name, problems, f"{checked} rows of rate and LvR recounted in the six versions")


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
    """The intermediate-class check's table, recounted from the unit and feature tables, the fits
    table and the saved mixtures. The table holds one row for every class other than the narrowest
    and the broadest of each area's main fit of an analysis with statements whose smaller number
    of classes by BIC and by ICL is three or more. For each row: the class's members, mean
    trough-to-peak and share; the likely contaminated units; step 1 from the saved version without
    those units (its units and classes, whether it breaks the class, the shift and the change of
    share); the testable and slow members and the enrichment test; the break rate from the row's
    breaks and refits; and the reading from the row's own numbers. Not recounted: the random
    refits, the blends, and rate and LvR after the refit. Skipped if there is no table."""
    name = "intermediate-class check"
    path = OUTPUT_DIR / f"class_intermediate_{run_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no table for {run_name}")
        return True
    written_table = pd.read_csv(path)
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{run_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{run_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    units, features, _, masks = load_tables(sessions)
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
                inside = contamination[members & testable]
                outside = contamination[~members & testable]
                enriched_p = np.nan
                if len(inside) >= MIN_TESTABLE_MEMBERS and len(outside) > 0:
                    enriched_p = stats.mannwhitneyu(inside, outside, alternative="greater").pvalue
                expected = {
                    "classes": claimed, "units": len(keys), "members": int(members.sum()),
                    "mean_trough_to_peak_ms": means[k - 1], "share": shares[k - 1],
                    "likely_contaminated_units": int(likely.sum()),
                    "refit_units": len(refit_keys), "refit_classes": refit_claimed,
                    "moved_us": 1000 * moved, "share_change_points": 100 * changed,
                    "testable_members": int((members & testable).sum()),
                    "slow_members": int((members & ~testable).sum()), "enriched_p": enriched_p,
                }
                for column, value in expected.items():
                    if not same_number(row[column], value, 1e-6):
                        problems.append(f"{label} class {k}: {column}")
                if mark(row["broken"]) != broken:
                    problems.append(f"{label} class {k}: broken")
                if mark(row["enriched"]) != bool(enriched_p < ENRICHED_BELOW):
                    problems.append(f"{label} class {k}: enriched")
                rate = np.nan
                if row["random_refits"] > 0:
                    rate = row["random_breaks"] / row["random_refits"]
                if not same_number(row["break_rate"], rate, 1e-9):
                    problems.append(f"{label} class {k}: the break rate")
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
    the valley ratio of its two classes, and the largest valley ratio of the fit of the smaller of
    the two choices where that is three classes or more (NaN otherwise). The fit of K classes
    starts from the seed + K, as the rule code documents; the fits and the scores are this file's
    own. Returns a dict."""
    best_bic = None  # (classes, score) of the lowest BIC among the fits whose smallest class has 5 units
    best_icl = None  # the same for ICL
    fits = {}
    counts = eligible_counts(len(points), features)
    for classes in counts:
        numbers = fit_by_rule_4(points, classes, seed + classes)
        fits[classes] = numbers
        probabilities, distances, log_density = mixture_probabilities(points, numbers)
        labels = probabilities.argmax(axis=1)
        smallest = min(int((labels == k).sum()) for k in range(classes))
        bic = -2 * float(log_density.sum()) + free_parameters(classes, features) * np.log(len(points))
        icl = bic - 2 * float(np.log(probabilities.max(axis=1)).sum())
        if smallest >= MIN_CLASS_UNITS:
            if best_bic is None or bic < best_bic[1]:
                best_bic = (classes, bic)
            if best_icl is None or icl < best_icl[1]:
                best_icl = (classes, icl)
    claimed = min(best_bic[0], best_icl[0])  # the classes a third-class claim is about (rule 10)
    claimed_valley = np.nan
    if claimed >= 3:
        claimed_valley = largest_valley(fits[claimed])
    own_labels = mixture_probabilities(points, fits[2])[0].argmax(axis=1)
    training_labels = mixture_probabilities(points, training_two)[0].argmax(axis=1)
    return {
        "bic_classes": best_bic[0], "icl_classes": best_icl[0], "three_eligible": 3 in counts,
        "rand_index": float(adjusted_rand_score(training_labels, own_labels)),
        "two_valley": valley_between(fits[2], 0, 1), "claimed_valley": claimed_valley,
    }


def held_out_refit_problems(row, recount, level, valley_limit):
    """What is wrong in the cells of a tested row that come from the held-out session fitted alone:
    its numbers of classes by BIC and by ICL, its Rand index and its two-class valley (recounted
    from the fits), and its two readings and the condition that failed, which must be those rule
    10 gives under the training statements' setting from its written p-values, shares and overlaps
    and its recounted numbers of classes and valleys. A claim that meets every condition reads the
    candidate pending the intermediate-class check, which is not run on a session alone."""
    wrong = []
    if row["held_out_bic_classes"] != recount["bic_classes"]:
        wrong.append("held_out_bic_classes")
    if row["held_out_icl_classes"] != recount["icl_classes"]:
        wrong.append("held_out_icl_classes")
    if not same_number(row["rand_index"], recount["rand_index"], CLASS_TOLERANCE):
        wrong.append("rand_index")
    if not same_number(row["held_out_two_valley"], recount["two_valley"], CLASS_TOLERANCE):
        wrong.append("held_out_two_valley")
    numbers = SimpleNamespace(
        two_eligible=True, three_eligible=recount["three_eligible"], bic_classes=recount["bic_classes"],
        icl_classes=recount["icl_classes"], p_one_two=row["held_out_p_one_two"], p_two_three=row["held_out_p_two_three"],
        two_valley=recount["two_valley"], two_share=row["held_out_two_share"], two_overlap=row["held_out_two_overlap"],
        many_valley=recount["claimed_valley"], many_share=row["held_out_many_share"],
        many_overlap=row["held_out_many_overlap"],
    )
    for column in blank_numbers(numbers):
        wrong.append(f"held_out_{column}")
    reading_1, reading_2, failed = expected_readings(numbers, level, valley_limit, "pending")
    written_failed = row["held_out_failed_condition"]
    if is_empty(written_failed):
        written_failed = ""
    if [row["held_out_reading_1"], row["held_out_reading_2"], written_failed] != [reading_1, reading_2, failed]:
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


def gain_p_recount(gains):
    """The one-sided p of a mean held-out gain (rule 14), from this file's own resamples of the
    units: (the share of resampled means at or below 0, and how far from it a p from
    GAIN_RESAMPLES resamples may lie: two such estimates of one p differ by more less than about
    once in a million)."""
    rng = np.random.default_rng(20261110)
    means = np.zeros(OWN_RESAMPLES)
    for resample in range(OWN_RESAMPLES):
        means[resample] = rng.choice(gains, size=len(gains)).mean()
    p = (1 + int((means <= 0).sum())) / (1 + OWN_RESAMPLES)
    tolerance = 6 * np.sqrt(p * (1 - p) * (1 / GAIN_RESAMPLES + 1 / OWN_RESAMPLES)) + 5 / GAIN_RESAMPLES
    return p, tolerance


def held_out_row_problems(row, saved, analysis, training_points, held_out_points, calibration, level, valley_limit, frozen):
    """What is wrong in one tested row of the fold table, as a list of column names: the training
    classes' counts among the training and the held-out units, the unmatched units, the mean
    held-out gains, the p of the gain of three classes over two in the prospective fold (it decides
    the verdict on a third class), the mark that follows from the classifier's p, the cells of the
    held-out session fitted alone (held_out_refit_problems, under the training statements' `level`
    and `valley_limit`), and the detection rates (where `frozen` is true a rate may be empty: rule
    11). Not recounted: the p of the class shares and of the unmatched units, which no verdict
    reads; the classifier's p, the other gains' p and the p and the stability behind the held-out
    session's readings, which need the shuffles, the resamples and the simulations run again."""
    wrong = []
    classes = saved["chosen"]
    numbers = saved["numbers"][str(classes)]
    training_labels = mixture_probabilities(training_points, numbers)[0].argmax(axis=1) + 1
    held_out_probabilities, held_out_distances = mixture_probabilities(held_out_points, numbers)[:2]
    held_out_labels = held_out_probabilities.argmax(axis=1) + 1
    if row["training_units_classes"] != class_counts_text(training_labels, classes):
        wrong.append("training_units_classes")
    if row["held_out_classes"] != class_counts_text(held_out_labels, classes):
        wrong.append("held_out_classes")
    unmatched = 0
    if saved["unmatched"]["threshold"] is not None:
        unmatched = int((held_out_distances.min(axis=1) > saved["unmatched"]["threshold"]).sum())
    if row["unmatched_units"] != unmatched:
        wrong.append("unmatched_units")
    for smaller, larger, column in [("1", "2", "gain_two_over_one_gain"), ("2", "3", "gain_three_over_two_gain")]:
        expected_gain = np.nan
        if larger in saved["numbers"]:
            larger_density = mixture_probabilities(held_out_points, saved["numbers"][larger])[2]
            smaller_density = mixture_probabilities(held_out_points, saved["numbers"][smaller])[2]
            gains = larger_density - smaller_density
            expected_gain = float(gains.mean())
            if larger == "3" and mark(row["prospective"]) is True:
                p, tolerance = gain_p_recount(gains)
                if not same_number(row["gain_three_over_two_p"], p, tolerance):
                    wrong.append("gain_three_over_two_p")
        if not same_number(row[column], expected_gain, CLASS_TOLERANCE):
            wrong.append(column)
    if pd.isna(row["classifier_p"]) or mark(row["sessions_differ"]) != bool(row["classifier_p"] <= DIFFER_LEVEL):
        wrong.append("sessions_differ")
    features = len(ANALYSIS_FEATURES[analysis])
    if 2 in eligible_counts(len(held_out_points), features):
        if is_empty(row["refit_seed"]):
            wrong.append("no seed to recount the held-out session's fits from")
        else:
            recount = refit_recount(held_out_points, features, int(row["refit_seed"]), saved["numbers"]["2"])
            wrong = wrong + held_out_refit_problems(row, recount, level, valley_limit)
    elif not is_empty(row["held_out_reading_1"]):
        wrong.append("a reading of a refit that was not run")
    for column, (truth, counted_column) in DETECTION_TRUTHS.items():
        at_nearest_size = detection_rate(calibration, features, truth, counted_column, len(held_out_points))
        if not (frozen and pd.isna(row[column])) and not same_number(row[column], at_nearest_size, 1e-9):
            wrong.append(column)
    return wrong


def check_chain_tables(sessions):
    """Every later session of the pool has a chain table against the first session (chain_check.py;
    rule 14), and no row of it makes the later session a different chain. Skipped for a single
    session, which has nothing to be compared with."""
    name = "chain tables"
    if len(sessions) == 1:
        print(f"SKIP  {name}: one session")
        return True
    first = sessions[0]
    problems = []
    for session in sessions[1:]:
        path = OUTPUT_DIR / f"class_chain_{session}_against_{first}.csv"
        if not path.exists():
            problems.append(f"{session}: no chain table")
        elif True in marks(pd.read_csv(path).blocking):
            problems.append(f"{session}: a difference that makes it a different chain")
    return problems_result(name, problems, f"{len(sessions) - 1} later sessions compared with {first}")


def frozen_analysis_named(sessions):
    """Whether an analysis under these sessions' name (dataset_name) is frozen or named as frozen:
    models/ holds one of its files, or analysis_plan.md names one."""
    text = plan_text()
    for file_name in frozen_file_names(sessions):
        if (PROJECT_DIR / "models" / file_name).exists() or f"models/{file_name}" in text:
            return True
    return False


def check_frozen(sessions):
    """The frozen analyses these sessions rest on, where one is frozen or named: that of these
    sessions and, for a pool, that of its earlier sessions, on which the newest is held out. All
    of its files are in models/, the SHA-256 of each file's text is in analysis_plan.md, and its
    model was fitted to exactly its sessions. A frozen copy of the analysis of these sessions also
    holds the same text as its file in outputs/. Skipped where nothing is frozen."""
    name = "frozen analyses"
    text = plan_text()
    analyses = [list(sessions)]
    if len(sessions) > 1:
        analyses.append(list(sessions[:-1]))
    problems = []
    found = []
    for listed in analyses:
        if not frozen_analysis_named(listed):
            continue
        found.append(dataset_name(listed))
        for file_name in frozen_file_names(listed):
            path = PROJECT_DIR / "models" / file_name
            if not path.exists():
                problems.append(f"models/{file_name} is missing")
                continue
            if text_sha256(path) not in text:
                problems.append(f"the SHA-256 of models/{file_name} is not in analysis_plan.md")
            current = OUTPUT_DIR / file_name
            if listed == list(sessions) and (not current.exists() or text_sha256(current) != text_sha256(path)):
                problems.append(f"models/{file_name} differs from outputs/{file_name}")
        model_path = PROJECT_DIR / "models" / f"class_model_{dataset_name(listed)}.json"
        if model_path.exists():
            with open(model_path, encoding="utf-8") as f:
                if json.load(f).get("sessions") != listed:
                    problems.append(f"models/{model_path.name} was fitted to other sessions")
    if len(found) == 0:
        print(f"SKIP  {name}: nothing is frozen")
        return True
    return problems_result(name, problems, "; ".join(found))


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


def main_readings(statements, analysis, fit):
    """The two readings of the main version of one analysis and area in a statements table, or two
    empty texts where it has none."""
    found = statements[(statements.analysis == analysis) & (statements.fit == fit) & (statements.version == "main")]
    if len(found) == 0:
        return "", ""
    return found.reading_1.iloc[0], found.reading_2.iloc[0]


def check_leave_out(sessions):
    """The folds of a pool (rule 14), recounted from each fold's training model and statements, the
    pooled analysis and the unit tables. The fold table has one row per held-out session, analysis
    with statements and analysed area of the pool, each naming the training analysis that rule 14
    gives the fold. A row not tested reads its reason and has no mark of a testable fold: the area
    not analysed in the training sessions, no training fit there, fewer than 10 main units, more
    than 5% of them lacking a feature, or no claim. A tested row holds the training classes and readings and the held-out
    units; its transfer, gains, refit and detection rates (held_out_row_problems); its marks of a
    testable fold for two classes and for three; the adjusted Rand indices of the training and the
    pooled labels of the training units, each model on its own constants; and its verdict. A row
    that ended in an error fails. The summary has one row per analysis and area
    (summary_problems). Skipped for one session, and where the pool has no fold table."""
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
    empty_text(table, [
        "verdict", "training_units_classes", "held_out_classes", "held_out_reading_1", "held_out_reading_2",
        "held_out_failed_condition",
    ])
    with open(OUTPUT_DIR / f"class_model_{pool_name}.json", encoding="utf-8") as f:
        pooled_model = json.load(f)
    pooled_statements = pd.read_csv(OUTPUT_DIR / f"class_statements_{pool_name}.csv")
    calibration = adopted_rows()
    areas = analysed_areas(sessions)
    frozen = frozen_analysis_named(sessions)  # a frozen pool keeps a detection rate that was empty when it was frozen
    problems = []
    prospective_statements = None
    rows_expected = 0
    tested = 0
    for held_out in sessions:
        training, training_name, prospective = fold_training_analysis(sessions, held_out)
        folder = OUTPUT_DIR
        if prospective:
            folder = PROJECT_DIR / "models"
        model_path = folder / f"class_model_{training_name}.json"
        statements_path = folder / f"class_statements_{training_name}.csv"
        if not model_path.exists() or not statements_path.exists():
            problems.append(f"{training_name}: no model or statements")
            continue
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)
        training_statements = pd.read_csv(statements_path)
        if prospective:
            prospective_statements = training_statements
        reliability = load_reliability_tables([held_out])
        training_units, training_features, _, training_masks = load_tables(training)
        held_out_units, held_out_features, _, held_out_masks = load_tables([held_out])
        training_areas = analysed_areas(training)
        for analysis in STATEMENT_ANALYSES:
            names = ANALYSIS_FEATURES[analysis]
            for fit in areas:
                rows_expected += 1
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
                        if no_claim != "":
                            reason = f"no claim: {no_claim}"
                if reason != "":
                    no_marks = mark(row["testable_two"]) is None and mark(row["testable_three"]) is None
                    if row["verdict"] != reason or not no_marks:
                        problems.append(f"{label}: should read '{reason}', with no mark of a testable fold")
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
                }
                for column in differing_cells(row, expected, 0):
                    problems.append(f"{label}: {column}")
                training_keys = version_keys(training_units, training_features, training_masks, analysis, fit, "main")
                training_points = scaled_points(training_features.loc[training_keys], names, model["scaling"])
                held_out_points = scaled_points(held_out_features.loc[keys], names, model["scaling"])
                level = float(training_main.level.iloc[0])  # the held-out session is read under the training setting
                valley_limit = float(training_main.valley_limit.iloc[0])
                wrong = held_out_row_problems(
                    row, saved, analysis, training_points, held_out_points, calibration, level, valley_limit, frozen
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
    if len(table) != rows_expected:
        problems.append(f"{len(table)} rows, expected {rows_expected}")
    problems = problems + summary_problems(table, pool_name, pooled_statements, prospective_statements)
    return problems_result(name, problems, f"{rows_expected} rows of {len(sessions)} folds recounted; {tested} of them tested")


def two_class_verdict_recount(rows, pooled_reading_1):
    """The verdict on the pooled two classes of one analysis and area (rule 14), from its rows of
    every fold: nothing to replicate unless the pooled reading 1 is "two classes"; not tested by
    leaving sessions out without a testable fold; replicated when every testable fold replicates,
    and otherwise not replicated."""
    if pooled_reading_1 != "two classes":
        return "nothing to replicate"
    testable = 0
    replicated = 0
    for row in rows.itertuples():
        if mark(row.testable_two) is True:
            testable += 1
            if row.verdict == "replicated":
                replicated += 1
    if testable == 0:
        return "not tested by leaving sessions out"
    if replicated == testable:
        return "replicated"
    return "not replicated"


def third_class_verdict_recount(rows, pooled_reading_2, prospective_reading_2):
    """The verdict on more than two classes of one analysis and area (rule 14), from its rows of
    every fold and the prospective fold's frozen reading 2 (empty without a prospective fold):
    waiting while either reading 2 has the intermediate-class check pending; no third class to
    replicate unless one of them reads "more than two classes (candidate)"; "not yet held out"
    unless the prospective fold is testable for three and its frozen reading 2 is the candidate;
    then "replicated in this animal" or "not replicated"."""
    if PENDING in [pooled_reading_2, prospective_reading_2]:
        return "waiting: the intermediate-class check is pending"
    if CANDIDATE not in [pooled_reading_2, prospective_reading_2]:
        return "no third class to replicate"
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


def summary_problems(table, pool_name, pooled_statements, prospective_statements):
    """What is wrong in the summary of the folds (rule 14): one row per analysis and area of the
    fold table, with the pooled analysis's main readings, the prospective fold's frozen reading 2
    (`prospective_statements` is None without a prospective fold), "m of k testable folds (of n)"
    and the two verdicts."""
    summary = pd.read_csv(OUTPUT_DIR / f"class_replication_summary_{pool_name}.csv")
    empty_text(summary, ["pooled_reading_1", "pooled_reading_2", "prospective_reading_2"])
    pairs = []
    for row in table.itertuples():
        if (row.analysis, row.fit) not in pairs:
            pairs.append((row.analysis, row.fit))
    if list(zip(summary.analysis, summary.fit)) != pairs:
        return ["the summary does not hold one row per analysis and area of the fold table, in its order"]
    problems = []
    for entry in summary.itertuples():
        rows = table[(table.analysis == entry.analysis) & (table.fit == entry.fit)]
        reading_1, reading_2 = main_readings(pooled_statements, entry.analysis, entry.fit)
        frozen_2 = ""
        if prospective_statements is not None:
            frozen_2 = main_readings(prospective_statements, entry.analysis, entry.fit)[1]
        testable = 0
        replicated = 0
        for row in rows.itertuples():
            if mark(row.testable_two) is True:
                testable += 1
                if row.verdict == "replicated":
                    replicated += 1
        expected = {
            "pooled_reading_1": reading_1, "pooled_reading_2": reading_2, "prospective_reading_2": frozen_2,
            "two_classes": two_class_verdict_recount(rows, reading_1),
            "two_classes_folds": f"{replicated} of {testable} testable folds (of {len(rows)})",
            "more_than_two": third_class_verdict_recount(rows, reading_2, frozen_2),
        }
        for column in differing_cells(entry._asdict(), expected, 0):
            problems.append(f"summary {entry.analysis} {entry.fit}: {column}")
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


def false_calls_of(truth, more, either):
    """A calibration cell's false calls: for a truth with one class, runs called two classes or
    more; for a truth with two classes, runs called more than two."""
    if truth in ONE_CLASS_TRUTHS:
        return either
    return more


def check_calibration():
    """The calibration, recounted from its rows. Every row was made with the current rule code (the
    SHA-256 of mixture.py and class_rules.py). For every cell under an adopted setting: the runs
    read "two classes" and "more than two classes", and for a truth without an extra class its
    false calls and whether a gating cell passes. For each number of features with a setting
    adopted, that setting is the first of the five under which every gating cell has its 300
    repeats and at most 21 false calls. Skipped if the calibration has not been summarised."""
    name = "calibration"
    if not (OUTPUT_DIR / "class_calibration.csv").exists():
        print(f"SKIP  {name}: no calibration table")
        return True
    mixture_code = text_sha256(PROJECT_DIR / "mixture.py")
    rules_code = text_sha256(PROJECT_DIR / "class_rules.py")
    problems = []
    cells = {}
    for cell_path in sorted((OUTPUT_DIR / "class_calibration").glob("*.csv")):
        rows = pd.read_csv(cell_path)
        if (rows.mixture_sha256 != mixture_code).any() or (rows.class_rules_sha256 != rules_code).any():
            problems.append(f"{cell_path.name}: rows made with other rule code")
        cells[(rows.truth.iloc[0], int(rows.dimensions.iloc[0]), int(rows.units.iloc[0]))] = rows
    adopted = adopted_rows()
    for row in adopted.to_dict("records"):
        features = int(row["dimensions"])
        label = f"{row['truth']} {row['units']} units, {features} features"
        rows = cells.get((row["truth"], features, int(row["units"])))
        if rows is None or len(rows) != row["repeats_done"]:
            problems.append(f"{label}: the summary does not match the cell's rows")
            continue
        two, more, either = count_readings(rows, row["level"], row["valley_limit"])
        expected = {"two_classes": two, "more_than_two": more, "false_calls": np.nan}
        passes = None
        if row["truth"] in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            expected["false_calls"] = false_calls_of(row["truth"], more, either)
            if row["units"] in GATING_SIZES[features]:
                passes = len(rows) == GATING_REPEATS and expected["false_calls"] <= MAX_FALSE_CALLS
        for column in differing_cells(row, expected, 1e-9):
            problems.append(f"{label}: {column} differs from the table")
        if mark(row["passes"]) != passes:
            problems.append(f"{label}: the passing mark")
    for dimensions in sorted(adopted.dimensions.unique()):
        features = int(dimensions)
        adopted_cells = adopted[adopted.dimensions == dimensions]
        setting = (float(adopted_cells.level.iloc[0]), float(adopted_cells.valley_limit.iloc[0]))
        first_passing = None
        for level, valley_limit in SETTINGS:
            every_cell_passes = True
            for units in GATING_SIZES[features]:
                for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
                    rows = cells.get((truth, features, units))
                    if rows is None or len(rows) != GATING_REPEATS:
                        every_cell_passes = False
                        continue
                    _, more, either = count_readings(rows, level, valley_limit)
                    if false_calls_of(truth, more, either) > MAX_FALSE_CALLS:
                        every_cell_passes = False
            if every_cell_passes:
                first_passing = (level, valley_limit)
                break
        if first_passing != setting:
            problems.append(f"{features} features: the adopted setting {setting} is not the first that passes")
    detail = f"{len(adopted)} cells recounted under {adopted.dimensions.nunique()} adopted settings"
    return problems_result(name, problems, detail)


def run_check(check, *arguments):
    """A check's result. A check that cannot find a table or a column it needs fails, and the
    other checks still run."""
    try:
        return check(*arguments)
    except (FileNotFoundError, KeyError, AttributeError) as error:
        print(f"FAIL  {check.__name__}: {error!r}")
        return False


def main(sessions):
    """Run the checks on each listed session's outputs, on the reviewed copies of the tables and on
    the class tables fitted to those sessions together; for a pool, also on the chain table of
    each later session against the first and on the class tables of each refitted fold; then on
    the frozen analyses, the rows of the folds and their summary, and the calibration. Exit with
    status 1 if any fails."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    results = []
    analyzers_by_session = {}
    for session in sessions:
        analyzers = load_analyzers(session)
        analyzers_by_session[session] = analyzers
        results.append(run_check(check_good_cells, session))
        results.append(run_check(check_lower_bound, session, analyzers))
        results.append(run_check(check_features_table, session, analyzers))
        results.append(run_check(check_firing, session, analyzers))
        results.append(run_check(check_report, session))
        results.append(run_check(check_reliability, session, analyzers))
    results.append(run_check(check_reviewed_tables))
    results.append(run_check(check_chain_tables, sessions))
    run_name = dataset_name(sessions)
    frozen = frozen_analysis_named(sessions)  # a frozen analysis keeps a detection rate that was empty when it was frozen
    print(f"Class tables of {run_name}:")
    results.append(run_check(check_class_fits, sessions, run_name))
    results.append(run_check(check_class_model, sessions, run_name))
    results.append(run_check(check_class_statements, sessions, run_name, frozen))
    results.append(run_check(check_class_outside, sessions, run_name))
    results.append(run_check(check_class_intermediate, sessions, run_name, analyzers_by_session))
    for training, fold in refitted_folds(sessions):
        print(f"Class tables of {fold}, fitted to {', '.join(training)}:")
        results.append(run_check(check_class_fits, training, fold))
        results.append(run_check(check_class_model, training, fold))
        results.append(run_check(check_class_statements, training, fold, frozen))
        results.append(run_check(check_class_intermediate, training, fold, analyzers_by_session))
    print("The frozen analyses, the folds of the pool and the calibration:")
    results.append(run_check(check_frozen, sessions))
    results.append(run_check(check_leave_out, sessions))
    results.append(run_check(check_calibration))
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(sessions_from_command_line())
