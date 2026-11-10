"""Checks on the outputs: a regression against reference copies of the tables, and independent
recounts of the tables the pipeline and the class scripts write. Each check prints PASS, FAIL or
SKIP with what it found. Tests of the measurement code itself are in tests/.

`checks.py <session>` checks one session; `checks.py <first> <last>` checks every session of a
run and the class tables fitted to them together."""

import hashlib
import json
import sys

import diptest
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import adjusted_rand_score

from good_cells import contamination_from_pairs
from load_data import OUTPUT_DIR, PROJECT_DIR, chain_steps, load_analyzer, load_broadband_provenance
from sessions import REFERENCE_SESSION, SESSIONS, dataset_name, sessions_from_command_line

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


def version_masks(units, features):
    """The units of each reporting version, as name -> True/False per row of the unit table, whose
    rows match the feature table's."""
    in_main = units.main_analysis
    return {
        "main": in_main,
        "strict check": units.main_analysis_strict,
        "SNR-only check": units.main_analysis_snr_only,
        "main without likely contaminated": in_main & (units.rp_contamination_lower <= LIKELY_CONTAMINATED_CUT),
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


def load_round(sessions):
    """The unit, feature and firing tables of the listed sessions, each one under the other with
    matching rows and with every unit's key (session, probe and unit ID as one text) as its index,
    and the reporting versions' masks."""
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


def fit_members(units, fit, areas):
    """True for each unit in the area of a fit (any analysed area for the fit of all areas)."""
    if fit == ALL_AREAS_FIT:
        return units.area.isin(areas)
    return units.area == fit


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


def fitted_rows(fits, analysis, fit, version):
    """The fits table's rows of one fitted version, one per number of classes; no rows if that
    version was not fitted."""
    return fits[
        (fits.analysis == analysis) & (fits.fit == fit) & (fits.version == version) & (fits.status == "fitted")
    ]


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


def check_class_fits(sessions):
    """The table of class fits, recounted. Every analysis has rows for every fit and version.
    Each version's units; which numbers of classes are eligible (3 units per free parameter,
    decided on the main version except in the strict and SNR-only versions); an analysis stopped
    where more than 5% of the fit's main units lack a feature; each BIC from its log-likelihood;
    the numbers chosen by BIC and by ICL (the lowest score among the fits whose smallest class has
    5 units or more); and the dip test of each version's trough-to-peak. Skipped if there is no
    table."""
    name = "class fits"
    path = OUTPUT_DIR / f"class_fits_{dataset_name(sessions)}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {dataset_name(sessions)}")
        return True
    fits = pd.read_csv(path)
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    checked = 0
    expected = []
    for analysis in ANALYSIS_FEATURES:
        for fit in areas + [ALL_AREAS_FIT]:
            expected.append((analysis, fit))
    for pair in sorted(set(zip(fits.analysis, fits.fit)) - set(expected)):
        problems.append(f"{pair[0]} {pair[1]}: not an analysis and fit of this round")
    for analysis, fit in expected:
        names = ANALYSIS_FEATURES[analysis]
        group = fits[(fits.analysis == analysis) & (fits.fit == fit)]
        measured = pd.Series(~np.isnan(log_points(features, names)).any(axis=1), index=units.index)
        in_fit = fit_members(units, fit, areas)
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
            if 2 not in main_eligible or 2 not in eligible:
                if list(rows.status) != ["not yet estimable"]:
                    problems.append(f"{label}: should be not yet estimable")
                continue
            if stopped:
                if list(rows.status) != ["stopped: units lack a feature"]:
                    problems.append(f"{label}: should be stopped for units that lack a feature")
                continue
            if list(rows.status) != ["fitted"] * len(eligible) or list(rows.classes) != eligible:
                problems.append(f"{label}: numbers of classes fitted")
                continue
            for row in rows.itertuples():
                parameters = free_parameters(int(row.classes), len(names))
                bic = -2 * row.log_likelihood + parameters * np.log(row.units)
                if row.parameters != parameters or not abs(bic - row.bic) <= CLASS_TOLERANCE:
                    problems.append(f"{label}: BIC with {int(row.classes)} classes")
            for column, score in [("chosen", "bic"), ("chosen_by_icl", "icl")]:
                marked = rows[rows[column].astype(bool)]
                lowest = lowest_classes(rows, score)
                if lowest is None or len(marked) != 1 or int(marked.classes.iloc[0]) != lowest:
                    problems.append(f"{label}: number of classes by {score.upper()}")
            width = features.trough_to_peak_ms[members & in_fit & measured].to_numpy(dtype=float)
            dip, dip_p = diptest.diptest(width)
            if not (np.allclose(rows.dip, dip, rtol=0, atol=1e-9) and np.allclose(rows.dip_p, dip_p, rtol=0, atol=1e-9)):
                problems.append(f"{label}: dip test")
    return problems_result(name, problems, f"{checked} versions of {len(expected)} fits recounted")


def check_class_units(sessions):
    """Each main unit's class in each fit, and the class summary. The unit table and the summary
    hold exactly the fits whose main version was fitted. In each: the units are the fit's main
    units that have every feature; the class is the most probable one; the probabilities sum to
    1; a unit is uncertain below 0.9; the classes are in order of mean trough-to-peak; and every
    number of the summary is recounted (units, share and its interval, range of trough-to-peak,
    medians, areas and sessions). Skipped if there is no table."""
    name = "class of each unit"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_units_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {round_name}")
        return True
    class_units = pd.read_csv(path)
    summary = pd.read_csv(OUTPUT_DIR / f"class_summary_{round_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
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
        measured = pd.Series(~np.isnan(log_points(features, ANALYSIS_FEATURES[analysis])).any(axis=1), index=units.index)
        members = masks["main"] & fit_members(units, fit, areas) & measured
        found = list(unit_keys(group))
        if sorted(found) != sorted(units.index[members]):
            problems.append(f"{label}: not the fit's main units")
            continue
        chosen = fitted_rows(fits, analysis, fit, "main")
        chosen = chosen[chosen.chosen.astype(bool)]
        if len(chosen) != 1:
            problems.append(f"{label}: no chosen fit in the fits table")
            continue
        classes = int(chosen.classes.iloc[0])
        probabilities = group[[f"probability_{k}" for k in range(1, classes + 1)]].to_numpy()
        unused = group[[f"probability_{k}" for k in range(classes + 1, MAX_CLASSES + 1)]]
        labels = group["class"].to_numpy()
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=CLASS_TOLERANCE) or unused.notna().any().any():
            problems.append(f"{label}: probabilities")
            continue
        if (labels != probabilities.argmax(axis=1) + 1).any():
            problems.append(f"{label}: a class is not the most probable one")
        uncertain = probabilities.max(axis=1) < UNCERTAIN_BELOW
        if (group.uncertain.to_numpy() != uncertain).any():
            problems.append(f"{label}: uncertain marks")
        summary_rows = summary[(summary.analysis == analysis) & (summary.fit == fit)]
        if sorted(summary_rows["class"]) != list(range(1, classes + 1)):
            problems.append(f"{label}: classes in the summary")
            continue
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
            if sorted(row["by_session"].split("; ")) != counted(units.session[member_keys]):
                problems.append(f"{label} class {k}: sessions in the summary")
    return problems_result(name, problems, f"{len(class_units)} rows and {len(summary)} classes of {len(expected)} fits recounted")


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


def reference_scaling(units, features, masks):
    """The scaling a round's model must hold: that of the frozen model of the reference session's
    round if there is one, otherwise the mean and SD of each feature's log10 over the reference
    session's main units in that session's analysed areas."""
    frozen = PROJECT_DIR / "models" / f"class_model_{REFERENCE_SESSION}.json"
    if frozen.exists():
        with open(frozen, encoding="utf-8") as f:
            return json.load(f)["scaling"]
    reference = masks["main"] & units.area.isin(analysed_areas([REFERENCE_SESSION])) & (units.session == REFERENCE_SESSION)
    logs = log_points(features[reference.to_numpy()], ANALYSIS_FEATURES["nine_feature"])
    scaling = {}
    for place, feature in enumerate(ANALYSIS_FEATURES["nine_feature"]):
        scaling[feature] = {"mean": float(np.nanmean(logs[:, place])), "sd": float(np.nanstd(logs[:, place]))}
    return scaling


def check_class_model(sessions):
    """The saved model reproduces the class tables. It holds exactly the fits whose main version
    was fitted. Its scaling is the frozen first round's, or the mean and SD of each feature's
    log10 over the reference session's main units. Every saved mixture gives the log-likelihood,
    ICL and smallest class of its row in the fits table. The chosen mixture gives each unit's
    probabilities, class, distances and unmatched mark, and the unmatched threshold's rank and
    in-sample value follow from the units. A frozen copy in models/, if there is one, has its
    SHA-256 written in analysis_plan.md and the same content. Skipped if there is no model file."""
    name = "class model"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_model_{round_name}.json"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {round_name}")
        return True
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{round_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    expected = expected_fits(fits, areas + [ALL_AREAS_FIT], list(ANALYSIS_FEATURES))
    saved_pairs = []
    for analysis, saved_fits in model["fits"].items():
        for fit in saved_fits:
            saved_pairs.append((analysis, fit))
    if sorted(saved_pairs) != sorted(expected):
        problems.append("the model does not hold exactly the fits whose main version was fitted")
    expected_scaling = reference_scaling(units, features, masks)
    for feature in ANALYSIS_FEATURES["nine_feature"]:
        saved = model["scaling"].get(feature, {"mean": np.nan, "sd": np.nan})
        same_mean = same_number(saved["mean"], expected_scaling[feature]["mean"], 1e-12)
        same_sd = same_number(saved["sd"], expected_scaling[feature]["sd"], 1e-12)
        if not (same_mean and same_sd) or np.isnan(saved["mean"]):
            problems.append(f"scaling of {feature}")
    checked = 0
    for analysis, fit in saved_pairs:
        checked += 1
        label = f"{analysis} {fit}"
        saved = model["fits"][analysis][fit]
        names = ANALYSIS_FEATURES[analysis]
        group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
        main_rows = fitted_rows(fits, analysis, fit, "main")
        if saved["features"] != names or saved["units"] != len(group) or len(main_rows) == 0:
            problems.append(f"{label}: features or units")
            continue
        chosen = main_rows[main_rows.chosen.astype(bool)]
        same_counts = saved["eligible"] == [int(classes) for classes in main_rows.classes]
        if not same_counts or len(chosen) != 1 or saved["chosen"] != int(chosen.classes.iloc[0]):
            problems.append(f"{label}: eligible or chosen numbers of classes")
            continue
        if sorted(saved["numbers"]) != sorted(str(classes) for classes in saved["eligible"]):
            problems.append(f"{label}: a mixture is missing")
            continue
        points = scaled_points(features.loc[list(unit_keys(group))], names, model["scaling"])
        for row in main_rows.itertuples():
            probabilities, distances, log_density = mixture_probabilities(points, saved["numbers"][str(int(row.classes))])
            log_likelihood = float(log_density.sum())
            bic = -2 * log_likelihood + free_parameters(int(row.classes), len(names)) * np.log(len(points))
            icl = bic - 2 * float(np.log(probabilities.max(axis=1)).sum())
            smallest = min(int((probabilities.argmax(axis=1) == k).sum()) for k in range(int(row.classes)))
            if not abs(row.log_likelihood - log_likelihood) <= 1e-6 or not abs(row.icl - icl) <= 1e-6:
                problems.append(f"{label}: likelihood or ICL of the mixture with {int(row.classes)} classes")
            if row.smallest_class != smallest:
                problems.append(f"{label}: smallest class of the mixture with {int(row.classes)} classes")
        classes = saved["chosen"]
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
            if threshold is None or not threshold > 0 or not same_number(saved["unmatched"]["in_sample_threshold"], in_sample, CLASS_TOLERANCE):
                problems.append(f"{label}: unmatched threshold")
                continue
            unmatched = distances.min(axis=1) > threshold
        if (group.unmatched.to_numpy() != unmatched).any():
            problems.append(f"{label}: unmatched marks")
    frozen_path = PROJECT_DIR / "models" / f"class_model_{round_name}.json"
    frozen_note = "no frozen copy yet"
    if frozen_path.exists():
        frozen_note = "the frozen copy has the recorded SHA-256 and the same content"
        plan_text = (PROJECT_DIR / "analysis_plan.md").read_text(encoding="utf-8")
        if text_sha256(frozen_path) not in plan_text:
            problems.append("the frozen copy's SHA-256 is not in analysis_plan.md")
        with open(frozen_path, encoding="utf-8") as f:
            if json.load(f) != model:
                problems.append("the frozen copy differs from the current model")
    return problems_result(name, problems, f"{checked} fits reproduced from the saved model; {frozen_note}")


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


def makes_no_claim(analysis, fit, main_units, sessions, calibration):
    """Whether an analysis may make no claim in an area in this round: one of its features has a
    reliability below 0.8 in that area in some session (or no reliability there), or the fit has
    more main units than twice the largest calibrated size."""
    for session in sessions:
        path = OUTPUT_DIR / f"feature_reliability_{session}.csv"
        if not path.exists():
            return True
        reliability = pd.read_csv(path)
        for feature in ANALYSIS_FEATURES[analysis]:
            found = reliability[(reliability.area == fit) & (reliability.feature == feature)]
            if len(found) != 1 or not found.reliability.iloc[0] >= RELIABLE_FROM:
                return True
    return main_units > 2 * largest_calibrated(calibration, len(ANALYSIS_FEATURES[analysis]))


def detection_rate(calibration, features, truth, column, units):
    """A truth's detection rate at the calibrated size nearest to a fit's units (the smaller size
    on a tie): its count in `column` over its repeats. NaN if that cell has not finished."""
    cells = calibration[(calibration.dimensions == features) & (calibration.truth == truth)]
    nearest = None
    for cell in cells.to_dict("records"):
        if nearest is None or abs(cell["units"] - units) < abs(nearest["units"] - units):
            nearest = cell
    if nearest is None or nearest["repeats_done"] != nearest["repeats_planned"]:
        return np.nan
    return nearest[column] / nearest["repeats_done"]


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


def check_class_statements(sessions):
    """The statements, re-derived. Every analysis with statements has the three tested versions of
    every area whose main version was fitted, and no others. A fit that the reliability or the
    calibrated size excludes reads "no claim", and no other does. For each version that was read:
    its units, eligible numbers of classes, numbers of classes by BIC and by ICL and dip test are
    those of the fits table; its readings follow from its numbers by rule 10 under the adopted
    setting; its detection rates are the calibration's at the nearest size; and the main version's
    extra classes are named from the saved model. The fragile marks follow from the three
    versions' readings and eligible classes. Skipped if there is no statements table."""
    name = "class statements"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_statements_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no statements for {round_name}")
        return True
    statements = pd.read_csv(path)
    for column in ["failed_condition", "extra_classes"]:
        if column in statements.columns:  # a table in which no version was read lacks them
            statements[column] = statements[column].fillna("")  # an empty text reads back as NaN
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{round_name}.csv")
    with open(OUTPUT_DIR / f"class_model_{round_name}.json", encoding="utf-8") as f:
        model = json.load(f)
    calibration = pd.read_csv(OUTPUT_DIR / "class_calibration.csv")
    calibration = calibration[calibration.adopted]
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    expected = expected_fits(fits, areas, STATEMENT_ANALYSES)
    problems = []
    if set(zip(statements.analysis, statements.fit)) != set(expected):
        problems.append("the statements are not of exactly the fits whose main version was fitted")
    for analysis, fit in expected:
        names = ANALYSIS_FEATURES[analysis]
        group = statements[(statements.analysis == analysis) & (statements.fit == fit)]
        if list(group.version) != TESTED_VERSIONS:
            problems.append(f"{analysis} {fit}: not the three tested versions")
            continue
        main_units = int(fitted_rows(fits, analysis, fit, "main").units.iloc[0])
        no_claim = makes_no_claim(analysis, fit, main_units, sessions, calibration)
        adopted = calibration[calibration.dimensions == len(names)]
        flags = {}  # version -> (two classes eligible, three classes eligible)
        for row in group.itertuples():
            label = f"{analysis} {fit} {row.version}"
            flags[row.version] = (False, False)
            if len(adopted) == 0 or adopted.level.iloc[0] != row.level or adopted.valley_limit.iloc[0] != row.valley_limit:
                problems.append(f"{label}: not the adopted setting")
            if no_claim:
                if [row.reading_1, row.reading_2] != ["no claim", "no claim"] or row.failed_condition == "":
                    problems.append(f"{label}: should read no claim, with the reason")
                continue
            version_fits = fitted_rows(fits, analysis, fit, row.version)
            if len(version_fits) == 0:
                if [row.reading_1, row.reading_2] != ["not testable", "not testable"]:
                    problems.append(f"{label}: should read not testable")
                continue
            eligible = [int(classes) for classes in version_fits.classes]
            flags[row.version] = (2 in eligible, 3 in eligible)
            from_fits = {
                "units": int(version_fits.units.iloc[0]),
                "bic_classes": lowest_classes(version_fits, "bic"), "icl_classes": lowest_classes(version_fits, "icl"),
                "dip": version_fits.dip.iloc[0], "dip_p": version_fits.dip_p.iloc[0],
            }
            for truth_column, (truth, counted_column) in DETECTION_TRUTHS.items():
                from_fits[truth_column] = detection_rate(calibration, len(names), truth, counted_column, from_fits["units"])
            for column, value in from_fits.items():
                if value is None:
                    value = np.nan
                if not same_number(getattr(row, column), value, 1e-9):
                    problems.append(f"{label}: {column}")
            if row.two_eligible != flags[row.version][0] or row.three_eligible != flags[row.version][1]:
                problems.append(f"{label}: eligible classes")
            if str(row.eligible) != " ".join(str(classes) for classes in eligible):
                problems.append(f"{label}: eligible numbers of classes")
            reading_1, reading_2, failed = expected_readings(row, row.level, row.valley_limit, "pending")
            if [row.reading_1, row.reading_2, row.failed_condition] != [reading_1, reading_2, failed]:
                problems.append(f"{label}: readings")
            if row.version == "main":
                names_expected = ""
                if not np.isnan(row.claimed_classes):
                    fit_units = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
                    keys = list(unit_keys(fit_units))
                    points = scaled_points(features.loc[keys], names, model["scaling"])
                    claimed = model["fits"][analysis][fit]["numbers"][str(int(row.claimed_classes))]
                    probabilities, distances, log_density = mixture_probabilities(points, claimed)
                    width = features.trough_to_peak_ms[keys].to_numpy(dtype=float)
                    names_expected = extra_class_names(width, probabilities.argmax(axis=1) + 1)
                if row.extra_classes != names_expected:
                    problems.append(f"{label}: names of the extra classes")
        main = group.iloc[0]
        fragile_1 = False
        fragile_2 = False
        for other in group.iloc[1:].itertuples():
            if flags["main"][0] and flags[other.version][0] and other.reading_1 != main.reading_1:
                fragile_1 = True
            if flags["main"][1] and flags[other.version][1] and other.reading_2 != main.reading_2:
                fragile_2 = True
        if bool(main.fragile_reading_1) != fragile_1 or bool(main.fragile_reading_2) != fragile_2:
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


def resampled_interval(first, second):
    """A 95% interval of pair_share from 2,000 resamples of each group, drawn with this check's
    own random numbers. The share of each resample is counted from sorted values."""
    rng = np.random.default_rng(20261110)
    shares = []
    for resample in range(2000):
        one = rng.choice(first, size=len(first))
        other = np.sort(rng.choice(second, size=len(second)))
        below = np.searchsorted(other, one, side="left")  # values of the other group below each value
        at_or_below = np.searchsorted(other, one, side="right")
        shares.append((below.sum() + 0.5 * (at_or_below - below).sum()) / (len(one) * len(other)))
    return float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5))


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
    that get there, NaN if neither does."""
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


def footprints_of(keys, features, analyzers_by_session, stored):
    """The recounted footprint decay length of each listed unit. `stored` keeps what was read
    from each probe's files, so that each is read once."""
    lengths = []
    for key in keys:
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
        lengths.append(decay_length_recount(template, channels[row.unit_id], locations, int(row.channel)))
    return np.array(lengths)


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


def check_class_outside(sessions, analyzers_by_session):
    """The outside checks, recounted. In every version: the rows are those of the fits with two
    classes or more and of the variables that did not form the classes; no row is about a feature
    that did, and the rows about features carry no test; a stated direction is tested wherever
    its fit has two classes, and the three are Holm-adjusted again and their marks re-derived; the
    by-class table has one row per class. In the main version, from the unit tables and each
    unit's class: every row's units, medians, AUC (recounted pair by pair), interval (against a
    second set of resamples) and p-values, the comparison of the two fits' broadest classes, and
    every number of the by-class table, with the footprint recounted from the stored templates
    when the analyzers are given. Skipped if there is no table."""
    name = "outside checks"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_outside_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no outside checks for {round_name}")
        return True
    differences = pd.read_csv(path)
    for column in ["test", "direction", "met"]:
        differences[column] = differences[column].fillna("")  # an empty text reads back as NaN
    by_class = pd.read_csv(OUTPUT_DIR / f"class_outside_by_class_{round_name}.csv")
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{round_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    main_labels = {}  # (analysis, fit) -> (the fit's unit keys, each unit's class) in the main version
    for analysis, fit in expected_fits(fits, areas, STATEMENT_ANALYSES):
        group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
        main_labels[(analysis, fit)] = (list(unit_keys(group)), group["class"].to_numpy(), group.uncertain.to_numpy())

    tables = [firing, features, units]
    recounted = 0
    for analysis in STATEMENT_ANALYSES:
        unused = [feature for feature in RELIABLE_FEATURES if feature not in ANALYSIS_FEATURES[analysis]]
        for version in masks:
            rows = differences[(differences.analysis == analysis) & (differences.version == version)]
            classes_of = {}  # fit -> the number of classes chosen in this version, for the fits that were made
            for fit in areas:
                version_fits = fitted_rows(fits, analysis, fit, version)
                if len(version_fits) > 0:
                    classes_of[fit] = int(version_fits[version_fits.chosen.astype(bool)].classes.iloc[0])
            # which rows there must be
            expected_rows = []
            for fit, classes in classes_of.items():
                if classes >= 2:
                    for variable in ["rate_hz", "lvr"] + unused:
                        expected_rows.append((fit, variable))
            pair_name = f"{BROADEST_PAIR[0]} against {BROADEST_PAIR[1]}"
            if classes_of.get(BROADEST_PAIR[0], 0) >= 2 and classes_of.get(BROADEST_PAIR[1], 0) >= 2:
                expected_rows = expected_rows + [(pair_name, "rate_hz"), (pair_name, "lvr")]
            if sorted(zip(rows.fit, rows.variable)) != sorted(expected_rows):
                problems.append(f"{analysis} {version}: not the rows of the fits with two classes or more")
                continue
            # the stated directions, their Holm correction and their marks
            p_values = []
            stated_rows = []
            for fit, variable, direction in STATED_DIRECTIONS:
                found = rows[(rows.fit == fit) & (rows.variable == variable)]
                if len(found) == 1 and found.direction.iloc[0] == f"{direction} in the narrowest class":
                    p_values.append(float(found.p_one_sided.iloc[0]))
                    stated_rows.append(found.iloc[0])
                else:
                    if len(found) == 1:
                        problems.append(f"{analysis} {version} {fit} {variable}: the stated direction is not tested")
                    p_values.append(None)
                    stated_rows.append(None)
            if (rows.direction != "").sum() != len([p for p in p_values if p is not None]):
                problems.append(f"{analysis} {version}: a direction that was not stated")
            for row, adjusted in zip(stated_rows, holm_three(p_values)):
                if row is None:
                    continue
                mark = "not met"
                if adjusted <= 0.05:
                    mark = "met"
                if not same_number(row.p_holm, adjusted, 1e-12) or row.met != mark:
                    problems.append(f"{analysis} {version} {row.fit} {row.variable}: Holm correction or mark")
            for row in rows.itertuples():
                label = f"{analysis} {row.fit} {version} {row.variable}"
                if row.kind == "feature not used by the analysis":
                    if row.variable in ANALYSIS_FEATURES[analysis] or row.test != "" or not np.isnan(row.p):
                        problems.append(f"{label}: a feature that formed the classes, or a test on a feature")
                if not row.auc_low <= row.auc <= row.auc_high:
                    problems.append(f"{label}: the AUC is outside its interval")
                if version != "main":
                    continue
                # the main version, recounted from each unit's class
                recounted += 1
                if row.kind == "broadest classes, descriptive":
                    groups = []
                    for fit in BROADEST_PAIR:
                        keys, labels, uncertain = main_labels[(analysis, fit)]
                        groups.append(narrowest_and_broadest(values_of(row.variable, keys, tables), labels)[1])
                    first, second = groups
                else:
                    keys, labels, uncertain = main_labels[(analysis, row.fit)]
                    first, second = narrowest_and_broadest(values_of(row.variable, keys, tables), labels)
                if row.units_1 != len(first) or row.units_2 != len(second) or len(first) == 0 or len(second) == 0:
                    problems.append(f"{label}: units")
                    continue
                if not same_number(row.median_1, np.median(first), 1e-9) or not same_number(row.median_2, np.median(second), 1e-9):
                    problems.append(f"{label}: medians")
                if not same_number(row.auc, pair_share(first, second), CLASS_TOLERANCE):
                    problems.append(f"{label}: AUC")
                low, high = resampled_interval(first, second)
                if not (abs(row.auc_low - low) <= 0.05 and abs(row.auc_high - high) <= 0.05):
                    problems.append(f"{label}: interval of the AUC")
                if row.kind == "firing":
                    keys, labels, uncertain = main_labels[(analysis, row.fit)]
                    if labels.max() == 2:
                        p = stats.mannwhitneyu(first, second, alternative="two-sided").pvalue
                        test = "Mann-Whitney"
                    else:
                        values = values_of(row.variable, keys, tables)
                        groups = []
                        for k in range(1, labels.max() + 1):
                            groups.append(values[~np.isnan(values) & (labels == k)])
                        p = stats.kruskal(*groups).pvalue
                        test = "Kruskal-Wallis"
                    if row.test != test or not same_number(row.p, p, CLASS_TOLERANCE):
                        problems.append(f"{label}: test across the classes")
                if row.direction != "":
                    if row.direction.startswith("higher"):
                        one_sided = stats.mannwhitneyu(first, second, alternative="greater").pvalue
                    else:
                        one_sided = stats.mannwhitneyu(first, second, alternative="less").pvalue
                    if not same_number(row.p_one_sided, one_sided, CLASS_TOLERANCE):
                        problems.append(f"{label}: one-sided p")
            # the by-class table: one row per class of every fit that was made in this version
            for fit, classes in classes_of.items():
                profile = by_class[(by_class.analysis == analysis) & (by_class.fit == fit) & (by_class.version == version)]
                version_units = int(fitted_rows(fits, analysis, fit, version).units.iloc[0])
                if list(profile["class"]) != list(range(1, classes + 1)) or profile.units.sum() != version_units:
                    problems.append(f"{analysis} {fit} {version}: classes in the by-class table")
    found_profiles = set(zip(by_class.analysis, by_class.fit, by_class.version))
    for analysis, fit, version in sorted(found_profiles):
        if analysis not in STATEMENT_ANALYSES or len(fitted_rows(fits, analysis, fit, version)) == 0:
            problems.append(f"{analysis} {fit} {version}: in the by-class table without a fit")
    stored = {}
    footprints = 0
    for row in by_class[by_class.version == "main"].to_dict("records"):
        label = f"{row['analysis']} {row['fit']} class {row['class']}"
        if (row["analysis"], row["fit"]) not in main_labels:
            continue  # reported above
        keys, labels, uncertain = main_labels[(row["analysis"], row["fit"])]
        member_keys = [key for key, class_label in zip(keys, labels) if class_label == row["class"]]
        width = features.trough_to_peak_ms[member_keys].to_numpy(dtype=float)
        expected_values = {
            "units": len(member_keys), "uncertain_units": int(uncertain[labels == row["class"]].sum()),
            "bombcell_units": int(features.bombcell_non_somatic[member_keys].sum()),
        }
        for variable in ["rate_hz", "lvr", "snr", "amplitude_median", "num_spikes", "rp_contamination", "depth_um"]:
            values = values_of(variable, member_keys, tables)
            expected_values[f"median_{variable}"] = np.median(values[~np.isnan(values)])
        for variable in ["rate_hz", "lvr"]:
            rho, p = spearman(values_of(variable, member_keys, tables), width)
            expected_values[f"{variable}_trend_rho"] = rho
            expected_values[f"{variable}_trend_p"] = p
        if row["fit"] not in FOOTPRINT_FITS:
            expected_values.update({"footprint_units": np.nan, "median_footprint_um": np.nan, "axon_like_units": np.nan})
        elif analyzers_by_session is not None:
            footprints += 1
            lengths = footprints_of(member_keys, features, analyzers_by_session, stored)
            reach = lengths[~np.isnan(lengths)]
            expected_values["footprint_units"] = len(reach)
            expected_values["median_footprint_um"] = np.median(reach) if len(reach) > 0 else np.nan
            expected_values["axon_like_units"] = int((reach < AXON_LIKE_BELOW_UM).sum())
        for column, value in expected_values.items():
            if not same_number(row[column], value, 1e-6):
                problems.append(f"{label}: {column} in the by-class table")
        if sorted(row["by_session"].split("; ")) != counted(units.session[member_keys]):
            problems.append(f"{label}: sessions in the by-class table")
    detail = f"{recounted} main rows and {int((by_class.version == 'main').sum())} classes recounted; {footprints} classes' footprints recounted from the templates"
    return problems_result(name, problems, detail)


def check_class_versions(sessions):
    """The comparison of versions and the agreement between analyses. Every fitted version of
    every analysis and area has its row, with the units, eligible numbers of classes and chosen
    number of the fits table; the main version's shares are those of the unit table and it
    agrees with itself. Every pair of analyses fitted in an area has its row, with the adjusted
    Rand index of their main classes recounted from the unit table. Skipped if there is no
    table."""
    name = "versions and agreement"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_versions_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no statements for {round_name}")
        return True
    version_table = pd.read_csv(path)
    agreement = pd.read_csv(OUTPUT_DIR / f"class_agreement_{round_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{round_name}.csv")
    units, features, firing, masks = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    expected_rows = 0
    labels_of = {}  # (analysis, fit) -> {unit key: class} of the main version
    for analysis, fit in expected_fits(fits, areas, list(ANALYSIS_FEATURES)):
        group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
        labels_of[(analysis, fit)] = dict(zip(unit_keys(group), group["class"]))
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
            if len(row) != 1:
                problems.append(f"{analysis} {fit} {version}: no row")
                continue
            row = row.iloc[0]
            chosen = int(version_fits[version_fits.chosen.astype(bool)].classes.iloc[0])
            eligible = " ".join(str(int(classes)) for classes in version_fits.classes)
            if row.units != version_fits.units.iloc[0] or str(row.eligible) != eligible or row.classes != chosen:
                problems.append(f"{analysis} {fit} {version}: units, eligible or chosen numbers of classes")
            if version == "main":
                labels = group["class"].to_numpy()
                shares = [round(float(np.mean(labels == k)), 2) for k in range(1, chosen + 1)]
                written = [float(share) for share in str(row.shares).split("; ")]
                same_units = row.units_shared_with_main == len(group)
                if written != shares or not same_units or not same_number(row.rand_index_against_main, 1.0, 1e-12):
                    problems.append(f"{analysis} {fit} main: shares, or its agreement with itself")
    if len(version_table) != expected_rows:
        problems.append(f"{len(version_table)} version rows, expected {expected_rows}")
    expected_pairs = 0
    analyses = list(ANALYSIS_FEATURES)
    for fit in areas:
        for i in range(len(analyses)):
            for j in range(i + 1, len(analyses)):
                if (analyses[i], fit) not in labels_of or (analyses[j], fit) not in labels_of:
                    continue
                expected_pairs += 1
                first = labels_of[(analyses[i], fit)]
                second = labels_of[(analyses[j], fit)]
                shared = [key for key in first if key in second]
                row = agreement[
                    (agreement.fit == fit) & (agreement.analysis == analyses[i]) & (agreement.other_analysis == analyses[j])
                ]
                index = adjusted_rand_score([first[key] for key in shared], [second[key] for key in shared])
                if len(row) != 1 or row.units_shared.iloc[0] != len(shared) or not same_number(row.rand_index.iloc[0], index, 1e-9):
                    problems.append(f"{fit} {analyses[i]} and {analyses[j]}: agreement")
    if len(agreement) != expected_pairs:
        problems.append(f"{len(agreement)} agreement rows, expected {expected_pairs}")
    return problems_result(name, problems, f"{expected_rows} versions and {expected_pairs} pairs of analyses recounted")


def count_false_calls(rows, truth, level, valley_limit):
    """How many of a calibration cell's rows are false calls under a setting: for a truth with one
    class, "two classes" or "more than two classes"; for a truth with two classes, "more than two
    classes"."""
    false_calls = 0
    for row in rows.itertuples():
        reading_1, reading_2, failed = expected_readings(row, level, valley_limit, "")
        more = reading_2 == "more than two classes (candidate)"
        if truth in ONE_CLASS_TRUTHS and (reading_1 == "two classes" or more):
            false_calls += 1
        if truth in TWO_CLASS_TRUTHS and more:
            false_calls += 1
    return false_calls


def check_calibration():
    """The calibration, recounted from its rows: every row was made with the current rule code
    (the SHA-256 of mixture.py and class_rules.py); the summary table counts the rows the cells
    hold now; for each number of features with a setting adopted, every gating cell has its 300
    repeats and at most 21 false calls under that setting, as the summary table says, and some
    gating cell does not pass under each setting tried before it. Skipped if the calibration has
    not been summarised."""
    name = "calibration"
    path = OUTPUT_DIR / "class_calibration.csv"
    if not path.exists():
        print(f"SKIP  {name}: no calibration table")
        return True
    summary = pd.read_csv(path)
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
    adopted = summary[summary.adopted]
    for row in adopted.itertuples():
        rows = cells.get((row.truth, int(row.dimensions), int(row.units)))
        if rows is None or len(rows) != row.repeats_done:
            problems.append(f"{row.truth} {row.units} units, {row.dimensions} features: the summary is older than the cell's rows")
        if row.mixture_sha256 != mixture_code or row.class_rules_sha256 != rules_code:
            problems.append(f"{row.truth} {row.units} units, {row.dimensions} features: summarised with other rule code")
    recounted = 0
    for dimensions in sorted(adopted.dimensions.unique()):
        adopted_rows = adopted[adopted.dimensions == dimensions]
        setting = (float(adopted_rows.level.iloc[0]), float(adopted_rows.valley_limit.iloc[0]))
        for level, valley_limit in SETTINGS:
            not_passing = 0
            for units in GATING_SIZES[int(dimensions)]:
                for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
                    rows = cells.get((truth, int(dimensions), units))
                    if rows is None or len(rows) != GATING_REPEATS:
                        not_passing += 1
                        continue
                    false_calls = count_false_calls(rows, truth, level, valley_limit)
                    if false_calls > MAX_FALSE_CALLS:
                        not_passing += 1
                    if (level, valley_limit) == setting:
                        recounted += 1
                        listed = adopted_rows[(adopted_rows.truth == truth) & (adopted_rows.units == units)]
                        if len(listed) != 1 or listed.false_calls.iloc[0] != false_calls:
                            problems.append(f"{truth} {units} units, {dimensions} features: false calls differ from the table")
            if (level, valley_limit) == setting:
                if not_passing > 0:
                    problems.append(f"{dimensions} features: {not_passing} gating cells do not pass under the adopted setting")
                break
            if not_passing == 0:
                problems.append(f"{dimensions} features: the earlier setting ({level}, {valley_limit}) passes too")
    detail = (
        f"{len(cells)} cells made with the current rule code; a setting adopted for "
        f"{adopted.dimensions.nunique()} numbers of features; {recounted} gating cells recounted"
    )
    return problems_result(name, problems, detail)


def main(sessions):
    """Run the checks on each listed session's outputs and on the class tables fitted to those
    sessions together; exit with status 1 if any fails."""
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
    results.append(check_class_fits(sessions))
    results.append(check_class_units(sessions))
    results.append(check_class_model(sessions))
    results.append(check_class_statements(sessions))
    results.append(check_class_versions(sessions))
    results.append(check_class_outside(sessions, analyzers_by_session))
    results.append(check_calibration())
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(sessions_from_command_line())
