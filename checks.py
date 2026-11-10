"""Checks on the outputs: a regression against reference copies of the tables, and independent
recounts of the tables the pipeline and the class scripts write. Each check prints PASS, FAIL or
SKIP with what it found. Tests of the measurement code itself are in tests/.

`checks.py <session>` checks one session; `checks.py <first> <last>` checks every session of a
run and the class tables fitted to them together."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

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


def load_round(sessions):
    """The unit tables and the feature tables of the listed sessions, one under the other with
    matching rows, the reporting versions' masks, and each unit's key (session, probe and unit ID
    as one text)."""
    unit_tables = []
    feature_tables = []
    for session in sessions:
        unit_tables.append(pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv"))
        feature_tables.append(pd.read_csv(OUTPUT_DIR / f"features_{session}.csv"))
    units = pd.concat(unit_tables, ignore_index=True)
    features = pd.concat(feature_tables, ignore_index=True)
    return units, features, version_masks(units, features), unit_keys(units)


def unit_keys(table):
    """Each row's session, probe and unit ID as one text."""
    return table.session.astype(str) + " " + table.probe.astype(str) + " " + table.unit_id.astype(str)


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


def check_class_fits(sessions):
    """The table of class fits, recounted: each version's units; which numbers of classes are
    eligible (3 units per free parameter, decided on the main version except in the strict and
    SNR-only versions); each BIC from its log-likelihood; and the number chosen (the lowest BIC
    among the fits whose smallest class has 5 units or more). Skipped if there is no table."""
    name = "class fits"
    path = OUTPUT_DIR / f"class_fits_{dataset_name(sessions)}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {dataset_name(sessions)}")
        return True
    fits = pd.read_csv(path)
    units, features, masks, keys = load_round(sessions)
    areas = analysed_areas(sessions)
    problems = []
    checked = 0
    for (analysis, fit), group in fits.groupby(["analysis", "fit"], sort=False):
        names = ANALYSIS_FEATURES[analysis]
        measured = ~np.isnan(log_points(features, names)).any(axis=1)
        in_fit = fit_members(units, fit, areas)
        counts = {}
        for version, members in masks.items():
            counts[version] = int((members & in_fit & measured).sum())
        main_eligible = eligible_counts(counts["main"], len(names))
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
            if list(rows.status) != ["fitted"] * len(eligible) or list(rows.classes) != eligible:
                problems.append(f"{label}: numbers of classes fitted")
                continue
            best = None
            for row in rows.itertuples():
                parameters = free_parameters(int(row.classes), len(names))
                bic = -2 * row.log_likelihood + parameters * np.log(row.units)
                if row.parameters != parameters or not abs(bic - row.bic) <= CLASS_TOLERANCE:
                    problems.append(f"{label}: BIC with {int(row.classes)} classes")
                if row.smallest_class >= MIN_CLASS_UNITS and (best is None or row.bic < best.bic):
                    best = row
            chosen = rows[rows.chosen.astype(bool)]
            if best is None or len(chosen) != 1 or int(chosen.classes.iloc[0]) != int(best.classes):
                problems.append(f"{label}: number of classes chosen")
    return problems_result(name, problems, f"{checked} versions of {fits.groupby(['analysis', 'fit']).ngroups} fits recounted")


def check_class_units(sessions):
    """Each main unit's class in each fit: the units are the fit's main units that have every
    feature; the class is the most probable one; the probabilities sum to 1; a unit is uncertain
    below 0.9; the classes are in order of mean trough-to-peak; and the class summary counts the
    same units. Skipped if there is no table."""
    name = "class of each unit"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_units_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {round_name}")
        return True
    class_units = pd.read_csv(path)
    summary = pd.read_csv(OUTPUT_DIR / f"class_summary_{round_name}.csv")
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    fits = fits[(fits.version == "main") & (fits.status == "fitted")]
    units, features, masks, keys = load_round(sessions)
    areas = analysed_areas(sessions)
    width_by_key = dict(zip(keys, features.trough_to_peak_ms))
    problems = []
    for (analysis, fit), group in class_units.groupby(["analysis", "fit"], sort=False):
        label = f"{analysis} {fit}"
        measured = ~np.isnan(log_points(features, ANALYSIS_FEATURES[analysis])).any(axis=1)
        expected = sorted(keys[masks["main"] & fit_members(units, fit, areas) & measured])
        found = list(unit_keys(group))
        if sorted(found) != expected:
            problems.append(f"{label}: not the fit's main units")
            continue
        chosen = fits[(fits.analysis == analysis) & (fits.fit == fit) & fits.chosen.astype(bool)]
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
        if (group.uncertain.to_numpy() != (probabilities.max(axis=1) < UNCERTAIN_BELOW)).any():
            problems.append(f"{label}: uncertain marks")
        width = np.array([width_by_key[key] for key in found])
        previous_mean = -np.inf
        for k in range(1, classes + 1):
            members = labels == k
            counted = summary[(summary.analysis == analysis) & (summary.fit == fit) & (summary["class"] == k)]
            if len(counted) != 1 or int(counted.units.iloc[0]) != int(members.sum()):
                problems.append(f"{label}: class {k} in the summary")
            if members.sum() > 0:
                if not width[members].mean() > previous_mean:
                    problems.append(f"{label}: classes not in order of trough-to-peak")
                previous_mean = width[members].mean()
    groups = class_units.groupby(["analysis", "fit"]).ngroups
    return problems_result(name, problems, f"{len(class_units)} rows of {groups} fits recounted")


def mixture_probabilities(points, numbers):
    """Each point's probability of each class of a saved mixture, and its distance to each class
    in units of the class's own spread. Written from the formulas, separately from mixture.py."""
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
    shares = np.exp(log_terms - log_terms.max(axis=1, keepdims=True))
    return shares / shares.sum(axis=1, keepdims=True), np.column_stack(distances)


def check_class_model(sessions):
    """The saved model reproduces the class tables: its scaling is the mean and SD of each
    feature's log10 over the reference session's main units; its mixtures give each unit's
    probabilities, class, distances and unmatched mark; and a frozen copy in models/, if there is
    one, has its SHA-256 written in analysis_plan.md and the same content. Skipped if there is no
    model file."""
    name = "class model"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_model_{round_name}.json"
    if not path.exists():
        print(f"SKIP  {name}: no class tables for {round_name}")
        return True
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    class_units = pd.read_csv(OUTPUT_DIR / f"class_units_{round_name}.csv")
    units, features, masks, keys = load_round(sessions)
    areas = analysed_areas(sessions)
    position_by_key = {}
    for position, key in enumerate(keys):
        position_by_key[key] = position
    problems = []
    reference = masks["main"] & units.area.isin(areas) & (units.session == REFERENCE_SESSION)
    reference_logs = log_points(features[reference], ANALYSIS_FEATURES["nine_feature"])
    for place, feature in enumerate(ANALYSIS_FEATURES["nine_feature"]):
        saved = model["scaling"][feature]
        mean_difference = abs(saved["mean"] - np.nanmean(reference_logs[:, place]))
        sd_difference = abs(saved["sd"] - np.nanstd(reference_logs[:, place]))
        if not (mean_difference <= 1e-12 and sd_difference <= 1e-12):
            problems.append(f"scaling of {feature}")
    checked = 0
    for analysis, saved_fits in model["fits"].items():
        names = ANALYSIS_FEATURES[analysis]
        points_all = log_points(features, names)
        for place, feature in enumerate(names):
            points_all[:, place] = (points_all[:, place] - model["scaling"][feature]["mean"]) / model["scaling"][feature]["sd"]
        for fit, saved in saved_fits.items():
            checked += 1
            label = f"{analysis} {fit}"
            group = class_units[(class_units.analysis == analysis) & (class_units.fit == fit)]
            if saved["features"] != names or saved["units"] != len(group):
                problems.append(f"{label}: features or units")
                continue
            positions = [position_by_key[key] for key in unit_keys(group)]
            classes = saved["chosen"]
            probabilities, distances = mixture_probabilities(points_all[positions], saved["numbers"][str(classes)])
            saved_probabilities = group[[f"probability_{k}" for k in range(1, classes + 1)]].to_numpy()
            saved_distances = group[[f"distance_{k}" for k in range(1, classes + 1)]].to_numpy()
            if not np.allclose(probabilities, saved_probabilities, rtol=0, atol=CLASS_TOLERANCE):
                problems.append(f"{label}: probabilities")
            if not np.allclose(distances, saved_distances, rtol=0, atol=CLASS_TOLERANCE):
                problems.append(f"{label}: distances")
            if (group["class"].to_numpy() != probabilities.argmax(axis=1) + 1).any():
                problems.append(f"{label}: classes")
            threshold = saved["unmatched"]["threshold"]
            if threshold is None:
                unmatched = np.zeros(len(group), dtype=bool)
            else:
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


def check_class_statements(sessions):
    """Every statement follows from its row by rule 10 under the row's setting; its number of
    classes by BIC is the one chosen in the fits table; the setting is the one the calibration
    adopted; and the fragile marks follow from the three versions' readings. Skipped if there is
    no statements table."""
    name = "class statements"
    round_name = dataset_name(sessions)
    path = OUTPUT_DIR / f"class_statements_{round_name}.csv"
    if not path.exists():
        print(f"SKIP  {name}: no statements for {round_name}")
        return True
    statements = pd.read_csv(path)
    statements["failed_condition"] = statements.failed_condition.fillna("")  # an empty text reads back as NaN
    fits = pd.read_csv(OUTPUT_DIR / f"class_fits_{round_name}.csv")
    fits = fits[fits.status == "fitted"]
    calibration = pd.read_csv(OUTPUT_DIR / "class_calibration.csv")
    calibration = calibration[calibration.adopted]
    problems = []
    for row in statements.itertuples():
        label = f"{row.analysis} {row.fit} {row.version}"
        reading_1, reading_2, failed = expected_readings(row, row.level, row.valley_limit, "pending")
        if [row.reading_1, row.reading_2, row.failed_condition] != [reading_1, reading_2, failed]:
            problems.append(f"{label}: readings")
        adopted = calibration[calibration.dimensions == len(ANALYSIS_FEATURES[row.analysis])]
        if len(adopted) == 0 or adopted.level.iloc[0] != row.level or adopted.valley_limit.iloc[0] != row.valley_limit:
            problems.append(f"{label}: not the adopted setting")
        chosen = fits[
            (fits.analysis == row.analysis) & (fits.fit == row.fit) & (fits.version == row.version)
            & fits.chosen.astype(bool)
        ]
        if row.two_eligible == True and (len(chosen) != 1 or chosen.classes.iloc[0] != row.bic_classes):  # noqa: E712
            problems.append(f"{label}: classes by BIC differ from the fits table")
    for (analysis, fit), group in statements.groupby(["analysis", "fit"], sort=False):
        main = group[group.version == "main"].iloc[0]
        fragile_1 = False
        fragile_2 = False
        for other in group[group.version != "main"].itertuples():
            if other.reading_1 == "not testable":
                continue
            if other.reading_1 != main.reading_1:
                fragile_1 = True
            if "not testable" not in [other.reading_2, main.reading_2] and other.reading_2 != main.reading_2:
                fragile_2 = True
        if bool(main.fragile_reading_1) != fragile_1 or bool(main.fragile_reading_2) != fragile_2:
            problems.append(f"{analysis} {fit}: fragile marks")
    return problems_result(name, problems, f"{len(statements)} statements re-derived from their rows")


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


def check_class_outside(sessions):
    """The outside checks, recounted. No row is about a feature that formed its analysis's
    classes, and the rows about features carry no test. In the main version, each AUC is recounted
    pair by pair from the unit tables and the classes, with its units and, for rate and LvR, the p
    across the classes. In every version the three stated directions are Holm-adjusted again from
    their one-sided p-values and their marks re-derived. Each class's units and median rate in the
    by-class table are recounted for the main version. Skipped if there is no table."""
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
    units, features, masks, keys = load_round(sessions)
    firing_tables = []
    for session in sessions:
        firing_tables.append(pd.read_csv(OUTPUT_DIR / f"firing_{session}.csv"))
    firing = pd.concat(firing_tables, ignore_index=True)
    values_by_key = {}  # variable -> {unit key: value}
    for variable in ["rate_hz", "lvr"]:
        values_by_key[variable] = dict(zip(keys, firing[variable]))
    for variable in ANALYSIS_FEATURES["nine_feature"] + ["pre_peak_ratio", "pre_peak_width_ms"]:
        values_by_key[variable] = dict(zip(keys, features[variable]))
    problems = []
    recounted = 0
    for row in differences.itertuples():
        label = f"{row.analysis} {row.fit} {row.version} {row.variable}"
        if row.kind == "feature not used by the analysis":
            if row.variable in ANALYSIS_FEATURES[row.analysis] or row.test != "" or not np.isnan(row.p):
                problems.append(f"{label}: a feature that formed the classes, or a test on a feature")
        if row.version != "main" or row.kind == "broadest classes, descriptive":
            continue
        group = class_units[(class_units.analysis == row.analysis) & (class_units.fit == row.fit)]
        values = np.array([values_by_key[row.variable][key] for key in unit_keys(group)], dtype=float)
        labels = group["class"].to_numpy()
        measured = ~np.isnan(values)
        narrowest = values[measured & (labels == 1)]
        broadest = values[measured & (labels == labels.max())]
        recounted += 1
        if row.units_1 != len(narrowest) or row.units_2 != len(broadest):
            problems.append(f"{label}: units")
            continue
        if not abs(row.auc - pair_share(narrowest, broadest)) <= CLASS_TOLERANCE:
            problems.append(f"{label}: AUC")
        if row.kind == "firing":
            if labels.max() == 2:
                p = stats.mannwhitneyu(narrowest, broadest, alternative="two-sided").pvalue
            else:
                groups = []
                for k in range(1, labels.max() + 1):
                    groups.append(values[measured & (labels == k)])
                p = stats.kruskal(*groups).pvalue
            if not abs(row.p - p) <= CLASS_TOLERANCE:
                problems.append(f"{label}: p across the classes")
        if row.direction != "":
            if row.direction.startswith("higher"):
                one_sided = stats.mannwhitneyu(narrowest, broadest, alternative="greater").pvalue
            else:
                one_sided = stats.mannwhitneyu(narrowest, broadest, alternative="less").pvalue
            if not abs(row.p_one_sided - one_sided) <= CLASS_TOLERANCE:
                problems.append(f"{label}: one-sided p")
    for (analysis, version), group in differences.groupby(["analysis", "version"], sort=False):
        stated = group[group.direction != ""]
        p_values = []
        found_rows = []
        for fit, variable, direction in STATED_DIRECTIONS:
            found = stated[(stated.fit == fit) & (stated.variable == variable)]
            if len(found) == 1 and found.direction.iloc[0] == f"{direction} in the narrowest class":
                p_values.append(float(found.p_one_sided.iloc[0]))
                found_rows.append(found.iloc[0])
            else:
                p_values.append(None)
                found_rows.append(None)
        if len(stated) != len([p for p in p_values if p is not None]):
            problems.append(f"{analysis} {version}: a direction that was not stated")
        for row, adjusted in zip(found_rows, holm_three(p_values)):
            if row is None:
                continue
            mark = "not met"
            if adjusted <= 0.05:
                mark = "met"
            if not abs(row.p_holm - adjusted) <= 1e-12 or row.met != mark:
                problems.append(f"{analysis} {version} {row.fit} {row.variable}: Holm correction or mark")
    rate_by_key = values_by_key["rate_hz"]
    for row in by_class[by_class.version == "main"].to_dict("records"):
        group = class_units[
            (class_units.analysis == row["analysis"]) & (class_units.fit == row["fit"])
            & (class_units["class"] == row["class"])
        ]
        rates = [rate_by_key[key] for key in unit_keys(group)]
        if row["units"] != len(group) or not abs(row["median_rate_hz"] - np.median(rates)) <= CLASS_TOLERANCE:
            problems.append(f"{row['analysis']} {row['fit']} class {row['class']}: units or median rate")
    return problems_result(name, problems, f"{recounted} main rows recounted; {len(differences)} rows read")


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
    (the SHA-256 of mixture.py and class_rules.py); for each number of features with a setting
    adopted, every gating cell has its 300 repeats and at most 21 false calls under that setting,
    as the summary table says, and some gating cell does not pass under each setting tried before
    it. Skipped if the calibration has not been summarised."""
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
        cells[(rows.truth.iloc[0], int(rows.dimensions.iloc[0]), int(rows.units.iloc[0]))] = rows
    adopted = summary[summary.adopted]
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
    return problems_result(name, problems, f"{len(cells)} cells made with the current rule code; {recounted} gating cells recounted")


def main(sessions):
    """Run the checks on each listed session's outputs and on the class tables fitted to those
    sessions together; exit with status 1 if any fails."""
    results = []
    for session in sessions:
        analyzers = load_analyzers(session)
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
    results.append(check_class_outside(sessions))
    results.append(check_calibration())
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(sessions_from_command_line())
