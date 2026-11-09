"""Checks on a session's outputs: a regression against a reference unit table, and independent
recounts of the tables the pipeline writes. Each check prints PASS, FAIL or SKIP with what it
found. Tests of the measurement code itself are in tests/."""

import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

from good_cells import contamination_from_pairs
from load_data import OUTPUT_DIR, PROJECT_DIR, chain_steps, load_analyzer, load_broadband_provenance
from sessions import SESSIONS, session_from_command_line

# Copies of the unit table and metric histograms made with commit 0cb6002, before the session
# input, the new columns and Task 2 were added
REFERENCE_DIR = PROJECT_DIR / "reference" / "0cb6002"
FORMULA_TOLERANCE = 1e-12
BOUND_TOLERANCE = 1e-9

# The rules' numbers as the README states them, written out here rather than imported, so that a
# change to them in the code under test makes a check fail
NARROW_CUT_MS = 0.40
LIKELY_CONTAMINATED_CUT = 0.20
LVR_R_MS = 5.0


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


def check_report(session):
    """Every row of the narrow-share report, recomputed from the unit and feature tables (whose
    rows match, as the feature-table check confirms)."""
    name = "narrow-share report"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    features = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    shares = pd.read_csv(OUTPUT_DIR / f"narrow_shares_{session}.csv")
    in_main = units.main_analysis
    masks = {
        "main": in_main,
        "strict check": units.main_analysis_strict,
        "SNR-only check": units.main_analysis_snr_only,
        "main without likely contaminated": in_main & (units.rp_contamination_lower <= LIKELY_CONTAMINATED_CUT),
        "main without near white matter": in_main & ~units.near_wm_limit,
        "main without Bombcell non-somatic": in_main & ~features.bombcell_non_somatic,
    }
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


def main(session):
    """Run the checks on one session's outputs; exit with status 1 if any fails."""
    analyzers = load_analyzers(session)
    results = [
        check_regression(session),
        check_lower_bound(session, analyzers),
        check_features_table(session, analyzers),
        check_firing(session, analyzers),
        check_report(session),
    ]
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(session_from_command_line())
