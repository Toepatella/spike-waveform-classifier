"""Checks on the outputs of every session listed in sessions.py: the tables are the same as the
reviewed copies, no later session is a different processing chain, and each unit's stored
contamination follows from its refractory pairs by the formula the README states. Each check
prints PASS, FAIL or SKIP with what it found. Tests of the code itself are in tests/."""

import sys

import numpy as np
import pandas as pd

from load_data import OUTPUT_DIR, PROJECT_DIR, load_analyzer
from sessions import SESSIONS

# Copies of the tables as they were when the analysis was reviewed (commit beaf8e9)
REVIEWED_DIR = PROJECT_DIR / "reference" / "reviewed_beaf8e9"
FORMULA_TOLERANCE = 1e-12
REFRACTORY_MS = 1.0  # rp_violations: spike pairs at most this far apart...
CENSOR_MS = 0.2  # ...and at least this far, closer spikes having been removed as duplicates


def print_result(name, passed, detail):
    """Print one check's result and return whether it passed."""
    if passed:
        word = "PASS"
    else:
        word = "FAIL"
    print(f"{word}  {name}: {detail}")
    return passed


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


def check_chain_tables(sessions):
    """Every later session has a chain table against the first session (chain_check.py), and no row
    of it makes the later session a different chain. Skipped for a single session, which has
    nothing to be compared with."""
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
        elif (pd.read_csv(path).blocking.astype(str) == "True").any():
            problems.append(f"{session}: a difference that makes it a different chain")
    if problems:
        return print_result(name, False, "; ".join(problems))
    return print_result(name, True, f"{len(sessions) - 1} later sessions compared with {first}")


def contamination_from_pairs(num_pairs, num_spikes, total_samples, fs):
    """The share of spikes from other neurons, c, that a unit's refractory pairs imply by the
    rp_contamination formula pairs = c (2 - c) N^2 (t_r - t_c) / (T - 2 N t_c), with N spikes, T
    samples in the recording, and t_r and t_c the refractory and censored periods in samples."""
    t_r = round(REFRACTORY_MS * fs / 1000)
    t_c = round(CENSOR_MS * fs / 1000)
    pairs_if_all_stray = num_spikes**2 * (t_r - t_c) / (total_samples - 2 * num_spikes * t_c)
    ratio = num_pairs / pairs_if_all_stray
    if ratio >= 1:
        return 1.0
    return 1 - np.sqrt(1 - ratio)  # c (2 - c) = ratio, solved for c


def check_contamination_formula(session):
    """The stored rp_contamination of every unit, which the good-cell rule cuts, follows from its
    refractory pairs (rp_violations), its spikes and the recording's length by the formula with the
    1 ms refractory and 0.2 ms censored periods that the README states."""
    name = f"contamination formula, {session}"
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    analyzers = {}
    for probe in SESSIONS[session]["probes"]:
        analyzers[probe] = load_analyzer(session, probe)
    largest = 0.0  # np.maximum carries a NaN through, so a missing value makes the check fail
    for unit in units.itertuples():
        analyzer = analyzers[unit.probe]
        estimate = contamination_from_pairs(
            unit.rp_violations, unit.num_spikes, analyzer.get_total_samples(), analyzer.sampling_frequency
        )
        largest = np.maximum(largest, abs(estimate - unit.rp_contamination))
    detail = f"{len(units)} units; largest difference from rp_contamination {largest:.1e}"
    return print_result(name, largest <= FORMULA_TOLERANCE, detail)


def main():
    """Run the checks on the outputs of every session listed in sessions.py. Exit with status 1 if
    any fails."""
    sessions = list(SESSIONS)
    results = [check_reviewed_tables(), check_chain_tables(sessions)]
    for session in sessions:
        results.append(check_contamination_formula(session))
    failed = results.count(False)
    print(f"{len(results) - failed} of {len(results)} checks passed or were skipped")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
