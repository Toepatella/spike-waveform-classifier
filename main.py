"""Run every step, in order, for every session listed in sessions.py."""

import chain_check
import class_outside
import classes
import features
import firing
import good_cells
import held_out
import plot_waveforms
import provenance
import reliability
import report
import results
from sessions import SESSIONS


def run_session(session):
    """Run every step of one session, in order."""
    print(f"--- {session}: processing steps recorded ---")
    provenance.main(session)
    print(f"--- {session}: picking good cells ---")
    good_cells.main(session)
    print(f"--- {session}: plotting waveforms ---")
    plot_waveforms.main(session)
    print(f"--- {session}: waveform features ---")
    features.main(session)
    print(f"--- {session}: firing rate and LvR ---")
    firing.main(session)
    print(f"--- {session}: narrow shares ---")
    report.main(session)
    print(f"--- {session}: feature reliability ---")
    reliability.main(session)


def main():
    """Run every listed session, then the analysis of the sessions together."""
    sessions = list(SESSIONS)
    for session in sessions:
        run_session(session)
    print("--- Processing chains compared ---")
    chain_check.main(sessions)
    print("--- Classes ---")
    classes.main(sessions)
    print("--- Differences between classes ---")
    class_outside.main(sessions)
    print("--- Each session left out ---")
    held_out.main(sessions)
    print("--- Results ---")
    results.main(sessions)
    print("--- Done. Results are in outputs/ ---")


if __name__ == "__main__":
    main()
