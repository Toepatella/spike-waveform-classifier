"""Facts about each recorded session that the code doesn't read from the data files."""

import sys

# One entry per session, named like its folder in the data directory, in the order in which the
# sessions entered the analysis: each session is tested against the round frozen from the sessions
# listed before it (replication.py). 2026-07-20 was recorded the day before 2026-07-21 and entered
# after it. "probes" maps each probe folder to the areas analysed on it; the area names must match
# the probe's area-limits file. animal, insertion and track describe how sessions relate; no step
# reads them. A session whose processing chain differs from the reference session's
# (replication.py reports it) gets "different_chain": True and is then left out of every round of
# the class analysis.
SESSIONS = {
    "2026-07-21": {
        "animal": "Mars",  # from the SpikeGLX folder name in the recording's provenance
        "insertion": "acute",  # the probes are inserted anew each session, so each session's neurons are new
        "track": "same trajectory each session",
        "probes": {
            "PFC": ["PFC"],
            "HPC": ["CA3", "DG"],
        },
    },
    "2026-07-20": {
        "animal": "Mars",  # from the SpikeGLX folder name in the recording's provenance
        "insertion": "acute",
        "track": "same trajectory each session",
        "probes": {
            "PFC": ["PFC"],
            "HPC": ["CA3", "DG"],
        },
    },
}

# The session whose main units give the scaling constants of the class fits. It stays the same when
# sessions are added, so that saved class models remain comparable between rounds.
REFERENCE_SESSION = "2026-07-21"


def session_from_command_line():
    """The session named as the only command-line argument. Stops the run, listing the known
    sessions, unless exactly one known session is named."""
    # sys.argv[0] is the script's own name, so one argument makes 2
    if len(sys.argv) != 2 or sys.argv[1] not in SESSIONS:
        known = ", ".join(sorted(SESSIONS))
        raise SystemExit(f"Name one known session. Known sessions: {known}")
    return sys.argv[1]


def is_different_chain(session):
    """Whether a session is marked as recorded or processed through another chain than the
    reference session."""
    return SESSIONS[session].get("different_chain", False)


def sessions_between(first, last):
    """The sessions of a run: every session listed in SESSIONS from first to last, both included,
    in the order listed, without those marked as a different chain. A single session (first and
    last the same) is returned whatever its mark. Raises ValueError if either is unknown, if last
    comes before first, or if the first or last of several is marked as a different chain."""
    known = list(SESSIONS)
    if first not in known or last not in known:
        raise ValueError(f"unknown session; known sessions: {', '.join(known)}")
    start = known.index(first)
    stop = known.index(last)
    if stop < start:
        raise ValueError(f"{last} is listed before {first}")
    if first == last:
        return [first]
    for session in [first, last]:
        if is_different_chain(session):
            raise ValueError(f"{session} is marked as a different chain: it is not part of a run")
    return [session for session in known[start:stop + 1] if not is_different_chain(session)]


def sessions_from_command_line():
    """The sessions named on the command line: one session, or the first and the last of a run,
    which stands for every session listed between them. Stops the run, listing the known sessions,
    unless one or two known sessions are named in the order listed."""
    names = sys.argv[1:]
    try:
        if len(names) == 1:
            return sessions_between(names[0], names[0])
        if len(names) == 2:
            return sessions_between(names[0], names[1])
    except ValueError as error:
        raise SystemExit(f"{error}")
    known = ", ".join(SESSIONS)
    raise SystemExit(f"Name one session, or the first and last of a run. Known sessions: {known}")


def dataset_name(sessions):
    """The name used in output file names: the session itself, or first_to_last for several."""
    if len(sessions) == 1:
        return sessions[0]
    return f"{sessions[0]}_to_{sessions[-1]}"
