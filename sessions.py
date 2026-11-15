"""Facts about each recorded session that the code doesn't read from the data files."""

import sys

# One entry per session, named like its folder in the data directory, in the order in which the
# sessions were received: 2026-07-20 was recorded the day before 2026-07-21 and received after it.
# The first session of the pool is the one every later session's chain is compared with, and the
# last is the newest, tested on the frozen analysis of the others where one was frozen before it
# was opened (analysis_plan.md, Objective 1, rule 14). The order also fixes the order of the units
# in a pooled analysis, and with it the k-means starts, the threshold folds and the resamples, so a
# new session is added at the end. replication.py's test of a new session reads it too, for the
# sessions before that one. "probes" maps each probe folder to the areas analysed on it; the area
# names must match the probe's area-limits file. animal, insertion, track, sorter and curation
# describe the sessions; no step reads them. sorter and curation are recorded from the recording
# lab's statements (rule 14). A session whose processing chain differs from that of the first
# session of the pool (chain_check.py reports it) gets "different_chain": True and is then left
# out of the pool.
SESSIONS = {
    "2026-07-21": {
        "animal": "Mars",  # from the SpikeGLX folder name in the recording's provenance
        "insertion": "acute",  # the probes are inserted anew each session, so each session's neurons are new
        "track": "same trajectory each session",
        "sorter": "not yet given",
        "curation": "the recording lab's curation in Phy; the procedure is not yet described",
        "probes": {
            "PFC": ["PFC"],
            "HPC": ["CA3", "DG"],
        },
    },
    "2026-07-20": {
        "animal": "Mars",  # from the SpikeGLX folder name in the recording's provenance
        "insertion": "acute",
        "track": "same trajectory each session",
        "sorter": "not yet given",
        "curation": (
            "the same procedure as 2026-07-21: the lab's statement of 2026-11-13 on the PFC probe "
            "(\"It is likely\"), taken for both probes by the decision of 2026-11-14 (rule 14)"
        ),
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
    """Whether a session is marked as recorded or processed through another chain than the first
    session of the pool."""
    return SESSIONS[session].get("different_chain", False)


def pool_sessions():
    """The pool of Objective 1 (analysis_plan.md, rule 14): every session listed in SESSIONS that is
    not marked as a different chain, in the order listed."""
    pool = []
    for session in SESSIONS:
        if not is_different_chain(session):
            pool.append(session)
    return pool


def sessions_from_command_line():
    """The sessions named on the command line: one known session (whatever its mark), or the first
    and the last session of the pool, which stand for the whole pool. Stops the run, naming the
    pool, otherwise."""
    names = sys.argv[1:]
    pool = pool_sessions()
    if len(names) == 1 and names[0] in SESSIONS:
        return [names[0]]
    if len(names) == 2 and names == [pool[0], pool[-1]]:
        return pool
    raise SystemExit(
        f"Name one session, or the first and the last session of the pool. The pool: {', '.join(pool)}"
    )


def pool_from_command_line():
    """The whole pool, named on the command line by its first and its last session (by its only
    session when it holds one). Stops the run if the sessions named are not the whole pool."""
    sessions = sessions_from_command_line()
    pool = pool_sessions()
    if sessions != pool:
        raise SystemExit(f"Name the whole pool by its first and its last session. The pool: {', '.join(pool)}")
    return sessions


def dataset_name(sessions):
    """The name used in output file names: the session itself for one session, or
    pooled_<first>_to_<last> for several. Two lists with the same first and last session get the
    same name: the class scripts and freeze.py refuse a name already frozen in models/, and
    replication.load_frozen and freeze.py refuse a model saved with other sessions. Raises
    ValueError for an empty list."""
    if len(sessions) == 0:
        raise ValueError("no session to name")
    if len(sessions) == 1:
        return sessions[0]
    return f"pooled_{sessions[0]}_to_{sessions[-1]}"


def fold_name(pool, held_out):
    """The name of the fold of a pool that leaves one of its sessions out:
    <the pool's name>_without_<session>. Raises ValueError if the session is not in the pool."""
    if held_out not in pool:
        raise ValueError(f"{held_out} is not in the pool")
    return f"{dataset_name(pool)}_without_{held_out}"
