"""Facts about each recorded session that the code doesn't read from the data files."""

import sys

# One entry per session, named like its folder in the data directory, in the order in which the
# sessions were received: 2026-07-20 was recorded the day before 2026-07-21 and received after it.
# The order fixes the order of the units in the class fits, and with it the k-means starts, so a new
# session is added at the end. The first session is the one every later session's processing chain
# is compared with. "probes" maps each probe folder to the areas analysed on it; the area names must
# match the probe's area-limits file. animal, insertion, track, sorter and curation describe the
# sessions; no step reads them. sorter and curation are recorded from the recording lab's statements.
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
            "(\"It is likely\"), taken for both probes by the decision of 2026-11-14"
        ),
        "probes": {
            "PFC": ["PFC"],
            "HPC": ["CA3", "DG"],
        },
    },
}


def session_from_command_line():
    """The session named as the only command-line argument. Stops the run, listing the known
    sessions, unless exactly one known session is named."""
    # sys.argv[0] is the script's own name, so one argument makes 2
    if len(sys.argv) != 2 or sys.argv[1] not in SESSIONS:
        known = ", ".join(sorted(SESSIONS))
        raise SystemExit(f"Name one known session. Known sessions: {known}")
    return sys.argv[1]
