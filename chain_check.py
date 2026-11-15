"""The processing chain of every later session of the pool compared with that of the first session
of the pool (analysis_plan.md, Objective 1, rule 14). One table per later session,
outputs/class_chain_<later session>_against_<first session>.csv, with one row per probe and fact
that differs and whether that difference makes the later session a different chain. classes.py
stops before fitting anything if a session it is given, other than the first session of the
pool, has no such table or one with such a row; replication.py stops in the same way before it
tests a new session, for that session and the sessions of the pool before it.

`chain_check.py <first> <last>`: the first and the last session of the pool."""

import numpy as np
import pandas as pd

from load_data import OUTPUT_DIR, load_analyzer, load_metrics, load_processing_chain
from sessions import SESSIONS, pool_from_command_line

RATE_TOLERANCE_HZ = 1.0  # two sampling rates are the same within this (each probe's clock is calibrated)
# Processing steps and stored settings in which any difference from the first session makes a later
# session a different chain
BLOCKING_STEPS = ["HighpassFilterRecording", "CommonReferenceRecording"]
RECORDED_ONLY = ["saved results", "gain (uV per bit)", "probe", "artifact events"]  # never a different chain
STORED_SETTINGS = {
    "random_spikes": ["max_spikes_per_unit", "method"],
    "waveforms": ["ms_before", "ms_after"],
    "templates": ["ms_before", "ms_after"],
}
# What the probe's own settings say of its built-in high-pass filter and of its reference, site by
# site: fact -> the name the settings are stored under
PROBE_SETTINGS = {"probe's built-in high-pass filter": "ap_hp_filters", "probe's reference": "references"}
# "reference" holds the first session's value of a fact and "new" the later session's
CHAIN_COLUMNS = ["probe", "fact", "reference", "new", "blocking"]


def sorting_properties(property_keys, metric_columns):
    """The properties saved with a sorting that are compared between sessions (rule 14), in
    alphabetical order: those not named like a column of the session's metrics table. A property
    named like a metric column holds that metric's values as saved with the sorting at its
    curation, which may carry more or fewer of them (their values need not equal the table's);
    the analysis reads the metrics from the table, whose columns are compared in their own
    right."""
    kept = []
    for name in sorted(property_keys):
        if name not in metric_columns:
            kept.append(name)
    return kept


def chain_facts(session, probe):
    """What is compared between sessions for one probe, as {fact: value}: the sampling rate, the
    list of processing steps, the settings of the high-pass filter and of the reference, the
    probe's own built-in filter and reference, how the spikes of the stored waveforms and
    templates were drawn (the cap per unit and the method) and the window they were cut over, what
    the sorted files hold (the kind of sorting, its properties other than those named like a column
    of the session's metrics table, and the metrics table's columns), and four facts that are
    recorded only: the saved results, the gain, the probe and the number of artifact events."""
    analyzer = load_analyzer(session, probe)
    steps = load_processing_chain(session, probe, analyzer)
    facts = {"sampling rate (Hz)": float(analyzer.sampling_frequency)}
    facts["processing steps"] = " > ".join(name for name, settings in steps)
    for name, settings in steps:
        if name in BLOCKING_STEPS:
            for key, value in settings.items():
                facts[f"{name} {key}"] = str(value)
        if name == "RemoveArtifactsRecording":
            facts["artifact events"] = str(len(settings["list_triggers"][0]))
    for result, keys in STORED_SETTINGS.items():
        settings = analyzer.get_extension(result).params
        for key in keys:
            facts[f"{result} {key}"] = str(settings[key])
    metric_columns = sorted(load_metrics(session, probe).columns)
    facts["kind of sorting"] = type(analyzer.sorting).__name__
    facts["sorting properties"] = ", ".join(sorting_properties(analyzer.sorting.get_property_keys(), metric_columns))
    facts["saved results"] = ", ".join(sorted(analyzer.get_saved_extension_names()))
    facts["metric columns"] = ", ".join(metric_columns)
    gains = np.unique(np.round(analyzer.recording.get_channel_gains(), 4))
    facts["gain (uV per bit)"] = ", ".join(str(gain) for gain in gains)
    probe_notes = analyzer.get_probe().annotations
    facts["probe"] = f"{probe_notes.get('model_name', 'unknown')}, serial {probe_notes.get('serial_number', 'unknown')}"
    site_settings = analyzer.get_probe().contact_annotations
    for fact, stored_name in PROBE_SETTINGS.items():
        if stored_name in site_settings:
            values = np.unique(site_settings[stored_name])  # one value if every site is set alike
            facts[fact] = ", ".join(str(value) for value in values)
    return facts


def filter_and_reference_steps(steps):
    """The steps of a processing chain, written as "a > b > c", that filter or re-reference the
    signal."""
    kept = []
    for name in steps.split(" > "):
        if "Filter" in name or "Reference" in name:
            kept.append(name)
    return kept


def is_blocking(fact, reference_value, new_value):
    """Whether a difference in one fact makes the later session a different chain.
    `reference_value` is the first session's value and `new_value` the later session's."""
    if fact == "sampling rate (Hz)":
        return abs(new_value - reference_value) > RATE_TOLERANCE_HZ
    if fact == "processing steps":
        # a filtering or re-referencing step that only one session has; other steps are recorded only
        return filter_and_reference_steps(reference_value) != filter_and_reference_steps(new_value)
    if fact in RECORDED_ONLY:
        return False
    if fact in ["sorting properties", "metric columns"]:
        for item in reference_value.split(", "):
            if item not in new_value.split(", "):
                return True  # something the first session has is missing
        return False
    return reference_value != new_value


def chain_differences(new_session, reference_session):
    """One row per fact that differs between a later session of the pool (`new_session`) and the
    first session of the pool (`reference_session`), probe by probe, with whether it makes the
    later session a different chain. A fact that only one session has counts as a difference. A
    probe that the later session lacks is recorded only: it adds no units. A probe that only the
    later session has cannot be compared, so it is a different chain."""
    rows = []
    for probe in SESSIONS[new_session]["probes"]:
        if probe not in SESSIONS[reference_session]["probes"]:
            rows.append({"probe": probe, "fact": "probe recorded", "reference": "no", "new": "yes", "blocking": True})
    for probe in SESSIONS[reference_session]["probes"]:
        if probe not in SESSIONS[new_session]["probes"]:
            rows.append({"probe": probe, "fact": "probe recorded", "reference": "yes", "new": "no", "blocking": False})
            continue
        reference_facts = chain_facts(reference_session, probe)
        new_facts = chain_facts(new_session, probe)
        for fact in list(reference_facts) + [fact for fact in new_facts if fact not in reference_facts]:
            if fact not in reference_facts or fact not in new_facts:
                rows.append({
                    "probe": probe, "fact": fact, "reference": reference_facts.get(fact, "missing"),
                    "new": new_facts.get(fact, "missing"), "blocking": fact not in RECORDED_ONLY,
                })
            elif reference_facts[fact] != new_facts[fact]:
                rows.append({
                    "probe": probe, "fact": fact, "reference": reference_facts[fact], "new": new_facts[fact],
                    "blocking": is_blocking(fact, reference_facts[fact], new_facts[fact]),
                })
    return rows


def chain_table_path(later_session, first_session):
    """Where the chain table of a later session against the first session of the pool is
    written. Both names are in it, so a table made against another first session is not read."""
    return OUTPUT_DIR / f"class_chain_{later_session}_against_{first_session}.csv"


def main(sessions):
    """Write the chain table of every later session of the pool against the first session, and
    stop, naming them, if any later session is a different chain."""
    first = sessions[0]
    different = []
    for session in sessions[1:]:
        table = pd.DataFrame(chain_differences(session, first), columns=CHAIN_COLUMNS)
        table.to_csv(chain_table_path(session, first), index=False)
        if table.blocking.any():
            print(f"{session} against {first}:")
            print(table[table.blocking].to_string(index=False))
            different.append(session)
        else:
            print(f"{session}: no difference from {first} makes it a different chain")
    if len(different) > 0:
        raise SystemExit(
            f"A different chain: {', '.join(different)}. Mark each in sessions.py with \"different_chain\": True"
        )


if __name__ == "__main__":
    main(pool_from_command_line())
