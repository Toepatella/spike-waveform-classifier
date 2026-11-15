"""Tests of the chain check (analysis_plan.md, Objective 1, rule 14) on made-up facts and a made-up
sorted recording: which differences make a later session a different chain, and the tables that
main writes."""

import numpy as np
import pandas as pd
import pytest

import chain_check

# The rule's number as analysis_plan.md states it, written out here rather than imported
RATE_TOLERANCE_HZ = 1.0


def test_stated_numbers():
    """The number the rule states."""
    assert chain_check.RATE_TOLERANCE_HZ == RATE_TOLERANCE_HZ


def test_is_blocking():
    """Sampling rates within 1 Hz are the same chain. In the list of steps only a filtering or
    re-referencing step that one session lacks is a different chain. The saved results, the gain,
    the probe and the number of events are recorded only. A metric column or a sorting property
    that the later session lacks (also one whose name is part of another name), a changed
    setting of the filter, of the reference or of the stored waveforms, and another built-in
    filter or reference of the probe are a different chain; a column or a property that only
    the later session has is not."""
    assert not chain_check.is_blocking("sampling rate (Hz)", 30000.158, 30000.216)
    assert chain_check.is_blocking("sampling rate (Hz)", 30000.158, 25000.0)
    steps = "PhaseShiftRecording > HighpassFilterRecording > CommonReferenceRecording"
    assert not chain_check.is_blocking("processing steps", steps, steps + " > InterpolateMotionRecording")
    assert chain_check.is_blocking("processing steps", steps, steps + " > BandpassFilterRecording")
    assert chain_check.is_blocking("processing steps", steps, "PhaseShiftRecording > HighpassFilterRecording")
    assert not chain_check.is_blocking("saved results", "templates, waveforms", "templates")
    assert not chain_check.is_blocking("gain (uV per bit)", "2.3438", "4.6875")
    assert not chain_check.is_blocking("probe", "NP1015, serial 1", "NP1015, serial 2")
    assert not chain_check.is_blocking("artifact events", "640", "512")
    assert not chain_check.is_blocking("metric columns", "num_spikes, snr", "num_spikes, snr, extra")
    assert chain_check.is_blocking("metric columns", "num_spikes, snr", "num_spikes")
    assert chain_check.is_blocking("sorting properties", "group, original_cluster_id", "group")
    assert not chain_check.is_blocking("sorting properties", "group", "group, original_cluster_id")
    # ch is part of main_channel_id
    assert chain_check.is_blocking("sorting properties", "ch, main_channel_id", "main_channel_id")
    assert chain_check.is_blocking("HighpassFilterRecording freq_min", "300", "150")
    assert chain_check.is_blocking("waveforms ms_after", "2.0", "3.0")
    assert chain_check.is_blocking("kind of sorting", "NumpySorting", "PhySortingExtractor")
    assert chain_check.is_blocking("probe's built-in high-pass filter", "0", "1")
    assert chain_check.is_blocking("probe's reference", "0", "1")
    assert chain_check.is_blocking("CommonReferenceRecording operator", "median", "average")


def test_sorting_properties_leave_out_those_named_like_a_metric_column():
    """Of a sorting's saved properties, those named like a column of the session's metrics table
    are left out, the others kept in alphabetical order. Would catch those properties compared,
    or any other property left out."""
    keys = ["snr", "original_cluster_id", "group", "rp_contamination", "depth"]
    columns = ["num_spikes", "rp_contamination", "snr"]
    assert chain_check.sorting_properties(keys, columns) == ["depth", "group", "original_cluster_id"]
    everything = ["depth", "group", "original_cluster_id", "rp_contamination", "snr"]
    assert chain_check.sorting_properties(keys, []) == everything


def test_chain_facts_on_a_made_up_sorted_recording(tmp_path, monkeypatch):
    """On a made-up sorted recording, chain_facts gives every fact that the chain check compares,
    with the recording's own values for all but the saved results, the gain and the probe. The
    settings of a filtering step other than the high-pass (here a notch filter) are not facts,
    and the sampling rate keeps its decimals. "sorting properties" holds the properties saved
    with the sorting but not the one named like a column of the metrics table (whose values are
    not the table's), and "metric columns" holds every column of the metrics table. Would catch
    a fact or a setting left out or read from elsewhere, the settings of another filtering step
    read, or a property named like a metric column compared."""
    import spikeinterface as si

    recording, sorting = si.generate_ground_truth_recording(
        durations=[5.0], sampling_frequency=30000.158, num_channels=4, num_units=2, seed=1
    )
    probe = recording.get_probe()
    probe.annotate_contacts(ap_hp_filters=np.array([0, 0, 1, 1]), references=np.array([2, 0, 0, 0]))
    recording.set_probe(probe)
    sorting.set_property("group", np.array(["good", "mua"]))
    sorting.set_property("snr", np.array([4.0, 2.5]))
    analyzer = si.create_sorting_analyzer(sorting, recording, format="binary_folder", folder=tmp_path / "analyzer", sparse=False)
    analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=50, seed=1)
    analyzer.compute("waveforms", ms_before=1.0, ms_after=2.0)
    analyzer.compute("templates", operators=["average"])
    steps = [
        ("HighpassFilterRecording", {"freq_min": 300.0, "filter_order": 2}),
        ("CommonReferenceRecording", {"reference": "global", "operator": "median"}),
        ("NotchFilterRecording", {"freq": 60.0}),
        ("RemoveArtifactsRecording", {"list_triggers": [[100, 200, 300]]}),
    ]
    metrics = pd.DataFrame({"snr": [5.0, 3.0], "num_spikes": [10, 20]})
    monkeypatch.setattr(chain_check, "load_analyzer", lambda session, probe: analyzer)
    monkeypatch.setattr(chain_check, "load_processing_chain", lambda session, probe, given: steps)
    monkeypatch.setattr(chain_check, "load_metrics", lambda session, probe: metrics)
    facts = chain_check.chain_facts("made up", "probe")
    assert sorted(facts) == sorted([
        "sampling rate (Hz)", "processing steps", "HighpassFilterRecording freq_min",
        "HighpassFilterRecording filter_order", "CommonReferenceRecording reference",
        "CommonReferenceRecording operator", "artifact events", "random_spikes max_spikes_per_unit",
        "random_spikes method", "waveforms ms_before", "waveforms ms_after", "templates ms_before",
        "templates ms_after", "kind of sorting", "sorting properties", "saved results", "metric columns",
        "gain (uV per bit)", "probe", "probe's built-in high-pass filter", "probe's reference",
    ])
    assert facts["sampling rate (Hz)"] == 30000.158
    assert facts["processing steps"] == (
        "HighpassFilterRecording > CommonReferenceRecording > NotchFilterRecording > RemoveArtifactsRecording"
    )
    assert facts["HighpassFilterRecording freq_min"] == "300.0"
    assert facts["HighpassFilterRecording filter_order"] == "2"
    assert facts["CommonReferenceRecording reference"] == "global"
    assert facts["CommonReferenceRecording operator"] == "median"
    assert facts["artifact events"] == "3"
    assert facts["random_spikes max_spikes_per_unit"] == "50"
    assert facts["random_spikes method"] == "uniform"
    assert facts["waveforms ms_before"] == "1.0"
    assert facts["waveforms ms_after"] == "2.0"
    assert facts["templates ms_before"] == "1.0"
    assert facts["templates ms_after"] == "2.0"
    assert facts["probe's built-in high-pass filter"] == "0, 1"  # every value that a site has
    assert facts["probe's reference"] == "0, 2"
    # how an analyzer saved as a binary folder holds its sorting
    assert facts["kind of sorting"] == "NumpyFolderSorting"
    # the generator gives the sorting gt_unit_locations and main_channel_id; snr is named like a
    # metric column
    assert facts["sorting properties"] == "group, gt_unit_locations, main_channel_id"
    assert facts["metric columns"] == "num_spikes, snr"


def made_up_chains(monkeypatch):
    """Four made-up sessions and their facts: "same" differs from "first" only in what is
    recorded or within the tolerance, "one_probe" has a changed filter and lacks a probe, and
    "another_probe" has a probe that "first" lacks."""
    made_up = {
        "first": {"probes": {"PFC": ["PFC"], "HPC": ["CA3"]}},
        "same": {"probes": {"PFC": ["PFC"], "HPC": ["CA3"]}},
        "one_probe": {"probes": {"PFC": ["PFC"]}},
        "another_probe": {"probes": {"PFC": ["PFC"], "HPC": ["CA3"], "HPC2": ["DG"]}},
    }
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    facts = {
        "first": {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300", "artifact events": "640"},
        "same": {"sampling rate (Hz)": 30000.4, "HighpassFilterRecording freq_min": "300"},
        "one_probe": {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "150", "artifact events": "640"},
        "another_probe": {"sampling rate (Hz)": 30000.2, "HighpassFilterRecording freq_min": "300", "artifact events": "640"},
    }

    def made_up_facts(session, probe):
        return facts[session]

    monkeypatch.setattr(chain_check, "chain_facts", made_up_facts)


def test_chain_differences(monkeypatch):
    """Only the facts that differ get a row. A fact that one session lacks is a difference, and a
    different chain unless it is recorded only. A probe the later session lacks is recorded only;
    a probe that only the later session has is a different chain."""
    made_up_chains(monkeypatch)
    rows = chain_check.chain_differences("same", "first")
    assert [(row["probe"], row["fact"], row["blocking"]) for row in rows] == [
        ("PFC", "sampling rate (Hz)", False), ("PFC", "artifact events", False),
        ("HPC", "sampling rate (Hz)", False), ("HPC", "artifact events", False),
    ]
    assert rows[1]["new"] == "missing"
    rows = chain_check.chain_differences("one_probe", "first")
    assert [(row["probe"], row["fact"], row["blocking"]) for row in rows] == [
        ("PFC", "HighpassFilterRecording freq_min", True), ("HPC", "probe recorded", False),
    ]
    rows = chain_check.chain_differences("another_probe", "first")
    assert [(row["probe"], row["fact"], row["blocking"]) for row in rows] == [("HPC2", "probe recorded", True)]


def test_the_first_session_is_the_reference(monkeypatch):
    """chain_differences reads the first session's values as the reference: a metric column or a
    sorting property that the later session lacks makes it a different chain, and one that only
    the later session has does not."""
    made_up = {
        "first": {"probes": {"PFC": ["PFC"]}},
        "fewer": {"probes": {"PFC": ["PFC"]}},
        "more": {"probes": {"PFC": ["PFC"]}},
    }
    facts = {
        "first": {"metric columns": "num_spikes, snr", "sorting properties": "depth, group"},
        "fewer": {"metric columns": "num_spikes", "sorting properties": "depth"},
        "more": {"metric columns": "num_spikes, snr, extra", "sorting properties": "depth, group, extra"},
    }
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    monkeypatch.setattr(chain_check, "chain_facts", lambda session, probe: facts[session])
    rows = chain_check.chain_differences("fewer", "first")
    assert [(row["fact"], row["blocking"]) for row in rows] == [("metric columns", True), ("sorting properties", True)]
    rows = chain_check.chain_differences("more", "first")
    assert [(row["fact"], row["blocking"]) for row in rows] == [("metric columns", False), ("sorting properties", False)]


def test_chain_table_path_names_both_sessions(tmp_path, monkeypatch):
    """A later session's table is named by it and by the first session it was compared with, so
    a table made against another first session is a different file."""
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    assert chain_check.chain_table_path("later", "first") == tmp_path / "class_chain_later_against_first.csv"
    assert chain_check.chain_table_path("later", "first") != chain_check.chain_table_path("later", "other")


def test_main_writes_a_table_per_later_session(tmp_path, monkeypatch):
    """main compares every later session with the first, writes one table each, and writes none
    for the first session."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    chain_check.main(["first", "same"])
    written = sorted(path.name for path in tmp_path.iterdir())
    assert written == ["class_chain_same_against_first.csv"]
    table = pd.read_csv(tmp_path / "class_chain_same_against_first.csv")
    assert list(table.columns) == ["probe", "fact", "reference", "new", "blocking"]
    assert not table.blocking.any()


def test_main_stops_and_names_a_different_chain(tmp_path, monkeypatch):
    """A later session with a difference that blocks still gets its table, and the run stops
    naming it."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="one_probe"):
        chain_check.main(["first", "same", "one_probe"])
    assert (tmp_path / "class_chain_same_against_first.csv").exists()
    blocked = pd.read_csv(tmp_path / "class_chain_one_probe_against_first.csv")
    assert blocked.blocking.any()


def test_main_with_one_session_writes_nothing(tmp_path, monkeypatch):
    """A pool of one session has nothing to compare."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    chain_check.main(["first"])
    assert list(tmp_path.iterdir()) == []


def test_main_compares_every_later_session_with_the_first(tmp_path, monkeypatch):
    """Each later session is compared with the first session of the pool, not with the session
    before it: "same" follows two sessions that differ from "first" and still has no blocking
    row, and its table holds the first session's values as "reference". The run stops naming
    every later session that is a different chain, after writing the tables of all of them."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit) as stopped:
        chain_check.main(["first", "another_probe", "one_probe", "same"])
    assert "another_probe" in str(stopped.value)
    assert "one_probe" in str(stopped.value)
    assert (tmp_path / "class_chain_another_probe_against_first.csv").exists()
    assert (tmp_path / "class_chain_one_probe_against_first.csv").exists()
    table = pd.read_csv(tmp_path / "class_chain_same_against_first.csv")
    assert not table.blocking.any()
    rate = table[(table.probe == "PFC") & (table.fact == "sampling rate (Hz)")]
    assert float(rate.reference.iloc[0]) == 30000.2
    assert float(rate.new.iloc[0]) == 30000.4


def test_main_writes_the_header_alone_when_nothing_differs(tmp_path, monkeypatch):
    """A later session whose facts all equal the first session's gets a table that holds the
    header alone."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(chain_check, "chain_facts", lambda session, probe: {"sampling rate (Hz)": 30000.2})
    chain_check.main(["first", "same"])
    text = (tmp_path / "class_chain_same_against_first.csv").read_text(encoding="utf-8")
    assert text == "probe,fact,reference,new,blocking\n"
