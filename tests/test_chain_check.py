"""Tests of the chain check on made-up facts and a made-up
sorted recording: which differences make a later session a different chain, and the tables that
main writes."""

import pandas as pd
import pytest

import chain_check


def test_is_blocking():
    """Sampling rates within 1 Hz are the same chain. Of the steps, only a filtering or
    re-referencing step that one session lacks blocks. Facts recorded only never block; a column or
    property that the later session lacks, and any other changed setting, do."""
    assert not chain_check.is_blocking("sampling rate (Hz)", 30000.158, 30001.1)
    assert chain_check.is_blocking("sampling rate (Hz)", 30000.158, 30001.2)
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
    are left out, the others kept in alphabetical order."""
    keys = ["snr", "original_cluster_id", "group", "rp_contamination", "depth"]
    columns = ["num_spikes", "rp_contamination", "snr"]
    assert chain_check.sorting_properties(keys, columns) == ["depth", "group", "original_cluster_id"]
    everything = ["depth", "group", "original_cluster_id", "rp_contamination", "snr"]
    assert chain_check.sorting_properties(keys, []) == everything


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
    """chain_differences reads the first session's values as the reference: a metric column that
    the later session lacks, or a whole fact that is not recorded only, makes it a different
    chain, and a column or a property that only the later session has does not."""
    made_up = {
        "first": {"probes": {"PFC": ["PFC"]}},
        "fewer": {"probes": {"PFC": ["PFC"]}},
        "more": {"probes": {"PFC": ["PFC"]}},
    }
    facts = {
        "first": {"metric columns": "num_spikes, snr", "sorting properties": "depth, group"},
        "fewer": {"metric columns": "num_spikes"},
        "more": {"metric columns": "num_spikes, snr, extra", "sorting properties": "depth, group, extra"},
    }
    monkeypatch.setattr(chain_check, "SESSIONS", made_up)
    monkeypatch.setattr(chain_check, "chain_facts", lambda session, probe: facts[session])
    rows = chain_check.chain_differences("fewer", "first")
    assert [(row["fact"], row["blocking"]) for row in rows] == [("metric columns", True), ("sorting properties", True)]
    rows = chain_check.chain_differences("more", "first")
    assert [(row["fact"], row["blocking"]) for row in rows] == [("metric columns", False), ("sorting properties", False)]


def test_main_compares_every_later_session_with_the_first(tmp_path, monkeypatch, capsys):
    """Each later session is compared with the first session, not with the session before it: "same"
    follows two sessions that differ from "first" and has no blocking row. The run writes every
    table, names every later session that is a different chain and goes on."""
    made_up_chains(monkeypatch)
    monkeypatch.setattr(chain_check, "OUTPUT_DIR", tmp_path)
    chain_check.main(["first", "another_probe", "one_probe", "same"])
    printed = capsys.readouterr().out
    assert "A different chain: another_probe" in printed
    assert "A different chain: one_probe" in printed
    assert "A different chain: same" not in printed
    assert (tmp_path / "class_chain_another_probe_against_first.csv").exists()
    assert (tmp_path / "class_chain_one_probe_against_first.csv").exists()
    table = pd.read_csv(tmp_path / "class_chain_same_against_first.csv")
    assert not table.blocking.any()
    rate = table[(table.probe == "PFC") & (table.fact == "sampling rate (Hz)")]
    assert float(rate.reference.iloc[0]) == 30000.2
    assert float(rate.new.iloc[0]) == 30000.4
