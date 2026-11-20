"""Record how each probe's data were processed, from the files saved with the recording."""

import numpy as np

from load_data import OUTPUT_DIR, load_analyzer, load_processing_chain
from sessions import SESSIONS, session_from_command_line

MAX_LIST_VALUES = 4  # lists and arrays holding more values are shown by their count
STORED_RESULTS = ["random_spikes", "waveforms", "templates", "unit_locations"]  # analyzer extensions whose settings are listed


def describe_setting(value):
    """Short text for one setting: the value itself, or how many values it holds if it is a list
    or array of more than MAX_LIST_VALUES (np.size counts inside nested lists too)."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.size(value) > MAX_LIST_VALUES:
        return f"<{np.size(value)} values>"
    return str(value)


def describe_step(name, settings):
    """One line for one processing step: its name, then each setting."""
    parts = []
    for key, value in settings.items():
        parts.append(f"{key}={describe_setting(value)}")
    line = f"{name}: " + ", ".join(parts)
    if name == "HighpassFilterRecording" and "direction" not in settings:
        line += " (direction not saved; SpikeInterface's default is forward-backward)"
    return line


def describe_probe(session, probe):
    """Lines about one probe: the recording's size, every processing step, and how the stored
    waveforms, templates, unit positions and metrics were made."""
    analyzer = load_analyzer(session, probe)
    fs = analyzer.sampling_frequency
    lines = [
        f"== {probe}",
        f"sampling rate (Hz): {fs}",
        f"duration (s): {analyzer.get_total_samples() / fs:.3f}",
        f"channels: {analyzer.get_num_channels()}",
        "processing, first step first:",
    ]
    for name, settings in load_processing_chain(session, probe, analyzer):
        lines.append("  " + describe_step(name, settings))
    lines.append("stored results:")
    for name in STORED_RESULTS:
        lines.append(f"  {name}: {analyzer.get_extension(name).params}")
    metric_names = analyzer.get_extension("quality_metrics").params["metric_names"]
    lines.append("  quality_metrics: " + ", ".join(metric_names))
    return lines


def main(session):
    """Write every processing step recorded in the session's data files to
    outputs/processing_<session>.txt."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    lines = [f"session: {session}"]
    for probe in SESSIONS[session]["probes"]:
        lines.append("")
        lines = lines + describe_probe(session, probe)
    path = OUTPUT_DIR / f"processing_{session}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Processing record: {path}")


if __name__ == "__main__":
    main(session_from_command_line())
