"""Split-half reliability of each waveform feature within each analysed area of one session, and
how often the peak time of a broad unit moves between the halves. Measurement only: no class fit
enters it."""

import pandas as pd

from features import FEATURES, NARROW_TTP_MS, waveform_features
from load_data import OUTPUT_DIR, load_analyzer
from sessions import SESSIONS, session_from_command_line

PEAK_MOVE_MS = 0.1  # a peak time has moved if trough-to-peak differs by this much between the halves


def half_template_features(session, probe, units):
    """Features of each main-analysis unit of one probe's analysed areas, measured twice: on the
    average of its odd-numbered stored spikes and of its even-numbered ones, on the channel used
    for the full template. Returns one row per unit: unit_id, area, the full template's
    trough-to-peak, and each feature as <name>_odd and <name>_even."""
    analyzer = load_analyzer(session, probe)
    templates_extension = analyzer.get_extension("templates")
    waveforms_extension = analyzer.get_extension("waveforms")
    fs = analyzer.sampling_frequency
    sorted_ms = templates_extension.nbefore * 1000 / fs
    areas = SESSIONS[session]["probes"][probe]
    chosen = units[(units.probe == probe) & units.main_analysis & units.area.isin(areas)]
    rows = []
    for unit in chosen.itertuples():
        # the unit's stored spikes on its own channels: spikes x time x channels
        spikes = waveforms_extension.get_waveforms_one_unit(unit.unit_id, force_dense=False)
        unit_channels = list(analyzer.sparsity.unit_id_to_channel_indices[unit.unit_id])
        on_channel = spikes[:, :, unit_channels.index(unit.channel)].astype(float)
        odd, landmarks = waveform_features(on_channel[0::2].mean(axis=0), fs, sorted_ms)
        even, landmarks = waveform_features(on_channel[1::2].mean(axis=0), fs, sorted_ms)
        row = {"unit_id": unit.unit_id, "area": unit.area, "trough_to_peak_ms": unit.trough_to_peak_ms}
        for name in FEATURES:
            row[name + "_odd"] = odd[name]
            row[name + "_even"] = even[name]
        rows.append(row)
    # the columns are named so that a probe without a main unit still gives a table with them
    columns = ["unit_id", "area", "trough_to_peak_ms"]
    for name in FEATURES:
        columns = columns + [name + "_odd", name + "_even"]
    return pd.DataFrame(rows, columns=columns)


def reliability_rows(session, probe, halves):
    """One row per area and feature: the units measured in both halves, the Spearman correlation
    between the halves, and that correlation corrected to a template of all the stored spikes
    (Spearman-Brown: 2 r / (1 + r)). Each row also carries its area's number of broad units and
    the share of them whose trough-to-peak differs by PEAK_MOVE_MS or more between the halves.
    An area with fewer than two units has no correlation: its rows hold empty values."""
    rows = []
    for area in SESSIONS[session]["probes"][probe]:
        in_area = halves[halves.area == area]
        broad = in_area[in_area.trough_to_peak_ms >= NARROW_TTP_MS]
        moved = (broad.trough_to_peak_ms_odd - broad.trough_to_peak_ms_even).abs() >= PEAK_MOVE_MS
        for name in FEATURES:
            both = in_area[in_area[name + "_odd"].notna() & in_area[name + "_even"].notna()]
            correlation = both[name + "_odd"].corr(both[name + "_even"], method="spearman")
            rows.append({
                "session": session,
                "probe": probe,
                "area": area,
                "feature": name,
                "units": len(both),
                "halves_correlation": correlation,
                "reliability": 2 * correlation / (1 + correlation),
                "broad_units": len(broad),
                "broad_peak_moved_share": float(moved.mean()),
            })
    return rows


def main(session):
    """Write the split-half reliability of every feature in each analysed area to
    outputs/feature_reliability_<session>.csv, and print it."""
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    measured = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    units = units.merge(measured[["probe", "unit_id", "channel", "trough_to_peak_ms"]], on=["probe", "unit_id"])
    rows = []
    for probe in SESSIONS[session]["probes"]:
        halves = half_template_features(session, probe, units)
        rows = rows + reliability_rows(session, probe, halves)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / f"feature_reliability_{session}.csv", index=False)
    wide = table.pivot(index="feature", columns="area", values="reliability").reindex(FEATURES)
    print("Split-half reliability, corrected to full templates:")
    print(wide.round(2).to_string())
    per_area = table.drop_duplicates("area")[["area", "broad_units", "broad_peak_moved_share"]]
    print(f"Broad units whose trough-to-peak differs by {PEAK_MOVE_MS} ms or more between the halves:")
    print(per_area.round(3).to_string(index=False))


if __name__ == "__main__":
    main(session_from_command_line())
