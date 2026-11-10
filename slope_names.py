"""One figure showing which part of a spike each of the three slopes in features.py measures, and
what other sources call it."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import features
from load_data import OUTPUT_DIR, load_analyzer
from sessions import SESSIONS, session_from_command_line

EXAMPLE_QUANTILE = 0.75  # the example is a broad unit: this far up the main units' trough-to-peak order

# For each slope: its colour, and its name in features.py, in Ye et al. 2025, the Allen Institute
# pipeline and SpikeInterface, and on the recording lab's drawing of 2026-11-09
SLOPES = {
    "fall_slope": {
        "colour": "tab:purple",
        "others": "no name in Ye 2025, Allen or SpikeInterface",
        "drawing": "not on the recording lab's drawing",
    },
    "rise_slope": {
        "colour": "tab:blue",
        "others": '"repolarization slope" in Ye 2025, Allen and SpikeInterface',
        "drawing": '"depolarization slope (D)" on the recording lab\'s drawing',
    },
    "recovery_slope": {
        "colour": "tab:green",
        "others": '"recovery slope" in Ye 2025, Allen and SpikeInterface',
        "drawing": '"repolarization slope (R)" on the recording lab\'s drawing',
    },
}


def example_unit(session):
    """The row of the unit drawn: a broad main-analysis unit of the first analysed area, chosen by
    its place in that area's trough-to-peak order, so the same unit is drawn on every run."""
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    measured = pd.read_csv(OUTPUT_DIR / f"features_{session}.csv")
    table = units.merge(measured[["probe", "unit_id", "trough_to_peak_ms"]], on=["probe", "unit_id"])
    probe = list(SESSIONS[session]["probes"])[0]
    area = SESSIONS[session]["probes"][probe][0]
    in_area = table[table.main_analysis & (table.probe == probe) & (table.area == area)]
    ordered = in_area.sort_values("trough_to_peak_ms")
    return ordered.iloc[int(EXAMPLE_QUANTILE * (len(ordered) - 1))]


def scaled_trace(session, unit):
    """The unit's scaled x10 trace on its feature channel: (times_ms, y, index of the trough)."""
    analyzer = load_analyzer(session, unit.probe)
    templates_extension = analyzer.get_extension("templates")
    templates = templates_extension.get_data(operator="average")  # units x time x channels
    fs = analyzer.sampling_frequency
    sorted_ms = templates_extension.nbefore * 1000 / fs
    k = list(analyzer.unit_ids).index(unit.unit_id)
    trace = templates[k][:, features.largest_channel(templates[k])].astype(float)
    times_ms, values = features.upsample(trace, fs)
    trough_i = features.find_trough(times_ms, values, sorted_ms)
    y = features.normalize(values, trough_i, features.baseline_level(trace, fs))
    return times_ms, y, trough_i


def slope_stretches(times_ms, y, trough_i):
    """The stretch of the trace each slope belongs to and where features.py measures it:
    name -> (first index, last index, slope in trough depths per ms, time of the steepest point in
    ms). The searches are those of features.measure_phases and features.measure_post_trough_peak;
    the drawn descent into the trough starts where the trace passes 10% of the trough depth."""
    peak_i, peak_ms, last_top_i, code = features.find_peak(times_ms, y, trough_i)
    if code:
        raise ValueError(f"the example unit has no measurable post-trough peak ({code})")
    search_start = features.index_at(times_ms, times_ms[trough_i] - features.FALL_SLOPE_MS)
    fall_slope, fall_ms = features.steepest_slope(times_ms, y, search_start, trough_i, "down")
    descent_ms = features.crossing_time(times_ms, y, features.PHASE_LEVEL, trough_i, -1)
    if descent_ms is None:
        descent_start = search_start
    else:
        descent_start = features.index_at(times_ms, descent_ms)
    rise_slope, rise_ms = features.steepest_slope(times_ms, y, trough_i, peak_i, "up")
    recovery_end = features.first_return_to_zero(y, last_top_i)
    recovery_slope, recovery_ms = features.steepest_slope(times_ms, y, last_top_i, recovery_end, "down")
    return {
        "fall_slope": (descent_start, trough_i, fall_slope, fall_ms),
        "rise_slope": (trough_i, peak_i, rise_slope, rise_ms),
        "recovery_slope": (last_top_i, recovery_end, recovery_slope, recovery_ms),
    }


def main(session):
    """Draw one unit's scaled trace with the stretch of each slope coloured, its steepest point
    marked and its names listed, and save it as outputs/slope_names_<session>.png."""
    unit = example_unit(session)
    times_ms, y, trough_i = scaled_trace(session, unit)
    stretches = slope_stretches(times_ms, y, trough_i)
    from_trough_ms = times_ms - times_ms[trough_i]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(from_trough_ms, y, color="black", linewidth=1.0)
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    text_y = 0.62
    for name, (first, last, slope, slope_ms) in stretches.items():
        colour = SLOPES[name]["colour"]
        ax.plot(from_trough_ms[first:last + 1], y[first:last + 1], color=colour, linewidth=5, alpha=0.6)
        ax.plot(
            slope_ms - times_ms[trough_i], float(np.interp(slope_ms, times_ms, y)),
            marker="o", markersize=9, color=colour, markeredgecolor="black",
        )
        label = (
            f"{name} in features.py ({slope:.1f} trough depths per ms here)\n"
            f"{SLOPES[name]['others']}\n{SLOPES[name]['drawing']}"
        )
        ax.text(0.40, text_y, label, color=colour, fontsize=9, va="top", transform=ax.transAxes)
        text_y -= 0.17
    ax.set_xlim(-1, 2)
    ax.set_xlabel("time from the trough (ms)")
    ax.set_ylabel("scaled trace (baseline 0, trough -1)")
    ax.set_title(
        f"The three slopes, on unit {unit.unit_id} (Phy {unit.phy_cluster_id}) of {unit.area}\n"
        "Coloured: the stretch each slope belongs to. Dot: its steepest point, where features.py "
        "measures it.\nThe other sources fit a line over a window on the voltage instead.",
        fontsize=10,
    )
    fig.tight_layout()
    path = OUTPUT_DIR / f"slope_names_{session}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Slope names: {path}")


if __name__ == "__main__":
    main(session_from_command_line())
