"""Task 1: sparse waveform plots of good, rejected and flagged units.

Reads the unit table written by good_cells.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spikeinterface.widgets as sw

from load_data import OUTPUT_DIR, load_analyzer
from sessions import SESSIONS, session_from_command_line

UNITS_PER_FIGURE = 8


def note(unit):
    """Why the unit is in the figure, for the third line of its panel title."""
    notes = []
    if unit.fail_reason:
        notes.append(f"fails: {unit.fail_reason}")
    if unit.good and not unit.good_strict:
        notes.append("not in the strict check")
    # Both ID columns are blank for most units, so pandas reads them as floats (503.0); :.0f
    # prints the ID without the .0
    if pd.notna(unit.same_neuron_as):
        notes.append(f"same neuron as {unit.same_neuron_as:.0f}")
    if pd.notna(unit.possible_duplicate_of):
        notes.append(f"possible duplicate of {unit.possible_duplicate_of:.0f}")
    if unit.low_presence:
        notes.append(f"presence {unit.presence_ratio:.2f}")
    return ", ".join(notes)


def plot_units(analyzer, rows, title, path):
    """One panel per unit, on the sites near it. Faint lines: 50 spikes. Bold line: their average."""
    if rows.empty:
        path.unlink(missing_ok=True)  # no units: remove any figure left from an earlier run
        return
    nrows = int(np.ceil(len(rows) / 4))
    fig, axes = plt.subplots(nrows, 4, figsize=(13, 4.5 * nrows), squeeze=False)
    sw.plot_unit_waveforms(
        analyzer, unit_ids=list(rows.unit_id), axes=list(axes.flat[: len(rows)]), max_spikes_per_unit=50
    )
    for ax, unit in zip(axes.flat, rows.itertuples()):
        ax.set_title(
            f"unit {unit.unit_id} (Phy {unit.phy_cluster_id}), {unit.polarity}\n"
            f"SNR {unit.snr:.1f}  contam {unit.rp_contamination:.2f}  spikes {unit.num_spikes}\n{note(unit)}",
            fontsize=7,
        )
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def with_partners(flagged, partner_column, probe_units):
    """One-row tables of each flagged unit followed by the unit named in partner_column, so pairs
    sit side by side."""
    rows = []
    for _, unit in flagged.iterrows():
        rows.append(probe_units[probe_units.unit_id == unit.unit_id])
        rows.append(probe_units[probe_units.unit_id == unit[partner_column]])
    return rows


def pick_rejected_examples(rejected):
    """Up to 2 random rejected units per fail reason, grouped by reason."""
    shuffled = rejected.sample(frac=1, random_state=0)  # random order, the same every run
    examples = shuffled.groupby("fail_reason").head(2)  # the first 2 of each reason
    return examples.sort_values("fail_reason")


def plot_area(analyzer, probe_units, area, session):
    """All figures for one brain area."""
    in_area = probe_units[probe_units.area == area]
    good = in_area[in_area.good]
    rejected = in_area[~in_area.good]
    prefix = f"waveforms_{session}_{area}"

    main_units = in_area[in_area.main_analysis]  # good and downward
    upward = good[~good.main_analysis]

    # random_state fixes the sample so reruns show the same units
    main_sample = main_units.sample(min(UNITS_PER_FIGURE, len(main_units)), random_state=0)
    plot_units(
        analyzer, main_sample,
        f"{area}: random good downward units ({len(main_units)} of {len(in_area)} are in the main analysis)",
        OUTPUT_DIR / f"{prefix}_good.png",
    )
    upward_sample = upward.sample(min(UNITS_PER_FIGURE, len(upward)), random_state=0)
    plot_units(
        analyzer, upward_sample,
        f"{area}: good upward units, kept out of the main analysis ({len(upward)})",
        OUTPUT_DIR / f"{prefix}_upward.png",
    )
    plot_units(
        analyzer, pick_rejected_examples(rejected),
        f"{area}: rejected units, up to 2 per reason", OUTPUT_DIR / f"{prefix}_rejected.png",
    )
    # Duplicate pairs side by side, then low-presence units
    flagged_rows = with_partners(in_area[in_area.same_neuron_as.notna()], "same_neuron_as", probe_units)
    flagged_rows = flagged_rows + with_partners(
        in_area[in_area.possible_duplicate_of.notna()], "possible_duplicate_of", probe_units
    )
    flagged_rows.append(good[good.low_presence].head(UNITS_PER_FIGURE))
    plot_units(
        analyzer, pd.concat(flagged_rows),
        f"{area}: flagged units (duplicate pairs side by side, then low presence)",
        OUTPUT_DIR / f"{prefix}_flagged.png",
    )


def main(session):
    """Draw each analysed area's waveform figures from the unit table."""
    np.random.seed(0)  # SpikeInterface draws the 50 spikes shown per unit with numpy's global generator
    units = pd.read_csv(OUTPUT_DIR / f"good_cells_{session}.csv")
    units["fail_reason"] = units.fail_reason.fillna("")  # good units have no fail reason
    for probe, areas in SESSIONS[session]["probes"].items():
        analyzer = load_analyzer(session, probe)  # slow, so load once per probe
        probe_units = units[units.probe == probe]
        for area in areas:
            plot_area(analyzer, probe_units, area, session)


if __name__ == "__main__":
    main(session_from_command_line())
