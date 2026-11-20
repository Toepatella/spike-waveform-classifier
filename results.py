"""Objective 1's results, from the tables the other scripts write: outputs/objective1_results.csv,
with one row per analysis and area, and outputs/objective1_results.md, the same results in words.
Nothing is fitted or tested here."""

import numpy as np
import pandas as pd

import chain_check
import classes
import held_out
from class_calibration import SETTINGS, planned_sizes
from class_outside import VARIABLES
from features import NARROW_TTP_MS
from load_data import OUTPUT_DIR
from mixture import UNITS_PER_PARAMETER, parameter_count
from report import versions
from sessions import SESSIONS

ANALYSIS_NAMES = {"two_feature": "two features", "four_feature": "four features"}
VARIABLE_NAMES = {"rate_hz": "Firing rate (Hz)", "lvr": "LvR", "snr": "SNR"}
COPIED_COLUMNS = [
    "units", "no_features", "reading_1", "reading_2", "failed_condition", "bic_classes", "icl_classes",
    "settings_two_classes", "two_valley", "two_share", "two_overlap", "p_one_two", "p_two_three", "dip_p",
] + list(classes.DETECTION_COLUMNS) + ["calibrated_units_two", "calibrated_units_third"]
HELD_OUT_NOTE = (
    "Each row fits a one-class and a two-class model to the main units of the other sessions and applies both to the "
    "left-out session's main units. The gain is the mean difference in log-density per left-out unit between the two "
    "models: a positive gain shows that the shape of the fitted units recurs in the left-out session, and one skewed "
    "population without classes can also give one. The 95% interval resamples the left-out units with both fitted "
    "models held fixed, so it leaves out the uncertainty of the fits. Where two fits are nearly equally good, a row "
    "depends on the start of the fit (methods.md, \"Sessions left out\")."
)


def load_outputs(sessions):
    """The tables that the results are made from, by name, and the calibration's rows under the
    adopted settings."""
    reliability = []
    for session in sessions:
        reliability.append(pd.read_csv(OUTPUT_DIR / f"feature_reliability_{session}.csv"))
    adopted = classes.adopted_settings()[1]  # the calibration's rows under the adopted settings
    return {
        "readings": pd.read_csv(OUTPUT_DIR / "class_readings.csv"),
        "summary": pd.read_csv(OUTPUT_DIR / "class_summary.csv"),
        "units": pd.read_csv(OUTPUT_DIR / "class_units.csv"),
        "differences": pd.read_csv(OUTPUT_DIR / "class_differences.csv"),
        "footprint": pd.read_csv(OUTPUT_DIR / "class_footprint.csv"),
        "held_out": pd.read_csv(OUTPUT_DIR / "held_out.csv"),
        "reliability": pd.concat(reliability, ignore_index=True),
        "adopted": adopted,
    }


def reading_of(outputs, analysis, area, version):
    """The readings table's row of one version of one analysis and area."""
    readings = outputs["readings"]
    rows = readings[(readings.analysis == analysis) & (readings.area == area) & (readings.version == version)]
    return rows.iloc[0]


def units_under_narrow_cut(outputs, table, analysis, area):
    """How many units of each class of the main fit have a trough-to-peak under NARROW_TTP_MS: {class: count}."""
    units = outputs["units"]
    members = units[(units.analysis == analysis) & (units.area == area)]
    widths = table[["session", "probe", "unit_id", "trough_to_peak_ms"]]
    members = members.merge(widths, on=["session", "probe", "unit_id"], how="left")
    counts = {}
    for label, rows in members.groupby("class"):
        counts[int(label)] = int((rows.trough_to_peak_ms < NARROW_TTP_MS).sum())
    return counts


def rate_at(adopted, truth, counted, dimensions, size):
    """The share of one calibration cell's data sets that the rules called as `counted` says; NaN
    while that cell has not finished its repeats."""
    cell = adopted[(adopted.dimensions == dimensions) & (adopted.truth == truth) & (adopted.units == size)]
    if len(cell) == 1 and cell.repeats_done.iloc[0] == cell.repeats_planned.iloc[0]:
        return float(cell[counted].iloc[0] / cell.repeats_done.iloc[0])
    return np.nan


def sizes_around(truth, dimensions, units):
    """The calibrated sizes of a truth on either side of `units`: the largest at or below it and the
    smallest at or above it; one size if `units` is a calibrated size or lies outside them."""
    below = None
    above = None
    for size in planned_sizes(truth, dimensions):
        if size <= units:
            below = size
        if size >= units and above is None:
            above = size
    around = []
    if below is not None:
        around.append(below)
    if above is not None and above != below:
        around.append(above)
    return around


def rates_text(adopted, detection_column, dimensions, units):
    """The detection rate of one calibration truth at the calibrated sizes on either side of `units`, in words."""
    truth, counted = classes.DETECTION_COLUMNS[detection_column]
    parts = []
    for size in sizes_around(truth, dimensions, units):
        rate = percent(rate_at(adopted, truth, counted, dimensions, size))
        if len(parts) == 0:
            parts.append(f"{rate} of data sets at {size} units")
        else:
            parts.append(f"{rate} at {size} units")
    return " and ".join(parts)


def simulation_p_text(p, drawn):
    """The p of a test by simulation in words. At its floor, 1 / (1 + the data sets drawn), the
    text says that no simulated data set reached the observed gain."""
    if p * (drawn + 1) <= 1 + 1e-9:
        return f"{p_text(p)} (none of the {drawn:.0f} simulated data sets reached the observed gain)"
    return p_text(p)


def bic_decided_text(row, reading):
    """A sentence for a fit whose test of two classes against three rejects at the reading's level
    while reading 2 is "no third component shown", which then follows BIC's choice of fewer than
    three classes; "" otherwise."""
    if row["reading_2"] != "no third component shown" or pd.isna(row["p_two_three"]):
        return ""
    if row["p_two_three"] > reading["level"]:
        return ""
    return (
        f"That test rejects at the {reading['level']:g} level, but BIC chooses {row['bic_classes']:.0f} classes, "
        f"and the reading follows BIC."
    )


def lowest_reliability(reliability, analysis, area):
    """The lowest split-half reliability of any feature of an analysis in an area, over the sessions
    in the table; NaN if none was measured."""
    rows = reliability[(reliability.area == area) & reliability.feature.isin(classes.ANALYSES[analysis])]
    return float(rows.reliability.min())


def joined(values, digits):
    """Numbers as one text, each with this many decimals, separated by "; "."""
    return "; ".join(f"{value:.{digits}f}" for value in values)


def result_row(analysis, area, outputs):
    """The row of one analysis and area: the main version's reading and its numbers, the strict
    version's reading, the sizes and shares of the classes, the differences between them, the
    axon-like shares where they are read, and the lowest feature reliability."""
    main = reading_of(outputs, analysis, area, classes.MAIN)
    strict = reading_of(outputs, analysis, area, classes.STRICT)
    row = {"analysis": analysis, "area": area}
    for column in COPIED_COLUMNS:
        row[column] = main[column]
    row["strict_units"] = strict["units"]
    row["strict_bic_classes"] = strict["bic_classes"]
    row["strict_reading_1"] = strict["reading_1"]
    row["strict_reading_2"] = strict["reading_2"]
    row["lowest_feature_reliability"] = lowest_reliability(outputs["reliability"], analysis, area)
    summary = outputs["summary"]
    of_classes = summary[(summary.analysis == analysis) & (summary.area == area)].sort_values("class")
    row["class_units"] = joined(of_classes.units, 0)
    row["class_shares"] = joined(of_classes.share, 3)
    differences = outputs["differences"]
    for variable in VARIABLES:
        found = differences[
            (differences.analysis == analysis) & (differences.area == area) & (differences.variable == variable)
        ]
        for column in ["test", "median_1", "median_2", "auc", "auc_low", "auc_high", "p"]:
            row[f"{variable}_{column}"] = found[column].iloc[0] if len(found) == 1 else np.nan
    footprint = outputs["footprint"]
    of_area = footprint[(footprint.analysis == analysis) & (footprint.area == area)].sort_values("class")
    row["axon_like_shares"] = joined(of_area.axon_like_share, 3)
    return row


def percent(share):
    """A share as a whole percentage; a share that was not calibrated is said to be unknown."""
    if pd.isna(share):
        return "an unknown share"
    return f"{100 * share:.0f}%"


def p_text(p):
    """A p-value in words, to three decimals."""
    if p < 0.001:
        return "p < 0.001"
    return f"p {p:.3f}"


def units_needed(analysis):
    """How many units two classes need in an analysis."""
    return UNITS_PER_PARAMETER * parameter_count(2, len(classes.ANALYSES[analysis]))


def class_sentences(row, outputs, table):
    """What the classes of the main fit hold, one sentence per class."""
    summary = outputs["summary"]
    chosen = summary[(summary.analysis == row["analysis"]) & (summary.area == row["area"])].sort_values("class")
    footprint = outputs["footprint"]
    narrow = units_under_narrow_cut(outputs, table, row["analysis"], row["area"])
    sentences = []
    for entry in chosen.to_dict("records"):
        text = (
            f"Class {entry['class']} holds {entry['units']} units ({percent(entry['share'])}), "
            f"{narrow[int(entry['class'])]} of them under {NARROW_TTP_MS:.2f} ms, with trough-to-peak from "
            f"{entry['trough_to_peak_min_ms']:.2f} to {entry['trough_to_peak_max_ms']:.2f} ms; by session: "
            f"{entry['by_session']}."
        )
        reach = footprint[
            (footprint.analysis == row["analysis"]) & (footprint.area == row["area"])
            & (footprint["class"] == entry["class"])
        ]
        if len(reach) == 1:
            text = text + f" {reach.axon_like_units.iloc[0]} of its {reach.footprint_units.iloc[0]} measured footprints are axon-like."
        sentences.append(text)
    return sentences


def difference_sentences(row):
    """How the narrowest and the broadest class differ, one sentence per variable, with the test
    across the classes; none if the main fit has one class. The AUC is the chance that a unit of
    the narrowest class has the higher value."""
    sentences = []
    for variable in VARIABLES:
        auc = row[f"{variable}_auc"]
        if pd.isna(auc):
            continue
        narrowest = row[f"{variable}_median_1"]
        broadest = row[f"{variable}_median_2"]
        low = row[f"{variable}_auc_low"]
        high = row[f"{variable}_auc_high"]
        test = row[f"{variable}_test"]
        if test == "Kruskal-Wallis":
            test = f"Kruskal-Wallis across the {row['bic_classes']:.0f} classes"
        sentences.append(
            f"{VARIABLE_NAMES[variable]}: median {narrowest:.2f} in the narrowest class and {broadest:.2f} in the "
            f"broadest; AUC {auc:.2f} (95% interval {low:.2f} to {high:.2f}); {test}, {p_text(row[f'{variable}_p'])}."
        )
    return sentences


def fit_paragraph(row, outputs, table):
    """One analysis in one area, in words."""
    title = f"### {row['area']}, {ANALYSIS_NAMES[row['analysis']]}"
    reliability = (
        f"Lowest split-half reliability of this analysis's features in any session: "
        f"{row['lowest_feature_reliability']:.2f}."
    )
    if row["reading_1"] == "not testable":
        text = (
            f"Main units with every feature: {row['units']}; without: {row['no_features']}. Two classes need "
            f"{units_needed(row['analysis'])}, so this analysis was not fitted here. {reliability}"
        )
        return f"{title}\n\n{text}\n"
    reading = reading_of(outputs, row["analysis"], row["area"], classes.MAIN)
    tests = f"Test of one class against two: {simulation_p_text(row['p_one_two'], reading['drawn_one_two'])}."
    if not pd.isna(row["p_two_three"]):
        tests = tests + (
            f" Test of two classes against three: {simulation_p_text(row['p_two_three'], reading['drawn_two_three'])}."
        )
    decided = bic_decided_text(row, reading)
    if decided != "":
        tests = tests + " " + decided
    dimensions = len(classes.ANALYSES[row["analysis"]])
    lines = [
        f"Main units with every feature: {row['units']}; without: {row['no_features']}. Strict units with every feature: "
        f"{row['strict_units']}. Classes chosen by BIC: {row['bic_classes']:.0f}; by ICL: {row['icl_classes']:.0f}.",
        f"Main units read: {row['reading_1']}; {row['reading_2']}. Strict units read: {row['strict_reading_1']}; "
        f"{row['strict_reading_2']}.",
        f"Valley ratio of the two-class fit: {row['two_valley']:.2f}. Calibrated settings that give \"two classes\": "
        f"{row['settings_two_classes']:.0f} of {len(SETTINGS)}. {tests} Dip test on trough-to-peak in ms: "
        f"{p_text(row['dip_p'])}.",
    ]
    if isinstance(row["failed_condition"], str) and row["failed_condition"] != "":
        lines.append(f"Condition not met for a third class: {row['failed_condition']}.")
    lines = lines + class_sentences(row, outputs, table) + difference_sentences(row)
    two_rates = rates_text(outputs["adopted"], "detect_two_at_4_sd", dimensions, row["units"])
    third_rates = rates_text(outputs["adopted"], "detect_20_percent_third_at_4_sd", dimensions, row["units"])
    lines.append(
        f"In the calibration, two simulated classes 4 SD apart read \"two classes\" in {two_rates}, and a third class "
        f"holding a fifth of the units, 4 SD from its neighbours, reads \"more than two classes\" in {third_rates}; this "
        f"fit has {row['units']} units."
    )
    lines.append(reliability)
    return title + "\n\n" + "\n".join(f"- {line}" for line in lines) + "\n"


def higher_or_lower(value):
    """A difference in words: its size and its direction."""
    if value < 0:
        return f"{abs(value):.3f} lower"
    return f"{value:.3f} higher"


def held_out_sentence(row):
    """One row of the held-out table in words."""
    return (
        f"{row['area']}, {ANALYSIS_NAMES[row['analysis']]}, leaving out {row['left_out_session']}: the two-class model "
        f"fitted on {row['fitted_units']} units put {percent(row['fitted_share_class_1'])} in class 1 (the narrower "
        f"class) and put {percent(row['left_out_share_class_1'])} of the {row['left_out_units']} left-out units there. "
        f"Per left-out unit, its log-density was {higher_or_lower(row['gain'])} than the one-class model's (95% interval "
        f"{higher_or_lower(row['gain_low'])} to {higher_or_lower(row['gain_high'])})."
    )


def rows_not_run(sessions, table, held_out_table):
    """In words, every combination of analysis, area and left-out session without a held-out row, with
    the units that the other sessions have there and the number that two classes need."""
    main_units = versions(table)[classes.MAIN] & table.analysed
    sentences = []
    for left_out in sessions:
        others = held_out.other_sessions(sessions, left_out)
        if len(others) == 0:
            continue
        for analysis in classes.ANALYSES:
            measured = classes.log_features(table, classes.ANALYSES[analysis]).notna().all(axis=1)
            for area in classes.analysed_areas(sessions):
                found = held_out_table[
                    (held_out_table.analysis == analysis) & (held_out_table.area == area)
                    & (held_out_table.left_out_session == left_out)
                ]
                if len(found) > 0:
                    continue
                in_area = main_units & measured & (table.area == area)
                fitted = int((in_area & table.session.isin(others)).sum())
                left = int((in_area & (table.session == left_out)).sum())
                needed = units_needed(analysis)
                reason = f"the other sessions have {fitted} units there and two classes need {needed}"
                if fitted >= needed:
                    reason = f"the left-out session has {left} units there"
                sentences.append(f"{area}, {ANALYSIS_NAMES[analysis]}, leaving out {left_out}: no row, because {reason}.")
    return sentences


def chain_note(sessions):
    """Whether any later session differs from the first in a way that makes it a different chain."""
    if len(sessions) == 1:
        return "One session is listed, so no processing chains are compared."
    different = []
    for session in sessions[1:]:
        table = pd.read_csv(chain_check.chain_table_path(session, sessions[0]))
        if table.blocking.any():
            different.append(f"{session} (differences: {int(table.blocking.sum())})")
    if len(different) == 0:
        return f"No later session differs from {sessions[0]} in a way that makes it a different processing chain."
    return f"These sessions are a different processing chain from {sessions[0]}: {', '.join(different)}."


def report_text(sessions, rows, outputs, table):
    """The results in words."""
    lines = [
        "# Objective 1 results", "",
        f"Exploratory analysis of the sessions listed in sessions.py: {', '.join(sessions)}. methods.md describes it.", "",
        chain_note(sessions), "", "## Classes in each area", "",
    ]
    for row in rows:
        lines.append(fit_paragraph(row, outputs, table))
    lines = lines + ["## Sessions left out", ""]
    if len(sessions) == 1:
        lines.append("One session is listed, so none can be left out.")
    else:
        lines = lines + [HELD_OUT_NOTE, ""]
    for row in outputs["held_out"].to_dict("records"):
        lines.append(f"- {held_out_sentence(row)}")
    for sentence in rows_not_run(sessions, table, outputs["held_out"]):
        lines.append(f"- {sentence}")
    return "\n".join(lines) + "\n"


def main(sessions):
    """Write the results table and the results in words."""
    outputs = load_outputs(sessions)
    table = classes.load_table(sessions)
    rows = []
    for analysis in classes.ANALYSES:
        for area in classes.analysed_areas(sessions):
            rows.append(result_row(analysis, area, outputs))
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "objective1_results.csv", index=False)
    (OUTPUT_DIR / "objective1_results.md").write_text(report_text(sessions, rows, outputs, table), encoding="utf-8")


if __name__ == "__main__":
    main(list(SESSIONS))
