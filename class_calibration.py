"""The calibration of Objective 1's rules on simulated units (analysis_plan.md, Objective 1,
rule 11): how often the rules call classes that are not there, and how often they find classes
that are.

`class_calibration.py <truth> <units> <features>` runs one cell (one truth at one size) and adds
one row per repeat to outputs/class_calibration/<truth>_<features>d_<units>.csv, skipping repeats
already there. `class_calibration.py list <features>` prints the cells of that number of features,
gating cells first. `class_calibration.py all <features> <processes>` runs every cell of that
number of features in that order, <processes> repeats at a time. `class_calibration.py summary`
writes outputs/class_calibration.csv and the setting adopted for each number of features."""

import csv
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from class_rules import decide, largest_valley_ratio, statement
from load_data import OUTPUT_DIR, PROJECT_DIR
from mixture import eligible_class_counts

CELL_DIR = OUTPUT_DIR / "class_calibration"
TEST_REPEATS = 99  # simulated data sets per test
STOP_AFTER = 5  # a test stops drawing once this many simulated gains have reached the observed one
SUBSETS = 50  # stability subsets
SCATTER_SHARE = 0.10  # share of units drawn as scatter...
SCATTER_SD = 3.0  # ...from a round Gaussian this wide, at the overall mean
SKEW_SHAPE = 4.0  # shape of the skew-normal distribution of a skewed class's first coordinate
GATING_REPEATS = 300
OTHER_REPEATS = 100
MAX_FALSE_CALLS = 21  # a gating cell passes with at most this many false calls of GATING_REPEATS
DETECTION_TARGET = 0.8

# Settings in the order they are tried: (test level, valley limit)
SETTINGS = [(0.05, 1.0), (0.05, 0.9), (0.05, 0.8), (0.02, 0.8), (0.01, 0.8)]

# Truths in the scaled space: the weight and the centre (on the first axis) of each class, which
# class is skewed and towards which side (+1: tail to the right, -1: to the left), and scatter.
# Every class is round with SD 1.
TRUTHS = {
    "one_class": {"weights": [1.0], "centres": [0.0], "skewed": None, "scatter": False},
    "one_skewed": {"weights": [1.0], "centres": [0.0], "skewed": (0, +1), "scatter": False},
    "one_scatter": {"weights": [1.0], "centres": [0.0], "skewed": None, "scatter": True},
    "two_classes": {"weights": [0.35, 0.65], "centres": [0.0, 4.0], "skewed": None, "scatter": False},
    "two_skewed": {"weights": [0.35, 0.65], "centres": [0.0, 4.0], "skewed": (1, -1), "scatter": False},
    "two_scatter": {"weights": [0.35, 0.65], "centres": [0.0, 4.0], "skewed": None, "scatter": True},
    "two_at_2.0": {"weights": [0.35, 0.65], "centres": [0.0, 2.0], "skewed": None, "scatter": False},
    "two_at_2.5": {"weights": [0.35, 0.65], "centres": [0.0, 2.5], "skewed": None, "scatter": False},
    "two_at_3.0": {"weights": [0.35, 0.65], "centres": [0.0, 3.0], "skewed": None, "scatter": False},
    "two_at_5.0": {"weights": [0.35, 0.65], "centres": [0.0, 5.0], "skewed": None, "scatter": False},
    "third_20_at_3": {"weights": [0.28, 0.20, 0.52], "centres": [0.0, 3.0, 6.0], "skewed": None, "scatter": False},
    "third_20_at_4": {"weights": [0.28, 0.20, 0.52], "centres": [0.0, 4.0, 8.0], "skewed": None, "scatter": False},
    "third_10_at_4": {"weights": [0.315, 0.10, 0.585], "centres": [0.0, 4.0, 8.0], "skewed": None, "scatter": False},
}
ONE_CLASS_TRUTHS = ["one_class", "one_skewed", "one_scatter"]  # a false call: "two classes" or more
TWO_CLASS_TRUTHS = ["two_classes", "two_skewed", "two_scatter"]  # a false call: "more than two classes"
CLOSER_TRUTHS = ["two_at_2.0", "two_at_2.5", "two_at_3.0", "two_at_5.0"]  # detection of "two classes"
THIRD_TRUTHS = ["third_20_at_3", "third_20_at_4", "third_10_at_4"]  # detection of "more than two classes"

# The four classes read from Fig. 1C of Trainito et al. 2019, in ms: trough-to-peak and
# repolarization time. Figure-read values from another recording chain; two features only.
FOUR_CLASS = "four_class"
FOUR_CLASS_WEIGHTS = [0.078, 0.108, 0.123, 0.691]
FOUR_CLASS_CENTRES_MS = [(0.18, 0.05), (0.27, 0.08), (0.39, 0.17), (0.63, 0.21)]
FOUR_CLASS_SDS_MS = [(0.02, 0.01), (0.025, 0.015), (0.035, 0.03), (0.085, 0.035)]
FOUR_CLASS_CORRELATIONS = [0.4, 0.0, 0.5, 0.45]
SMALLEST_MS = 0.001  # simulated durations are kept above this before the log

# Sizes by number of features: the gating sizes of the no-extra-class truths, and the other sizes
GATING_SIZES = {2: [51, 100], 4: [100, 217], 9: [350, 500]}
OTHER_SIZES = {2: [217, 450], 4: [450], 9: [900]}
LARGE_SIZE = 900  # two features only: the third-class and four-class truths, 50 repeats
LARGE_REPEATS = 50
FOUR_CLASS_FULL_SIZE = 2207  # two features only: the four-class truth at that paper's sample size
FOUR_CLASS_FULL_REPEATS = 20


def cells(dimensions):
    """Every cell of one number of features as (truth, units, repeats): the gating cells first,
    then the detection truths at the gating sizes, then every truth at the other sizes."""
    detection_truths = CLOSER_TRUTHS + THIRD_TRUTHS
    if dimensions == 2:
        detection_truths = detection_truths + [FOUR_CLASS]
    listed = []
    for units in GATING_SIZES[dimensions]:
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            listed.append((truth, units, GATING_REPEATS))
    for units in GATING_SIZES[dimensions]:
        for truth in detection_truths:
            listed.append((truth, units, OTHER_REPEATS))
    for units in OTHER_SIZES[dimensions]:
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS + detection_truths:
            listed.append((truth, units, OTHER_REPEATS))
    if dimensions == 2:
        for truth in THIRD_TRUTHS + [FOUR_CLASS]:
            listed.append((truth, LARGE_SIZE, LARGE_REPEATS))
        listed.append((FOUR_CLASS, FOUR_CLASS_FULL_SIZE, FOUR_CLASS_FULL_REPEATS))
    return listed


def skewed_values(count, side, rng):
    """`count` values from a skew-normal distribution of shape SKEW_SHAPE, shifted and scaled to
    mean 0 and SD 1, with the long tail to the right (side +1) or to the left (side -1)."""
    values = stats.skewnorm.rvs(SKEW_SHAPE, size=count, random_state=rng)
    values = (values - stats.skewnorm.mean(SKEW_SHAPE)) / stats.skewnorm.std(SKEW_SHAPE)
    return side * values


def draw_truth(truth, units, dimensions, rng):
    """`units` points in `dimensions` features drawn from one of the TRUTHS."""
    spec = TRUTHS[truth]
    scatter_units = 0
    if spec["scatter"]:
        scatter_units = int(rng.binomial(units, SCATTER_SHARE))
    sizes = rng.multinomial(units - scatter_units, spec["weights"])
    parts = []
    for k in range(len(sizes)):
        part = rng.normal(0.0, 1.0, size=(sizes[k], dimensions))
        if spec["skewed"] is not None and spec["skewed"][0] == k:
            part[:, 0] = skewed_values(sizes[k], spec["skewed"][1], rng)
        part[:, 0] += spec["centres"][k]
        parts.append(part)
    if scatter_units > 0:
        scatter = rng.normal(0.0, SCATTER_SD, size=(scatter_units, dimensions))
        scatter[:, 0] += float(np.dot(spec["weights"], spec["centres"]))  # the overall mean
        parts.append(scatter)
    return np.vstack(parts)


def four_class_numbers():
    """The four-class truth as plain numbers, in ms."""
    covariances = []
    for (sd_first, sd_second), correlation in zip(FOUR_CLASS_SDS_MS, FOUR_CLASS_CORRELATIONS):
        covariance = correlation * sd_first * sd_second
        covariances.append([[sd_first**2, covariance], [covariance, sd_second**2]])
    return {
        "weights": np.array(FOUR_CLASS_WEIGHTS),
        "means": np.array(FOUR_CLASS_CENTRES_MS),
        "covariances": np.array(covariances),
    }


def draw_four_class(units, rng):
    """`units` points from the four-class truth: drawn in ms, then log10 and z-scores with their
    own means and SDs, as the features of recorded units are prepared."""
    numbers = four_class_numbers()
    sizes = rng.multinomial(units, numbers["weights"])
    parts = []
    for size, mean, covariance in zip(sizes, numbers["means"], numbers["covariances"]):
        parts.append(rng.multivariate_normal(mean, covariance, size=size))
    logs = np.log10(np.maximum(np.vstack(parts), SMALLEST_MS))
    return (logs - logs.mean(axis=0)) / logs.std(axis=0)


def true_valley_ratio(truth, dimensions):
    """The largest valley ratio over the pairs of classes of a truth's own density: 1.0 means some
    pair of its classes has no valley, at any sample size. NaN for one class, and for skewed or
    scattered truths, whose density is not a Gaussian mixture. For the four-class truth it is the
    ratio of the density in ms, before the log of rule 3."""
    if truth == FOUR_CLASS:
        return largest_valley_ratio(four_class_numbers())
    spec = TRUTHS[truth]
    if len(spec["weights"]) == 1 or spec["skewed"] is not None or spec["scatter"]:
        return np.nan
    means = np.zeros((len(spec["weights"]), dimensions))
    means[:, 0] = spec["centres"]
    covariances = np.array([np.eye(dimensions)] * len(spec["weights"]))
    return largest_valley_ratio({"weights": np.array(spec["weights"]), "means": means, "covariances": covariances})


def file_hash(name):
    """SHA-256 of the text of one of the project's files. The file is read as text, so that the
    hash is the same whether its lines end as on Windows or as on Linux."""
    text = (PROJECT_DIR / name).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cell_path(truth, units, dimensions):
    """The file holding one cell's rows."""
    return CELL_DIR / f"{truth}_{dimensions}d_{units}.csv"


def planned_sizes(truth, dimensions):
    """The sizes at which one truth is run with one number of features, smallest first."""
    sizes = []
    for listed_truth, listed_units, repeats in cells(dimensions):
        if listed_truth == truth:
            sizes.append(listed_units)
    return sorted(sizes)


def planned_repeats(truth, units, dimensions):
    """The number of repeats planned for one cell. Raises ValueError if it is not a cell."""
    for listed_truth, listed_units, repeats in cells(dimensions):
        if listed_truth == truth and listed_units == units:
            return repeats
    raise ValueError(f"{truth} at {units} units is not a cell of {dimensions} features")


def repeats_left(truth, units, dimensions):
    """The repeats of one cell that are not in its file yet, in order."""
    done = set()
    path = cell_path(truth, units, dimensions)
    if path.exists():
        done = set(pd.read_csv(path).repeat)
    left = []
    for repeat in range(planned_repeats(truth, units, dimensions)):
        if repeat not in done:
            left.append(repeat)
    return left


def rule_code_hashes():
    """The SHA-256 of the two files of rule code, as the columns that every row carries."""
    return {"mixture_sha256": file_hash("mixture.py"), "class_rules_sha256": file_hash("class_rules.py")}


def run_repeat(truth, units, dimensions, repeat, hashes):
    """One repeat of one cell, as a row: the cell and the repeat, the numbers of
    class_rules.decide on its simulated units, the seconds it took, and the hashes given."""
    started = time.perf_counter()
    # the data and the rules use different random numbers: the data's come from the cell and the
    # repeat, the rules' from a seed apart for each repeat
    truth_names = list(TRUTHS) + [FOUR_CLASS]
    rng = np.random.default_rng([truth_names.index(truth), units, dimensions, repeat])
    if truth == FOUR_CLASS:
        points = draw_four_class(units, rng)
    else:
        points = draw_truth(truth, units, dimensions, rng)
    counts = eligible_class_counts(units, dimensions)
    numbers, fits = decide(points, counts, 10000 * (repeat + 1), TEST_REPEATS, SUBSETS, STOP_AFTER)
    row = {"truth": truth, "dimensions": dimensions, "units": units, "repeat": repeat}
    row.update(numbers)
    row["seconds"] = round(time.perf_counter() - started, 2)
    row.update(hashes)
    return row


def add_row(row):
    """Add one repeat's row to the end of its cell's file, with the column names if the file is
    new."""
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    path = cell_path(row["truth"], row["units"], row["dimensions"])
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_cell(truth, units, dimensions):
    """Run the repeats of one cell that are not in its file yet, one after another."""
    hashes = rule_code_hashes()
    for repeat in repeats_left(truth, units, dimensions):
        add_row(run_repeat(truth, units, dimensions, repeat, hashes))
    print(f"{truth} {units} units, {dimensions} features: every repeat is in {cell_path(truth, units, dimensions).name}")


def run_cells(dimensions, processes):
    """Run every repeat that is not in a file yet, of every cell of one number of features, in the
    order of cells(), `processes` repeats at a time.

    Each repeat runs in one of `processes` processes, each on one thread: the fits are small, and
    they run faster on one thread each than when every process starts as many threads as the
    machine has. Only this process writes the files, one row as each repeat finishes. A repeat
    that fails, or whose row cannot be written (its file is open in another program, say), is
    printed and left out; the others go on, and the next run does the ones left out.
    """
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the processes started below
    hashes = rule_code_hashes()
    left_out = 0
    pool = ProcessPoolExecutor(max_workers=processes)
    try:
        started = {}  # each repeat's task -> the cell and repeat it runs
        for truth, units, repeats in cells(dimensions):
            for repeat in repeats_left(truth, units, dimensions):
                task = pool.submit(run_repeat, truth, units, dimensions, repeat, hashes)
                started[task] = (truth, units, repeat)
        print(f"{dimensions} features: {len(started)} repeats to run", flush=True)
        for task in as_completed(started):
            if task.exception() is not None:
                left_out += 1
                print(f"FAILED {started[task]}: {task.exception()!r}", flush=True)
                continue
            try:
                add_row(task.result())
            except OSError as error:
                left_out += 1
                print(f"NOT SAVED {started[task]}: {error!r}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # after an interrupt: drops the repeats that no process has taken yet
    print(f"{dimensions} features: finished, {left_out} repeats left out", flush=True)


def reading_counts(rows, level, valley_limit):
    """How many of a cell's rows give each reading under one setting: (rows with reading 1 "two
    classes", rows with reading 2 "more than two classes (candidate)", rows with either)."""
    two = 0
    more = 0
    either = 0
    for row in rows.to_dict("records"):
        result = statement(row, level, valley_limit, "")
        is_two = result["reading_1"] == "two classes"
        is_more = result["reading_2"] == "more than two classes (candidate)"
        if is_two:
            two += 1
        if is_more:
            more += 1
        if is_two or is_more:
            either += 1
    return two, more, either


def exact_interval(count, total):
    """The exact (Clopper-Pearson) 95% interval of a share: (low, high)."""
    interval = stats.binomtest(count, total).proportion_ci(confidence_level=0.95, method="exact")
    return float(interval.low), float(interval.high)


def one_hash(column):
    """The SHA-256 that every row of a cell carries in one of its hash columns, or "mixed" if its
    rows were made with more than one version of that file."""
    if column.nunique() == 1:
        return str(column.iloc[0])
    return "mixed"


def summary_rows(dimensions):
    """One row per cell and setting: the readings' counts, the rule code the cell's rows were made
    with, and for the no-extra-class truths the false calls with their exact interval and whether
    a gating cell passes."""
    rows = []
    for truth, units, repeats in cells(dimensions):
        path = cell_path(truth, units, dimensions)
        if not path.exists():
            continue
        cell = pd.read_csv(path)
        gating = units in GATING_SIZES[dimensions] and truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS
        mixture_hash = one_hash(cell.mixture_sha256)
        rules_hash = one_hash(cell.class_rules_sha256)
        for level, valley_limit in SETTINGS:
            two, more, either = reading_counts(cell, level, valley_limit)
            row = {
                "dimensions": dimensions, "truth": truth, "units": units, "repeats_planned": repeats,
                "repeats_done": len(cell), "level": level, "valley_limit": valley_limit,
                "two_classes": two, "more_than_two": more,
                "true_valley_ratio": true_valley_ratio(truth, dimensions),
                "gating": gating, "false_calls": np.nan, "false_call_rate": np.nan,
                "interval_low": np.nan, "interval_high": np.nan, "passes": np.nan,
                "seconds_per_repeat": round(float(cell.seconds.mean()), 1),
                "mixture_sha256": mixture_hash, "class_rules_sha256": rules_hash,
                "code_matches": mixture_hash == file_hash("mixture.py") and rules_hash == file_hash("class_rules.py"),
            }
            if truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
                if truth in ONE_CLASS_TRUTHS:
                    false_calls = either  # one class: "two classes" or more is a false call
                else:
                    false_calls = more  # two classes: "more than two classes" is a false call
                row["false_calls"] = false_calls
                row["false_call_rate"] = false_calls / len(cell)
                row["interval_low"], row["interval_high"] = exact_interval(false_calls, len(cell))
                if gating:
                    row["passes"] = bool(len(cell) == GATING_REPEATS and false_calls <= MAX_FALSE_CALLS)
            rows.append(row)
    return rows


def adopted_setting(table, dimensions):
    """The first setting under which every gating cell of this number of features is complete and
    passes, as (level, valley limit), or None."""
    planned = len(GATING_SIZES[dimensions]) * len(ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS)
    for level, valley_limit in SETTINGS:
        gating = table[
            (table.dimensions == dimensions) & table.gating & (table.level == level)
            & (table.valley_limit == valley_limit)
        ]
        if len(gating) == planned and gating.passes.all():
            return level, valley_limit
    return None


def adopted_settings():
    """The setting adopted for each number of features, as {features: (test level, valley limit)},
    and the summary table's rows under those settings. Stops the run if the calibration has not
    been summarised, or if any of those rows was made with another version of mixture.py or
    class_rules.py than the files as they are now."""
    path = OUTPUT_DIR / "class_calibration.csv"
    if not path.exists():
        raise SystemExit("No calibration table: run class_calibration.py summary first")
    table = pd.read_csv(path)
    if "mixture_sha256" not in table.columns or "class_rules_sha256" not in table.columns:
        raise SystemExit("The calibration table does not say which rule code made it: run class_calibration.py summary again")
    adopted = table[table.adopted]
    current = rule_code_hashes()
    same_mixture = adopted.mixture_sha256 == current["mixture_sha256"]
    same_rules = adopted.class_rules_sha256 == current["class_rules_sha256"]
    if not (same_mixture & same_rules).all():
        raise SystemExit("The calibration was made with another version of mixture.py or class_rules.py: run it again")
    settings = {}
    for dimensions, rows in adopted.groupby("dimensions"):
        settings[int(dimensions)] = (float(rows.level.iloc[0]), float(rows.valley_limit.iloc[0]))
    return settings, adopted


def largest_calibrated_size(adopted, dimensions):
    """The largest number of units at which every truth without an extra class has finished its
    repeats, for one number of features (0 if none has). `adopted` holds the summary table's rows
    under the adopted settings."""
    largest = 0
    for units in GATING_SIZES[dimensions] + OTHER_SIZES[dimensions]:
        finished = 0
        for truth in ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS:
            cell = adopted[(adopted.dimensions == dimensions) & (adopted.truth == truth) & (adopted.units == units)]
            if len(cell) == 1 and cell.repeats_done.iloc[0] == cell.repeats_planned.iloc[0]:
                finished += 1
        if finished == len(ONE_CLASS_TRUTHS + TWO_CLASS_TRUTHS):
            largest = max(largest, units)
    return largest


def units_for_detection(adopted_rows, truth):
    """The smallest size at which a third-class truth is called "more than two classes" in at
    least DETECTION_TARGET of its runs, as text; "more than <the largest size run>" if none."""
    cell_rows = adopted_rows[adopted_rows.truth == truth].sort_values("units")
    for row in cell_rows.itertuples():
        if row.more_than_two / row.repeats_done >= DETECTION_TARGET:
            return str(row.units)
    return f"more than {int(cell_rows.units.max())}"


def summarize():
    """Write outputs/class_calibration.csv from the cells run so far, and print the setting adopted
    for each number of features and each cell's rates under it."""
    rows = []
    for dimensions in GATING_SIZES:
        rows = rows + summary_rows(dimensions)
    table = pd.DataFrame(rows)
    table["adopted"] = False
    for dimensions in GATING_SIZES:
        if not (table.dimensions == dimensions).any():
            continue
        setting = adopted_setting(table, dimensions)
        if setting is None:
            print(f"{dimensions} features: no setting adopted (gating cells incomplete, or none passes)")
            continue
        level, valley_limit = setting
        chosen = (table.dimensions == dimensions) & (table.level == level) & (table.valley_limit == valley_limit)
        table.loc[chosen, "adopted"] = True
        print(f"{dimensions} features: adopted test level {level}, valley limit {valley_limit}")
        shown = table[chosen][[
            "truth", "units", "repeats_done", "two_classes", "more_than_two", "false_calls", "false_call_rate",
            "interval_low", "interval_high", "passes", "true_valley_ratio", "seconds_per_repeat",
        ]]
        print(shown.round(3).to_string(index=False))
        for truth in THIRD_TRUTHS:
            if (table[chosen].truth == truth).any():
                needed = units_for_detection(table[chosen], truth)
                print(f"  units for {DETECTION_TARGET:.0%} detection of {truth}: {needed}")
    if not table.code_matches.all():
        print("WARNING: some cells were run with another version of mixture.py or class_rules.py")
    table.to_csv(OUTPUT_DIR / "class_calibration.csv", index=False)


def main(arguments):
    """Run one cell, list or run the cells of a number of features, or write the summary."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    if arguments == ["summary"]:
        summarize()
    elif len(arguments) == 2 and arguments[0] == "list":
        for truth, units, repeats in cells(int(arguments[1])):
            print(truth, units, arguments[1])
    elif len(arguments) == 3 and arguments[0] == "all":
        run_cells(int(arguments[1]), int(arguments[2]))
    elif len(arguments) == 3:
        run_cell(arguments[0], int(arguments[1]), int(arguments[2]))
    else:
        raise SystemExit(
            "Give <truth> <units> <features>, or list <features>, or all <features> <processes>, or summary"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
