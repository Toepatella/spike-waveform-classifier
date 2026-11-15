"""Freeze Objective 1's pooled analysis (analysis_plan.md, rule 14) before a new session is opened:
copy its model and its statements table from outputs/ to models/, and from two sessions on the
two tables of its folds (their rows and their summary), and print the SHA-256 of each for
analysis_plan.md. An analysis is frozen once: a file already in models/ is not replaced."""

import json
import shutil

import pandas as pd

from class_calibration import file_hash
from classes import ALL_AREAS, MAIN, STATEMENT_ANALYSES
from load_data import OUTPUT_DIR, PROJECT_DIR
from sessions import dataset_name, pool_from_command_line

PENDING = "more than two classes (candidate), intermediate-class check pending"  # as class_rules writes it


def fits_with_statements(model):
    """The (analysis, fit) pairs of a model file that get statements: each area's fit of every
    analysis with statements."""
    pairs = []
    for analysis in STATEMENT_ANALYSES:
        for fit in model["fits"][analysis]:
            if fit != ALL_AREAS:
                pairs.append((analysis, fit))
    return pairs


def frozen_file_names(sessions):
    """The files that freezing the pooled analysis of these sessions copies: its model and its
    statements table, and from two sessions on the two tables of its folds."""
    name = dataset_name(sessions)
    file_names = [f"class_model_{name}.json", f"class_statements_{name}.csv"]
    if len(sessions) > 1:
        file_names = file_names + [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]
    return file_names


def pending_check(statements):
    """Why the statements cannot be frozen while a reading 2 has the intermediate-class check
    pending, or "" if none has. A main version's check is run by intermediate_check.py; that of a
    strict or SNR-only version whose main fit claims fewer than three classes is never run, and a
    dated note settles it. A main version's reason is given before any other's: running the check
    also settles the strict and SNR-only rows of that fit."""
    for row in statements.itertuples():
        if row.reading_2 == PENDING and row.version == MAIN:
            return (
                f"{row.analysis}, {row.fit}: the intermediate-class check is pending: run intermediate_check.py and "
                "class_statements.py again before freezing"
            )
    for row in statements.itertuples():
        if row.reading_2 == PENDING:
            return (
                f"{row.analysis}, {row.fit}, {row.version}: the intermediate-class check is pending, and it is not run on "
                "that version while the main fit claims fewer than three classes: a dated note settles it before freezing"
            )
    return ""


def main(sessions):
    """Copy the pooled analysis's model, its statements table and, from two sessions on, the two
    tables of its folds to models/, and print their SHA-256. It is not frozen if a file is missing
    or was last written under another name (its .unsaved.csv beside it), if its statements table
    holds a reading that failed ("error") or a reading 2 whose intermediate-class check is
    pending, if a row of its folds ended in an error, if the model file was written after the
    statements table or the statements table after a table of the folds (each must be read from
    the files that are frozen), if the model was fitted to other sessions than these (a pool's
    name holds only its first and its last session), or if the table does not hold the
    statements of exactly the model's fits."""
    name = dataset_name(sessions)
    file_names = frozen_file_names(sessions)
    models = PROJECT_DIR / "models"
    models.mkdir(exist_ok=True)
    for file_name in file_names:
        if (models / file_name).exists():
            raise SystemExit(f"models/{file_name} exists: {name} is already frozen")
        if not (OUTPUT_DIR / file_name).exists():
            if file_name.startswith("class_replication_"):  # a table of the folds
                raise SystemExit(f"outputs/{file_name} is missing: run replication.py first")
            raise SystemExit(f"outputs/{file_name} is missing: run the class scripts first")
        if file_name.endswith(".csv"):
            unsaved = OUTPUT_DIR / file_name.replace(".csv", ".unsaved.csv")
            if unsaved.exists():
                raise SystemExit(f"outputs/{unsaved.name} exists: the table was last written under that name, not as the table to freeze")
    statements_path = OUTPUT_DIR / f"class_statements_{name}.csv"
    statements = pd.read_csv(statements_path)
    if (statements.reading_1 == "error").any():
        raise SystemExit("A reading in the statements table failed: run class_statements.py again before freezing")
    reason = pending_check(statements)
    if reason != "":
        raise SystemExit(reason)
    model_path = OUTPUT_DIR / f"class_model_{name}.json"
    if model_path.stat().st_mtime > statements_path.stat().st_mtime:
        raise SystemExit(f"outputs/{model_path.name} was written after the statements table: run class_statements.py again before freezing")
    if len(sessions) > 1:
        for file_name in [f"class_replication_{name}.csv", f"class_replication_summary_{name}.csv"]:  # the folds
            if statements_path.stat().st_mtime > (OUTPUT_DIR / file_name).stat().st_mtime:
                raise SystemExit(
                    f"outputs/{statements_path.name} was written after outputs/{file_name}: run replication.py again "
                    "before freezing"
                )
        fold_rows = pd.read_csv(OUTPUT_DIR / f"class_replication_{name}.csv")
        if fold_rows.verdict.astype(str).str.startswith("error").any():
            raise SystemExit("A row of the folds ended in an error: run replication.py again before freezing")
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)
    if model["sessions"] != list(sessions):
        raise SystemExit(
            f"outputs/{model_path.name} was fitted to {', '.join(model['sessions'])}, not to the pool: "
            "run the class scripts again before freezing"
        )
    if sorted(set(zip(statements.analysis, statements.fit))) != sorted(fits_with_statements(model)):
        raise SystemExit("The statements table does not hold the fits of the model file: run class_statements.py again before freezing")
    for file_name in file_names:
        shutil.copyfile(OUTPUT_DIR / file_name, models / file_name)
        print(f"models/{file_name}: SHA-256 {file_hash('models/' + file_name)}")


if __name__ == "__main__":
    main(pool_from_command_line())
