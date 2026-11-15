"""Freeze Objective 1's pooled analysis (analysis_plan.md, rule 14) before a new session is opened:
copy its model and its statements table from outputs/ to models/, and print the SHA-256 of each
for analysis_plan.md. An analysis is frozen once: a file already in models/ is not replaced."""

import json
import shutil

import pandas as pd

from class_calibration import file_hash
from classes import ALL_AREAS, STATEMENT_ANALYSES
from load_data import OUTPUT_DIR, PROJECT_DIR
from sessions import dataset_name, pool_from_command_line


def fits_with_statements(model):
    """The (analysis, fit) pairs of a model file that get statements: each area's fit of every
    analysis with statements."""
    pairs = []
    for analysis in STATEMENT_ANALYSES:
        for fit in model["fits"][analysis]:
            if fit != ALL_AREAS:
                pairs.append((analysis, fit))
    return pairs


def main(sessions):
    """Copy the pooled analysis's model and statements table to models/ and print their SHA-256.
    It is not frozen if its statements table holds a reading that failed ("error"), if the
    statements were last written under another name (class_statements_<name>.unsaved.csv), if
    the model file was written after the statements table (the statements must be read from the
    model that is frozen), if the model was fitted to other sessions than these (a pool's name
    holds only its first and its last session), or if the table does not hold the statements of
    exactly the model's fits."""
    name = dataset_name(sessions)
    file_names = [f"class_model_{name}.json", f"class_statements_{name}.csv"]
    models = PROJECT_DIR / "models"
    models.mkdir(exist_ok=True)
    for file_name in file_names:
        if (models / file_name).exists():
            raise SystemExit(f"models/{file_name} exists: {name} is already frozen")
        if not (OUTPUT_DIR / file_name).exists():
            raise SystemExit(f"outputs/{file_name} is missing: run classes.py and class_statements.py first")
    statements = pd.read_csv(OUTPUT_DIR / f"class_statements_{name}.csv")
    if (statements.reading_1 == "error").any():
        raise SystemExit("A reading in the statements table failed: run class_statements.py again before freezing")
    unsaved = OUTPUT_DIR / f"class_statements_{name}.unsaved.csv"
    if unsaved.exists():
        raise SystemExit(f"outputs/{unsaved.name} exists: the statements were last written under that name, not as the table to freeze")
    model_path = OUTPUT_DIR / f"class_model_{name}.json"
    if model_path.stat().st_mtime > (OUTPUT_DIR / f"class_statements_{name}.csv").stat().st_mtime:
        raise SystemExit(f"outputs/{model_path.name} was written after the statements table: run class_statements.py again before freezing")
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
