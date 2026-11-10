"""Freeze a round of the class analysis (analysis_plan.md, Objective 1, rule 14): copy its model
and its statements table from outputs/ to models/, and print the SHA-256 of each for
analysis_plan.md. A round is frozen once: a file already in models/ is not replaced."""

import shutil

import pandas as pd

from class_calibration import file_hash
from load_data import OUTPUT_DIR, PROJECT_DIR
from sessions import dataset_name, sessions_from_command_line


def main(sessions):
    """Copy the round's model and statements table to models/ and print their SHA-256. A round
    whose statements table holds a reading that failed ("error") is not frozen."""
    name = dataset_name(sessions)
    file_names = [f"class_model_{name}.json", f"class_statements_{name}.csv"]
    models = PROJECT_DIR / "models"
    models.mkdir(exist_ok=True)
    for file_name in file_names:
        if (models / file_name).exists():
            raise SystemExit(f"models/{file_name} exists: the round {name} is already frozen")
        if not (OUTPUT_DIR / file_name).exists():
            raise SystemExit(f"outputs/{file_name} is missing: run classes.py and class_statements.py first")
    statements = pd.read_csv(OUTPUT_DIR / f"class_statements_{name}.csv")
    if (statements.reading_1 == "error").any():
        raise SystemExit("A reading in the statements table failed: run class_statements.py again before freezing")
    for file_name in file_names:
        shutil.copyfile(OUTPUT_DIR / file_name, models / file_name)
        print(f"models/{file_name}: SHA-256 {file_hash('models/' + file_name)}")


if __name__ == "__main__":
    main(sessions_from_command_line())
