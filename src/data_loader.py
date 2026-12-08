from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "german_credit_data.csv"
TARGET_COLUMN = "Risk"
NUMERIC_FEATURES = ["Age", "Credit amount", "Duration"]
CATEGORICAL_FEATURES = [
    "Sex",
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_MAPPING = {"good": 0, "bad": 1}


def load_dataset(path=DATA_PATH):
    """Load and validate the source CSV, excluding any row-index column."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. Letakkan CSV di folder data/."
        )

    dataframe = pd.read_csv(path, na_values=["NA", "N/A", ""])
    index_columns = [
        column
        for column in dataframe.columns
        if column.lower().startswith("unnamed:")
    ]
    dataframe = dataframe.drop(columns=index_columns)

    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak lengkap: " + ", ".join(sorted(missing_columns))
        )

    dataframe = dataframe[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    dataframe["Job"] = dataframe["Job"].astype("string")
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype("string").str.lower()

    unexpected_targets = set(dataframe[TARGET_COLUMN].dropna().unique()).difference(
        TARGET_MAPPING
    )
    if unexpected_targets:
        raise ValueError(
            "Nilai Risk tidak dikenal: " + ", ".join(sorted(unexpected_targets))
        )
    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError("Kolom Risk berisi nilai kosong.")

    return dataframe
