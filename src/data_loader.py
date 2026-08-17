import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


DEFAULT_DATA_PATH = Path("data")
DEFAULT_FILENAME = "Mall_Customers.csv"
REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]


def normalize_columns(columns: List[str]) -> List[str]:
    cleaned = []
    for col in columns:
        normalized = col.strip()
        # handle common alternate column names (e.g., 'Genre' -> 'Gender')
        if normalized.lower() == "genre":
            normalized = "Gender"
        normalized = normalized.replace(" ", " ")
        cleaned.append(normalized)
    return cleaned


def find_dataset_path(data_dir: Optional[str] = None) -> Path:
    base = Path(data_dir or DEFAULT_DATA_PATH)
    primary = base / DEFAULT_FILENAME
    if primary.exists():
        return primary

    candidates = list(base.glob("*.csv"))
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        f"Dataset CSV not found. Place the Mall Customers CSV in '{base.resolve()}' and name it '{DEFAULT_FILENAME}' or a .csv file."
    )


def load_data(data_dir: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    path = find_dataset_path(data_dir)
    df = pd.read_csv(path)
    df.columns = normalize_columns(list(df.columns))

    summary = {
        "path": str(path.resolve()),
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    summary["invalid_values"] = detect_invalid_values(df)
    return df, summary


def detect_invalid_values(df: pd.DataFrame) -> Dict[str, List[str]]:
    invalid: Dict[str, List[str]] = {}
    if "Age" in df.columns:
        ages = df["Age"]
        invalid_ages = ages[(ages < 0) | (ages > 120)]
        if not invalid_ages.empty:
            invalid["Age"] = ["negative or >120"]

    for col in ["Annual Income (k$)", "Spending Score (1-100)"]:
        if col in df.columns:
            values = df[col]
            lower = 0 if col == "Annual Income (k$)" else 1
            upper = 200 if col == "Annual Income (k$)" else 100
            invalid_values = values[(values < lower) | (values > upper)]
            if not invalid_values.empty:
                invalid[col] = [f"outside [{lower}, {upper}] range"]

    if "Gender" in df.columns:
        genders = df["Gender"].dropna().unique()
        valid_genders = {"Male", "Female", "M", "F", "male", "female"}
        invalid_genders = [g for g in genders if g not in valid_genders]
        if invalid_genders:
            invalid["Gender"] = ["unexpected categories", ",".join(map(str, invalid_genders))]

    return invalid


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns missing from dataset: {missing}. "
            f"Detected columns: {list(df.columns)}"
        )
