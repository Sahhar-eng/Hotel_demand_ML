"""Load and validate the H2 (City Hotel) booking dataset."""


from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Exact H2 schema: 31 source variables.
EXPECTED_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "AssignedRoomType", "BookingChanges", "DepositType",
    "Agent", "Company", "DaysInWaitingList", "CustomerType", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "ReservationStatus",
    "ReservationStatusDate",
]

MONTH_TO_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}

# Columns stored as fixed-width strings in the CSV. "NULL" is the file's own
# missing-value marker for Agent / Company.
_STRIP_COLUMNS = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "CustomerType",
    "ReservationStatus", "ArrivalDateMonth", "Agent", "Company",
]


def resolve_data_path(config_path: str | None, cli_path: str | None = None) -> Path:
    """Config value < CLI flag < H2_DATA_PATH env var (most specific wins)."""
    env_path = os.environ.get("H2_DATA_PATH")
    chosen = cli_path or env_path or config_path
    if not chosen:
        raise ValueError("No dataset path given: set paths.data_path in config.yaml, "
                         "pass --data-path, or export H2_DATA_PATH.")
    return Path(chosen).expanduser()


def load_raw(path: str | Path) -> pd.DataFrame:
    
    df = pd.read_csv(path)
    for col in _STRIP_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    for col in ("Agent", "Company"):
        if col in df.columns:
            df[col] = df[col].replace({"NULL": "NONE", "nan": "NONE"})
    if "Country" in df.columns:
        df["Country"] = df["Country"].replace({"nan": "UNK", "": "UNK"})
    return df


def validate_schema(df: pd.DataFrame) -> dict:
    
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    report = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_columns": missing,
        "unexpected_columns": extra,
        "is_h2_schema": not missing and not extra,
        "n_duplicate_rows": int(df.duplicated().sum()),
    }
    if missing:
        raise ValueError(f"Dataset is not the H2 schema, missing columns: {missing}")
    return report


def profile(df: pd.DataFrame) -> pd.DataFrame:
   
    rows = []
    for col in df.columns:
        s = df[col]
        row = {
            "column": col,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(100 * s.isna().mean(), 3),
        }
        if pd.api.types.is_numeric_dtype(s):
            row.update({
                "min": s.min(), "median": s.median(), "mean": round(s.mean(), 3),
                "max": s.max(), "skew": round(s.skew(), 3),
            })
        else:
            top = s.astype(str).value_counts().head(1)
            row["min"] = row["median"] = row["mean"] = row["max"] = row["skew"] = None
            row["most_frequent"] = f"{top.index[0]} ({int(top.iloc[0])})" if len(top) else None
        rows.append(row)
    return pd.DataFrame(rows)
