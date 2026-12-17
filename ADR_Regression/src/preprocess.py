
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

TARGET = "ADR"

_MONTHS = {"January": 1, "February": 2, "March": 3, "April": 4, "May": 5,
           "June": 6, "July": 7, "August": 8, "September": 9, "October": 10,
           "November": 11, "December": 12}


class TargetWinsorizer:

    def __init__(self, upper_quantile: float = 0.995):
        self.upper_quantile = upper_quantile
        self.upper_bound_: float | None = None
        self.n_clipped_: int = 0

    def fit(self, y: pd.Series) -> "TargetWinsorizer":
        self.upper_bound_ = float(np.quantile(np.asarray(y, dtype=float),
                                              self.upper_quantile))
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        if self.upper_bound_ is None:
            raise RuntimeError("TargetWinsorizer is not fitted")
        y = pd.Series(y).astype(float)
        self.n_clipped_ = int((y > self.upper_bound_).sum())
        return y.clip(upper=self.upper_bound_)

    def fit_transform(self, y: pd.Series) -> pd.Series:
        return self.fit(y).transform(y)

    def state(self) -> dict:
        return {"upper_quantile": self.upper_quantile,
                "upper_bound": self.upper_bound_}


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    log: dict = {"rows_in": int(len(df))}

    if cfg["data"].get("drop_duplicates", False):
        before = len(df)
        df = df.drop_duplicates()
        log["rows_dropped_duplicates"] = int(before - len(df))
    else:
        log["rows_dropped_duplicates"] = 0
        log["duplicate_rows_retained"] = int(df.duplicated().sum())

    
    n_child_na = int(df["Children"].isna().sum())
    df = df.assign(Children=df["Children"].fillna(0))
    log["children_missing_filled_zero"] = n_child_na

  
    if cfg["data"].get("drop_nonpositive_target", True):
        before = len(df)
        df = df[df[TARGET] > 0]
        log["rows_dropped_nonpositive_adr"] = int(before - len(df))
    else:
        log["rows_dropped_nonpositive_adr"] = 0

    log["rows_out"] = int(len(df))
    return df.reset_index(drop=True), log


def arrival_date(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(dict(year=df["ArrivalDateYear"],
                               month=df["ArrivalDateMonth"].map(_MONTHS),
                               day=df["ArrivalDateDayOfMonth"]), errors="coerce")


def booking_date(df: pd.DataFrame) -> pd.Series:
    return arrival_date(df) - pd.to_timedelta(df["LeadTime"], unit="D")


def duplicate_signature(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(df[feature_columns], index=False).to_numpy()


def _suffix_split(groups: pd.DataFrame, n_target: int) -> set:
    cum_from_latest = groups["n"][::-1].cumsum()[::-1].to_numpy()
    ok = np.where(cum_from_latest >= n_target)[0]
    if len(ok) == 0:
        return set()
    return set(groups.index[int(ok.max()):])


def split_data(df: pd.DataFrame, cfg: dict,
               feature_columns: list[str] | None = None) -> dict[str, pd.DataFrame]:
  
    seed = int(cfg["seed"])
    test_size = float(cfg["split"]["test_size"])
    val_size = float(cfg["split"]["val_size"])
    strategy = cfg["split"].get("strategy", "temporal")
    grouped = cfg["split"].get("group_by_duplicates", True)

    sig = (duplicate_signature(df, feature_columns) if (grouped and feature_columns)
           else np.arange(len(df)))
    n = len(df)
    n_test = int(round(n * test_size))
    n_val = int(round(n * val_size))

    if strategy == "temporal":
        dates = booking_date(df)
        groups = (pd.DataFrame({"sig": sig, "date": dates})
                    .groupby("sig")
                    .agg(date=("date", "min"), n=("date", "size"))
                    .sort_values("date", kind="mergesort"))
        test_sigs = _suffix_split(groups, n_test)
        remaining = groups.loc[~groups.index.isin(test_sigs)]
        val_sigs = _suffix_split(remaining, n_val)
        is_test = np.isin(sig, list(test_sigs))
        is_val = np.isin(sig, list(val_sigs))
        is_train = ~is_test & ~is_val
        return {"train": df[is_train], "val": df[is_val], "test": df[is_test],
                "strategy": strategy + ("_grouped" if grouped else "")}

    if grouped:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        rest_idx, test_idx = next(gss.split(df, groups=sig))
        rest = df.iloc[rest_idx]
        rel_val = val_size / (1.0 - test_size)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
        tr_idx, va_idx = next(gss2.split(rest, groups=sig[rest_idx]))
        return {"train": rest.iloc[tr_idx], "val": rest.iloc[va_idx],
                "test": df.iloc[test_idx], "strategy": "random_grouped"}

    train_val, test = train_test_split(df, test_size=test_size,
                                       random_state=seed, shuffle=True)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val,
                                  random_state=seed, shuffle=True)
    return {"train": train, "val": val, "test": test, "strategy": "random"}


def eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("rows", len(df)),
        ("duplicate_rows", int(df.duplicated().sum())),
        ("adr_zero_rows", int((df["ADR"] == 0).sum())),
        ("adr_negative_rows", int((df["ADR"] < 0).sum())),
        ("adr_min", float(df["ADR"].min())),
        ("adr_p50", float(df["ADR"].median())),
        ("adr_p99", float(df["ADR"].quantile(0.99))),
        ("adr_p995", float(df["ADR"].quantile(0.995))),
        ("adr_max", float(df["ADR"].max())),
        ("adr_rows_above_500", int((df["ADR"] > 500).sum())),
        ("adr_skew", float(df["ADR"].skew())),
        ("nights_zero_both", int(((df["StaysInWeekendNights"] + df["StaysInWeekNights"]) == 0).sum())),
        ("adults_zero", int((df["Adults"] == 0).sum())),
        ("country_unknown", int((df["Country"].astype(str) == "UNK").sum())),
        ("agent_none", int((df["Agent"].astype(str) == "NONE").sum())),
        ("company_none", int((df["Company"].astype(str) == "NONE").sum())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])
