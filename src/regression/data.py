"""Shared data loading, cleaning, features, split, preprocessors, and EDA."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer

# Basic settings (no YAML config needed)
SEED = 42
TARGET = "ADR"
DATA_PATH = "src/data/raw/H2.csv"
ARTIFACTS_DIR = Path("artifacts/regression")
OUTPUTS_DIR = Path("results")
FIGURES_DIR = Path("graphs")
WINSOR_QUANTILE = 0.995
TEST_SIZE = 0.15
VAL_SIZE = 0.15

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
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

# Dropped because they are only known after booking (data leakage)
LEAKAGE_DROP = {
    "IsCanceled": "Only known when booking ends (classification target).",
    "ReservationStatus": "Final booking outcome (post-booking).",
    "ReservationStatusDate": "Date of final status (post-booking).",
    "AssignedRoomType": "Room assigned at check-in (post-booking).",
    "BookingChanges": "Changes happen after booking creation.",
    "DaysInWaitingList": "Only known after confirmation finishes.",
}

NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "month_num", "month_sin", "month_cos", "arrival_dow_num", "dow_sin", "dow_cos",
    "StaysInWeekendNights", "StaysInWeekNights", "total_nights",
    "Adults", "Children", "Babies", "total_guests", "has_children",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "prev_success_rate", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "is_agent_booking", "is_company_booking",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType", "Agent", "Company",
]
HIGH_CARDINALITY = ["Country", "Agent", "Company"]
LOW_CARDINALITY = [c for c in CATEGORICAL_FEATURES if c not in HIGH_CARDINALITY]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with how often it appears in the training data."""
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.cols_ = list(df.columns)
        self.maps_ = {c: df[c].value_counts(normalize=True) for c in self.cols_}
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([df[c].map(self.maps_[c]).fillna(0.0).to_numpy() for c in self.cols_])


def ensure_dirs():
    (ARTIFACTS_DIR / "models").mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_raw(path=DATA_PATH):
    """Load H2.csv, clean whitespace/missing markers, and check the 31 columns."""
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing H2 columns: {missing}")

    strip_cols = CATEGORICAL_FEATURES + ["AssignedRoomType", "ReservationStatus"]
    for col in strip_cols:
        df[col] = df[col].astype(str).str.strip()
    for col in ("Agent", "Company"):
        df[col] = df[col].replace({"NULL": "NONE", "nan": "NONE"})
    df["Country"] = df["Country"].replace({"nan": "UNK", "": "UNK"})
    return df


def clean(df):
    """Fill missing Children with 0 and remove non-positive ADR rows."""
    df = df.copy()
    log = {"rows_in": len(df), "duplicates_kept": int(df.duplicated().sum())}
    log["children_filled_zero"] = int(df["Children"].isna().sum())
    df["Children"] = df["Children"].fillna(0)
    df = df[df[TARGET] > 0].reset_index(drop=True)
    log["rows_dropped_adr_nonpos"] = log["rows_in"] - len(df)
    log["rows_out"] = len(df)
    return df, log


def add_features(df):
    """Create booking-time features (safe: no post-booking columns used)."""
    out = df.copy()
    out["month_num"] = out["ArrivalDateMonth"].map(MONTH_TO_NUM).astype(float)
    out["month_sin"] = np.sin(2 * np.pi * out["month_num"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month_num"] / 12.0)

    arrival = pd.to_datetime(
        dict(year=out["ArrivalDateYear"], month=out["month_num"], day=out["ArrivalDateDayOfMonth"]),
        errors="coerce",
    )
    out["arrival_dow_num"] = arrival.dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * out["arrival_dow_num"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["arrival_dow_num"] / 7.0)

    out["total_nights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
    out["total_guests"] = out["Adults"] + out["Children"] + out["Babies"]
    out["has_children"] = ((out["Children"] + out["Babies"]) > 0).astype(int)
    denom = out["PreviousBookingsNotCanceled"] + out["PreviousCancellations"]
    out["prev_success_rate"] = np.where(denom > 0, out["PreviousBookingsNotCanceled"] / denom, 0.0)
    out["is_agent_booking"] = (out["Agent"] != "NONE").astype(int)
    out["is_company_booking"] = (out["Company"] != "NONE").astype(int)
    return out


def split_temporal_grouped(df):
    """Split 70/15/15 by booking date, keeping identical bookings in the same split."""
    dates = pd.to_datetime(
        dict(year=df["ArrivalDateYear"], month=df["month_num"], day=df["ArrivalDateDayOfMonth"]),
        errors="coerce",
    ) - pd.to_timedelta(df["LeadTime"], unit="D")
    sig = pd.util.hash_pandas_object(df[ALL_FEATURES], index=False).to_numpy()
    groups = pd.DataFrame({"sig": sig, "date": dates}).groupby("sig").agg(
        date=("date", "min"), n=("date", "size")
    ).sort_values("date", kind="mergesort")

    def latest_groups(g, n_target):
        ok = np.where(g["n"][::-1].cumsum()[::-1].to_numpy() >= n_target)[0]
        return set(g.index[int(ok.max()):]) if len(ok) else set()

    test_sigs = latest_groups(groups, round(len(df) * TEST_SIZE))
    val_sigs = latest_groups(groups.drop(index=list(test_sigs)), round(len(df) * VAL_SIZE))
    is_test = np.isin(sig, list(test_sigs))
    is_val = np.isin(sig, list(val_sigs))
    return df[~is_test & ~is_val], df[is_val], df[is_test]


def prepare_data(data_path=DATA_PATH):
    """Load, clean, engineer features, split, and clip outliers using train bound only."""
    cleaned, clean_log = clean(load_raw(data_path))
    frame = add_features(cleaned)[ALL_FEATURES + [TARGET]]
    train_df, val_df, test_df = split_temporal_grouped(frame)

    # Fit upper outlier bound on TRAIN only to prevent leakage
    upper = float(train_df[TARGET].quantile(WINSOR_QUANTILE))
    return {
        "train": (train_df[ALL_FEATURES], train_df[TARGET].clip(upper=upper)),
        "val": (val_df[ALL_FEATURES], val_df[TARGET].clip(upper=upper)),
        "test": (test_df[ALL_FEATURES], test_df[TARGET].clip(upper=upper)),
        "upper_bound": upper,
        "clean_log": clean_log,
    }


def make_preprocessor(kind):
    """Return a scikit-learn preprocessor fitted only inside a Pipeline."""
    if kind == "linear":
        num = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                          subsample=200_000, random_state=SEED)),
        ])
        cat = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
        ])
        return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)],
                                 remainder="drop", verbose_feature_names_out=False)

    if kind == "knn":
        num = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                          subsample=200_000, random_state=SEED)),
        ])
        low = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)),
        ])
        high = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("freq", FrequencyEncoder())])
        return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("low", low, LOW_CARDINALITY), ("high", high, HIGH_CARDINALITY)],
                                 remainder="drop", verbose_feature_names_out=False)

    # Tree models do not need feature scaling
    num = SimpleImputer(strategy="median")
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)],
                             remainder="drop", verbose_feature_names_out=False)


def get_metrics(y_true, y_pred):
    """Return the required regression metrics: MAE, MSE, RMSE, R2."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def save_rows(path, rows, key_cols):
    """Append/update rows in a CSV file without duplicating keys."""
    df = pd.DataFrame(rows)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        df = df.drop_duplicates(subset=key_cols, keep="last")
    df.to_csv(path, index=False)


def save_model_run(name, baseline_pipe, tuned_search, X_tr, y_tr, X_val, y_val,
                   base_time, tune_time):
    """Shared helper: save baseline + tuned models, CV results, and validation metrics."""
    ensure_dirs()
    joblib.dump(baseline_pipe, ARTIFACTS_DIR / "models" / f"{name}_baseline.joblib")
    joblib.dump(tuned_search.best_estimator_, ARTIFACTS_DIR / "models" / f"{name}_tuned.joblib")

    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in tuned_search.best_params_.items()}
    cv_rmse = round(float(-tuned_search.best_score_), 4)
    cv_std = round(float(tuned_search.cv_results_["std_test_score"][tuned_search.best_index_]), 4)

    base_m = get_metrics(y_val, baseline_pipe.predict(X_val))
    tuned_m = get_metrics(y_val, tuned_search.best_estimator_.predict(X_val))

    rows = [
        {"model": name, "config": "baseline", "n_train_used": len(X_tr), "train_time_s": round(base_time, 2),
         "cv_rmse_mean": None, "cv_rmse_std": None, "best_params": "default", **base_m},
        {"model": name, "config": "tuned", "n_train_used": len(X_tr), "train_time_s": round(tune_time, 2),
         "cv_rmse_mean": cv_rmse, "cv_rmse_std": cv_std, "best_params": json.dumps(best_params), **tuned_m},
    ]
    save_rows(OUTPUTS_DIR / "metrics_validation.csv", rows, ["model", "config"])

    # Save tuning results table and plot
    cv_df = pd.DataFrame(tuned_search.cv_results_)
    cv_df["cv_rmse_mean"] = -cv_df["mean_test_score"]
    cv_df[["params", "rank_test_score", "cv_rmse_mean", "std_test_score", "mean_fit_time"]].sort_values(
        "rank_test_score"
    ).to_csv(OUTPUTS_DIR / f"tuning_results_{name}.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.scatter(cv_df["rank_test_score"], cv_df["cv_rmse_mean"])
    plt.xlabel("Candidate rank (1 = best)")
    plt.ylabel("Mean CV RMSE")
    plt.title(f"{name}: tuning results")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"tuning_{name}.png", dpi=120)
    plt.close()

    print(f"[{name}] baseline val RMSE={base_m['rmse']} | tuned val RMSE={tuned_m['rmse']} "
          f"| CV RMSE={cv_rmse} | params={best_params}")
    return rows


def make_cv(n_splits=3):
    return KFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def analyze(data_path=DATA_PATH):
    """Run EDA: save profile, summary stats, leakage audit, and exploratory plots."""
    ensure_dirs()
    raw = load_raw(data_path)
    cleaned, log = clean(raw)

    # Profile table
    prof = []
    for col in raw.columns:
        s = raw[col]
        row = {"column": col, "dtype": str(s.dtype), "n_unique": s.nunique(),
               "n_missing": int(s.isna().sum()), "pct_missing": round(100 * s.isna().mean(), 3)}
        if pd.api.types.is_numeric_dtype(s):
            row.update({"min": s.min(), "median": s.median(), "mean": round(s.mean(), 3),
                        "max": s.max(), "skew": round(s.skew(), 3)})
        prof.append(row)
    pd.DataFrame(prof).to_csv(OUTPUTS_DIR / "data_profile.csv", index=False)
    pd.DataFrame([log]).to_csv(OUTPUTS_DIR / "cleaning_log.csv", index=False)

    # EDA summary & leakage audit
    summary = [
        ("rows", len(raw)), ("duplicates", int(raw.duplicated().sum())),
        ("adr_zero", int((raw[TARGET] == 0).sum())), ("adr_negative", int((raw[TARGET] < 0).sum())),
        ("adr_median", float(raw[TARGET].median())), ("adr_max", float(raw[TARGET].max())),
        ("adr_skew", round(float(raw[TARGET].skew()), 3)),
    ]
    pd.DataFrame(summary, columns=["metric", "value"]).to_csv(OUTPUTS_DIR / "eda_summary.csv", index=False)

    audit = [{"column": c, "status": "drop_leakage" if c in LEAKAGE_DROP else ("target" if c == TARGET else "keep"),
              "reason": LEAKAGE_DROP.get(c, "Target variable" if c == TARGET else "Known at booking time")}
             for c in raw.columns]
    pd.DataFrame(audit).to_csv(OUTPUTS_DIR / "leakage_audit.csv", index=False)

    # Exploratory plots
    upper = float(cleaned[TARGET].quantile(WINSOR_QUANTILE))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(cleaned[TARGET].clip(upper=cleaned[TARGET].quantile(0.999)), bins=60)
    ax[0].set_title("ADR Distribution")
    ax[1].boxplot(cleaned[TARGET].values)
    ax[1].axhline(upper, color="red", ls="--", label=f"upper={upper:.1f}")
    ax[1].set_title("ADR Boxplot")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_adr_distribution.png", dpi=120)
    plt.close()

    for fname, col in [("02_adr_by_segment.png", "MarketSegment"), ("03_adr_by_room_type.png", "ReservedRoomType")]:
        grp = cleaned.groupby(col)[TARGET].median().sort_values(ascending=False).head(10)
        plt.figure(figsize=(8, 4))
        grp.plot(kind="bar")
        plt.ylabel("Median ADR")
        plt.title(f"Median ADR by {col}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / fname, dpi=120)
        plt.close()

    print(f"[analyze] rows={len(raw)}, after_cleaning={len(cleaned)}, winsor_upper={upper:.2f}")
