"""Smoke tests for the ADR regression module (src/regression/data.py).

Run from the repo root: python -m pytest -q tests
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.regression.data import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    LEAKAGE_DROP,
    NUMERIC_FEATURES,
    TARGET,
    add_features,
    clean,
    get_metrics,
    load_raw,
    make_preprocessor,
    split_temporal_grouped,
)

# The module default is a relative path; anchor it to the repo root so the
# tests work whatever directory pytest is started from.
DATA_PATH = Path(__file__).resolve().parents[1] / "src" / "data" / "raw" / "H2.csv"
SAMPLE_ROWS = 6000


@pytest.fixture(scope="module")
def sample_csv(tmp_path_factory):
    """A few thousand real rows, spread over all years, saved as a small CSV."""
    raw = pd.read_csv(DATA_PATH)
    step = max(1, len(raw) // SAMPLE_ROWS)
    small = raw.iloc[::step].head(SAMPLE_ROWS).reset_index(drop=True)
    path = tmp_path_factory.mktemp("h2_sample") / "H2_sample.csv"
    small.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def raw_frame(sample_csv):
    return load_raw(sample_csv)


@pytest.fixture(scope="module")
def feature_frame(raw_frame):
    cleaned, _ = clean(raw_frame)
    return add_features(cleaned)


def booking_dates(df):
    """Booking-creation date, the same way split_temporal_grouped builds it."""
    return pd.to_datetime(
        dict(year=df["ArrivalDateYear"], month=df["month_num"], day=df["ArrivalDateDayOfMonth"]),
        errors="coerce",
    ) - pd.to_timedelta(df["LeadTime"], unit="D")


def signatures(df):
    """One hash per row over the feature set, so identical bookings share a value."""
    return set(pd.util.hash_pandas_object(df[ALL_FEATURES], index=False))


def assert_no_shared_bookings(left, right, label):
    shared = signatures(left) & signatures(right)
    assert len(shared) == 0, f"{len(shared)} identical bookings appear in both {label}"


# 1. Schema -----------------------------------------------------------------
def test_raw_file_has_every_expected_column(raw_frame):
    assert len(EXPECTED_COLUMNS) == 31
    assert set(EXPECTED_COLUMNS) <= set(raw_frame.columns)
    assert raw_frame.shape[0] > 0


def test_load_raw_rejects_missing_column(sample_csv, tmp_path):
    broken = pd.read_csv(sample_csv).drop(columns=["ReservationStatusDate"])
    broken_path = tmp_path / "H2_broken.csv"
    broken.to_csv(broken_path, index=False)
    with pytest.raises(ValueError, match="Missing H2 columns"):
        load_raw(broken_path)


# 2. Cleaning ---------------------------------------------------------------
def test_clean_drops_nonpositive_adr_and_fills_children():
    tiny = pd.DataFrame({"ADR": [0.0, -5.0, 50.0, 120.0],
                         "Children": [np.nan, 0.0, 2.0, np.nan]})
    out, log = clean(tiny)

    assert out["ADR"].tolist() == [50.0, 120.0]
    assert out["Children"].tolist() == [2.0, 0.0]
    assert log["rows_in"] == 4
    assert log["rows_dropped_adr_nonpos"] == 2
    assert log["children_filled_zero"] == 2
    assert log["rows_out"] == 2


def test_clean_on_real_sample_leaves_positive_adr(feature_frame):
    assert int((feature_frame[TARGET] <= 0).sum()) == 0
    assert int(feature_frame["Children"].isna().sum()) == 0


# 3. Feature engineering ----------------------------------------------------
def test_add_features_produces_every_feature(feature_frame):
    assert set(ALL_FEATURES) <= set(feature_frame.columns)
    assert ALL_FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(set(ALL_FEATURES)) == len(ALL_FEATURES)


# 4. Leakage ----------------------------------------------------------------
def test_no_leakage_columns_in_features(feature_frame):
    assert not set(LEAKAGE_DROP) & set(ALL_FEATURES)
    assert TARGET not in ALL_FEATURES
    assert not set(LEAKAGE_DROP) & set(feature_frame[ALL_FEATURES].columns)


# 5. Split ------------------------------------------------------------------
def test_split_is_temporal_grouped(feature_frame):
    train, val, test = split_temporal_grouped(feature_frame)
    n = len(feature_frame)

    # The sample really does repeat bookings, so the disjointness check bites.
    assert int(feature_frame.duplicated(subset=ALL_FEATURES).sum()) > 0

    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert len(train) + len(val) + len(test) == n
    assert abs(len(train) / n - 0.70) < 0.05
    assert abs(len(val) / n - 0.15) < 0.05
    assert abs(len(test) / n - 0.15) < 0.05

    # Identical bookings must never straddle two splits.
    assert_no_shared_bookings(train, val, "train and val")
    assert_no_shared_bookings(train, test, "train and test")
    assert_no_shared_bookings(val, test, "val and test")

    # Later bookings land in later splits.
    assert booking_dates(train).median() < booking_dates(val).median()
    assert booking_dates(val).median() < booking_dates(test).median()


# 6. Preprocessors ----------------------------------------------------------
@pytest.mark.parametrize("kind", ["linear", "knn", "tree"])
def test_preprocessor_fits_and_keeps_rows(feature_frame, kind):
    X = feature_frame[ALL_FEATURES]
    out = make_preprocessor(kind).fit_transform(X)
    assert out.shape[0] == len(X)


# 7. Full pipeline ----------------------------------------------------------
def test_pipeline_fits_and_predicts(feature_frame):
    X, y = feature_frame[ALL_FEATURES], feature_frame[TARGET]
    pipe = Pipeline([("prep", make_preprocessor("linear")),
                     ("model", Ridge(alpha=1.0))]).fit(X, y)
    pred = pipe.predict(X.head(20))
    assert len(pred) == 20
    assert np.isfinite(pred).all()


# 8. Metrics ----------------------------------------------------------------
def test_get_metrics_on_tiny_example():
    metrics = get_metrics([10.0, 20.0, 30.0, 40.0], [12.0, 18.0, 30.0, 44.0])

    assert set(metrics) == {"mae", "mse", "rmse", "r2"}
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["mse"] == pytest.approx(6.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(6.0), abs=1e-4)
    assert metrics["r2"] == pytest.approx(1 - 24 / 500, abs=1e-4)


def test_get_metrics_perfect_prediction():
    metrics = get_metrics([5.0, 6.0, 7.0], [5.0, 6.0, 7.0])
    assert metrics["mae"] == 0.0 and metrics["rmse"] == 0.0 and metrics["r2"] == 1.0
