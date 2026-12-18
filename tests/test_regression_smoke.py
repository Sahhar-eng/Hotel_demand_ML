"""Smoke tests: the regression pipeline runs end to end. Run: pytest -q tests/"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regression.load_data import validate_schema
from src.regression.build_features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                                         build_feature_frame,
                                         build_preprocessor)
from src.regression.preprocess import TargetWinsorizer, clean, split_data

DATA_PATH = "src/data/raw/H2.csv"


@pytest.fixture(scope="module")
def sample_frame():
    raw = pd.read_csv(DATA_PATH, nrows=4000)
    cfg = {"data": {"leakage_drop": ["IsCanceled", "ReservationStatus",
                                     "ReservationStatusDate", "AssignedRoomType",
                                     "BookingChanges", "DaysInWaitingList"],
                    "drop_nonpositive_target": True, "drop_duplicates": False},
           "seed": 0}
    cleaned, _ = clean(raw, cfg)
    return build_feature_frame(cleaned, cfg)


def test_schema_is_h2():
    assert validate_schema(pd.read_csv(DATA_PATH, nrows=50))["is_h2_schema"]


def test_no_leaky_columns_in_features(sample_frame):
    leaky = {"ReservationStatus", "ReservationStatusDate", "IsCanceled",
             "AssignedRoomType", "BookingChanges", "DaysInWaitingList"}
    assert not leaky & set(sample_frame.columns)


def test_split_keeps_duplicates_together(sample_frame):
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    cfg = {"seed": 0, "split": {"strategy": "random",
                                "group_by_duplicates": True,
                                "test_size": 0.2, "val_size": 0.2}}
    parts = split_data(sample_frame, cfg, feature_columns=cols)
    sig = {k: set(pd.util.hash_pandas_object(p[cols], index=False))
           for k, p in parts.items() if k in ("train", "val", "test")}
    assert not (sig["train"] & sig["test"])
    assert not (sig["train"] & sig["val"])


def test_winsorizer_clips_above_train_bound():
    w = TargetWinsorizer(0.5).fit(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert w.transform(pd.Series([1.0, 1000.0])).max() == w.upper_bound_


@pytest.mark.parametrize("kind", ["linear", "knn", "tree"])
def test_preprocessor_fits_and_transforms(sample_frame, kind):
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    out = build_preprocessor(kind, seed=0).fit_transform(sample_frame[cols])
    assert out.shape[0] == len(sample_frame)


def test_pipeline_fits_and_predicts(sample_frame):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X, y = sample_frame[cols], sample_frame["ADR"]
    pipe = Pipeline([("prep", build_preprocessor("linear", seed=0)),
                     ("model", Ridge(alpha=1.0))]).fit(X, y)
    pred = pipe.predict(X.head(20))
    assert len(pred) == 20 and np.isfinite(pred).all()
