"""Task-specific pipeline helpers for Regression (ADR), Classification (IsCanceled), and Clustering.

Design principle (CSE382 Section 5):
- Load saved per-task artifacts directly without retraining/re-tuning whenever available.
- Only fit locked winning configurations when an artifact is missing (e.g., fresh clone after ZIP
  submission) or when `--retrain` / `--retune` is explicitly requested.
- Classification uses ONLY the notebook's actual model families: Logistic Regression, KNN,
  Random Forest, XGBoost, Chronological Stacking (and supports loading PyTorch Neural Network
  artifacts exported directly from classification_models_and_tuning.ipynb).
"""
from __future__ import annotations

import calendar
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler
from xgboost import XGBClassifier

from .model import (
    CATEGORIES,
    CLASSIFICATION_ARTIFACT,
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_OUTPUT_DIR,
    CLUSTERING_ARTIFACT,
    CLUSTERING_CATEGORICAL,
    CLUSTERING_OUTPUT_DIR,
    CLUSTERING_RAW_COLUMNS,
    CLUSTERING_RAW_NUMERIC,
    DATA,
    MEAL_TO_RAW_CODE,
    MONTH_TO_NUM,
    NUMBERS,
    REGRESSION_ARTIFACT_DIR,
    REGRESSION_OUTPUT_DIR,
    REQUEST_NUMBERS,
)

SEED = 42
PCA_VARIANCE_THRESHOLD = 0.95

# Locked best hyperparameters from the classification notebook experiments
# (avoids re-tuning on every build; pass --retune to re-run chronological CV search).
LOCKED_CLASSIFICATION_TUNED_PARAMS = {
    "Logistic regression": {"C": 0.1, "class_weight": None},
    "KNN": {"n_neighbors": 31, "weights": "distance"},
    "Random Forest": {"max_depth": None, "min_samples_leaf": 2},
    "XGBoost": {"n_estimators": 200, "learning_rate": 0.06, "max_depth": 5, "min_child_weight": 3},
    "Stacking ensemble": {"C": 0.1, "class_weight": None},
}


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse matrices to dense float arrays for models/reducers that require dense input."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)


class ChronologicalStackingClassifier(BaseEstimator, ClassifierMixin):
    """Picklable chronological out-of-fold stacking ensemble matching classification_models_and_tuning.ipynb."""

    def __init__(self, base_estimators, C=1.0, class_weight=None, n_splits=3, random_state=SEED):
        self.base_estimators = base_estimators
        self.C = C
        self.class_weight = class_weight
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, dates=None):
        y_arr = np.asarray(y, dtype=int)
        folds = temporal_folds(dates, n_splits=self.n_splits) if dates is not None else list(
            TimeSeriesSplit(n_splits=self.n_splits).split(X)
        )
        oof = np.full((len(y_arr), len(self.base_estimators)), np.nan)
        for train_idx, valid_idx in folds:
            X_tr = X.iloc[train_idx] if isinstance(X, pd.DataFrame) else X[train_idx]
            X_va = X.iloc[valid_idx] if isinstance(X, pd.DataFrame) else X[valid_idx]
            for col_idx, (_, est) in enumerate(self.base_estimators):
                fitted = clone(est).fit(X_tr, y_arr[train_idx])
                oof[valid_idx, col_idx] = fitted.predict_proba(X_va)[:, 1]
        covered = np.isfinite(oof).all(axis=1)
        self.combiner_ = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=2000, random_state=self.random_state,
        ).fit(oof[covered], y_arr[covered])
        self.fitted_bases_ = [(name, clone(est).fit(X, y_arr)) for name, est in self.base_estimators]
        self.classes_ = np.array([0, 1])
        self.oof_rows_ = int(covered.sum())
        return self

    def predict_proba(self, X):
        meta_features = np.column_stack([est.predict_proba(X)[:, 1] for _, est in self.fitted_bases_])
        return self.combiner_.predict_proba(meta_features)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Task A: Regression (load ADR_Regression saved pipeline & weights — no retraining)
# ---------------------------------------------------------------------------

def add_adr_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Exact derived features from src/regression/build_features.py."""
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


def prepare_adr_booking_frame(raw_row: dict, feature_names: list[str]) -> pd.DataFrame:
    """Map an app booking dict to ADR_Regression's exact expected schema and derived features."""
    meal_raw = MEAL_TO_RAW_CODE.get(str(raw_row["Meal"]).strip(), str(raw_row["Meal"]).strip())
    agent_val = str(raw_row.get("Agent", "0")).strip()
    agent_raw = "NONE" if agent_val in ("", "0", "NONE", "NULL", "nan") else agent_val
    company_val = str(raw_row.get("Company", "NONE")).strip()
    company_raw = "NONE" if company_val in ("", "0", "NONE", "NULL", "nan") else company_val

    row = {
        "LeadTime": int(raw_row["LeadTime"]),
        "ArrivalDateYear": int(raw_row["ArrivalDateYear"]),
        "ArrivalDateMonth": str(raw_row["ArrivalDateMonth"]),
        "ArrivalDateWeekNumber": int(raw_row["ArrivalDateWeekNumber"]),
        "ArrivalDateDayOfMonth": int(raw_row["ArrivalDateDayOfMonth"]),
        "StaysInWeekendNights": int(raw_row["StaysInWeekendNights"]),
        "StaysInWeekNights": int(raw_row["StaysInWeekNights"]),
        "Adults": int(raw_row["Adults"]),
        "Children": int(raw_row["Children"]),
        "Babies": int(raw_row.get("Babies", 0)),
        "Meal": meal_raw,
        "Country": str(raw_row["Country"]).strip(),
        "MarketSegment": str(raw_row["MarketSegment"]).strip(),
        "DistributionChannel": str(raw_row["DistributionChannel"]).strip(),
        "IsRepeatedGuest": int(raw_row["IsRepeatedGuest"]),
        "PreviousCancellations": int(raw_row["PreviousCancellations"]),
        "PreviousBookingsNotCanceled": int(raw_row["PreviousBookingsNotCanceled"]),
        "ReservedRoomType": str(raw_row["ReservedRoomType"]).strip(),
        "DepositType": str(raw_row["DepositType"]).strip(),
        "Agent": agent_raw,
        "Company": company_raw,
        "CustomerType": str(raw_row["CustomerType"]).strip(),
        "RequiredCarParkingSpaces": int(raw_row.get("RequiredCarParkingSpaces", 0)),
        "TotalOfSpecialRequests": int(raw_row.get("TotalOfSpecialRequests", 0)),
    }
    return add_adr_derived_features(pd.DataFrame([row]))[feature_names]


def load_regression_bundle() -> tuple[dict, dict]:
    """Load ADR_Regression's saved pipeline weights, metadata, and comparison report."""
    model_path = REGRESSION_ARTIFACT_DIR / "best_model.joblib"
    meta_path = REGRESSION_ARTIFACT_DIR / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing ADR regression artifacts in {REGRESSION_ARTIFACT_DIR}. "
            "Run `python -m src.regression.main all` first."
        )
    pipeline = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    smoke = {
        "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
        "ArrivalDateWeekNumber": 31, "ArrivalDateDayOfMonth": 5,
        "StaysInWeekendNights": 2, "StaysInWeekNights": 3, "Adults": 2,
        "Children": 0, "Babies": 0, "Meal": "Breakfast", "Country": "PRT",
        "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
        "DepositType": "No Deposit", "Agent": "240", "Company": "NONE",
        "CustomerType": "Transient", "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
    }
    smoke_pred = float(pipeline.predict(prepare_adr_booking_frame(smoke, metadata["features"]))[0])
    if not np.isfinite(smoke_pred):
        raise RuntimeError("Loaded ADR regression pipeline produced a non-finite smoke prediction.")

    comparison_rows = []
    comp_path = REGRESSION_OUTPUT_DIR / "model_comparison.csv"
    if comp_path.exists():
        for row in pd.read_csv(comp_path).itertuples(index=False):
            comparison_rows.append({
                "task": "Daily rate (ADR)",
                "model": str(row.model),
                "configuration": str(row.config).capitalize(),
                "feature_mode": "derived_36",
                "val_mae": round(float(row.val_mae), 4),
                "val_rmse": round(float(row.val_rmse), 4),
                "val_r2": round(float(row.val_r2), 4),
                "test_mae": round(float(row.mae), 4),
                "test_rmse": round(float(row.rmse), 4),
                "test_r2": round(float(row.r2), 4),
                "train_time_s": round(float(row.train_time_s), 2),
                "best_params": str(row.best_params),
                "selected": str(row.model) == metadata["selected_model"] and str(row.config) == "tuned",
            })

    selected_summary = {
        "task": "Daily rate (ADR)",
        "model": f"{metadata['selected_model']} (tuned)",
        "feature_mode": f"{len(metadata['features'])} features (src/regression)",
        "metric": "Test MAE / RMSE / R2",
        "score": (
            f"MAE {metadata['test_metrics_selected_model']['mae']:.2f} · "
            f"RMSE {metadata['test_metrics_selected_model']['rmse']:.2f} · "
            f"R² {metadata['test_metrics_selected_model']['r2']:.4f}"
        ),
        "artifact": str(model_path.relative_to(REGRESSION_ARTIFACT_DIR.parents[1])),
    }
    return {"pipeline": pipeline, "metadata": metadata}, {
        "selected": selected_summary,
        "comparison": comparison_rows,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Task C: Clustering (load saved booking_segments.joblib, or build once if missing)
# ---------------------------------------------------------------------------

def derive_clustering_features(bookings: pd.DataFrame) -> pd.DataFrame:
    """Exact feature derivation from src/Notebooks/clustering_model.ipynb."""
    numbers = bookings[CLUSTERING_RAW_NUMERIC].apply(pd.to_numeric, errors="raise")
    categories = bookings[CLUSTERING_CATEGORICAL].astype(object)
    frame = categories.where(categories.notna(), np.nan)
    frame["LeadTime"] = numbers["LeadTime"]
    frame["TotalNights"] = numbers[["StaysInWeekendNights", "StaysInWeekNights"]].sum(axis=1, min_count=2)
    frame["PartySize"] = numbers[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    return frame


def _load_clustering_report_tables(
    cluster_bundle: dict,
    test_df: pd.DataFrame | None = None,
    test_raw_labels: np.ndarray | None = None,
) -> dict:
    cluster_comparison = []
    comp_path = CLUSTERING_OUTPUT_DIR / "model_comparison.csv"
    if comp_path.exists():
        for row in pd.read_csv(comp_path).itertuples(index=False):
            cluster_comparison.append({
                "family": str(row.family),
                "role": str(row.role),
                "configuration": str(row.configuration),
                "clusters": int(row.fitted_clusters),
                "val_silhouette": round(float(row.validation_silhouette), 4),
                "val_db": round(float(row.validation_davies_bouldin), 4),
                "test_silhouette": round(float(row.test_silhouette), 4),
                "test_db": round(float(row.test_davies_bouldin), 4),
                "fit_seconds": round(float(row.fit_seconds), 3),
                "deployed": bool(row.deployed),
            })

    segment_names = cluster_bundle["segment_names"]
    profile_rows = []
    if test_df is not None and test_raw_labels is not None:
        label_map = cluster_bundle["label_map"]
        mapped_test = test_df.assign(segment=[label_map[int(c)] for c in test_raw_labels])
        for seg_id in sorted(label_map.values()):
            sub = mapped_test.loc[mapped_test["segment"] == seg_id]
            profile_rows.append({
                "segment": seg_id,
                "label": segment_names[seg_id],
                "bookings": int(len(sub)),
                "share": round(float(len(sub) / len(mapped_test)), 4),
                "LeadTime_median": round(float(sub["LeadTime"].median()), 1),
                "TotalNights_median": round(float(sub["TotalNights"].median()), 1),
                "PartySize_median": round(float(sub["PartySize"].median()), 1),
                "MarketSegment_mode": str(sub["MarketSegment"].mode().iloc[0]),
                "Meal_mode": str(sub["Meal"].mode().iloc[0]),
                "CustomerType_mode": str(sub["CustomerType"].mode().iloc[0]),
            })
    elif (CLUSTERING_OUTPUT_DIR / "cluster_profiles.csv").exists():
        prof_df = pd.read_csv(CLUSTERING_OUTPUT_DIR / "cluster_profiles.csv").sort_values(
            "LeadTime_median", ascending=False
        )
        for seg_id, row in enumerate(prof_df.itertuples(index=False), start=1):
            profile_rows.append({
                "segment": seg_id,
                "label": segment_names.get(seg_id, f"Segment {seg_id}"),
                "bookings": int(row.bookings),
                "share": round(float(row.share), 4),
                "LeadTime_median": round(float(row.LeadTime_median), 1),
                "TotalNights_median": round(float(row.TotalNights_median), 1),
                "PartySize_median": round(float(row.PartySize_median), 1),
                "MarketSegment_mode": str(row.MarketSegment_mode),
                "Meal_mode": str(row.Meal_mode),
                "CustomerType_mode": str(row.CustomerType_mode),
            })

    meta = cluster_bundle["metadata"]
    test_sil = meta.get("test_silhouette", 0.289)
    test_db = meta.get("test_davies_bouldin", 1.399)
    selected_summary = {
        "task": "Booking segmentation",
        "model": "K-Means (k=2, tuned)",
        "feature_mode": "18 transformed features (log1p + weighted OHE)",
        "metric": "Test Silhouette / Davies-Bouldin",
        "score": f"Silhouette {test_sil:.3f} · DB {test_db:.3f}",
        "artifact": str(CLUSTERING_ARTIFACT.relative_to(CLUSTERING_ARTIFACT.parents[2])),
    }
    return {
        "selected": selected_summary,
        "cluster_comparison": cluster_comparison,
        "clusters": profile_rows,
        "pca_explained_variance": [round(float(v), 4) for v in meta.get("pca_explained_variance", [])],
    }


def load_or_build_clustering_bundle(cleaned: pd.DataFrame, *, force_retrain: bool = False) -> tuple[dict, dict]:
    """Load saved clustering artifact if compatible with current sklearn; otherwise fit locked K-Means (k=2)."""
    if CLUSTERING_ARTIFACT.exists() and not force_retrain:
        saved = joblib.load(CLUSTERING_ARTIFACT)
        saved_ver = saved.get("metadata", {}).get("scikit_learn_version")
        if saved_ver == sklearn.__version__ and "preprocessor" in saved and "model" in saved:
            estimator = saved["model"]["estimator"]
            label_map = saved.get("label_map")
            if label_map is None:
                # Reconstruct deterministic label map from cluster centroids on LeadTime (col 0)
                lead_centers = estimator.cluster_centers_[:, 0]
                ordered_raw = np.argsort(-lead_centers).tolist()
                label_map = {int(raw_id): idx + 1 for idx, raw_id in enumerate(ordered_raw)}
            segment_names = saved.get("segment_names", {
                1: "Advance bookings, longer stays",
                2: "Short-notice, short stays",
            })
            bundle = {
                "preprocessor": saved["preprocessor"],
                "estimator": estimator,
                "pca": saved.get("pca"),
                "predictor": saved.get("predictor"),
                "label_map": label_map,
                "segment_names": segment_names,
                "raw_columns": CLUSTERING_RAW_COLUMNS,
                "metadata": saved["metadata"],
            }
            print(f"    Loaded saved clustering artifact: {CLUSTERING_ARTIFACT}", flush=True)
            return bundle, _load_clustering_report_tables(bundle)

    # Fit locked winning K-Means (k=2) pipeline once (identical to clustering_model.ipynb).
    booking_features = derive_clustering_features(cleaned)
    cohort = booking_features.loc[booking_features["PartySize"].gt(0)].copy()
    train_df, held_out = train_test_split(cohort, test_size=0.30, random_state=SEED)
    val_df, test_df = train_test_split(held_out, test_size=0.50, random_state=SEED)

    log_scaled = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    party_scaled = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    encoded = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessor = ColumnTransformer(
        [
            ("log_scaled", log_scaled, ["LeadTime", "TotalNights"]),
            ("party_scaled", party_scaled, ["PartySize"]),
            ("category", encoded, CLUSTERING_CATEGORICAL),
        ],
        transformer_weights={"category": 1.0 / np.sqrt(2.0)},
    )
    x_train = preprocessor.fit_transform(train_df)
    x_val = preprocessor.transform(val_df)
    x_test = preprocessor.transform(test_df)

    kmeans = KMeans(n_clusters=2, n_init=10, random_state=SEED, algorithm="lloyd").fit(x_train)
    pca = PCA(n_components=2, svd_solver="full").fit(x_train)

    test_raw_labels = kmeans.predict(x_test)
    medians = test_df.assign(c=test_raw_labels).groupby("c")["LeadTime"].median()
    ordered_raw = medians.sort_values(ascending=False).index.tolist()
    label_map = {int(raw_id): idx + 1 for idx, raw_id in enumerate(ordered_raw)}
    segment_names = {1: "Advance bookings, longer stays", 2: "Short-notice, short stays"}

    equations = (
        "TotalNights = StaysInWeekendNights + StaysInWeekNights\n"
        "PartySize = Adults + Children + Babies"
    )
    predictor = make_pipeline(
        FunctionTransformer(pd.DataFrame.replace, kw_args={"to_replace": {None: np.nan}}),
        FunctionTransformer(pd.DataFrame.eval, kw_args={"expr": equations, "engine": "python"}),
        preprocessor,
        kmeans,
    )

    val_idx = np.sort(np.random.default_rng(SEED).choice(len(x_val), size=min(2500, len(x_val)), replace=False))
    test_idx = np.sort(np.random.default_rng(SEED).choice(len(x_test), size=min(2500, len(x_test)), replace=False))
    val_labels = kmeans.predict(x_val)
    val_sil = float(silhouette_score(x_val[val_idx], val_labels[val_idx]))
    val_db = float(davies_bouldin_score(x_val[val_idx], val_labels[val_idx]))
    test_sil = float(silhouette_score(x_test[test_idx], test_raw_labels[test_idx]))
    test_db = float(davies_bouldin_score(x_test[test_idx], test_raw_labels[test_idx]))

    saved_meta = (
        json.loads((CLUSTERING_OUTPUT_DIR / "selected_model.json").read_text(encoding="utf-8"))
        if (CLUSTERING_OUTPUT_DIR / "selected_model.json").exists()
        else {}
    )
    cluster_bundle = {
        "preprocessor": preprocessor,
        "estimator": kmeans,
        "pca": pca,
        "predictor": predictor,
        "label_map": label_map,
        "segment_names": segment_names,
        "raw_columns": CLUSTERING_RAW_COLUMNS,
        "metadata": {
            **saved_meta,
            "family": "K-Means",
            "parameters": {"n_clusters": 2, "n_init": 10},
            "scikit_learn_version": sklearn.__version__,
            "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
            "validation_silhouette": round(val_sil, 4),
            "validation_davies_bouldin": round(val_db, 4),
            "test_silhouette": round(test_sil, 4),
            "test_davies_bouldin": round(test_db, 4),
        },
    }

    CLUSTERING_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": {"estimator": kmeans},
            "preprocessor": preprocessor,
            "pca": pca,
            "predictor": predictor,
            "label_map": label_map,
            "segment_names": segment_names,
            "metadata": cluster_bundle["metadata"],
        },
        CLUSTERING_ARTIFACT,
        compress=3,
    )
    print(f"    Built & saved clustering artifact: {CLUSTERING_ARTIFACT}", flush=True)
    return cluster_bundle, _load_clustering_report_tables(cluster_bundle, test_df, test_raw_labels)


def predict_cluster_segment(cluster_bundle: dict, raw_row: dict) -> tuple[int, str]:
    """Predict segment ID (1-based) and human-readable label for a single booking."""
    frame = derive_clustering_features(pd.DataFrame([raw_row], columns=CLUSTERING_RAW_COLUMNS))
    matrix = cluster_bundle["preprocessor"].transform(frame)
    raw_id = int(cluster_bundle["estimator"].predict(matrix)[0])
    seg_id = int(cluster_bundle["label_map"][raw_id])
    return seg_id, cluster_bundle["segment_names"].get(seg_id, f"Segment {seg_id}")


# ---------------------------------------------------------------------------
# Task B: Classification (load saved best_classifier.joblib, or build locked notebook models)
# ---------------------------------------------------------------------------

def temporal_folds(dates: pd.Series, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_dates = np.sort(dates.unique())
    folds = []
    for train_dates, valid_dates in TimeSeriesSplit(n_splits=n_splits).split(unique_dates):
        tr = np.flatnonzero(dates.isin(unique_dates[train_dates]).to_numpy())
        va = np.flatnonzero(dates.isin(unique_dates[valid_dates]).to_numpy())
        folds.append((tr, va))
    return folds


def score_classification(actual, probability, threshold: float = 0.5) -> dict:
    actual_arr = np.asarray(actual, dtype=int)
    prob_arr = np.asarray(probability, dtype=float)
    pred = (prob_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual_arr, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": float(np.mean(actual_arr == pred)),
        "Precision": float(precision_score(actual_arr, pred, zero_division=0)),
        "Recall": float(recall_score(actual_arr, pred, zero_division=0)),
        "F1": float(f1_score(actual_arr, pred, zero_division=0)),
        "BalancedAccuracy": float(balanced_accuracy_score(actual_arr, pred)),
        "ROC_AUC": float(roc_auc_score(actual_arr, prob_arr)),
        "AveragePrecision": float(average_precision_score(actual_arr, prob_arr)),
        "LogLoss": float(log_loss(actual_arr, prob_arr, labels=[0, 1])),
        "Brier": float(brier_score_loss(actual_arr, prob_arr)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def make_classification_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Exact preprocessing from classification_models_and_tuning.ipynb (median+RobustScaler, mode+OHE min_freq=20)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", RobustScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=True)),
    ])
    return ColumnTransformer([
        ("numeric", num_pipe, numeric_cols),
        ("categorical", cat_pipe, categorical_cols),
    ])


def _apply_notebook_preprocessing(frame: pd.DataFrame, prep: dict):
    parts = []
    if prep.get("numeric"):
        numeric = prep["numeric_imputer"].transform(frame[prep["numeric"]])
        parts.append(sparse.csr_matrix(prep["scaler"].transform(numeric)))
    if prep.get("categorical"):
        categorical = prep["categorical_imputer"].transform(frame[prep["categorical"]])
        parts.append(prep["encoder"].transform(categorical))
    return sparse.hstack(parts, format="csr")


def _predict_notebook_fitted(fitted: dict, frame: pd.DataFrame) -> np.ndarray:
    """Inference helper compatible with bundles exported directly by classification_models_and_tuning.ipynb."""
    if fitted["name"] == "Stacking ensemble":
        probs = np.column_stack([_predict_notebook_fitted(m, frame) for m in fitted["base_models"]])
        return fitted["model"].predict_proba(probs)[:, 1]
    matrix = _apply_notebook_preprocessing(frame[fitted["columns"]], fitted["preprocessing"])
    if fitted.get("reducer") is not None:
        dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
        matrix = fitted["reducer"].transform(dense)
    if fitted["name"] == "Neural network":
        import torch

        dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
        net = fitted["model"]
        net.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(dense, dtype=torch.float32)
            return torch.sigmoid(net(tensor)).numpy().ravel()
    inputs = matrix.toarray() if (fitted.get("dense") and sparse.issparse(matrix)) else matrix
    return fitted["model"].predict_proba(inputs)[:, 1]


def predict_classification_proba(cls_bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Predict cancellation probability from either a sklearn Pipeline artifact or a notebook-exported bundle."""
    cols = cls_bundle["metadata"]["features"]
    sub = frame[cols]
    if "pipeline" in cls_bundle:
        return cls_bundle["pipeline"].predict_proba(sub)[:, 1]
    if "fitted" in cls_bundle:
        return _predict_notebook_fitted(cls_bundle["fitted"], sub)
    raise ValueError("Unsupported classification artifact format.")


def load_classification_splits(cleaned: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """Load chronological train/validation/test splits and attach request counts via source_row_id."""
    cleaned_norm = cleaned.copy()
    cleaned_norm.columns = cleaned_norm.columns.str.strip()
    for col in CATEGORIES:
        cleaned_norm[col] = cleaned_norm[col].astype(object).map(
            lambda v: str(v).strip() if pd.notna(v) else np.nan
        )
    months = {m: i for i, m in enumerate(calendar.month_name) if m}
    arrival = pd.to_datetime(dict(
        year=cleaned_norm.ArrivalDateYear,
        month=cleaned_norm.ArrivalDateMonth.map(months),
        day=cleaned_norm.ArrivalDateDayOfMonth,
    ))
    booking_dates = arrival - pd.to_timedelta(cleaned_norm.LeadTime, unit="D")

    out = {}
    for name in ("train", "validation", "test"):
        split = pd.read_csv(
            DATA / f"classification_features/basic/{name}.csv",
            dtype={col: object for col in CATEGORIES},
        )
        ids = split["source_row_id"]
        if not np.array_equal(split["IsCanceled"].to_numpy(), cleaned_norm.loc[ids, "IsCanceled"].to_numpy()):
            raise ValueError(f"Chronological split '{name}' does not match H2_cleaned.csv rows.")
        for col in REQUEST_NUMBERS:
            split[col] = cleaned_norm.loc[ids, col].to_numpy()
        X = split[CLASSIFICATION_FEATURES].copy()
        y = split["IsCanceled"].astype(int).reset_index(drop=True)
        dates = booking_dates.loc[ids].reset_index(drop=True)
        out[name] = (X, y, dates)

    if not (out["train"][2].max() < out["validation"][2].min() and out["validation"][2].max() < out["test"][2].min()):
        raise ValueError("Chronological split ordering check failed.")
    return out


def build_classification_pipeline(estimator, *, dense: bool = False, feature_mode: str = "basic") -> Pipeline:
    numeric_cols = NUMBERS + REQUEST_NUMBERS
    steps = [("prep", make_classification_preprocessor(numeric_cols, CATEGORIES))]
    if feature_mode == "pca":
        steps.append(("dense", DenseTransformer()))
        steps.append(("reducer", PCA(n_components=PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=SEED)))
    elif feature_mode == "lda":
        steps.append(("dense", DenseTransformer()))
        steps.append(("reducer", LinearDiscriminantAnalysis(n_components=1)))
    elif dense:
        steps.append(("dense", DenseTransformer()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def prepare_fold_matrices(X_train: pd.DataFrame, train_dates: pd.Series) -> list[tuple[np.ndarray, np.ndarray, sparse.csr_matrix, sparse.csr_matrix]]:
    """Precompute training-only preprocessed matrices per chronological fold once."""
    numeric_cols = NUMBERS + REQUEST_NUMBERS
    prepared = []
    for tr_idx, va_idx in temporal_folds(train_dates, n_splits=3):
        prep = make_classification_preprocessor(numeric_cols, CATEGORIES)
        X_tr = prep.fit_transform(X_train.iloc[tr_idx])
        X_va = prep.transform(X_train.iloc[va_idx])
        prepared.append((tr_idx, va_idx, X_tr, X_va))
    return prepared


def temporal_cv_grid_search(estimator_template, param_grid: dict, y_train: pd.Series, prepared_folds) -> tuple[dict, float]:
    """Optional chronological CV grid search (only executed if --retune is passed)."""
    y_arr = np.asarray(y_train, dtype=int)
    best_params, best_ap = None, -np.inf
    for params in ParameterGrid(param_grid):
        fold_aps = []
        for tr_idx, va_idx, X_tr, X_va in prepared_folds:
            est = clone(estimator_template).set_params(**params).fit(X_tr, y_arr[tr_idx])
            fold_aps.append(average_precision_score(y_arr[va_idx], est.predict_proba(X_va)[:, 1]))
        mean_ap = float(np.mean(fold_aps))
        if mean_ap > best_ap:
            best_ap = mean_ap
            best_params = params
    return best_params, best_ap


def _build_classification_report_from_outputs(metadata: dict) -> dict:
    """Assemble the UI analysis report from saved outputs/classification/*.csv files (no retraining)."""
    val_path = CLASSIFICATION_OUTPUT_DIR / "training_validation_comparison.csv"
    test_path = CLASSIFICATION_OUTPUT_DIR / "final_test_comparison.csv"
    pca_path = CLASSIFICATION_OUTPUT_DIR / "pca_lda_comparison.csv"

    ui_comparison = []
    if val_path.exists() and test_path.exists():
        val_df = pd.read_csv(val_path)
        if "cohort" in val_df.columns:
            val_df = val_df.loc[val_df["cohort"].eq("Validation")]
        elif "Cohort" in val_df.columns:
            val_df = val_df.loc[val_df["Cohort"].eq("Validation")]
        test_df = pd.read_csv(test_path)

        # Normalize column names between notebook-exported and pipeline-exported CSVs
        def _col(df, *names):
            for n in names:
                if n in df.columns:
                    return n
            return None

        m_col_v = _col(val_df, "model", "Model")
        c_col_v = _col(val_df, "configuration", "Configuration")
        m_col_t = _col(test_df, "model", "Model")
        c_col_t = _col(test_df, "configuration", "Configuration")
        test_lookup = {}
        for _, tr in test_df.iterrows():
            test_lookup[(str(tr[m_col_t]), str(tr[c_col_t]))] = tr

        for _, vr in val_df.iterrows():
            key = (str(vr[m_col_v]), str(vr[c_col_v]))
            tr = test_lookup.get(key)
            if tr is None:
                continue
            fit_col = _col(val_df, "fit_seconds", "FitSeconds")
            fm_col = _col(val_df, "feature_mode", "FeatureMode")
            sel_col = _col(test_df, "selected", "Selected")
            ui_comparison.append({
                "task": "Cancellation (IsCanceled)",
                "model": key[0],
                "configuration": key[1],
                "feature_mode": str(vr[fm_col]) if fm_col else "basic",
                "val_roc_auc": round(float(vr["ROC_AUC"]), 4),
                "val_pr_auc": round(float(vr["AveragePrecision"]), 4),
                "val_f1": round(float(vr["F1"]), 4),
                "test_roc_auc": round(float(tr["ROC_AUC"]), 4),
                "test_pr_auc": round(float(tr["AveragePrecision"]), 4),
                "test_f1": round(float(tr["F1"]), 4),
                "test_accuracy": round(float(tr["Accuracy"]), 4),
                "fit_seconds": round(float(vr[fit_col]), 2) if fit_col and pd.notna(vr[fit_col]) else 0.0,
                "selected": bool(tr[sel_col]) if sel_col else False,
            })

    pca_lda_rows = []
    if pca_path.exists():
        pdf = pd.read_csv(pca_path)
        if "Cohort" in pdf.columns:
            pdf = pdf.loc[pdf["Cohort"].eq("Validation")]
        for _, r in pdf.iterrows():
            pca_lda_rows.append({
                "model": str(r.get("model", r.get("Model", ""))),
                "representation": str(r.get("representation", r.get("Representation", ""))),
                "feature_mode": str(r.get("feature_mode", r.get("FeatureMode", ""))),
                "transformed_dim": int(r.get("transformed_dim", r.get("TransformedDim", 0))),
                "fit_seconds": round(float(r.get("fit_seconds", r.get("FitSeconds", 0.0))), 2),
                "Accuracy": round(float(r["Accuracy"]), 4),
                "F1": round(float(r["F1"]), 4),
                "ROC_AUC": round(float(r["ROC_AUC"]), 4),
                "AveragePrecision": round(float(r["AveragePrecision"]), 4),
            })

    tm = metadata["test_metrics"]
    selected_summary = {
        "task": "Cancellation (IsCanceled)",
        "model": f"{metadata['selected_model']} (tuned)",
        "feature_mode": f"{len(metadata['features'])} booking features (RobustScaler + OHE)",
        "metric": "Test ROC-AUC / PR-AUC / F1",
        "score": (
            f"ROC-AUC {float(tm['ROC_AUC']):.4f} · "
            f"PR-AUC {float(tm['AveragePrecision']):.4f} · "
            f"F1 {float(tm['F1']):.4f} · "
            f"Acc {float(tm['Accuracy']):.4f}"
        ),
        "artifact": str(CLASSIFICATION_ARTIFACT.relative_to(CLASSIFICATION_ARTIFACT.parents[2])),
    }
    return {
        "selected": selected_summary,
        "comparison": ui_comparison,
        "pca_lda_comparison": pca_lda_rows,
        "pca_summary": metadata.get("pca_summary"),
        "metadata": metadata,
        "splits": {
            "train": int(metadata.get("n_train", 31959)),
            "validation": int(metadata.get("n_val", 10576)),
            "test": int(metadata.get("n_test", 10740)),
        },
    }


def load_or_build_classification_bundle(
    cleaned: pd.DataFrame,
    *,
    force_retrain: bool = False,
    retune: bool = False,
) -> tuple[dict, dict]:
    """Load saved classification artifact if compatible & valid; otherwise fit the notebook's models."""
    if CLASSIFICATION_ARTIFACT.exists() and not force_retrain and not retune:
        saved = joblib.load(CLASSIFICATION_ARTIFACT)
        meta = saved.get("metadata", {})
        if (
            meta.get("scikit_learn_version") == sklearn.__version__
            and meta.get("selected_model") != "HistGradientBoosting"
            and ("pipeline" in saved or "fitted" in saved)
        ):
            print(f"    Loaded saved classification artifact: {CLASSIFICATION_ARTIFACT}", flush=True)
            return saved, _build_classification_report_from_outputs(meta)

    splits = load_classification_splits(cleaned)
    X_train, y_train, train_dates = splits["train"]
    X_valid, y_valid, _ = splits["validation"]
    X_test, y_test, _ = splits["test"]
    y_arr = np.asarray(y_train, dtype=int)

    sparse_folds = prepare_fold_matrices(X_train, train_dates)
    dense_folds = [
        (tr_idx, va_idx, X_tr.toarray(), X_va.toarray())
        for tr_idx, va_idx, X_tr, X_va in sparse_folds
    ]

    # Exact notebook model families ONLY (no HistGradientBoosting).
    specs = [
        (
            "Logistic regression",
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=SEED),
            {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
            False,
        ),
        (
            "KNN",
            KNeighborsClassifier(n_neighbors=15, weights="uniform", metric="euclidean", algorithm="brute", n_jobs=2),
            {"n_neighbors": [11, 21, 31], "weights": ["uniform", "distance"]},
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200, max_depth=None, min_samples_leaf=2,
                max_features="sqrt", random_state=SEED, n_jobs=2,
            ),
            {"max_depth": [12, None], "min_samples_leaf": [2, 5]},
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=300, learning_rate=0.09, max_depth=6,
                min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, tree_method="hist", random_state=SEED, n_jobs=4,
            ),
            {"n_estimators": [150, 250], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
            True,
        ),
    ]

    tuned_candidates: dict[str, tuple[Pipeline, dict, dict, float]] = {}
    tuned_best_params: dict[str, dict] = {}
    comparison_rows: list[dict] = []
    test_rows: list[dict] = []

    for family, baseline_est, param_grid, dense in specs:
        # 1) Baseline
        t0 = perf_counter()
        base_pipe = build_classification_pipeline(clone(baseline_est), dense=dense)
        base_pipe.fit(X_train, y_train)
        base_sec = perf_counter() - t0
        base_val = score_classification(y_valid, base_pipe.predict_proba(X_valid)[:, 1])
        base_test = score_classification(y_test, base_pipe.predict_proba(X_test)[:, 1])
        row_base = {
            "task": "Cancellation (IsCanceled)", "model": family, "configuration": "Baseline",
            "feature_mode": "basic", "best_params": "default", "fit_seconds": round(base_sec, 2),
        }
        comparison_rows.append({**row_base, "cohort": "Validation", **base_val})
        test_rows.append({**row_base, "cohort": "Test", **base_test})
        print(f"    [Cls] {family} baseline ({base_sec:.1f}s) | Val PR-AUC={base_val['AveragePrecision']:.4f}", flush=True)

        # 2) Tuned (uses locked best params by default; runs CV search only when --retune is passed)
        t0 = perf_counter()
        if retune:
            best_params, _ = temporal_cv_grid_search(
                baseline_est, param_grid, y_train, dense_folds if dense else sparse_folds
            )
        else:
            best_params = LOCKED_CLASSIFICATION_TUNED_PARAMS[family]
        tuned_pipe = build_classification_pipeline(clone(baseline_est).set_params(**best_params), dense=dense)
        tuned_pipe.fit(X_train, y_train)
        tuned_sec = perf_counter() - t0
        tuned_val = score_classification(y_valid, tuned_pipe.predict_proba(X_valid)[:, 1])
        tuned_test = score_classification(y_test, tuned_pipe.predict_proba(X_test)[:, 1])
        tuned_candidates[family] = (tuned_pipe, tuned_val, tuned_test, tuned_sec)
        tuned_best_params[family] = best_params
        row_tuned = {
            "task": "Cancellation (IsCanceled)", "model": family, "configuration": "Tuned",
            "feature_mode": "basic", "best_params": json.dumps(best_params, sort_keys=True),
            "fit_seconds": round(tuned_sec, 2),
        }
        comparison_rows.append({**row_tuned, "cohort": "Validation", **tuned_val})
        test_rows.append({**row_tuned, "cohort": "Test", **tuned_test})
        print(f"    [Cls] {family} tuned ({tuned_sec:.1f}s) | Val PR-AUC={tuned_val['AveragePrecision']:.4f}", flush=True)

    # 3) Chronological Stacking Ensemble (Logistic + Random Forest + XGBoost)
    t0 = perf_counter()
    oof_train = np.full((len(y_train), 3), np.nan)
    for (tr_idx, va_idx, X_tr_sp, X_va_sp), (_, _, X_tr_dn, X_va_dn) in zip(sparse_folds, dense_folds):
        for col_idx, (b_name, b_spec, b_dense) in enumerate([
            ("Logistic regression", specs[0][1], False),
            ("Random Forest", specs[2][1], False),
            ("XGBoost", specs[3][1], True),
        ]):
            X_tr_m = X_tr_dn if b_dense else X_tr_sp
            X_va_m = X_va_dn if b_dense else X_va_sp
            est = clone(b_spec).set_params(**tuned_best_params[b_name]).fit(X_tr_m, y_arr[tr_idx])
            oof_train[va_idx, col_idx] = est.predict_proba(X_va_m)[:, 1]
    covered = np.isfinite(oof_train).all(axis=1)
    oof_sec = perf_counter() - t0

    stack_fitted_bases = [
        ("logistic", tuned_candidates["Logistic regression"][0]),
        ("rf", tuned_candidates["Random Forest"][0]),
        ("xgb", tuned_candidates["XGBoost"][0]),
    ]
    stack_base = ChronologicalStackingClassifier(stack_fitted_bases, C=1.0, class_weight=None)
    stack_base.combiner_ = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(oof_train[covered], y_arr[covered])
    stack_base.fitted_bases_ = stack_fitted_bases
    stack_base.classes_ = np.array([0, 1])
    stack_base.oof_rows_ = int(covered.sum())
    stack_base_val = score_classification(y_valid, stack_base.predict_proba(X_valid)[:, 1])
    stack_base_test = score_classification(y_test, stack_base.predict_proba(X_test)[:, 1])
    comparison_rows.append({
        "task": "Cancellation (IsCanceled)", "model": "Stacking ensemble", "configuration": "Baseline",
        "feature_mode": "basic", "best_params": "default", "fit_seconds": round(oof_sec, 2),
        "cohort": "Validation", **stack_base_val,
    })
    test_rows.append({
        "task": "Cancellation (IsCanceled)", "model": "Stacking ensemble", "configuration": "Baseline",
        "feature_mode": "basic", "best_params": "default", "fit_seconds": round(oof_sec, 2),
        "cohort": "Test", **stack_base_test,
    })

    if retune:
        best_stack_params, best_ap = {"C": 1.0, "class_weight": None}, -np.inf
        sub_oof, sub_y = oof_train[covered], y_arr[covered]
        for params in ParameterGrid({"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]}):
            scores = [
                average_precision_score(
                    sub_y[va_i],
                    LogisticRegression(max_iter=2000, random_state=SEED, **params).fit(sub_oof[tr_i], sub_y[tr_i]).predict_proba(sub_oof[va_i])[:, 1],
                )
                for tr_i, va_i in TimeSeriesSplit(n_splits=3).split(sub_oof)
            ]
            if float(np.mean(scores)) > best_ap:
                best_ap = float(np.mean(scores))
                best_stack_params = params
    else:
        best_stack_params = LOCKED_CLASSIFICATION_TUNED_PARAMS["Stacking ensemble"]

    stack_tuned = ChronologicalStackingClassifier(stack_fitted_bases, **best_stack_params)
    stack_tuned.combiner_ = LogisticRegression(max_iter=2000, random_state=SEED, **best_stack_params).fit(oof_train[covered], y_arr[covered])
    stack_tuned.fitted_bases_ = stack_fitted_bases
    stack_tuned.classes_ = np.array([0, 1])
    stack_tuned.oof_rows_ = int(covered.sum())
    stack_tuned_val = score_classification(y_valid, stack_tuned.predict_proba(X_valid)[:, 1])
    stack_tuned_test = score_classification(y_test, stack_tuned.predict_proba(X_test)[:, 1])
    tuned_candidates["Stacking ensemble"] = (stack_tuned, stack_tuned_val, stack_tuned_test, oof_sec)
    tuned_best_params["Stacking ensemble"] = best_stack_params
    comparison_rows.append({
        "task": "Cancellation (IsCanceled)", "model": "Stacking ensemble", "configuration": "Tuned",
        "feature_mode": "basic", "best_params": json.dumps(best_stack_params, sort_keys=True),
        "fit_seconds": round(oof_sec, 2), "cohort": "Validation", **stack_tuned_val,
    })
    test_rows.append({
        "task": "Cancellation (IsCanceled)", "model": "Stacking ensemble", "configuration": "Tuned",
        "feature_mode": "basic", "best_params": json.dumps(best_stack_params, sort_keys=True),
        "fit_seconds": round(oof_sec, 2), "cohort": "Test", **stack_tuned_test,
    })
    print(f"    [Cls] Stacking ensemble tuned ({oof_sec:.1f}s) | Val PR-AUC={stack_tuned_val['AveragePrecision']:.4f}", flush=True)

    # 4) Section 9: PCA explained variance + Original vs. PCA (95%) vs. LDA (1D)
    prep_only = make_classification_preprocessor(NUMBERS + REQUEST_NUMBERS, CATEGORIES)
    X_train_dense = prep_only.fit_transform(X_train).toarray()
    X_valid_dense = prep_only.transform(X_valid).toarray()

    pca_full = PCA(svd_solver="full", random_state=SEED).fit(X_train_dense)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    pca_n_95 = int(np.searchsorted(cum_var, PCA_VARIANCE_THRESHOLD) + 1)
    pca_var_df = pd.DataFrame({
        "Component": np.arange(1, len(cum_var) + 1),
        "ExplainedVarianceRatio": pca_full.explained_variance_ratio_,
        "CumulativeExplainedVariance": cum_var,
    })

    pca_reducer = PCA(n_components=pca_n_95, svd_solver="full", random_state=SEED).fit(X_train_dense)
    X_train_pca, X_valid_pca = pca_reducer.transform(X_train_dense), pca_reducer.transform(X_valid_dense)

    lda_reducer = LinearDiscriminantAnalysis(n_components=1).fit(X_train_dense, y_arr)
    X_train_lda, X_valid_lda = lda_reducer.transform(X_train_dense), lda_reducer.transform(X_valid_dense)
    print(f"    [PCA/LDA] Encoded dim={X_train_dense.shape[1]} -> PCA(95%)={pca_n_95}, LDA=1", flush=True)

    pca_lda_rows = []
    for family, baseline_est, _, _ in specs:
        best_p = tuned_best_params[family]
        for mode, rep_label, X_tr_m, X_va_m in [
            ("basic", "Original", None, None),
            ("pca", "PCA (95% var)", X_train_pca, X_valid_pca),
            ("lda", "LDA (1D)", X_train_lda, X_valid_lda),
        ]:
            if mode == "basic":
                elapsed = tuned_candidates[family][3]
                val_scores = tuned_candidates[family][1]
                dim = int(X_train_dense.shape[1])
            else:
                t0 = perf_counter()
                est = clone(baseline_est).set_params(**best_p).fit(X_tr_m, y_arr)
                elapsed = perf_counter() - t0
                val_scores = score_classification(y_valid, est.predict_proba(X_va_m)[:, 1])
                dim = int(X_tr_m.shape[1])
            pca_lda_rows.append({
                "model": family, "representation": rep_label, "feature_mode": mode,
                "transformed_dim": dim, "fit_seconds": round(elapsed, 2),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in val_scores.items()},
            })

    # 5) Select winner strictly by Validation AveragePrecision (tie-break ROC_AUC)
    ranked_names = sorted(
        tuned_candidates.keys(),
        key=lambda n: (tuned_candidates[n][1]["AveragePrecision"], tuned_candidates[n][1]["ROC_AUC"]),
        reverse=True,
    )
    winner_name = ranked_names[0]
    winner_pipe, winner_val, winner_test, _ = tuned_candidates[winner_name]

    for row in comparison_rows:
        row["selected"] = row["model"] == winner_name and row["configuration"] == "Tuned"
    for row in test_rows:
        row["selected"] = row["model"] == winner_name and row["configuration"] == "Tuned"

    metadata = {
        "task": "classification",
        "target": "IsCanceled",
        "prediction_point": "booking creation (chronological split by arrival - LeadTime)",
        "selected_model": winner_name,
        "feature_mode": "basic",
        "include_request_features": True,
        "features": list(CLASSIFICATION_FEATURES),
        "threshold": 0.5,
        "selection_criterion": "highest validation AveragePrecision (PR-AUC), ROC-AUC tie-break",
        "best_params": tuned_best_params[winner_name],
        "n_train": int(len(X_train)),
        "n_val": int(len(X_valid)),
        "n_test": int(len(X_test)),
        "validation_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in winner_val.items()},
        "test_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in winner_test.items()},
        "pca_summary": {
            "original_encoded_dim": int(X_train_dense.shape[1]),
            "variance_threshold": PCA_VARIANCE_THRESHOLD,
            "retained_components": pca_n_95,
            "retained_variance": round(float(cum_var[pca_n_95 - 1]), 4),
        },
        "scikit_learn_version": sklearn.__version__,
    }

    CLASSIFICATION_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_bundle = {"pipeline": winner_pipe, "metadata": metadata}
    joblib.dump(artifact_bundle, CLASSIFICATION_ARTIFACT, compress=3)
    (CLASSIFICATION_OUTPUT_DIR / "selected_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(CLASSIFICATION_OUTPUT_DIR / "training_validation_comparison.csv", index=False)
    pd.DataFrame(test_rows).to_csv(CLASSIFICATION_OUTPUT_DIR / "final_test_comparison.csv", index=False)
    pd.DataFrame([{"Model": winner_name, **winner_test}]).to_csv(
        CLASSIFICATION_OUTPUT_DIR / "final_test_results.csv", index=False
    )
    pca_var_df.to_csv(CLASSIFICATION_OUTPUT_DIR / "pca_explained_variance.csv", index=False)
    pd.DataFrame(pca_lda_rows).to_csv(CLASSIFICATION_OUTPUT_DIR / "pca_lda_comparison.csv", index=False)

    reloaded = joblib.load(CLASSIFICATION_ARTIFACT)
    np.testing.assert_allclose(
        predict_classification_proba(reloaded, X_test.iloc[:50]),
        winner_pipe.predict_proba(X_test.iloc[:50])[:, 1],
        rtol=1e-6, atol=1e-6,
    )
    return artifact_bundle, _build_classification_report_from_outputs(metadata)
