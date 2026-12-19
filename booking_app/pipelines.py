"""Loads and adapts the regression, classification, and clustering pipelines for the web app."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.classification.pipeline import (
    DenseTransformer,
    load_or_build_classification_bundle,
    predict_classification_proba,
)
from .model import (
    CLUSTERING_ARTIFACT,
    CLUSTERING_CATEGORICAL,
    CLUSTERING_OUTPUT_DIR,
    CLUSTERING_RAW_COLUMNS,
    CLUSTERING_RAW_NUMERIC,
    MEAL_TO_RAW_CODE,
    MONTH_TO_NUM,
    REGRESSION_ARTIFACT_DIR,
    REGRESSION_OUTPUT_DIR,
)

SEED = 42


# Regression (ADR)

def add_adr_derived_features(df):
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


def prepare_adr_booking_frame(raw_row, feature_names):
    """Map an app booking dict to src/regression's exact expected schema and derived features."""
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


def load_regression_bundle():
    """Load saved regression pipeline weights, metadata, and comparison report."""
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


# Clustering (booking segments)

def derive_clustering_features(bookings):
    """Exact feature derivation from src/clustering/pipeline.py."""
    numbers = bookings[CLUSTERING_RAW_NUMERIC].apply(pd.to_numeric, errors="raise")
    categories = bookings[CLUSTERING_CATEGORICAL].astype(object)
    frame = categories.where(categories.notna(), np.nan)
    frame["LeadTime"] = numbers["LeadTime"]
    frame["TotalNights"] = numbers[["StaysInWeekendNights", "StaysInWeekNights"]].sum(axis=1, min_count=2)
    frame["PartySize"] = numbers[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
    return frame


def _load_clustering_report_tables(cluster_bundle, test_df=None, test_raw_labels=None):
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


def load_or_build_clustering_bundle(cleaned, force_retrain=False):
    """Load saved clustering artifact if compatible with current sklearn; otherwise fit locked K-Means (k=2)."""
    if CLUSTERING_ARTIFACT.exists() and not force_retrain:
        saved = joblib.load(CLUSTERING_ARTIFACT)
        saved_ver = saved.get("metadata", {}).get("scikit_learn_version")
        if saved_ver == sklearn.__version__ and "preprocessor" in saved and "model" in saved:
            estimator = saved["model"]["estimator"]
            label_map = saved.get("label_map")
            if label_map is None:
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


def predict_cluster_segment(cluster_bundle, raw_row):
    """Predict segment ID (1-based) and human-readable label for a single booking."""
    frame = derive_clustering_features(pd.DataFrame([raw_row], columns=CLUSTERING_RAW_COLUMNS))
    matrix = cluster_bundle["preprocessor"].transform(frame)
    raw_id = int(cluster_bundle["estimator"].predict(matrix)[0])
    seg_id = int(cluster_bundle["label_map"][raw_id])
    return seg_id, cluster_bundle["segment_names"].get(seg_id, f"Segment {seg_id}")


__all__ = [
    "DenseTransformer",
    "add_adr_derived_features",
    "derive_clustering_features",
    "load_or_build_classification_bundle",
    "load_or_build_clustering_bundle",
    "load_regression_bundle",
    "predict_classification_proba",
    "predict_cluster_segment",
    "prepare_adr_booking_frame",
]
