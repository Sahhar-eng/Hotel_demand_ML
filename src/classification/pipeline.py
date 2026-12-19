"""Cancellation classification pipeline with CV tuning, PCA, and LDA."""
import argparse
import calendar
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.base import clone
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
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.classification.estimators import DenseTransformer, temporal_folds

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/data"
ARTIFACT = ROOT / "artifacts/classification/best_classifier.joblib"
OUTPUT_DIR = ROOT / "outputs/classification"

SEED = 42
PCA_VARIANCE_THRESHOLD = 0.95
OPTUNA_XGBOOST_TRIALS = 20

CATEGORIES = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType", "ArrivalDateMonth",
]
NUMBERS = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateYear",
]
REQUEST_NUMBERS = ["RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
CLASSIFICATION_FEATURES = NUMBERS + CATEGORIES + REQUEST_NUMBERS

# Best parameters found by chronological CV; use --retune to re-run the search.
LOCKED_CLASSIFICATION_TUNED_PARAMS = {
    "Logistic regression": {"C": 0.1, "class_weight": None},
    "KNN": {"n_neighbors": 31, "weights": "distance"},
    "Random Forest": {"max_depth": None, "min_samples_leaf": 2},
    "XGBoost": {"n_estimators": 200, "learning_rate": 0.06, "max_depth": 5, "min_child_weight": 3},
}


def load_classification_splits(cleaned):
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

    splits = {}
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
        splits[name] = (X, y, dates)

    if not (splits["train"][2].max() < splits["validation"][2].min()
            and splits["validation"][2].max() < splits["test"][2].min()):
        raise ValueError("Chronological split ordering check failed.")
    return splits


def make_classification_preprocessor(numeric_cols, categorical_cols):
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


def build_classification_pipeline(estimator, dense=False, feature_mode="basic"):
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


def score_classification(actual, probability, threshold=0.5):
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


def prepare_fold_matrices(X_train, train_dates):
    # Fit preprocessing separately on each fold's training rows.
    numeric_cols = NUMBERS + REQUEST_NUMBERS
    prepared = []
    for tr_idx, va_idx in temporal_folds(train_dates, n_splits=3):
        prep = make_classification_preprocessor(numeric_cols, CATEGORIES)
        X_tr = prep.fit_transform(X_train.iloc[tr_idx])
        X_va = prep.transform(X_train.iloc[va_idx])
        prepared.append((tr_idx, va_idx, X_tr, X_va))
    return prepared


def _mean_cv_pr_auc(estimator_template, params, y_arr, prepared_folds):
    fold_aps = []
    for tr_idx, va_idx, X_tr, X_va in prepared_folds:
        est = clone(estimator_template).set_params(**params).fit(X_tr, y_arr[tr_idx])
        fold_aps.append(average_precision_score(y_arr[va_idx], est.predict_proba(X_va)[:, 1]))
    return float(np.mean(fold_aps))


def temporal_cv_grid_search(estimator_template, param_grid, y_train, prepared_folds):
    y_arr = np.asarray(y_train, dtype=int)
    best_params, best_ap = None, -np.inf
    for params in ParameterGrid(param_grid):
        mean_ap = _mean_cv_pr_auc(estimator_template, params, y_arr, prepared_folds)
        if mean_ap > best_ap:
            best_ap = mean_ap
            best_params = params
    return best_params, best_ap


def temporal_cv_optuna_search(estimator_template, y_train, prepared_folds, n_trials=OPTUNA_XGBOOST_TRIALS):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_arr = np.asarray(y_train, dtype=int)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
        }
        return _mean_cv_pr_auc(estimator_template, params, y_arr, prepared_folds)

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def run_pca_lda_experiments(X_train, y_train, X_valid, y_valid, model_specs, tuned_params, tuned_candidates):
    y_arr = np.asarray(y_train, dtype=int)
    prep = make_classification_preprocessor(NUMBERS + REQUEST_NUMBERS, CATEGORIES)
    X_train_dense = prep.fit_transform(X_train).toarray()
    X_valid_dense = prep.transform(X_valid).toarray()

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

    rows = []
    for family, baseline_est, _, _, _ in model_specs:
        best_p = tuned_params[family]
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
            rows.append({
                "model": family, "representation": rep_label, "feature_mode": mode,
                "transformed_dim": dim, "fit_seconds": round(elapsed, 2),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in val_scores.items()},
            })

    pca_summary = {
        "original_encoded_dim": int(X_train_dense.shape[1]),
        "variance_threshold": PCA_VARIANCE_THRESHOLD,
        "retained_components": pca_n_95,
        "retained_variance": round(float(cum_var[pca_n_95 - 1]), 4),
    }
    return pca_var_df, rows, pca_summary


def get_model_specs():
    return [
        (
            "Logistic regression",
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=SEED),
            "grid",
            {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
            False,
        ),
        (
            "KNN",
            KNeighborsClassifier(n_neighbors=15, weights="uniform", metric="euclidean", algorithm="brute", n_jobs=2),
            "grid",
            {"n_neighbors": [5, 15, 31], "weights": ["uniform", "distance"]},
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200, max_depth=None, min_samples_leaf=2,
                max_features="sqrt", random_state=SEED, n_jobs=2,
            ),
            "grid",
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
            "optuna",
            None,
            True,
        ),
    ]


def load_or_build_classification_bundle(cleaned, force_retrain=False, retune=False):
    if ARTIFACT.exists() and not force_retrain and not retune:
        saved = joblib.load(ARTIFACT)
        meta = saved.get("metadata", {})
        if (
            meta.get("scikit_learn_version") == sklearn.__version__
            and meta.get("selected_model") != "HistGradientBoosting"
            and ("pipeline" in saved or "fitted" in saved)
        ):
            print(f"    Loaded saved classification artifact: {ARTIFACT}", flush=True)
            return saved, build_classification_report_from_outputs(meta)

    splits = load_classification_splits(cleaned)
    X_train, y_train, train_dates = splits["train"]
    X_valid, y_valid, _ = splits["validation"]
    X_test, y_test, _ = splits["test"]

    sparse_folds = prepare_fold_matrices(X_train, train_dates) if retune else None
    dense_folds = (
        [(tr, va, X_tr.toarray(), X_va.toarray()) for tr, va, X_tr, X_va in sparse_folds]
        if retune else None
    )

    specs = get_model_specs()
    tuned_candidates, tuned_params = {}, {}
    comparison_rows, test_rows = [], []

    for family, baseline_est, search_method, param_grid, dense in specs:
        t0 = perf_counter()
        base_pipe = build_classification_pipeline(clone(baseline_est), dense=dense).fit(X_train, y_train)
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

        t0 = perf_counter()
        if retune:
            folds = dense_folds if dense else sparse_folds
            if search_method == "optuna":
                best_params, _ = temporal_cv_optuna_search(baseline_est, y_train, folds)
            else:
                best_params, _ = temporal_cv_grid_search(baseline_est, param_grid, y_train, folds)
        else:
            best_params = LOCKED_CLASSIFICATION_TUNED_PARAMS[family]

        tuned_pipe = build_classification_pipeline(
            clone(baseline_est).set_params(**best_params), dense=dense
        ).fit(X_train, y_train)
        tuned_sec = perf_counter() - t0
        tuned_val = score_classification(y_valid, tuned_pipe.predict_proba(X_valid)[:, 1])
        tuned_test = score_classification(y_test, tuned_pipe.predict_proba(X_test)[:, 1])
        tuned_candidates[family] = (tuned_pipe, tuned_val, tuned_test, tuned_sec)
        tuned_params[family] = best_params
        row_tuned = {
            "task": "Cancellation (IsCanceled)", "model": family, "configuration": "Tuned",
            "feature_mode": "basic", "best_params": json.dumps(best_params, sort_keys=True),
            "fit_seconds": round(tuned_sec, 2),
        }
        comparison_rows.append({**row_tuned, "cohort": "Validation", **tuned_val})
        test_rows.append({**row_tuned, "cohort": "Test", **tuned_test})
        print(f"    [Cls] {family} tuned ({tuned_sec:.1f}s) | Val PR-AUC={tuned_val['AveragePrecision']:.4f}", flush=True)

    pca_var_df, pca_lda_rows, pca_summary = run_pca_lda_experiments(
        X_train, y_train, X_valid, y_valid, specs, tuned_params, tuned_candidates
    )

    # Select best model on validation PR-AUC (ROC-AUC tie-break).
    winner_name = sorted(
        tuned_candidates,
        key=lambda n: (tuned_candidates[n][1]["AveragePrecision"], tuned_candidates[n][1]["ROC_AUC"]),
        reverse=True,
    )[0]
    winner_pipe, winner_val, winner_test, _ = tuned_candidates[winner_name]

    for row in comparison_rows + test_rows:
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
        "best_params": tuned_params[winner_name],
        "n_train": int(len(X_train)),
        "n_val": int(len(X_valid)),
        "n_test": int(len(X_test)),
        "validation_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in winner_val.items()},
        "test_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in winner_test.items()},
        "pca_summary": pca_summary,
        "scikit_learn_version": sklearn.__version__,
    }

    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_bundle = {"pipeline": winner_pipe, "metadata": metadata}
    joblib.dump(artifact_bundle, ARTIFACT, compress=3)
    (OUTPUT_DIR / "selected_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(OUTPUT_DIR / "training_validation_comparison.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUTPUT_DIR / "final_test_comparison.csv", index=False)
    pd.DataFrame([{"Model": winner_name, **winner_test}]).to_csv(OUTPUT_DIR / "final_test_results.csv", index=False)
    pca_var_df.to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)
    pd.DataFrame(pca_lda_rows).to_csv(OUTPUT_DIR / "pca_lda_comparison.csv", index=False)

    reloaded = joblib.load(ARTIFACT)
    np.testing.assert_allclose(
        predict_classification_proba(reloaded, X_test.iloc[:50]),
        winner_pipe.predict_proba(X_test.iloc[:50])[:, 1],
        rtol=1e-6, atol=1e-6,
    )
    return artifact_bundle, build_classification_report_from_outputs(metadata)


def _apply_notebook_preprocessing(frame, prep):
    parts = []
    if prep.get("numeric"):
        numeric = prep["numeric_imputer"].transform(frame[prep["numeric"]])
        parts.append(sparse.csr_matrix(prep["scaler"].transform(numeric)))
    if prep.get("categorical"):
        categorical = prep["categorical_imputer"].transform(frame[prep["categorical"]])
        parts.append(prep["encoder"].transform(categorical))
    return sparse.hstack(parts, format="csr")


def predict_classification_proba(cls_bundle, frame):
    sub = frame[cls_bundle["metadata"]["features"]]
    if "pipeline" in cls_bundle:
        return cls_bundle["pipeline"].predict_proba(sub)[:, 1]
    if "fitted" in cls_bundle:
        fitted = cls_bundle["fitted"]
        matrix = _apply_notebook_preprocessing(sub[fitted["columns"]], fitted["preprocessing"])
        if fitted.get("reducer") is not None:
            dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
            matrix = fitted["reducer"].transform(dense)
        inputs = matrix.toarray() if (fitted.get("dense") and sparse.issparse(matrix)) else matrix
        return fitted["model"].predict_proba(inputs)[:, 1]
    raise ValueError("Unsupported classification artifact format.")


def build_classification_report_from_outputs(metadata):
    val_path = OUTPUT_DIR / "training_validation_comparison.csv"
    test_path = OUTPUT_DIR / "final_test_comparison.csv"
    pca_path = OUTPUT_DIR / "pca_lda_comparison.csv"

    ui_comparison = []
    if val_path.exists() and test_path.exists():
        val_df = pd.read_csv(val_path)
        for col in ("cohort", "Cohort"):
            if col in val_df.columns:
                val_df = val_df.loc[val_df[col].eq("Validation")]
        test_df = pd.read_csv(test_path)

        m_v = "model" if "model" in val_df.columns else "Model"
        c_v = "configuration" if "configuration" in val_df.columns else "Configuration"
        m_t = "model" if "model" in test_df.columns else "Model"
        c_t = "configuration" if "configuration" in test_df.columns else "Configuration"
        test_lookup = {(str(r[m_t]), str(r[c_t])): r for _, r in test_df.iterrows()}

        for _, vr in val_df.iterrows():
            key = (str(vr[m_v]), str(vr[c_v]))
            tr = test_lookup.get(key)
            if tr is None:
                continue
            fit_val = vr.get("fit_seconds", vr.get("FitSeconds", 0.0))
            ui_comparison.append({
                "task": "Cancellation (IsCanceled)",
                "model": key[0],
                "configuration": key[1],
                "feature_mode": str(vr.get("feature_mode", vr.get("FeatureMode", "basic"))),
                "val_roc_auc": round(float(vr["ROC_AUC"]), 4),
                "val_pr_auc": round(float(vr["AveragePrecision"]), 4),
                "val_f1": round(float(vr["F1"]), 4),
                "test_roc_auc": round(float(tr["ROC_AUC"]), 4),
                "test_pr_auc": round(float(tr["AveragePrecision"]), 4),
                "test_f1": round(float(tr["F1"]), 4),
                "test_accuracy": round(float(tr["Accuracy"]), 4),
                "fit_seconds": round(float(fit_val), 2) if pd.notna(fit_val) else 0.0,
                "selected": bool(tr.get("selected", tr.get("Selected", False))),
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
    return {
        "selected": {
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
            "artifact": str(ARTIFACT.relative_to(ROOT)),
        },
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cancellation classification pipeline.")
    parser.add_argument("--retune", action="store_true", help="Re-run CV Grid Search and Optuna tuning.")
    parser.add_argument("--load-only", action="store_true", help="Load existing artifact without refitting.")
    args = parser.parse_args(argv)

    cleaned = pd.read_csv(DATA / "processed_EDA/H2_cleaned.csv")
    cleaned.columns = cleaned.columns.str.strip()
    for col in CATEGORIES:
        cleaned[col] = cleaned[col].astype(object).map(
            lambda v: str(v).strip() if pd.notna(v) else np.nan
        )

    with threadpool_limits(limits=2):
        _, report = load_or_build_classification_bundle(
            cleaned, force_retrain=not args.load_only, retune=args.retune,
        )
    print("Selected:", report["selected"]["model"], "|", report["selected"]["score"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
