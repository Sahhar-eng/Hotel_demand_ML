"""Assemble the booking app's unified inference bundle from the project's saved task artifacts.

By default, this script LOADS saved artifacts for Regression, Classification, and Clustering
without retraining or re-tuning. Only missing/incompatible artifacts are built from locked
winning configurations. Pass `--retrain` to rebuild classification & clustering artifacts,
or `--retune` to also re-run chronological CV hyperparameter search for classification.
"""
from __future__ import annotations

import argparse
import os
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .model import ARTIFACT, CATEGORIES, DATA
from .pipelines import (
    load_or_build_classification_bundle,
    load_or_build_clustering_bundle,
    load_regression_bundle,
)


def train(*, retrain: bool = False, retune: bool = False) -> None:
    cleaned = pd.read_csv(DATA / "processed_EDA/H2_cleaned.csv")
    cleaned.columns = cleaned.columns.str.strip()
    for col in CATEGORIES:
        cleaned[col] = cleaned[col].astype(object).map(
            lambda v: str(v).strip() if pd.notna(v) else np.nan
        )

    print("1/3 Loading ADR Regression pipeline & saved weights (artifacts/regression)...", flush=True)
    regression_bundle, regression_report = load_regression_bundle()
    print("    Selected:", regression_report["selected"]["model"], "|", regression_report["selected"]["score"], flush=True)

    print("2/3 Loading/building Classification pipeline (Logistic, KNN, RF, XGBoost, Stacking + PCA/LDA)...", flush=True)
    classification_bundle, classification_report = load_or_build_classification_bundle(
        cleaned, force_retrain=retrain, retune=retune
    )
    print("    Selected:", classification_report["selected"]["model"], "|", classification_report["selected"]["score"], flush=True)

    print("3/3 Loading/building Clustering pipeline (K-Means k=2, weighted OHE + log1p)...", flush=True)
    clustering_bundle, clustering_report = load_or_build_clustering_bundle(
        cleaned, force_retrain=retrain
    )
    print("    Selected:", clustering_report["selected"]["model"], "|", clustering_report["selected"]["score"], flush=True)

    train_split = pd.read_csv(DATA / "classification_features/basic/train.csv", dtype={c: object for c in CATEGORIES})
    choices = {k: train_split[k].dropna().value_counts().index.tolist() for k in CATEGORIES}

    report = {
        "cleaned_rows": int(len(cleaned)),
        "training_rows": int(classification_report["splits"]["train"]),
        "validation_rows": int(classification_report["splits"]["validation"]),
        "test_rows": int(classification_report["splits"]["test"]),
        "selected": {
            "Cancellation": classification_report["selected"],
            "Daily rate": regression_report["selected"],
            "Clustering": clustering_report["selected"],
        },
        "classification_comparison": classification_report["comparison"],
        "pca_lda_comparison": classification_report["pca_lda_comparison"],
        "pca_summary": classification_report["pca_summary"],
        "regression_comparison": regression_report["comparison"],
        "cluster_comparison": clustering_report["cluster_comparison"],
        "clusters": clustering_report["clusters"],
        "clustering_pca_variance": clustering_report["pca_explained_variance"],
    }

    bundle = {
        "classification": classification_bundle,
        "regression": regression_bundle,
        "clustering": clustering_bundle,
        "choices": choices,
        "report": report,
    }

    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ARTIFACT.parent, delete=False) as temp:
        path = temp.name
    try:
        joblib.dump(bundle, path, compress=3)
        os.replace(path, ARTIFACT)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    print(f"Saved unified 3-task inference bundle to {ARTIFACT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble or rebuild the booking app's 3-task model bundle.")
    parser.add_argument("--retrain", action="store_true", help="Refit locked classification & clustering artifacts.")
    parser.add_argument("--retune", action="store_true", help="Re-run chronological CV tuning for classification.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        train(retrain=args.retrain, retune=args.retune)
