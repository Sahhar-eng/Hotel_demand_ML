"""CSE382 Task B: Cancellation classification + Section 9 PCA & LDA pipeline entrypoint.

Run from the project root:

    python -m src.classification.pipeline            # fit locked notebook models + PCA/LDA + test eval
    python -m src.classification.pipeline --retune   # also re-run chronological CV tuning
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from booking_app.model import CATEGORIES, DATA
from booking_app.pipelines import load_or_build_classification_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CSE382 Task B classification + PCA/LDA pipeline.")
    parser.add_argument("--retune", action="store_true", help="Re-run chronological CV hyperparameter search.")
    parser.add_argument("--load-only", action="store_true", help="Load existing artifact if present without refitting.")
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
