from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterSampler, cross_validate

from src.regression.models import MODEL_ZOO, build_tuned_pipeline

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def candidate_list(model_name: str, cfg: dict) -> list[dict]:
   
    spec = MODEL_ZOO[model_name]
    seed = int(cfg["seed"])
    budget = cfg["search"].get(model_name, {})
    if spec["search"] == "grid":
        keys = list(spec["param_grid"])
        combos = [()]
        for key in keys:
            combos = [c + (v,) for c in combos for v in spec["param_grid"][key]]
        return [dict(zip(keys, combo)) for combo in combos]
    n_iter = int(budget.get("n_iter", 10))
    sampler = ParameterSampler(spec["param_dist"], n_iter=n_iter, random_state=seed)
    return [dict(p) for p in sampler]


def _clean_params(params: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def _checkpoint_path(cfg: dict, model_name: str) -> Path:
    return Path(cfg["paths"]["outputs_dir"]) / f"tuning_candidates_{model_name}.csv"


def load_checkpoint(cfg: dict, model_name: str) -> pd.DataFrame:
    path = _checkpoint_path(cfg, model_name)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["candidate_id", "params", "cv_rmse_mean",
                                 "cv_rmse_std", "cv_mae_mean", "cv_r2_mean",
                                 "fit_time_s"])


def evaluate_candidate(model_name: str, params: dict, X, y, cv, seed: int) -> dict:
    pipeline = build_tuned_pipeline(model_name, seed=seed).set_params(**params)
    started = time.perf_counter()
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=1,
                            error_score=np.nan)
    return {
        "cv_rmse_mean": float(-scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_mae_mean": float(-scores["test_mae"].mean()),
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "fit_time_s": round(time.perf_counter() - started, 2),
    }


def search_candidates(model_name: str, X, y, cfg: dict,
                      budget_seconds: float | None = None) -> tuple[pd.DataFrame, bool]:
 
    seed = int(cfg["seed"])
    spec = MODEL_ZOO[model_name]
    budget = cfg["search"].get(model_name, {})
    cv_folds = int(budget.get("cv_folds", cfg["cv"]["n_splits"]))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    candidates = candidate_list(model_name, cfg)
    checkpoint = load_checkpoint(cfg, model_name)
    done = set(checkpoint["candidate_id"].astype(int)) if len(checkpoint) else set()
    rows = checkpoint.to_dict("records")
    started = time.perf_counter()

    for cid, params in enumerate(candidates):
        if cid in done:
            continue
        metrics = evaluate_candidate(model_name, params, X, y, cv, seed)
        rows.append({"candidate_id": cid, "params": json.dumps(_clean_params(params)),
                     **metrics})
        pd.DataFrame(rows).to_csv(_checkpoint_path(cfg, model_name), index=False)
        print(f"[tune] {model_name} candidate {cid + 1}/{len(candidates)} "
              f"cv_rmse={metrics['cv_rmse_mean']:.4f} ({metrics['fit_time_s']:.0f}s)",
              flush=True)
        if budget_seconds and (time.perf_counter() - started) > budget_seconds:
            break

    table = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    complete = len(table) == len(candidates)
    return table, complete


def finalize_search(model_name: str, table: pd.DataFrame, X, y, X_val, y_val,
                    cfg: dict) -> tuple[object, dict]:
   
    seed = int(cfg["seed"])
    best_params = json.loads(table.iloc[0]["params"])
    pipeline = build_tuned_pipeline(model_name, seed=seed).set_params(**best_params)
    started = time.perf_counter()
    pipeline.fit(X, y)
    fit_time = time.perf_counter() - started
    summary = {
        "model": model_name,
        "search_method": ("grid search" if MODEL_ZOO[model_name]["search"] == "grid"
                          else "random search"),
        "cv_folds": int(cfg["search"].get(model_name, {}).get(
            "cv_folds", cfg["cv"]["n_splits"])),
        "n_candidates": int(len(table)),
        "optimisation_metric": "mean cross-validated RMSE",
        "best_params": json.dumps(best_params),
        "best_cv_rmse": round(float(table.iloc[0]["cv_rmse_mean"]), 4),
        "best_cv_rmse_std": round(float(table.iloc[0]["cv_rmse_std"]), 4),
        "best_cv_mae": round(float(table.iloc[0]["cv_mae_mean"]), 4),
        "best_cv_r2": round(float(table.iloc[0]["cv_r2_mean"]), 4),
        "search_time_s": round(float(table["fit_time_s"].sum()), 2),
        "final_fit_time_s": round(fit_time, 2),
    }
    return pipeline, summary
