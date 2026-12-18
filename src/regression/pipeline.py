from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.regression.load_data import load_raw, profile, resolve_data_path, validate_schema
from src.regression.evaluate_regression import (METRIC_COLUMNS,
                                                plot_adr_by_category,
                                                plot_feature_importance,
                                                plot_model_comparison,
                                                plot_pred_vs_actual,
                                                plot_residuals,
                                                plot_search_progress,
                                                plot_target_distribution,
                                                regression_metrics, to_markdown)
from src.regression.build_features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                                         build_feature_frame,
                                         feature_audit_table)
from src.regression.preprocess import (TargetWinsorizer, clean, eda_summary,
                                          split_data)
from src.regression.models import (MODEL_ORDER, MODEL_ZOO, build_pipeline,
                                   describe_search_spaces)
from src.regression.tune_regression import (candidate_list, finalize_search,
                                        search_candidates)

TARGET = "ADR"


# Config / paths
def load_config(config_path: str | Path = "config.yaml",
                data_path: str | None = None) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["paths"]["data_path"] = str(resolve_data_path(cfg["paths"]["data_path"],
                                                      data_path))
    for key in ("artifacts_dir", "outputs_dir", "figures_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["artifacts_dir"], "models").mkdir(parents=True, exist_ok=True)
    return cfg


def prepare_data(cfg: dict) -> dict:
    raw = load_raw(cfg["paths"]["data_path"])
    report = validate_schema(raw)
    cleaned, clean_log = clean(raw, cfg)
    frame = build_feature_frame(cleaned, cfg)
    splits = split_data(frame, cfg,
                        feature_columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    winsorizer = TargetWinsorizer(cfg["target"]["winsorize_upper_quantile"])
    winsorizer.fit(splits["train"][TARGET])

    out = {"raw": raw, "clean_log": clean_log, "schema": report,
           "winsorizer": winsorizer, "strategy": splits["strategy"]}
    for name in ("train", "val", "test"):
        part = splits[name]
        X = part.drop(columns=[TARGET])
        y = winsorizer.transform(part[TARGET])
        out[name] = {"X": X, "y": y, "y_raw": part[TARGET].reset_index(drop=True)}
    return out


def fit_sample(model_name: str, X: pd.DataFrame, y: pd.Series,
               seed: int) -> tuple[pd.DataFrame, pd.Series]:
    n = MODEL_ZOO[model_name].get("train_subsample")
    if not n or n >= len(X):
        return X, y
    idx = X.sample(n=n, random_state=seed).index
    return X.loc[idx], y.loc[idx]


def _append_metrics(cfg: dict, rows: list[dict], filename: str):
    if not rows:
        return
    path = Path(cfg["paths"]["outputs_dir"]) / filename
    df = pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "config", "split"], keep="last")
    df.to_csv(path, index=False)


# Stage: analyze
def stage_analyze(cfg: dict) -> dict:
    raw = load_raw(cfg["paths"]["data_path"])
    validate_schema(raw)
    cleaned, clean_log = clean(raw, cfg)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])

    profile(raw).to_csv(out_dir / "data_profile.csv", index=False)
    eda_summary(raw).to_csv(out_dir / "eda_summary.csv", index=False)
    feature_audit_table().to_csv(out_dir / "leakage_audit.csv", index=False)
    pd.DataFrame(describe_search_spaces()).to_csv(
        out_dir / "search_spaces.csv", index=False)
    pd.DataFrame([clean_log]).to_csv(out_dir / "cleaning_log.csv", index=False)

    winsor = TargetWinsorizer(cfg["target"]["winsorize_upper_quantile"]).fit(
        cleaned[TARGET])
    plot_target_distribution(cleaned[TARGET], winsor.upper_bound_,
                             fig_dir / "01_adr_distribution.png")
    plot_adr_by_category(cleaned, "MarketSegment", fig_dir / "02_adr_by_segment.png")
    plot_adr_by_category(cleaned, "ReservedRoomType",
                         fig_dir / "03_adr_by_room_type.png")
    print(f"[analyze] rows={len(raw)} after_cleaning={len(cleaned)} "
          f"winsor_bound={winsor.upper_bound_:.2f}")
    print(f"[analyze] cleaning log: {clean_log}")
    return {"clean_log": clean_log, "winsor_bound": winsor.upper_bound_}


# Stage: train (baselines)
def stage_train(cfg: dict, models: list[str] | None = None) -> pd.DataFrame:
    data = prepare_data(cfg)
    models = models or MODEL_ORDER
    art = Path(cfg["paths"]["artifacts_dir"])
    rows = []

    for name in models:
        pipeline = build_pipeline(name, seed=int(cfg["seed"]))
        X_fit, y_fit = fit_sample(name, data["train"]["X"], data["train"]["y"],
                                  int(cfg["seed"]))
        started = time.perf_counter()
        pipeline.fit(X_fit, y_fit)
        train_time = time.perf_counter() - started
        pred = pipeline.predict(data["val"]["X"])
        metrics = regression_metrics(data["val"]["y"], pred)
        joblib.dump(pipeline, art / "models" / f"{name}_baseline.joblib")
        rows.append({"model": name, "config": "baseline", "split": "val",
                     "n_train_used": int(len(X_fit)),
                     "train_time_s": round(train_time, 2),
                     "cv_rmse_mean": None, "cv_rmse_std": None,
                     "best_params": "default", **metrics})
        print(f"[train] {name:24s} val RMSE={metrics['rmse']:.4f} "
              f"MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f} "
              f"({train_time:.1f}s)")

    _append_metrics(cfg, rows, "metrics_validation.csv")
    return pd.DataFrame(rows)


# Stage: tune
def stage_tune(cfg: dict, models: list[str] | None = None,
               budget_seconds: float | None = None) -> pd.DataFrame:

    data = prepare_data(cfg)
    models = models or MODEL_ORDER
    art = Path(cfg["paths"]["artifacts_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    rows, summaries = [], []

    for name in models:
        X_fit, y_fit = fit_sample(name, data["train"]["X"], data["train"]["y"],
                                  int(cfg["seed"]))
        table, complete = search_candidates(name, X_fit, y_fit, cfg,
                                            budget_seconds=budget_seconds)
        table.to_csv(out_dir / f"tuning_results_{name}.csv", index=False)
        plot_search_progress(table, name, fig_dir / f"tuning_{name}.png")

        if not complete:
            print(f"[tune] {name}: {len(table)} of "
                  f"{len(candidate_list(name, cfg))} candidates evaluated. "
                  f"Re-run `python main.py tune --model {name}` to continue.")
            break

        pipeline, summary = finalize_search(name, table, X_fit, y_fit,
                                            data["val"]["X"], data["val"]["y"], cfg)
        joblib.dump(pipeline, art / "models" / f"{name}_tuned.joblib")
        summaries.append(summary)

        pred = pipeline.predict(data["val"]["X"])
        metrics = regression_metrics(data["val"]["y"], pred)
        rows.append({"model": name, "config": "tuned", "split": "val",
                     "n_train_used": int(len(X_fit)),
                     "train_time_s": summary["search_time_s"],
                     "cv_rmse_mean": summary["best_cv_rmse"],
                     "cv_rmse_std": summary["best_cv_rmse_std"],
                     "best_params": summary["best_params"], **metrics})
        print(f"[tune] {name:24s} best CV RMSE={summary['best_cv_rmse']:.4f} "
              f"val RMSE={metrics['rmse']:.4f} params={summary['best_params']}")

        
        _append_metrics(cfg, [rows[-1]], "metrics_validation.csv")
        path = out_dir / "tuning_summary.csv"
        table = pd.DataFrame([summary])
        if path.exists():
            table = pd.concat([pd.read_csv(path), table], ignore_index=True)
            table = table.drop_duplicates(subset=["model"], keep="last")
        table.to_csv(path, index=False)

    return pd.DataFrame(rows)


# Stage: evaluate (the single test-set pass)
def stage_evaluate(cfg: dict, models: list[str] | None = None) -> pd.DataFrame:
    data = prepare_data(cfg)
    art = Path(cfg["paths"]["artifacts_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])

    X_fit = pd.concat([data["train"]["X"], data["val"]["X"]], ignore_index=True)
    y_fit = pd.concat([data["train"]["y"], data["val"]["y"]], ignore_index=True)
    X_test, y_test = data["test"]["X"], data["test"]["y"]

    val_table = pd.read_csv(out_dir / "metrics_validation.csv")
    models = models or MODEL_ORDER
    rows, fitted = [], {}

    for name in models:
        for config in ("baseline", "tuned"):
            path = art / "models" / f"{name}_{config}.joblib"
            if not path.exists():
                print(f"[evaluate] skip {name}/{config}: artifact missing")
                continue
            pipeline = joblib.load(path)
            X_use, y_use = fit_sample(name, X_fit, y_fit, int(cfg["seed"]))
            started = time.perf_counter()
            pipeline.fit(X_use, y_use)
            fit_time = time.perf_counter() - started
            pred = pipeline.predict(X_test)
            metrics = regression_metrics(y_test, pred)
            fitted[(name, config)] = (pipeline, pred)
            joblib.dump(pipeline, art / "models" / f"{name}_{config}_final.joblib")
            vrow = val_table[(val_table["model"] == name) &
                             (val_table["config"] == config)]
            rows.append({
                "model": name, "config": config, "split": "test",
                "n_train_used": int(len(X_use)),
                "train_time_s": round(fit_time, 2),
                "cv_rmse_mean": (None if vrow.empty
                                 else float(vrow["cv_rmse_mean"].iloc[0])),
                "cv_rmse_std": (None if vrow.empty
                                else float(vrow["cv_rmse_std"].iloc[0])),
                "best_params": ("" if vrow.empty
                                else str(vrow["best_params"].iloc[0])),
                **metrics})
            print(f"[evaluate] {name:24s} {config:8s} TEST RMSE={metrics['rmse']:.4f} "
                  f"MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f}")

    test_path = out_dir / "metrics_test.csv"
    new_rows = pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS)
    if test_path.exists():
        previous = pd.read_csv(test_path)
        previous = previous[~previous["model"].isin(models)]
        new_rows = pd.concat([previous, new_rows], ignore_index=True)
    test_table = new_rows.reindex(columns=METRIC_COLUMNS)
    test_table.to_csv(test_path, index=False)

    missing_models = [m for m in MODEL_ORDER if m not in set(test_table["model"])]
    if missing_models:
        print(f"[evaluate] still to run: {missing_models} - "
              f"re-run `python main.py evaluate --model {' '.join(missing_models)}`")
        return test_table
    return _finalize_evaluation(cfg, data, test_table, fitted)


def _finalize_evaluation(cfg: dict, data: dict, test_table: pd.DataFrame,
                         fitted: dict | None = None) -> pd.DataFrame:
    
    fitted = fitted or {}
    art = Path(cfg["paths"]["artifacts_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])

    X_fit = pd.concat([data["train"]["X"], data["val"]["X"]], ignore_index=True)
    y_fit = pd.concat([data["train"]["y"], data["val"]["y"]], ignore_index=True)
    X_test, y_test = data["test"]["X"], data["test"]["y"]

    val_table = pd.read_csv(out_dir / "metrics_validation.csv")
    val_idx = val_table.set_index(["model", "config"])
    test_table = test_table.copy()
    for metric in ("mae", "rmse", "r2"):
        test_table[f"val_{metric}"] = [val_idx.loc[(m, c), metric] for m, c in
                                       zip(test_table["model"], test_table["config"])]
    tuned = test_table[test_table["config"] == "tuned"].dropna(subset=["val_rmse"])
    tuned = tuned.assign(_cv=tuned["cv_rmse_mean"].fillna(1e9))
    best_row = tuned.sort_values(["val_rmse", "_cv"]).iloc[0]
    best_name = str(best_row["model"])

    if (best_name, "tuned") in fitted:
        best_pipeline, best_pred = fitted[(best_name, "tuned")]
    else:  
        best_pipeline = joblib.load(art / "models" / f"{best_name}_tuned.joblib")
        X_use, y_use = fit_sample(best_name, X_fit, y_fit, int(cfg["seed"]))
        best_pipeline.fit(X_use, y_use)
        best_pred = best_pipeline.predict(X_test)
    joblib.dump(best_pipeline, art / "best_model.joblib")

    comparison = test_table.copy()
    comparison = comparison[["model", "config", "cv_rmse_mean", "val_mae",
                             "val_rmse", "val_r2", "mae", "mse", "rmse", "r2",
                             "mape_pct", "train_time_s", "n_train_used",
                             "best_params"]]
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "model_comparison.md").write_text(
        "# ADR regression: baseline vs tuned\n\n"
        "CV = K-fold on TRAIN only. val/test are the held-out splits. "
        "Selection criterion: lowest validation RMSE among the tuned models.\n\n"
        + to_markdown(comparison.round(4)), encoding="utf-8")

    raw_metrics = regression_metrics(data["test"]["y_raw"], pd.Series(best_pred))
    pd.DataFrame([{"model": best_name,
                   **{f"raw_target_{k}": v for k, v in raw_metrics.items()}}]
                 ).to_csv(out_dir / "test_metrics_raw_target.csv", index=False)

    plot_model_comparison(test_table, fig_dir / "04_model_comparison.png",
                          split_label="test")
    plot_pred_vs_actual(y_test, best_pred, fig_dir / "05_pred_vs_actual.png",
                        f"{best_name} (tuned) - test set")
    plot_residuals(y_test, best_pred, fig_dir / "06_residuals.png",
                   f"{best_name} (tuned) - test set")
    plot_feature_importance(best_pipeline, fig_dir / "07_feature_importance.png")

    metadata = {
        "task": "regression",
        "target": TARGET,
        "prediction_point": "booking creation (LeadTime days before arrival)",
        "selected_model": best_name,
        "selection_criterion": "lowest validation RMSE among the tuned "
                               "configurations, CV RMSE as tie-break",
        "n_train": int(len(data["train"]["X"])),
        "n_val": int(len(data["val"]["X"])),
        "n_test": int(len(X_test)),
        "split_strategy": data["strategy"],
        "target_winsorizer": data["winsorizer"].state(),
        "features": list(data["train"]["X"].columns),
        "dropped_as_leakage": cfg["data"]["leakage_drop"],
        "test_metrics_selected_model": regression_metrics(y_test, best_pred),
        "test_metrics_raw_target": raw_metrics,
        "seed": int(cfg["seed"]),
    }
    (art / "metadata.json").write_text(json.dumps(metadata, indent=2),
                                       encoding="utf-8")
    joblib.dump(data["winsorizer"], art / "target_winsorizer.joblib")

    print(f"\n[finalize] selected model: {best_name} (tuned) by validation "
          f"RMSE={best_row['val_rmse']:.4f} (CV RMSE {best_row['cv_rmse_mean']:.4f})")
    print(to_markdown(comparison[["model", "config", "cv_rmse_mean", "val_rmse",
                                  "mae", "rmse", "r2"]].round(4)))
    return comparison


def stage_finalize(cfg: dict) -> pd.DataFrame:
    
    data = prepare_data(cfg)
    test_table = pd.read_csv(Path(cfg["paths"]["outputs_dir"]) / "metrics_test.csv")
    return _finalize_evaluation(cfg, data, test_table)


# Stage: protocols (split-strategy robustness check)
def stage_protocols(cfg: dict, models: tuple[str, ...] = ("random_forest",
                                                          "hist_gradient_boosting"),
                    only: list[str] | None = None) -> pd.DataFrame:

    import copy

    data_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    raw = load_raw(cfg["paths"]["data_path"])
    cleaned, _ = clean(raw, cfg)
    frame = build_feature_frame(cleaned, cfg)
    art = Path(cfg["paths"]["artifacts_dir"])

    protocols = [("temporal_grouped", "temporal", True),
                 ("random_grouped", "random", True),
                 ("random_ungrouped", "random", False)]
    if only:
        protocols = [p for p in protocols if p[0] in only]
    rows = []
    for label, strategy, grouped in protocols:
        cfg2 = copy.deepcopy(cfg)
        cfg2["split"]["strategy"] = strategy
        cfg2["split"]["group_by_duplicates"] = grouped
        splits = split_data(frame, cfg2, feature_columns=data_cols)
        winsor = TargetWinsorizer(cfg["target"]["winsorize_upper_quantile"]).fit(
            splits["train"][TARGET])
        X_tr = splits["train"].drop(columns=[TARGET])
        y_tr = winsor.transform(splits["train"][TARGET])
        X_te = splits["test"].drop(columns=[TARGET])
        y_te = winsor.transform(splits["test"][TARGET])
        for name in models:
            path = art / "models" / f"{name}_tuned.joblib"
            if not path.exists():
                print(f"[protocols] skip {name}: {path} missing (run `tune` first)")
                continue
            pipeline = joblib.load(path)
            pipeline.fit(X_tr, y_tr)
            metrics = regression_metrics(y_te, pipeline.predict(X_te))
            rows.append({"protocol": label, "model": name,
                         "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
                         "test_adr_mean": round(float(splits["test"][TARGET].mean()), 2),
                         **metrics})
            print(f"[protocols] {label:16s} {name:22s} RMSE={metrics['rmse']:.3f} "
                  f"MAE={metrics['mae']:.3f} R2={metrics['r2']:.3f}")

    out_path = Path(cfg["paths"]["outputs_dir"]) / "protocol_comparison.csv"
    table = pd.DataFrame(rows)
    if out_path.exists() and len(table):
        previous = pd.read_csv(out_path)
        keys = set(zip(table["protocol"], table["model"]))
        mask = [k not in keys for k in zip(previous["protocol"], previous["model"])]
        table = pd.concat([previous.loc[mask], table], ignore_index=True)
    table.to_csv(out_path, index=False)
    return table


# Stage: ablation (leakage sensitivity)
def stage_ablate(cfg: dict, only: list[str] | None = None) -> pd.DataFrame:
    
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.preprocessing import OrdinalEncoder

    data = prepare_data(cfg)
    X_tr, y_tr = data["train"]["X"], data["train"]["y"]
    X_va, y_va = data["val"]["X"], data["val"]["y"]

    summary_path = Path(cfg["paths"]["outputs_dir"]) / "tuning_summary.csv"
    tuned_params = {}
    if summary_path.exists():
        row = pd.read_csv(summary_path).set_index("model").loc["random_forest"]
        tuned_params = {k.replace("model__", ""): v
                        for k, v in json.loads(row["best_params"]).items()}

    experiments = {
        "full_feature_set": [],
        "without_CustomerType": ["CustomerType"],
        "without_self_reported": ["TotalOfSpecialRequests",
                                  "RequiredCarParkingSpaces"],
        "without_guest_history": ["IsRepeatedGuest", "PreviousCancellations",
                                  "PreviousBookingsNotCanceled"],
    }
    if only:
        experiments = {k: v for k, v in experiments.items() if k in only}

    rows = []
    for label, drop_cols in experiments.items():
        cols = [c for c in X_tr.columns if c not in drop_cols]
        num = [c for c in NUMERIC_FEATURES if c in cols]
        cat = [c for c in CATEGORICAL_FEATURES if c in cols]
        prep = ColumnTransformer([
            ("num", SkPipeline([("impute", SimpleImputer(strategy="median"))]), num),
            ("cat", SkPipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                ("ordinal", OrdinalEncoder(
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1))]), cat),
        ])
        model = RandomForestRegressor(random_state=int(cfg["seed"]), n_jobs=1,
                                      **tuned_params)
        pipe = SkPipeline([("prep", prep), ("model", model)])
        pipe.fit(X_tr[cols], y_tr)
        metrics = regression_metrics(y_va, pipe.predict(X_va[cols]))
        rows.append({"experiment": label,
                     "dropped": ", ".join(drop_cols) or "-", **metrics})
        print(f"[ablate] {label:26s} val RMSE={metrics['rmse']:.4f} "
              f"MAE={metrics['mae']:.4f} R2={metrics['r2']:.4f}")

    out_path = Path(cfg["paths"]["outputs_dir"]) / "ablation.csv"
    table = pd.DataFrame(rows)
    if out_path.exists() and len(table):
        previous = pd.read_csv(out_path)
        previous = previous[~previous["experiment"].isin(table["experiment"])]
        table = pd.concat([previous, table], ignore_index=True)
    table.to_csv(out_path, index=False)
    return table


def stage_all(cfg: dict) -> None:
    stage_analyze(cfg)
    stage_train(cfg)
    stage_tune(cfg)
    stage_evaluate(cfg)
    stage_protocols(cfg)
