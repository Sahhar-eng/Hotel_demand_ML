"""Final test-set evaluation, baseline-vs-tuned comparison, and best-model selection."""
import json
import time

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data as cfg
import hist_gradient_boosting
import knn
import linear_ridge
import random_forest

MODEL_MODULES = {
    "linear_ridge": linear_ridge,
    "knn": knn,
    "random_forest": random_forest,
    "hist_gradient_boosting": hist_gradient_boosting,
}


def evaluate_all(data_path=cfg.DATA_PATH):
    cfg.ensure_dirs()
    dataset = cfg.prepare_data(data_path)
    X_tr, y_tr = dataset["train"]
    X_val, y_val = dataset["val"]
    X_test, y_test = dataset["test"]

    # Refit on train + val for the single final test-set evaluation
    X_full = pd.concat([X_tr, X_val], ignore_index=True)
    y_full = pd.concat([y_tr, y_val], ignore_index=True)

    val_df = pd.read_csv(cfg.OUTPUTS_DIR / "metrics_validation.csv")
    rows, fitted = [], {}

    for name, mod in MODEL_MODULES.items():
        for kind in ("baseline", "tuned"):
            path = cfg.ARTIFACTS_DIR / "models" / f"{name}_{kind}.joblib"
            if not path.exists():
                print(f"[evaluate] missing {path}, skipping")
                continue

            pipe = joblib.load(path)
            X_use, y_use = X_full, y_full
            if mod.SUBSAMPLE and len(X_use) > mod.SUBSAMPLE:
                idx = X_use.sample(n=mod.SUBSAMPLE, random_state=cfg.SEED).index
                X_use, y_use = X_use.loc[idx], y_use.loc[idx]

            t0 = time.perf_counter()
            pipe.fit(X_use, y_use)
            fit_time = time.perf_counter() - t0
            pred = pipe.predict(X_test)
            metrics = cfg.get_metrics(y_test, pred)

            joblib.dump(pipe, cfg.ARTIFACTS_DIR / "models" / f"{name}_{kind}_final.joblib")
            fitted[(name, kind)] = (pipe, pred)

            vrow = val_df[(val_df["model"] == name) & (val_df["config"] == kind)].iloc[0]
            rows.append({
                "model": name, "config": kind,
                "cv_rmse_mean": vrow["cv_rmse_mean"],
                "val_mae": vrow["mae"], "val_rmse": vrow["rmse"], "val_r2": vrow["r2"],
                "mae": metrics["mae"], "mse": metrics["mse"],
                "rmse": metrics["rmse"], "r2": metrics["r2"],
                "train_time_s": round(fit_time, 2), "n_train_used": len(X_use),
                "best_params": vrow["best_params"],
            })

    if not rows:
        raise RuntimeError("No trained models found. Run training first.")

    comp = pd.DataFrame(rows)
    comp.to_csv(cfg.OUTPUTS_DIR / "model_comparison.csv", index=False)
    # Also save at outputs/regression/ where booking_app GUI expects it
    gui_out = Path("outputs/regression")
    gui_out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(gui_out / "model_comparison.csv", index=False)

    # Select best tuned model by lowest validation RMSE (never using the test set)
    tuned = comp[comp["config"] == "tuned"].copy()
    best_row = tuned.sort_values(["val_rmse", "cv_rmse_mean"]).iloc[0]
    best_name = str(best_row["model"])
    best_pipe, best_pred = fitted[(best_name, "tuned")]

    joblib.dump(best_pipe, cfg.ARTIFACTS_DIR / "best_model.joblib")
    best_metrics = {"n_rows": len(y_test), **cfg.get_metrics(y_test, best_pred)}
    metadata = {
        "task": "regression",
        "target": cfg.TARGET,
        "prediction_point": "booking creation (LeadTime days before arrival)",
        "selected_model": best_name,
        "selection_criterion": "lowest validation RMSE among tuned models (CV RMSE tie-break)",
        "n_train": len(X_tr), "n_val": len(X_val), "n_test": len(X_test),
        "split_strategy": "temporal_grouped",
        "target_winsorizer": {"upper_quantile": cfg.WINSOR_QUANTILE, "upper_bound": dataset["upper_bound"]},
        "features": cfg.ALL_FEATURES,
        "dropped_as_leakage": list(cfg.LEAKAGE_DROP.keys()),
        "test_metrics_selected_model": best_metrics,
        "seed": cfg.SEED,
    }
    meta_text = json.dumps(metadata, indent=2)
    (cfg.ARTIFACTS_DIR / "metadata.json").write_text(meta_text, encoding="utf-8")
    (cfg.OUTPUTS_DIR / "metadata.json").write_text(meta_text, encoding="utf-8")

    # Plots: model comparison, predicted vs actual, residuals
    _plot_comparison(comp)
    _plot_predictions(y_test, best_pred, best_name)
    print(f"\n[evaluate] Selected model: {best_name} (val RMSE={best_row['val_rmse']})")
    print(comp[["model", "config", "cv_rmse_mean", "val_rmse", "mae", "rmse", "r2"]].to_string(index=False))
    return comp


def _plot_comparison(comp):
    models = list(dict.fromkeys(comp["model"]))
    base = comp[comp["config"] == "baseline"].set_index("model")
    tuned = comp[comp["config"] == "tuned"].set_index("model")
    x, w = np.arange(len(models)), 0.35

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, metric in enumerate(("rmse", "r2")):
        ax[i].bar(x - w / 2, [base.loc[m, metric] for m in models], w, label="baseline")
        ax[i].bar(x + w / 2, [tuned.loc[m, metric] for m in models], w, label="tuned")
        ax[i].set_xticks(x)
        ax[i].set_xticklabels([m.replace("_", "\n") for m in models], fontsize=8)
        ax[i].set_title(metric.upper())
        ax[i].legend()
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "04_model_comparison.png", dpi=120)
    plt.close()


def _plot_predictions(y_true, y_pred, name):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Predicted vs actual
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(y_true, y_pred, s=6, alpha=0.25)
    lim = [0, max(y_true.max(), y_pred.max()) * 1.02]
    plt.plot(lim, lim, "r--", lw=1, label="perfect")
    plt.xlabel("Actual ADR")
    plt.ylabel("Predicted ADR")
    plt.title(f"{name} (tuned) - Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "05_pred_vs_actual.png", dpi=120)
    plt.close()

    # Residuals
    resid = y_pred - y_true
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(y_pred, resid, s=6, alpha=0.25)
    ax[0].axhline(0, color="black", lw=1)
    ax[0].set_title("Residuals vs Predicted")
    ax[1].hist(resid, bins=60)
    ax[1].axvline(0, color="black", lw=1)
    ax[1].set_title(f"Residual Distribution (mean={resid.mean():.2f})")
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "06_residuals.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    evaluate_all()
