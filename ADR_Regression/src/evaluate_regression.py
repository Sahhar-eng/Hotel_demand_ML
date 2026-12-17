from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)

METRIC_COLUMNS = ["model", "config", "split", "n_rows", "n_train_used", "mae",
                  "mse", "rmse", "r2", "mape_pct", "medae", "train_time_s",
                  "cv_rmse_mean", "cv_rmse_std", "best_params"]


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    safe = np.where(np.abs(y_true) < 1e-9, np.nan, y_true)
    return {
        "n_rows": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape_pct": round(float(np.nanmean(np.abs((y_true - y_pred) / safe)) * 100), 3),
        "medae": round(float(median_absolute_error(y_true, y_pred)), 4),
    }


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# Figures
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_target_distribution(adr: pd.Series, upper_bound: float, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(adr.clip(upper=adr.quantile(0.999)), bins=80, color="#4C72B0")
    axes[0].set_title("ADR distribution (clipped at 99.9th pct for display)")
    axes[0].set_xlabel("ADR"); axes[0].set_ylabel("bookings")
    axes[1].boxplot(adr.values, vert=True, widths=0.5)
    axes[1].axhline(upper_bound, color="red", ls="--",
                    label=f"winsor bound = {upper_bound:.1f}")
    axes[1].set_title("ADR box plot (outliers visible)")
    axes[1].legend()
    _save(fig, path)


def plot_adr_by_category(df: pd.DataFrame, column: str, path, top_n: int = 10):
    grp = (df.groupby(column)["ADR"].agg(["size", "median"])
             .sort_values("size", ascending=False).head(top_n))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(grp)), grp["median"], color="#55A868")
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels([str(i)[:14] for i in grp.index], rotation=45, ha="right")
    ax.set_ylabel("median ADR")
    ax.set_title(f"Median ADR by {column} (top {top_n} by volume)")
    _save(fig, path)


def plot_pred_vs_actual(y_true, y_pred, path, title: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color="#4C72B0", edgecolors="none")
    lim = [0, max(float(np.max(y_true)), float(np.max(y_pred))) * 1.02]
    ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("actual ADR"); ax.set_ylabel("predicted ADR")
    ax.set_title(title); ax.legend()
    _save(fig, path)


def plot_residuals(y_true, y_pred, path, title: str):
    resid = np.asarray(y_pred) - np.asarray(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, resid, s=6, alpha=0.25, color="#C44E52", edgecolors="none")
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_xlabel("predicted ADR"); axes[0].set_ylabel("residual (pred - actual)")
    axes[0].set_title("Residuals vs prediction")
    axes[1].hist(resid, bins=80, color="#8172B2")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_title(f"Residual distribution (mean {resid.mean():.2f})")
    axes[1].set_xlabel("residual")
    fig.suptitle(title)
    _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path, split_label: str = "validation"):
    models = list(dict.fromkeys(table["model"]))
    base = table[table["config"] == "baseline"].set_index("model")
    tuned = table[table["config"] == "tuned"].set_index("model")
    x = np.arange(len(models)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for metric, ax, better in [("rmse", axes[0], "lower"),
                               ("r2", axes[1], "higher")]:
        ax.bar(x - w / 2, [base.loc[m, metric] for m in models], w,
               label="baseline", color="#C44E52")
        ax.bar(x + w / 2, [tuned.loc[m, metric] for m in models], w,
               label="tuned", color="#4C72B0")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in models], fontsize=8)
        ax.set_title(f"{metric.upper()} on {split_label} set "
                     f"({'lower' if better == 'lower' else 'higher'} is better)")
        ax.legend()
    _save(fig, path)


def plot_feature_importance(pipeline, path, top_n: int = 20):
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    try:
        names = prep.get_feature_names_out()
    except Exception:
        return False
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        label = "impurity-based importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
        label = "|standardised coefficient|"
    else:
        return False
    order = np.argsort(values)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.2))
    ax.barh([str(names[i])[:40] for i in order], values[order], color="#4C72B0")
    ax.set_title(f"Top {top_n} features ({label})")
    _save(fig, path)
    return True


def plot_search_progress(results: pd.DataFrame, model_name: str, path):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.scatter(results["rank"], results["cv_rmse_mean"], s=28, color="#4C72B0")
    ax.set_xlabel("candidate rank (1 = best)")
    ax.set_ylabel("mean CV RMSE")
    ax.set_title(f"{model_name}: cross-validated RMSE per candidate")
    _save(fig, path)
