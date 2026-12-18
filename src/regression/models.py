from __future__ import annotations

from scipy.stats import loguniform, randint

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.regression.build_features import build_preprocessor

SEED = 42

MODEL_ZOO = {
    "linear_ridge": {
        "label": "Linear regression (OLS baseline / Ridge tuned)",
        "preprocessor": "linear",
        "baseline": LinearRegression(),
        "tuned": Ridge(random_state=SEED),
        "search": "grid",
        "param_grid": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "tuned_label": "Ridge(alpha)",
        "why": "OLS gives the reference point; Ridge adds L2 shrinkage, which "
               "is the only meaningful knob in this family and helps with the "
               "collinear one-hot columns.",
    },
    "knn": {
        "label": "K-nearest neighbours",
        "preprocessor": "knn",
        "train_subsample": 20000,
        "baseline": KNeighborsRegressor(n_neighbors=5, weights="uniform"),
        "tuned": KNeighborsRegressor(),
        "search": "randomized",
        "param_dist": {
            "model__n_neighbors": randint(5, 80),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        "tuned_label": "KNeighborsRegressor(n_neighbors, weights, p)",
        "why": "Distance-based, so it needs the scaled representation and its "
               "k / weighting / distance metric are worth searching.",
    },
    "random_forest": {
        "label": "Random forest",
        "preprocessor": "tree",
        "baseline": RandomForestRegressor(n_estimators=100, random_state=SEED,
                                          n_jobs=1),
        "tuned": RandomForestRegressor(random_state=SEED, n_jobs=1),
        "search": "randomized",
        "param_dist": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [None, 12, 20],
            "model__min_samples_leaf": [1, 3, 8],
            "model__max_features": ["sqrt", 0.3],
            "model__max_samples": [0.6, 0.9],
        },
        "tuned_label": "RandomForestRegressor(n_estimators, max_depth, ...)",
        "why": "Bagged trees: the required ensemble model. Depth and leaf size "
               "control over-fitting on the high-cardinality agency/company "
               "codes; max_features controls tree decorrelation.",
    },
    "hist_gradient_boosting": {
        "label": "Gradient boosting (scikit-learn HistGradientBoosting)",
        "preprocessor": "tree",
        "baseline": HistGradientBoostingRegressor(random_state=SEED,
                                                  max_iter=100),
        "tuned": HistGradientBoostingRegressor(random_state=SEED),
        "search": "randomized",
        "param_dist": {
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_iter": [150, 250, 350],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [10, 20, 50],
            "model__l2_regularization": loguniform(1e-3, 10.0),
        },
        "tuned_label": "HistGradientBoostingRegressor(learning_rate, ...)",
        "why": "Boosted trees are the usual strong baseline on tabular data and "
               "the spec asks for a boosting family next to bagging.",
    },
}

MODEL_ORDER = ["linear_ridge", "knn", "random_forest", "hist_gradient_boosting"]


def build_pipeline(model_name: str, seed: int = SEED) -> Pipeline:
  
    spec = MODEL_ZOO[model_name]
    return Pipeline([
        ("prep", build_preprocessor(spec["preprocessor"], seed=seed)),
        ("model", spec["baseline"]),
    ])


def build_tuned_pipeline(model_name: str, seed: int = SEED) -> Pipeline:
    spec = MODEL_ZOO[model_name]
    return Pipeline([
        ("prep", build_preprocessor(spec["preprocessor"], seed=seed)),
        ("model", spec["tuned"]),
    ])


def describe_search_spaces() -> list[dict]:
    rows = []
    for name in MODEL_ORDER:
        spec = MODEL_ZOO[name]
        space = spec.get("param_dist") or spec.get("param_grid")
        for param, values in space.items():
            pretty = (list(values) if isinstance(values, list)
                      else f"randint/loguniform({getattr(values, 'args', '')})")
            rows.append({"model": name, "search": spec["search"],
                         "parameter": param, "space": pretty})
    return rows
