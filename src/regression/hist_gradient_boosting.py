"""HistGradientBoosting Regressor (baseline) and tuning with RandomizedSearchCV."""
import time

from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from data import DATA_PATH, SEED, make_cv, make_preprocessor, prepare_data, save_model_run

NAME = "hist_gradient_boosting"
PREPROCESSOR = "tree"
SUBSAMPLE = None


def run(data=None):
    data = data or prepare_data(DATA_PATH)
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]

    # 1. Baseline: default 100 boosting iterations
    baseline = Pipeline([
        ("prep", make_preprocessor(PREPROCESSOR)),
        ("model", HistGradientBoostingRegressor(max_iter=100, random_state=SEED)),
    ])
    t0 = time.perf_counter()
    baseline.fit(X_tr, y_tr)
    base_time = time.perf_counter() - t0

    # 2. Tuning: RandomizedSearchCV over learning rate, trees, leaves, and L2 regularization
    pipe = Pipeline([
        ("prep", make_preprocessor(PREPROCESSOR)),
        ("model", HistGradientBoostingRegressor(random_state=SEED)),
    ])
    param_dist = {
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__max_iter": [150, 250, 350],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [10, 20, 50],
        "model__l2_regularization": loguniform(1e-3, 10.0),
    }
    search = RandomizedSearchCV(pipe, param_dist, n_iter=6, cv=make_cv(3),
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1)
    t0 = time.perf_counter()
    search.fit(X_tr, y_tr)
    tune_time = time.perf_counter() - t0

    return save_model_run(NAME, baseline, search, X_tr, y_tr, X_val, y_val, base_time, tune_time)


if __name__ == "__main__":
    run()
