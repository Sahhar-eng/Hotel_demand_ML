"""Random Forest Regressor (baseline) and tuning with RandomizedSearchCV."""
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from data import DATA_PATH, SEED, make_cv, make_preprocessor, prepare_data, save_model_run

NAME = "random_forest"
PREPROCESSOR = "tree"
SUBSAMPLE = None


def run(data=None):
    data = data or prepare_data(DATA_PATH)
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]

    # 1. Baseline: default 100 trees
    baseline = Pipeline([
        ("prep", make_preprocessor(PREPROCESSOR)),
        ("model", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1)),
    ])
    t0 = time.perf_counter()
    baseline.fit(X_tr, y_tr)
    base_time = time.perf_counter() - t0

    # 2. Tuning: RandomizedSearchCV over tree depth, leaf size, features, and sample ratio
    pipe = Pipeline([
        ("prep", make_preprocessor(PREPROCESSOR)),
        ("model", RandomForestRegressor(random_state=SEED, n_jobs=1)),
    ])
    param_dist = {
        "model__n_estimators": [100, 150],
        "model__max_depth": [None, 12, 20],
        "model__min_samples_leaf": [1, 3, 8],
        "model__max_features": ["sqrt", 0.3],
        "model__max_samples": [0.6, 0.9],
    }
    search = RandomizedSearchCV(pipe, param_dist, n_iter=4, cv=make_cv(3),
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1)
    t0 = time.perf_counter()
    search.fit(X_tr, y_tr)
    tune_time = time.perf_counter() - t0

    return save_model_run(NAME, baseline, search, X_tr, y_tr, X_val, y_val, base_time, tune_time)


if __name__ == "__main__":
    run()
