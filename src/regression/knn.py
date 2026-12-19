"""KNN Regressor (baseline) and tuning with RandomizedSearchCV."""
import time

from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from data import DATA_PATH, SEED, make_cv, make_preprocessor, prepare_data, save_model_run

NAME = "knn"
PREPROCESSOR = "knn"
SUBSAMPLE = 20000  # Keep KNN fast on CPU


def run(data=None):
    data = data or prepare_data(DATA_PATH)
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]

    if len(X_tr) > SUBSAMPLE:
        idx = X_tr.sample(n=SUBSAMPLE, random_state=SEED).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]

    # 1. Baseline: default K=5, uniform weights
    baseline = Pipeline([
        ("prep", make_preprocessor(PREPROCESSOR)),
        ("model", KNeighborsRegressor(n_neighbors=5, weights="uniform")),
    ])
    t0 = time.perf_counter()
    baseline.fit(X_tr, y_tr)
    base_time = time.perf_counter() - t0

    # 2. Tuning: RandomizedSearchCV over k, weights, and distance metric p
    pipe = Pipeline([("prep", make_preprocessor(PREPROCESSOR)), ("model", KNeighborsRegressor())])
    param_dist = {
        "model__n_neighbors": randint(5, 80),
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }
    search = RandomizedSearchCV(pipe, param_dist, n_iter=3, cv=make_cv(3),
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1)
    t0 = time.perf_counter()
    search.fit(X_tr, y_tr)
    tune_time = time.perf_counter() - t0

    return save_model_run(NAME, baseline, search, X_tr, y_tr, X_val, y_val, base_time, tune_time)


if __name__ == "__main__":
    run()
