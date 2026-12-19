"""Linear Regression (baseline) and Ridge (tuned with GridSearchCV)."""
import time

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from data import DATA_PATH, SEED, make_cv, make_preprocessor, prepare_data, save_model_run

NAME = "linear_ridge"
PREPROCESSOR = "linear"
SUBSAMPLE = None


def run(data=None):
    data = data or prepare_data(DATA_PATH)
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]

    # 1. Baseline: plain Linear Regression (OLS)
    baseline = Pipeline([("prep", make_preprocessor(PREPROCESSOR)), ("model", LinearRegression())])
    t0 = time.perf_counter()
    baseline.fit(X_tr, y_tr)
    base_time = time.perf_counter() - t0

    # 2. Tuning: Ridge regression with GridSearchCV on alpha
    pipe = Pipeline([("prep", make_preprocessor(PREPROCESSOR)), ("model", Ridge(random_state=SEED))])
    param_grid = {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
    search = GridSearchCV(pipe, param_grid, cv=make_cv(3),
                          scoring="neg_root_mean_squared_error", n_jobs=1)
    t0 = time.perf_counter()
    search.fit(X_tr, y_tr)
    tune_time = time.perf_counter() - t0

    return save_model_run(NAME, baseline, search, X_tr, y_tr, X_val, y_val, base_time, tune_time)


if __name__ == "__main__":
    run()
