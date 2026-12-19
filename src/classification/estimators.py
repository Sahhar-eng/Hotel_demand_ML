"""Custom scikit-learn helpers for the classification pipeline."""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import TimeSeriesSplit


def temporal_folds(dates, n_splits=3):
    # Split on unique booking dates so same-day bookings stay in one fold.
    unique_dates = np.sort(dates.unique())
    folds = []
    for train_dates, valid_dates in TimeSeriesSplit(n_splits=n_splits).split(unique_dates):
        tr = np.flatnonzero(dates.isin(unique_dates[train_dates]).to_numpy())
        va = np.flatnonzero(dates.isin(unique_dates[valid_dates]).to_numpy())
        folds.append((tr, va))
    return folds


class DenseTransformer(BaseEstimator, TransformerMixin):
    # Converts sparse encoder output to dense arrays for XGBoost, PCA, and LDA.
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
