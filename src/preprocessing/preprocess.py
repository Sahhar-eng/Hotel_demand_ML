"""Backward-compatibility shim for unpickling target_winsorizer.joblib."""
from src.regression.preprocess import TargetWinsorizer

__all__ = ["TargetWinsorizer"]
