"""Read and validate the numeric data needed by the web service."""

from typing import BinaryIO

import numpy as np
import pandas as pd

from ensembles.utils import FloatArray


def read_csv(stream: BinaryIO) -> pd.DataFrame:
    """Read an uploaded CSV, requiring at least one observation."""
    frame = pd.read_csv(stream)
    if frame.empty:
        raise ValueError("CSV must contain at least one data row")
    return frame


def feature_matrix(frame: pd.DataFrame, features: list[str]) -> FloatArray:
    """Select the trained features in order and require finite numeric values."""
    missing = [column for column in features if column not in frame]
    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")
    if len(frame[features].select_dtypes(include="number").columns) != len(features):
        raise ValueError("Model features must be numeric")
    matrix = frame[features].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Model features must be finite")
    return matrix


def training_data(frame: pd.DataFrame, target: str) -> tuple[list[str], FloatArray, FloatArray]:
    """Collect numeric predictors and a finite nonnegative target."""
    columns = frame.select_dtypes(include="number").columns
    if target not in columns:
        raise ValueError("The target column must exist and be numeric")
    features = [column for column in columns if column != target]
    if not features or len(frame) < 2:
        raise ValueError("Training requires at least one numeric feature and two rows")
    y = frame[target].to_numpy(dtype=np.float64)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("RMSLE requires finite nonnegative target values")
    return features, feature_matrix(frame, features), y
