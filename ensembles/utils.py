"""RMSLE and convergence tracking for the ensemble regressors."""

import json
from pathlib import Path
from typing import Any, TypedDict

import joblib

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class ConvergenceHistory(TypedDict):
    """RMSLE after each fitted tree."""

    train: list[float]
    val: list[float] | None


def rmsle(y: FloatArray, z: FloatArray) -> float:
    """Compute RMSLE after clipping predictions to the nonnegative domain."""
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.maximum(z, 0))) ** 2)))


def whether_to_stop(convergence_history: ConvergenceHistory, patience: int) -> bool:
    """Check if the best observed score is at least patience iterations old."""
    scores = convergence_history["val"] or convergence_history["train"]
    return bool(scores) and len(scores) - 1 - int(np.argmin(scores)) >= patience


class ConvergenceTracker:
    """Collect scores on demand and detect a plateau."""

    def __init__(
        self,
        y: FloatArray,
        x_val: FloatArray | None,
        y_val: FloatArray | None,
        trace: bool | None,
        patience: int | None,
    ) -> None:
        if (x_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must be supplied together")
        if patience is not None and patience < 1:
            raise ValueError("patience must be positive")
        self.y = y
        self.y_val = y_val
        self.trace = y_val is not None if trace is None else trace
        self.patience = patience
        self.history: ConvergenceHistory = {"train": [], "val": [] if y_val is not None else None}

    def update(self, train_prediction: FloatArray, val_prediction: FloatArray | None) -> bool:
        """Record one stage and report whether it exhausted patience."""
        self.history["train"].append(rmsle(self.y, train_prediction))
        validation = self.history["val"]
        if validation is not None and self.y_val is not None and val_prediction is not None:
            validation.append(rmsle(self.y_val, val_prediction))
        return self.patience is not None and whether_to_stop(self.history, self.patience)

    def result(self) -> ConvergenceHistory | None:
        """Return the public history when tracing was requested."""
        return self.history if self.trace else None


def save_trees(path: Path, params: dict[str, Any], trees: list[Any]) -> None:
    """Save fitted trees and model parameters in the template layout."""
    if not trees:
        raise ValueError("Fit the model before saving")
    trees_path = path / "trees"
    trees_path.mkdir(parents=True)
    (path / "params.json").write_text(json.dumps(params, indent=4), encoding="utf-8")
    for index, tree in enumerate(trees):
        joblib.dump(tree, trees_path / f"tree_{index:04d}.joblib")


def load_trees(path: Path) -> tuple[dict[str, Any], list[Any]]:
    """Read model parameters and trees from a trusted local artifact."""
    params = json.loads((path / "params.json").read_text(encoding="utf-8"))
    trees = [joblib.load(path / "trees" / f"tree_{i:04d}.joblib") for i in range(params["n_estimators"])]
    return params, trees
