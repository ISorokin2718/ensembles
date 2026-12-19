from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.tree import DecisionTreeRegressor

from .utils import ConvergenceHistory, ConvergenceTracker, load_trees, save_trees


class GradientBoostingMSE:
    const_prediction: float

    def __init__(
        self,
        n_estimators: int,
        tree_params: dict[str, Any] | None = None,
        learning_rate: float = 0.1,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        self.n_estimators = n_estimators
        params = dict(tree_params or {})
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        self.learning_rate = learning_rate
        self.const_prediction = 0.0
        self.forest = [DecisionTreeRegressor(**params) for _ in range(n_estimators)]
        self._fitted_count = 0

    def fit(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        X_val: npt.NDArray[np.float64] | None = None,
        y_val: npt.NDArray[np.float64] | None = None,
        trace: bool | None = None,
        patience: int | None = None,
    ) -> ConvergenceHistory | None:
        """Fit trees and optionally track train and validation RMSLE."""
        tracker = ConvergenceTracker(y, X_val, y_val, trace, patience)
        self._fitted_count = 0
        self.const_prediction = float(np.mean(y))
        train_prediction = np.full(len(y), self.const_prediction)
        val_prediction = np.full(len(y_val), self.const_prediction) if y_val is not None else None
        for tree in self.forest:
            tree.fit(X, y - train_prediction)
            self._fitted_count += 1
            train_prediction += self.learning_rate * tree.predict(X)
            if val_prediction is not None and X_val is not None and (tracker.trace or patience is not None):
                val_prediction += self.learning_rate * tree.predict(X_val)
            if (tracker.trace or patience is not None) and tracker.update(train_prediction, val_prediction):
                break
        return tracker.result()

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Sum the initial constant and the scaled tree predictions."""
        trees = self.forest[: self._fitted_count] or self.forest
        prediction = np.full(len(X), self.const_prediction)
        for tree in trees:
            prediction += self.learning_rate * tree.predict(X)
        return prediction

    def dump(self, dirpath: str) -> None:
        """Save the fitted ensemble in the template storage format."""
        params = {
            "n_estimators": self._fitted_count,
            "learning_rate": self.learning_rate,
            "const_prediction": self.const_prediction,
        }
        save_trees(Path(dirpath), params, self.forest[: self._fitted_count])

    @classmethod
    def load(cls, dirpath: str) -> "GradientBoostingMSE":
        """Restore a fitted ensemble from disk."""
        params, trees = load_trees(Path(dirpath))
        instance = cls(params["n_estimators"], learning_rate=params["learning_rate"])

        instance.forest = trees
        instance.const_prediction = params["const_prediction"]

        instance._fitted_count = len(instance.forest)
        return instance
