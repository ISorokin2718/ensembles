from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.tree import DecisionTreeRegressor

from .utils import ConvergenceHistory, ConvergenceTracker, load_trees, save_trees


class RandomForestMSE:
    def __init__(
        self, n_estimators: int, tree_params: dict[str, Any] | None = None
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        self.n_estimators = n_estimators
        params = dict(tree_params or {})
        params.setdefault("max_features", 1.0 / 3)
        seed = params.pop("random_state", None)
        if isinstance(seed, np.random.RandomState):  # pylint: disable=no-member
            seed = int(seed.randint(2**32, dtype=np.uint32))
        tree_seed, self._bootstrap_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(tree_seed)
        seeds = rng.integers(0, 2**32, size=n_estimators)
        self.forest = [DecisionTreeRegressor(**params, random_state=int(seed)) for seed in seeds]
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
        rng = np.random.default_rng(self._bootstrap_seed)
        train_sum = np.zeros(len(y))
        val_sum = np.zeros(len(y_val)) if y_val is not None else None
        for count, tree in enumerate(self.forest, start=1):
            rows = rng.integers(len(y), size=len(y))
            tree.fit(X[rows], y[rows])
            self._fitted_count = count
            if tracker.trace or patience is not None:
                train_sum += tree.predict(X)
                val_prediction = None
                if X_val is not None and val_sum is not None:
                    val_sum += tree.predict(X_val)
                    val_prediction = val_sum / count
                if tracker.update(train_sum / count, val_prediction):
                    break
        return tracker.result()

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Average predictions from the fitted bootstrap trees."""
        trees = self.forest[: self._fitted_count] or self.forest
        prediction = np.zeros(len(X))
        for tree in trees:
            prediction += tree.predict(X)
        return prediction / len(trees)

    def dump(self, dirpath: str) -> None:
        """Save the fitted ensemble in the template storage format."""
        params = {"n_estimators": self._fitted_count}
        save_trees(Path(dirpath), params, self.forest[: self._fitted_count])

    @classmethod
    def load(cls, dirpath: str) -> "RandomForestMSE":
        """Restore a fitted ensemble from disk."""
        params, trees = load_trees(Path(dirpath))
        instance = cls(params["n_estimators"])

        instance.forest = trees
        instance._fitted_count = len(instance.forest)
        return instance
