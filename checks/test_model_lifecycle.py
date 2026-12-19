"""Regressions for repeated fitting and early-stopped model serialization."""

import numpy as np
import pytest

from ensembles.boosting import GradientBoostingMSE
from ensembles.random_forest import RandomForestMSE


@pytest.mark.parametrize("model_class", [RandomForestMSE, GradientBoostingMSE])
def test_refit_matches_first_fit(model_class):
    """Refitting must reset counters and reproduce the same fitted ensemble."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3))
    y = 100 + 10 * x[:, 0] + x[:, 1] ** 2
    model = model_class(8, {"max_depth": 3, "random_state": 42})
    history = model.fit(x, y, trace=True)
    expected = model.predict(x)
    repeated = model.fit(x, y, trace=True)
    np.testing.assert_allclose(model.predict(x), expected)
    np.testing.assert_allclose(repeated["train"], history["train"])
    assert model._fitted_count == 8  # pylint: disable=protected-access


@pytest.mark.parametrize("model_class", [RandomForestMSE, GradientBoostingMSE])
def test_early_stopped_dump_load(model_class, tmp_path):
    """Persist exactly the trained trees after a constant-target plateau."""
    x = np.arange(60, dtype=float).reshape(20, 3)
    y = np.full(20, 42.0)
    model = model_class(10, {"random_state": 42})
    history = model.fit(x, y, x[:2], y[:2], patience=2)
    assert len(history["val"]) == 3
    path = str(tmp_path / "model")
    model.dump(path)
    restored = model_class.load(path)
    assert len(restored.forest) == 3
    np.testing.assert_allclose(restored.predict(x), y)
