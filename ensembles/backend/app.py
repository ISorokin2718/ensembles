"""FastAPI routes for experiment registration, training, and inference."""

from errno import EEXIST, ENOTEMPTY
import json
import os
from pathlib import Path
import tempfile
from typing import Annotated, BinaryIO

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
import numpy as np
from pydantic import ValidationError

from ensembles.boosting import GradientBoostingMSE
from ensembles.random_forest import RandomForestMSE
from ensembles.utils import ConvergenceHistory

from .data import feature_matrix, read_csv, training_data
from .schemas import (
    ConvergenceHistoryResponse,
    ExistingExperimentsResponse,
    ExperimentConfig,
    ExperimentName,
    PredictionResponse,
    TrainingNeededResponse,
)

app = FastAPI()


def get_runs_dir() -> Path:
    """Return the directory used for persistent experiments."""
    return Path(os.environ.get("RUNS_DIR", Path.cwd() / "runs")).resolve()


def experiment_dir(experiment_name: str) -> Path:
    """Resolve the directory for a validated experiment name."""
    path = get_runs_dir() / experiment_name
    if not (path / "config.json").is_file():
        raise HTTPException(404, "Experiment not found")
    return path


def trained_dir(path: Path) -> Path:
    """Resolve the published trained model directory."""
    trained = path / "trained"
    if not (trained / "history.json").is_file():
        raise HTTPException(409, "Train the experiment first")
    return trained


def load_config(path: Path) -> ExperimentConfig:
    """Load the settings recorded at registration."""
    return ExperimentConfig.model_validate_json((path / "config.json").read_text(encoding="utf-8"))


def publish_directory(stage: Path, destination: Path) -> bool:
    """Publish a complete artifact with a single rename on the same filesystem."""
    try:
        stage.rename(destination)
    except OSError as error:
        if error.errno in (EEXIST, ENOTEMPTY):
            return False
        raise
    return True


def register(config: ExperimentConfig, stream: BinaryIO) -> ExperimentConfig:
    """Validate training data, then publish the config and original CSV together."""
    runs = get_runs_dir()
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".register-", dir=runs) as temporary:
        stage = Path(temporary) / "experiment"
        stage.mkdir()
        features, _, _ = training_data(read_csv(stream), config.target_column)
        if isinstance(config.max_features, int) and config.max_features > len(features):
            raise ValueError("max_features exceeds the number of numeric predictors")
        stream.seek(0)
        (stage / "train.csv").write_bytes(stream.read())
        (stage / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
        if not publish_directory(stage, runs / config.name):
            raise HTTPException(409, "An experiment with that name already exists")
    return config


def model_class(config: ExperimentConfig) -> type[RandomForestMSE] | type[GradientBoostingMSE]:
    """Choose the ensemble family from the experiment config."""
    return RandomForestMSE if config.ml_model == "Random Forest" else GradientBoostingMSE


def fit_model(path: Path, config: ExperimentConfig) -> None:
    """Train one model and atomically publish it with the history and input schema."""
    with (path / "train.csv").open("rb") as stream:
        features, x, y = training_data(read_csv(stream), config.target_column)
    indices = np.random.default_rng(42).permutation(len(y))
    split = max(1, len(y) // 5)
    val, train = indices[:split], indices[split:]
    params = {
        "max_depth": config.max_depth,
        "max_features": 1.0 if config.max_features == "all" else config.max_features,
        "random_state": 42,
    }
    if config.ml_model == "Random Forest":
        model = RandomForestMSE(config.n_estimators, params)
    else:
        model = GradientBoostingMSE(config.n_estimators, params, config.learning_rate)

    history: ConvergenceHistory | None = model.fit(x[train], y[train], x[val], y[val])
    with tempfile.TemporaryDirectory(prefix=".fit-", dir=path) as temporary:
        stage = Path(temporary) / "trained"
        model.dump(str(stage / "model"))
        (stage / "history.json").write_text(json.dumps(history, allow_nan=False), encoding="utf-8")
        (stage / "features.json").write_text(json.dumps(features), encoding="utf-8")
        publish_directory(stage, path / "trained")


@app.get("/existing_experiments/")
def existing_experiments() -> ExistingExperimentsResponse:
    """List complete registered experiments."""
    runs = get_runs_dir()
    paths = sorted(
        path for path in runs.glob("*") if not path.name.startswith(".") and (path / "config.json").is_file()
    )
    return ExistingExperimentsResponse(location=runs, abs_paths=paths, experiment_names=[path.name for path in paths])


@app.post("/experiments", status_code=201)
def register_experiment(config: Annotated[str, Form()], train_file: Annotated[UploadFile, File()]) -> ExperimentConfig:
    """Create an experiment from multipart config JSON and training CSV."""
    try:
        return register(ExperimentConfig.model_validate_json(config), train_file.file)
    except (ValidationError, ValueError) as error:
        raise HTTPException(422, str(error)) from error


@app.get("/experiment_config")
def experiment_config(experiment_name: Annotated[ExperimentName, Query()]) -> ExperimentConfig:
    """Return settings for an existing experiment."""
    return load_config(experiment_dir(experiment_name))


@app.get("/needs_training")
def needs_training(experiment_name: Annotated[ExperimentName, Query()]) -> TrainingNeededResponse:
    """Indicate whether the experiment has a published trained model."""
    path = experiment_dir(experiment_name)
    return TrainingNeededResponse(response=not (path / "trained" / "history.json").is_file())


@app.post("/train")
def train_model(experiment_name: Annotated[ExperimentName, Query()]) -> TrainingNeededResponse:
    """Train the registered model if no complete model is available yet."""
    path = experiment_dir(experiment_name)
    if not (path / "trained" / "history.json").is_file():
        fit_model(path, load_config(path))
    return TrainingNeededResponse(response=False)


@app.get("/convergence_history")
def convergence_history(experiment_name: Annotated[ExperimentName, Query()]) -> ConvergenceHistoryResponse:
    """Return the learning curves for a trained experiment."""
    path = trained_dir(experiment_dir(experiment_name))
    return ConvergenceHistoryResponse.model_validate_json((path / "history.json").read_text(encoding="utf-8"))


@app.post("/predict")
def predict(
    experiment_name: Annotated[ExperimentName, Query()], test_file: Annotated[UploadFile, File()]
) -> PredictionResponse:
    """Predict prices for each uploaded row in order."""
    experiment = experiment_dir(experiment_name)
    path = trained_dir(experiment)
    features = json.loads((path / "features.json").read_text(encoding="utf-8"))
    try:
        matrix = feature_matrix(read_csv(test_file.file), features)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    model = model_class(load_config(experiment)).load(str(path / "model"))
    return PredictionResponse(predictions=model.predict(matrix).tolist())
