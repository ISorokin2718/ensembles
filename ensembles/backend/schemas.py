"""Request and response models shared by the API and Streamlit client."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

ExperimentName = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")]
PositiveInt = Annotated[int, Field(ge=1)]
FeatureFraction = Annotated[float, Field(gt=0, le=1)]


class ExperimentConfig(BaseModel):
    """Model settings and training CSV target column."""

    name: ExperimentName
    ml_model: Literal["Random Forest", "Gradient Boosting"]
    n_estimators: PositiveInt
    max_depth: PositiveInt | None
    max_features: Literal["all", "sqrt", "log2"] | PositiveInt | FeatureFraction
    target_column: Annotated[str, Field(min_length=1)]
    learning_rate: FeatureFraction = 0.1


class ExistingExperimentsResponse(BaseModel):
    """Published experiment directories and their names."""

    location: Path
    experiment_names: list[str] = Field(default_factory=list)
    abs_paths: list[Path] = Field(default_factory=list)


class TrainingNeededResponse(BaseModel):
    """Whether an experiment needs to be fitted before inference."""

    response: bool


class ConvergenceHistoryResponse(BaseModel):
    """Train and validation RMSLE after each tree."""

    train: list[float]
    val: list[float]


class PredictionResponse(BaseModel):
    """Predictions in the input CSV row order."""

    predictions: list[float]
