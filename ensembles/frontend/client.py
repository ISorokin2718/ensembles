"""Client for the endpoints used by the supplied Streamlit app."""

from typing import BinaryIO

import numpy as np
import requests

from ensembles.backend.schemas import ConvergenceHistoryResponse, ExperimentConfig


class Client:
    """Translate Streamlit actions into HTTP requests."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def get_names(self) -> list[str]:
        """List registered experiments."""
        response = self.session.get(f"{self.base_url}/existing_experiments/", timeout=15)
        response.raise_for_status()
        return response.json()["experiment_names"]

    def register_experiment(self, experiment_config: ExperimentConfig, train_file: BinaryIO) -> None:
        """Register settings and upload the training CSV."""
        train_file.seek(0)
        response = self.session.post(
            f"{self.base_url}/experiments",
            data={"config": experiment_config.model_dump_json()},
            files={"train_file": ("train.csv", train_file, "text/csv")},
            timeout=60,
        )
        response.raise_for_status()

    def load_experiment_config(self, experiment_name: str) -> ExperimentConfig:
        """Retrieve the settings for the selected experiment."""
        response = self.session.get(
            f"{self.base_url}/experiment_config", params={"experiment_name": experiment_name}, timeout=15
        )
        response.raise_for_status()
        return ExperimentConfig.model_validate(response.json())

    def is_training_needed(self, experiment_name: str) -> bool:
        """Check model availability."""
        response = self.session.get(
            f"{self.base_url}/needs_training", params={"experiment_name": experiment_name}, timeout=15
        )
        response.raise_for_status()
        return response.json()["response"]

    def train_model(self, experiment_name: str) -> None:
        """Fit and save the selected experiment."""
        response = self.session.post(
            f"{self.base_url}/train", params={"experiment_name": experiment_name}, timeout=600
        )
        response.raise_for_status()

    def get_convergence_history(self, experiment_name: str) -> ConvergenceHistoryResponse:
        """Retrieve the learning curves."""
        response = self.session.get(
            f"{self.base_url}/convergence_history", params={"experiment_name": experiment_name}, timeout=15
        )
        response.raise_for_status()
        return ConvergenceHistoryResponse.model_validate(response.json())

    def predict(self, experiment_name: str, test_file: BinaryIO) -> np.ndarray:
        """Submit a CSV and return one prediction per row."""
        test_file.seek(0)
        response = self.session.post(
            f"{self.base_url}/predict",
            params={"experiment_name": experiment_name},
            files={"test_file": ("test.csv", test_file, "text/csv")},
            timeout=60,
        )
        response.raise_for_status()
        return np.asarray(response.json()["predictions"], dtype=np.float64)
