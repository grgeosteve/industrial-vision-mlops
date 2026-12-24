"""Shared fixtures for unit tests."""

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import mlflow
import mlflow.tracking._tracking_service.utils as tracking_utils
import pytest
from mlflow.tracking import fluent

from src import paths
from src.validators.base_validator import BaseDatasetValidator

_MLFLOW_ENV_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME")


@pytest.fixture(autouse=True)
def pipeline_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Redirects the pipeline data directories and the validation log into tmp_path."""
    monkeypatch.setattr(paths, "EXTERNAL_DATA_DIR", tmp_path / "external")
    monkeypatch.setattr(paths, "RAW_DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(paths, "PROCESSED_DATA_DIR", tmp_path / "processed")
    monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "configs")
    monkeypatch.setattr(paths, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")

    # BaseDatasetValidator binds its default log path at import
    # Patching it needs to replace the default itself
    monkeypatch.setattr(BaseDatasetValidator.__init__, "__defaults__", (tmp_path / "logs" / "validation.log",))


@pytest.fixture(scope="session")
def mlflow_tracking_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Returns a session-scoped local SQLite MLflow tracking URI."""
    db_dir = tmp_path_factory.mktemp("mlflow_db")
    return f"sqlite:///{db_dir / 'mlflow.db'}"


@pytest.fixture
def mlflow_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mlflow_tracking_uri: str,
) -> Generator[str]:
    """Configures a self-contained local SQLite MLflow store for one test.

    Snapshots and restores all MLflow process-global state and environment variables
    (MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_ID, MLFLOW_EXPERIMENT_NAME), closes any
    active runs, and isolates the working directory in tmp_path.

    Yields:
        str: Local SQLite tracking URI configured for the test.
    """
    previous_tracking_uri: Any = tracking_utils._tracking_uri
    previous_env = {key: os.environ.get(key) for key in _MLFLOW_ENV_VARS}
    previous_active_experiment_id = fluent._active_experiment_id
    previous_last_run_id = fluent._last_active_run_id.get()
    real_end_run = mlflow.end_run
    real_set_tracking_uri = mlflow.set_tracking_uri

    # Register every key on monkeypatch's undo stack so test-level setenv/delenv calls
    # unwind back to the pre-fixture state rather than to this fixture's overrides.
    for key in _MLFLOW_ENV_VARS:
        monkeypatch.setenv(key, "")
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
    fluent._active_experiment_id = None
    fluent._last_active_run_id.set(None)
    monkeypatch.chdir(tmp_path)

    try:
        yield mlflow_tracking_uri
    finally:
        while mlflow.active_run() is not None:
            real_end_run()
        real_set_tracking_uri(previous_tracking_uri)
        fluent._active_experiment_id = previous_active_experiment_id
        fluent._last_active_run_id.set(previous_last_run_id)
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
