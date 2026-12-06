"""Shared fixtures for model training and tracking unit tests."""

import os
import shutil
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import mlflow.tracking._tracking_service.utils as tracking_utils
import pytest
from mlflow.tracking import fluent

_MLFLOW_ENV_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME")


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
) -> Generator[str, None, None]:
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


@pytest.fixture(scope="session")
def isolated_ultralytics(tmp_path_factory: pytest.TempPathFactory) -> Generator[Path, None, None]:
    """Redirects Ultralytics settings to a temp dir and keeps it offline."""
    config_dir = tmp_path_factory.mktemp("ultralytics_config")
    ultralytics_dir = config_dir / "Ultralytics"
    ultralytics_dir.mkdir()
    shutil.copy2(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
                 ultralytics_dir / "Arial.ttf")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("YOLO_CONFIG_DIR", str(config_dir))
        mp.setenv("YOLO_OFFLINE", "1")
        mp.setenv("YOLO_AUTOINSTALL", "0")

        assert "ultralytics" not in sys.modules

        yield ultralytics_dir
