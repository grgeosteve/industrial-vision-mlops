"""Experiment tracking contracts and MLflow implementation.

Defines the ExperimentTracker protocol and an MLflow backend configured via MLFLOW_TRACKING_URI.
"""

import logging
import math
import os
import sys
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

import mlflow

from src import paths

_logger = logging.getLogger(__name__)

# MLflow's own source name when no entry script is known
_CONSOLE_SOURCE_NAME = "<console>"


def _source_name() -> str:
    """Returns the entry script as a path relative to PROJECT_ROOT, or its file name when outside it.

    Returns "<console>" when the process has no entry script.
    """
    if not sys.argv or not sys.argv[0]:
        return _CONSOLE_SOURCE_NAME
    script = Path(sys.argv[0]).resolve()
    try:
        return script.relative_to(paths.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return script.name


class ExperimentTracker(Protocol):
    """Defines the contract for experiment tracking backends."""

    def start_run(self, experiment_name: str, run_name: str | None = None) -> AbstractContextManager[None]:
        """Opens a tracked run within the named experiment.

        Args:
            experiment_name (str): Name of the experiment.
            run_name (str | None): Optional display name for the run.

        Returns:
            AbstractContextManager[None]: Context manager controlling the active run.
        """
        ...

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Attaches string tags to the active run.

        Args:
            tags (Mapping[str, str]): Tag key-value pairs to record.
        """
        ...

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Logs configuration parameters to the active run.

        Args:
            params (Mapping[str, Any]): Parameter names and values to record.
        """
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Logs scalar metrics to the active run.

        Args:
            metrics (Mapping[str, float]): Metric names and finite float values.
            step (int | None): Optional step index, such as an epoch number.
        """
        ...

    def log_artifact(self, path: Path) -> None:
        """Uploads a local file as an artifact of the active run.

        Args:
            path (Path): Local file path to upload.
        """
        ...


class MlflowTracker:
    """Tracks training runs against an MLflow tracking server."""

    def __init__(
        self,
    ) -> None:
        """Configures the MLflow tracking URI.

        Reads MLFLOW_TRACKING_URI from the process environment.

        Raises:
            ValueError: If MLFLOW_TRACKING_URI is missing from environment variables.
        """
        resolved_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        if not resolved_uri:
            raise ValueError("MLflow tracking URI must be set via MLFLOW_TRACKING_URI environment variable.")

        self._tracking_uri = resolved_uri

    @contextmanager
    def start_run(self, experiment_name: str, run_name: str | None = None) -> Generator[None, None, None]:
        """Configures the tracking URI and opens an MLflow run context.

        The run's mlflow.source.name tag records the entry script relative to PROJECT_ROOT, or only its
        file name when the script is outside PROJECT_ROOT, so no absolute local path is logged.

        Args:
            experiment_name (str): Target MLflow experiment name.
            run_name (str | None): Optional MLflow run name.

        Yields:
            None: Control while the MLflow run is active.

        Raises:
            ValueError: If experiment_name is blank.
            RuntimeError: If a run is already active, or starting or closing the run fails.
        """
        clean_experiment_name = experiment_name.strip()
        if not clean_experiment_name:
            raise ValueError("MLflow experiment name is blank.")

        if mlflow.active_run() is not None:
            raise RuntimeError("An MLflow run is already active.")

        try:
            mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(clean_experiment_name)
            mlflow.start_run(run_name=run_name, tags={"mlflow.source.name": _source_name()})
        except Exception as e:
            raise RuntimeError(f"Failed to start MLflow run: {e}") from e

        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            status = "FAILED" if failed else "FINISHED"
            try:
                mlflow.end_run(status=status)
            except Exception as e:
                if not failed:
                    raise RuntimeError(f"Failed to end MLflow run: {e}") from e
                _logger.warning(f"Failed to end MLflow run cleanly after error: {e}")

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Attaches string tags to the active MLflow run.

        Empty mappings are ignored.

        Args:
            tags (Mapping[str, str]): Tag key-value pairs to record.

        Raises:
            RuntimeError: If no run is active or the backend call fails.
        """
        self._require_active_run()
        if not tags:
            return
        try:
            mlflow.set_tags(dict(tags))
        except Exception as e:
            raise RuntimeError(f"Failed to set MLflow tags: {e}") from e

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Logs configuration parameters to the active MLflow run.

        Empty mappings are ignored.

        Args:
            params (Mapping[str, Any]): Parameter names and values to record.

        Raises:
            RuntimeError: If no run is active or the backend call fails.
        """
        self._require_active_run()
        if not params:
            return
        try:
            mlflow.log_params(dict(params))
        except Exception as e:
            raise RuntimeError(f"Failed to log MLflow parameters: {e}") from e

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Logs finite scalar metrics to the active MLflow run.

        Empty mappings are ignored.

        Args:
            metrics (Mapping[str, float]): Metric names and values to record.
            step (int | None): Optional step index, such as an epoch number.

        Raises:
            ValueError: If any metric value is non-numeric or non-finite.
            RuntimeError: If no run is active or the backend call fails.
        """
        self._require_active_run()
        if not metrics:
            return

        validated: dict[str, float] = {}
        for key, value in metrics.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Metric '{key}' must be numeric, got {value!r}.") from e
            if not math.isfinite(numeric):
                raise ValueError(f"Metric '{key}' must be finite, got {numeric!r}.")
            validated[key] = numeric

        try:
            mlflow.log_metrics(validated, step=step)
        except Exception as e:
            raise RuntimeError(f"Failed to log MLflow metrics: {e}") from e

    def log_artifact(self, path: Path) -> None:
        """Uploads a local file as an artifact of the active MLflow run.

        Args:
            path (Path): Local file path to upload.

        Raises:
            FileNotFoundError: If path does not exist or is not a file.
            RuntimeError: If no run is active or the backend upload fails.
        """
        self._require_active_run()
        if not path.is_file():
            raise FileNotFoundError(f"Artifact file not found: {path}")
        try:
            mlflow.log_artifact(str(path))
        except Exception as e:
            raise RuntimeError(f"Failed to log MLflow artifact '{path}': {e}") from e

    def _require_active_run(self) -> None:
        """Raises RuntimeError when no MLflow run is currently active."""
        if mlflow.active_run() is None:
            raise RuntimeError("No active MLflow run. Call start_run() before logging.")
