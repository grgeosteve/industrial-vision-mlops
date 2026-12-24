"""Unit tests for ExperimentTracker and MlflowTracker."""

import logging
import sys
from pathlib import Path
from typing import Any

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src import paths
from src.tracking.tracker import MlflowTracker

EXPERIMENT_NAME = "loco_smoke"
RUN_NAME = "smoke"
EPOCH_ZERO = 0
EPOCH_ONE = 1
MAP50_EPOCH_ZERO = 0.42
MAP50_EPOCH_ONE = 0.68
FINAL_MAP50 = 0.71
BATCH_SIZE = 16
EXPECTED_HISTORY_LEN = 2


# --------------------------------------------------------------------------- #
# Initialisation
# --------------------------------------------------------------------------- #
def test_init_reads_env_uri(monkeypatch: pytest.MonkeyPatch, mlflow_store: str) -> None:
    """Verifies MlflowTracker reads and strips MLFLOW_TRACKING_URI from the environment."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"  {mlflow_store}  ")
    tracker = MlflowTracker()

    with tracker.start_run("env_uri_experiment", RUN_NAME):
        assert mlflow.active_run() is not None

    client = MlflowClient(tracking_uri=mlflow_store)
    experiment = client.get_experiment_by_name("env_uri_experiment")
    assert experiment is not None


@pytest.mark.parametrize(
    "env_uri",
    [
        pytest.param(None, id="env-missing"),
        pytest.param("   ", id="env-blank"),
    ],
)
def test_init_rejects_missing_uri(
    monkeypatch: pytest.MonkeyPatch,
    env_uri: str | None,
) -> None:
    """Verifies missing or blank MLFLOW_TRACKING_URI raises ValueError on construction."""
    if env_uri is None:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", env_uri)

    with pytest.raises(ValueError, match="MLflow tracking URI"):
        MlflowTracker()


# --------------------------------------------------------------------------- #
# Run lifecycle and logging happy path
# --------------------------------------------------------------------------- #
def test_start_run_logs_full_run(
    mlflow_store: str,
    tmp_path: Path,
) -> None:
    """Verifies a full run records tags, params, stepped metrics, artifacts, and FINISHED status."""
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"weights")
    dataset_yaml = tmp_path / "dataset.yaml"
    dataset_yaml.write_text("path: loco\n", encoding="utf-8")

    tracker = MlflowTracker()

    with tracker.start_run(f"  {EXPERIMENT_NAME}  ", RUN_NAME):
        active = mlflow.active_run()
        assert active is not None
        run_id = active.info.run_id

        tracker.set_tags({"dataset.name": "loco", "run.profile": RUN_NAME})
        tracker.log_params({"batch": BATCH_SIZE, "weights": "yolo26n.pt"})
        tracker.log_metrics({"metrics/mAP50": MAP50_EPOCH_ZERO}, step=EPOCH_ZERO)
        tracker.log_metrics({"metrics/mAP50": MAP50_EPOCH_ONE}, step=EPOCH_ONE)
        tracker.log_metrics({"best/metrics/mAP50": FINAL_MAP50})
        tracker.log_artifact(checkpoint)
        tracker.log_artifact(dataset_yaml)

    assert mlflow.active_run() is None

    client = MlflowClient(tracking_uri=mlflow_store)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == RUN_NAME
    assert run.data.tags["dataset.name"] == "loco"
    assert run.data.tags["run.profile"] == RUN_NAME
    assert run.data.params == {"batch": str(BATCH_SIZE), "weights": "yolo26n.pt"}
    assert run.data.metrics["best/metrics/mAP50"] == FINAL_MAP50

    history = client.get_metric_history(run_id, "metrics/mAP50")
    assert len(history) == EXPECTED_HISTORY_LEN
    assert [(item.step, item.value) for item in history] == [
        (EPOCH_ZERO, MAP50_EPOCH_ZERO),
        (EPOCH_ONE, MAP50_EPOCH_ONE),
    ]

    root_artifacts = {artifact.path for artifact in client.list_artifacts(run_id)}
    assert root_artifacts == {"best.pt", "dataset.yaml"}


# --------------------------------------------------------------------------- #
# Source name tag sanitisation
# --------------------------------------------------------------------------- #
def test_start_run_source_name_in_repo(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
) -> None:
    """Verifies mlflow.source.name is recorded relative to PROJECT_ROOT for project scripts."""
    script_path = paths.PROJECT_ROOT / "src" / "models" / "train.py"
    monkeypatch.setattr(sys, "argv", [str(script_path)])

    tracker = MlflowTracker()
    with tracker.start_run("source_name_inside", RUN_NAME):
        active = mlflow.active_run()
        assert active is not None
        run_id = active.info.run_id

    run = MlflowClient(tracking_uri=mlflow_store).get_run(run_id)
    assert run.data.tags["mlflow.source.name"] == "src/models/train.py"


def test_start_run_source_name_outside_repo(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
    tmp_path: Path,
) -> None:
    """Verifies mlflow.source.name drops directory components when the script is outside PROJECT_ROOT."""
    external_script = tmp_path / "external" / "runner.py"
    monkeypatch.setattr(sys, "argv", [str(external_script)])

    tracker = MlflowTracker()
    with tracker.start_run("source_name_outside", RUN_NAME):
        active = mlflow.active_run()
        assert active is not None
        run_id = active.info.run_id

    run = MlflowClient(tracking_uri=mlflow_store).get_run(run_id)
    assert run.data.tags["mlflow.source.name"] == "runner.py"


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="empty-argv"),
        pytest.param([""], id="empty-script"),
    ],
)
def test_start_run_source_name_console(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
    argv: list[str],
) -> None:
    """Verifies mlflow.source.name falls back to <console> when no entry script is present."""
    monkeypatch.setattr(sys, "argv", argv)

    tracker = MlflowTracker()
    with tracker.start_run("source_name_console", RUN_NAME):
        active = mlflow.active_run()
        assert active is not None
        run_id = active.info.run_id

    run = MlflowClient(tracking_uri=mlflow_store).get_run(run_id)
    assert run.data.tags["mlflow.source.name"] == "<console>"


# --------------------------------------------------------------------------- #
# Run lifecycle failures and guards
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("experiment_name", [pytest.param("", id="empty"), pytest.param(" \t\n ", id="whitespace")])
def test_start_run_rejects_blank_experiment(mlflow_store: str, experiment_name: str) -> None:
    """Verifies start_run rejects empty or whitespace-only experiment names."""
    tracker = MlflowTracker()

    with pytest.raises(ValueError, match="experiment name is blank"):
        with tracker.start_run(experiment_name):
            pass

    assert mlflow.active_run() is None


def test_start_run_rejects_nested_run(mlflow_store: str) -> None:
    """Verifies starting a second run while one is active raises RuntimeError."""
    tracker = MlflowTracker()

    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        active = mlflow.active_run()
        assert active is not None
        outer_run_id = active.info.run_id

        with pytest.raises(RuntimeError, match="already active"):
            with tracker.start_run(EXPERIMENT_NAME, "nested"):
                pass

    assert mlflow.active_run() is None
    client = MlflowClient(tracking_uri=mlflow_store)
    assert client.get_run(outer_run_id).info.status == "FINISHED"


@pytest.mark.parametrize("failing_attr", ["set_experiment", "start_run"])
def test_start_run_wraps_setup_error(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
    failing_attr: str,
) -> None:
    """Verifies third-party MLflow errors during run startup are wrapped in RuntimeError."""
    def failing_call(*args: Any, **kwargs: Any) -> Any:
        raise OSError("mlflow server unreachable")

    monkeypatch.setattr(mlflow, failing_attr, failing_call)
    tracker = MlflowTracker()

    with pytest.raises(RuntimeError, match="Failed to start MLflow run") as exc_info:
        with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
            pass

    assert isinstance(exc_info.value.__cause__, OSError)


def test_start_run_marks_failed_on_error(mlflow_store: str) -> None:
    """Verifies an exception inside the with block propagates unchanged and marks the run FAILED."""
    tracker = MlflowTracker()
    run_id = ""

    with pytest.raises(ValueError, match="training aborted"):
        with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
            active = mlflow.active_run()
            assert active is not None
            run_id = active.info.run_id
            raise ValueError("training aborted")

    assert mlflow.active_run() is None
    client = MlflowClient(tracking_uri=mlflow_store)
    assert client.get_run(run_id).info.status == "FAILED"


def test_start_run_wraps_close_error(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
) -> None:
    """Verifies an MLflow end_run failure after a successful body raises RuntimeError."""
    def failing_end_run(*args: Any, **kwargs: Any) -> None:
        raise OSError("connection reset on close")

    monkeypatch.setattr(mlflow, "end_run", failing_end_run)
    tracker = MlflowTracker()

    with pytest.raises(RuntimeError, match="Failed to end MLflow run") as exc_info:
        with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
            pass
    assert isinstance(exc_info.value.__cause__, OSError)


def test_start_run_warns_on_close_error_after_crash(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies an end_run error during a body crash logs a warning without masking the body error."""
    def failing_end_run(*args: Any, **kwargs: Any) -> None:
        raise OSError("connection reset on close")

    monkeypatch.setattr(mlflow, "end_run", failing_end_run)
    caplog.set_level(logging.WARNING)
    tracker = MlflowTracker()

    with pytest.raises(ValueError, match="cuda oom"):
        with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
            raise ValueError("cuda oom")
    assert "Failed to end MLflow run cleanly after error" in caplog.text


# --------------------------------------------------------------------------- #
# Logging guards, validation, and error wrapping
# --------------------------------------------------------------------------- #
def test_logging_requires_active_run(mlflow_store: str, tmp_path: Path) -> None:
    """Verifies all logging methods raise RuntimeError when called outside start_run."""
    artifact = tmp_path / "best.pt"
    artifact.write_bytes(b"weights")
    tracker = MlflowTracker()

    with pytest.raises(RuntimeError, match="No active MLflow run"):
        tracker.set_tags({"k": "v"})
    with pytest.raises(RuntimeError, match="No active MLflow run"):
        tracker.log_params({"k": "v"})
    with pytest.raises(RuntimeError, match="No active MLflow run"):
        tracker.log_metrics({"m": 1.0})
    with pytest.raises(RuntimeError, match="No active MLflow run"):
        tracker.log_artifact(artifact)


def test_logging_skips_empty_mappings(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
) -> None:
    """Verifies empty mappings return immediately without invoking MLflow logging calls."""
    def unexpected_call(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("MLflow backend should not be called for empty mappings")

    tracker = MlflowTracker()

    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        monkeypatch.setattr(mlflow, "set_tags", unexpected_call)
        monkeypatch.setattr(mlflow, "log_params", unexpected_call)
        monkeypatch.setattr(mlflow, "log_metrics", unexpected_call)

        tracker.set_tags({})
        tracker.log_params({})
        tracker.log_metrics({})


@pytest.mark.parametrize(
    ("bad_value", "match"),
    [
        pytest.param(float("nan"), "must be finite", id="nan"),
        pytest.param(float("inf"), "must be finite", id="pos-inf"),
        pytest.param(float("-inf"), "must be finite", id="neg-inf"),
        pytest.param("not-a-float", "must be numeric", id="non-numeric"),
    ],
)
def test_log_metrics_rejects_invalid_values(
    mlflow_store: str,
    bad_value: Any,
    match: str,
) -> None:
    """Verifies log_metrics rejects NaN, infinite, and non-numeric metric values."""
    tracker = MlflowTracker()

    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        with pytest.raises(ValueError, match=match):
            tracker.log_metrics({"metrics/mAP50": bad_value})


def test_log_artifact_rejects_missing_file(
    mlflow_store: str,
    tmp_path: Path,
) -> None:
    """Verifies log_artifact raises FileNotFoundError for missing paths and directories."""
    tracker = MlflowTracker()

    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        with pytest.raises(FileNotFoundError, match="Artifact file not found"):
            tracker.log_artifact(tmp_path / "missing.pt")
        with pytest.raises(FileNotFoundError, match="Artifact file not found"):
            tracker.log_artifact(tmp_path)


@pytest.mark.parametrize(
    ("mlflow_attr", "expected_match"),
    [
        ("set_tags", "Failed to set MLflow tags"),
        ("log_params", "Failed to log MLflow parameters"),
        ("log_metrics", "Failed to log MLflow metrics"),
        ("log_artifact", "Failed to log MLflow artifact"),
    ],
)
def test_logging_wraps_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: str,
    tmp_path: Path,
    mlflow_attr: str,
    expected_match: str,
) -> None:
    """Verifies backend exceptions from MLflow logging calls are wrapped in RuntimeError."""
    artifact = tmp_path / "best.pt"
    artifact.write_bytes(b"weights")

    def failing_call(*args: Any, **kwargs: Any) -> None:
        raise OSError("mlflow backend failure")

    tracker = MlflowTracker()

    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        monkeypatch.setattr(mlflow, mlflow_attr, failing_call)

        with pytest.raises(RuntimeError, match=expected_match) as exc_info:
            if mlflow_attr == "set_tags":
                tracker.set_tags({"k": "v"})
            elif mlflow_attr == "log_params":
                tracker.log_params({"k": "v"})
            elif mlflow_attr == "log_metrics":
                tracker.log_metrics({"m": FINAL_MAP50})
            else:
                tracker.log_artifact(artifact)

        assert isinstance(exc_info.value.__cause__, OSError)
