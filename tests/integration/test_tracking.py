"""Live integration test for MlflowTracker against a configured MLflow backend."""

import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.tracking.tracker import MlflowTracker

EXPERIMENT_NAME = "Integration_Test_Experiment"
RUN_NAME = "pytest_verification"
ARTIFACT_NAME = "probe.txt"
ARTIFACT_BYTES = b"mlflow-integration-probe\n"
CONNECTION_STATUS = 1.0


def test_mlflow_connection(tmp_path: Path) -> None:
    """Verifies live tracking and artifact round-trip persistence through MlflowTracker."""
    probe_path = tmp_path / ARTIFACT_NAME
    probe_path.write_bytes(ARTIFACT_BYTES)

    tracker = MlflowTracker()
    with tracker.start_run(EXPERIMENT_NAME, RUN_NAME):
        active_run = mlflow.active_run()
        assert active_run is not None
        run_id = active_run.info.run_id

        tracker.log_metrics({"connection_status": CONNECTION_STATUS})
        tracker.log_artifact(probe_path)

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"].strip())
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.metrics["connection_status"] == CONNECTION_STATUS

    download_dir = tmp_path / "downloaded"
    download_dir.mkdir()
    downloaded_path = Path(client.download_artifacts(run_id, ARTIFACT_NAME, str(download_dir)))
    assert downloaded_path.read_bytes() == ARTIFACT_BYTES
