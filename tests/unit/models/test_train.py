"""Unit tests for model training orchestration and CLI entry point."""

import logging
import sys
import types
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import pytest
import yaml
from mlflow.tracking import MlflowClient

from src import paths
from src.models import train as train_module
from src.models.base_trainer import BaseModelTrainer, EpochCallback, TrainConfigModel, TrainingResult
from src.models.train import main, train_model
from src.tracking.tracker import MlflowTracker

ARCHITECTURE = "yolo"
DATASET_NAME = "loco"
RUN_PROFILE = "smoke"
WEIGHTS = "yolo26n.pt"
OVERRIDE_WEIGHTS = "stage1/best.pt"
EPOCHS = 2
IMGSZ = 640
BATCH = 16
SEED = 13
MAX_DET = 500
EPOCH_ZERO = 0
EPOCH_ONE = 1
EPOCH_MAP50 = 0.55
BEST_MAP50 = 0.81
BEST_MAP50_95 = 0.60
DVC_MD5 = "46e8946743354a60b5a1660e3ecb9da3.dir"
DVC_REMOTE = "s3://industrial-vision-mlops"
DVC_PERCENT_REMOTE = "s3://industrial-vision-mlops/my%20dataset"
GIT_SHA = "c16ffe1000000000000000000000000000000000"
VALID_IMAGE_DIGEST = f"ghcr.io/org/industrial-vision-mlops@sha256:{'a' * 64}"
CUDA_VERSION = "12.6"
RESOLVED_SNAPSHOT: dict[str, Any] = {"epochs": EPOCHS, "imgsz": IMGSZ, "optimizer": "AdamW"}


@dataclass(frozen=True)
class _TrainEnv:
    """Isolated per-test MLflow store, experiment name, repository root, and processed dataset."""

    tracking_uri: str
    experiment_name: str
    project_root: Path
    dataset_dir: Path


class _FakeTrainer(BaseModelTrainer):
    """Concrete fake trainer invoking optional epoch callbacks and writing a dummy checkpoint."""

    def __init__(
        self,
        config: TrainConfigModel,
        dataset_dir: Path,
        train_error: Exception | None = None,
        resolved_snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Initialises the fake trainer with optional failure or resolved config snapshot."""
        super().__init__(config, dataset_dir)
        self.epoch_reports = [(EPOCH_ZERO, {"metrics/mAP50": EPOCH_MAP50}), (EPOCH_ONE, {"metrics/mAP50": BEST_MAP50})]
        self.train_error = train_error
        self._resolved_after_setup = resolved_snapshot
        self._resolved_snapshot: dict[str, Any] | None = None
        self.received_callbacks: list[EpochCallback | None] = []

    def resolved_config(self) -> dict[str, Any] | None:
        """Returns the resolved configuration snapshot captured during train(), or None."""
        return self._resolved_snapshot

    def train(self, on_epoch_end: EpochCallback | None = None) -> TrainingResult:
        """Simulates training, invokes on_epoch_end, and writes a fake checkpoint."""
        self.received_callbacks.append(on_epoch_end)
        self._resolved_snapshot = self._resolved_after_setup
        if on_epoch_end is not None:
            for epoch, metrics in self.epoch_reports:
                on_epoch_end(epoch, metrics)

        if self.train_error is not None:
            raise self.train_error

        checkpoint_path = paths.MODELS_DIR / self.config.experiment_name / "train" / "best.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(b"fake-checkpoint")
        return TrainingResult(
            checkpoint_path=checkpoint_path,
            metrics={"metrics/mAP50": BEST_MAP50, "metrics/mAP50-95": BEST_MAP50_95},
        )


def _make_fake_torch(gpu_names: Sequence[str], cuda_version: str | None) -> types.ModuleType:
    """Builds a minimal fake torch module exposing cuda device and version queries."""
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        device_count=lambda: len(gpu_names),
        get_device_name=lambda index: gpu_names[index],
    )
    fake_torch.version = types.SimpleNamespace(cuda=cuda_version)  # type: ignore[attr-defined]
    return fake_torch


def _single_run(env: _TrainEnv) -> Any:
    """Returns the sole MLflow run recorded under env.experiment_name."""
    client = MlflowClient(tracking_uri=env.tracking_uri)
    experiment = client.get_experiment_by_name(env.experiment_name)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    return runs[0]


def _run_artifacts(env: _TrainEnv, run_id: str) -> set[str]:
    """Returns the root artifact names uploaded to run_id."""
    return {artifact.path for artifact in MlflowClient(tracking_uri=env.tracking_uri).list_artifacts(run_id)}


def _run_tracked(env: _TrainEnv, **trainer_kwargs: Any) -> Any:
    """Runs train_model with a tracked _FakeTrainer and returns the recorded MLflow run."""
    trainer = _FakeTrainer(
        make_config(experiment_name=env.experiment_name),
        env.dataset_dir,
        **trainer_kwargs,
    )
    train_model(trainer, DATASET_NAME, RUN_PROFILE, tracker=MlflowTracker())
    return _single_run(env)


def _fail_resolved_config_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forces mlflow.log_artifact to fail with OSError only for resolved_config.yaml."""
    real_log_artifact = mlflow.log_artifact

    def fail_on_resolved(local_path: str, *args: Any, **kwargs: Any) -> None:
        if Path(local_path).name == "resolved_config.yaml":
            raise OSError("artifact upload failed")
        real_log_artifact(local_path, *args, **kwargs)

    monkeypatch.setattr(mlflow, "log_artifact", fail_on_resolved)


def _patch_yolo_trainer(monkeypatch: pytest.MonkeyPatch) -> list[_FakeTrainer]:
    """Replaces train_module.YoloDetectionTrainer with a _FakeTrainer factory and records created instances."""
    created: list[_FakeTrainer] = []

    def factory(config: TrainConfigModel, dataset_dir: Path) -> _FakeTrainer:
        trainer = _FakeTrainer(config, dataset_dir)
        created.append(trainer)
        return trainer

    monkeypatch.setattr(train_module, "YoloDetectionTrainer", factory)
    return created


def _set_cli_argv(
    monkeypatch: pytest.MonkeyPatch,
    config_path: Path,
    *extra_args: str,
    dataset: str = DATASET_NAME,
) -> None:
    """Sets sys.argv for invoking train.main() with the given dataset, config path, and extra flags."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--dataset", dataset, "--run", RUN_PROFILE, "--config", str(config_path), *extra_args],
    )


@pytest.fixture
def experiment_name(request: pytest.FixtureRequest) -> str:
    """Returns a deterministic experiment name isolated to the current test."""
    return f"exp_{request.node.name.replace('/', '_')}"


@pytest.fixture
def project_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirects PROJECT_ROOT into tmp_path and clears lineage env vars and torch for deterministic tests."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", root)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    monkeypatch.delenv("GIT_DIRTY", raising=False)
    monkeypatch.delenv("IMAGE_DIGEST", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    return root


@pytest.fixture
def processed_dataset_dir() -> Path:
    """Creates a valid processed dataset directory containing dataset.yaml."""
    dataset_dir = paths.PROCESSED_DATA_DIR / DATASET_NAME
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_yaml = {"path": DATASET_NAME, "train": "images/train", "val": "images/val"}
    (dataset_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml), encoding="utf-8")
    return dataset_dir


@pytest.fixture
def train_env(
    mlflow_store: str,
    experiment_name: str,
    project_root: Path,
    processed_dataset_dir: Path,
) -> _TrainEnv:
    """Bundles isolated MLflow store, experiment name, repo root, and dataset dir for tracked tests."""
    return _TrainEnv(
        tracking_uri=mlflow_store,
        experiment_name=experiment_name,
        project_root=project_root,
        dataset_dir=processed_dataset_dir,
    )


def make_config(experiment_name: str = "loco_smoke", **overrides: Any) -> TrainConfigModel:
    """Builds a valid TrainConfigModel with optional field overrides."""
    payload: dict[str, Any] = {
        "architecture": ARCHITECTURE,
        "weights": WEIGHTS,
        "experiment_name": experiment_name,
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "max_det": MAX_DET,
    }
    payload.update(overrides)
    return TrainConfigModel.model_validate(payload)


def write_train_config(payload: dict[str, Any]) -> Path:
    """Writes a training YAML config under the isolated CONFIG_DIR."""
    paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = paths.CONFIG_DIR / "train_config.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def write_profile_config(dataset: str = DATASET_NAME, **profile_overrides: Any) -> Path:
    """Writes a single valid dataset/profile YAML config under CONFIG_DIR."""
    profile: dict[str, Any] = {
        "architecture": ARCHITECTURE,
        "weights": WEIGHTS,
        "experiment_name": "loco_smoke",
        **profile_overrides,
    }
    return write_train_config({dataset: {RUN_PROFILE: profile}})


def write_dvc_config(root: Path, content: str | bytes) -> None:
    """Writes .dvc/config text or raw bytes under root."""
    dvc_dir = root / ".dvc"
    dvc_dir.mkdir(parents=True, exist_ok=True)
    config_path = dvc_dir / "config"
    if isinstance(content, bytes):
        config_path.write_bytes(content)
    else:
        config_path.write_text(content, encoding="utf-8")


def write_dvc_metadata(root: Path, quoted_section: bool = True, remote_url: str = DVC_REMOTE) -> None:
    """Writes valid dvc.lock and .dvc/config metadata files into root."""
    dvc_lock = {
        "schema": "2.0",
        "stages": {
            "other_stage": {"outs": [{"path": "data/processed/other", "md5": "0000"}]},
            "process_loco": {"outs": [{"path": f"data/processed/{DATASET_NAME}", "md5": DVC_MD5}]},
        },
    }
    (root / "dvc.lock").write_text(yaml.safe_dump(dvc_lock), encoding="utf-8")
    section_header = "['remote \"origin\"']" if quoted_section else '[remote "origin"]'
    write_dvc_config(root, f"[core]\n    remote = origin\n{section_header}\n    url = {remote_url}\n")


# --------------------------------------------------------------------------- #
# train_model orchestration
# --------------------------------------------------------------------------- #
def test_train_model_logs_full_run(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    tmp_path: Path,
) -> None:
    """Verifies tracked training logs lineage, configs, params, epoch and best metrics, and checkpoint."""
    write_dvc_metadata(train_env.project_root)
    monkeypatch.setenv("GIT_COMMIT", f"  {GIT_SHA}  ")
    monkeypatch.setenv("GIT_DIRTY", "false")
    monkeypatch.setenv("IMAGE_DIGEST", VALID_IMAGE_DIGEST)
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch(["NVIDIA GeForce RTX 4090"], CUDA_VERSION))

    fake_trainer = _FakeTrainer(
        make_config(experiment_name=train_env.experiment_name),
        train_env.dataset_dir,
        resolved_snapshot=RESOLVED_SNAPSHOT,
    )
    result = train_model(fake_trainer, DATASET_NAME, RUN_PROFILE, tracker=MlflowTracker())

    assert result.checkpoint_path.is_file()
    assert mlflow.active_run() is None

    run = _single_run(train_env)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == RUN_PROFILE

    expected_tags = {
        "dataset.name": DATASET_NAME,
        "run.profile": RUN_PROFILE,
        "dataset.dvc_md5": DVC_MD5,
        "dataset.remote": DVC_REMOTE,
        "git.commit": GIT_SHA,
        "git.dirty": "false",
        "docker.image_digest": VALID_IMAGE_DIGEST,
        "hardware.gpu_count": "1",
        "hardware.gpu_names": "NVIDIA GeForce RTX 4090",
        "hardware.cuda_version": CUDA_VERSION,
    }
    assert {key: run.data.tags[key] for key in expected_tags} == expected_tags
    assert run.data.params == {
        "architecture": ARCHITECTURE,
        "weights": WEIGHTS,
        "experiment_name": train_env.experiment_name,
        "epochs": str(EPOCHS),
        "imgsz": str(IMGSZ),
        "batch": str(BATCH),
        "seed": str(SEED),
        "max_det": str(MAX_DET),
    }
    assert "device" not in run.data.params
    assert run.data.metrics["best/metrics/mAP50"] == BEST_MAP50
    assert run.data.metrics["best/metrics/mAP50-95"] == BEST_MAP50_95

    client = MlflowClient(tracking_uri=train_env.tracking_uri)
    history = client.get_metric_history(run.info.run_id, "metrics/mAP50")
    assert [(item.step, item.value) for item in history] == [
        (EPOCH_ZERO, EPOCH_MAP50),
        (EPOCH_ONE, BEST_MAP50),
    ]
    assert _run_artifacts(train_env, run.info.run_id) == {"dataset.yaml", "best.pt", "resolved_config.yaml"}
    downloaded = Path(client.download_artifacts(run.info.run_id, "resolved_config.yaml", str(tmp_path)))
    assert yaml.safe_load(downloaded.read_text(encoding="utf-8")) == RESOLVED_SNAPSHOT


def test_train_model_untracked(train_env: _TrainEnv) -> None:
    """Verifies untracked runs invoke trainer.train() with no callback and record nothing in MLflow."""
    fake_trainer = _FakeTrainer(
        make_config(experiment_name=train_env.experiment_name),
        train_env.dataset_dir,
        resolved_snapshot=RESOLVED_SNAPSHOT,
    )

    result = train_model(fake_trainer, DATASET_NAME, RUN_PROFILE, tracker=None)

    assert fake_trainer.received_callbacks == [None]
    assert result.checkpoint_path.is_file()
    assert MlflowClient(tracking_uri=train_env.tracking_uri).get_experiment_by_name(train_env.experiment_name) is None


def test_train_model_warns_on_epoch_log_error(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies per-epoch tracker failures warn without aborting training or final logging."""
    real_log_metrics = mlflow.log_metrics

    def fail_stepped_metrics(metrics: dict[str, float], step: int | None = None, **kwargs: Any) -> None:
        if step is not None:
            raise OSError("transient tracking outage")
        real_log_metrics(metrics, step=step, **kwargs)

    monkeypatch.setattr(mlflow, "log_metrics", fail_stepped_metrics)
    monkeypatch.setenv("GIT_COMMIT", GIT_SHA)

    fake_trainer = _FakeTrainer(make_config(experiment_name=train_env.experiment_name), train_env.dataset_dir)
    caplog.set_level(logging.WARNING)
    result = train_model(fake_trainer, DATASET_NAME, RUN_PROFILE, tracker=MlflowTracker())

    assert result.checkpoint_path.is_file()
    assert "Failed to log metrics for epoch" in caplog.text

    run = _single_run(train_env)
    assert run.info.status == "FINISHED"
    assert run.data.metrics["best/metrics/mAP50"] == BEST_MAP50
    assert run.data.metrics["best/metrics/mAP50-95"] == BEST_MAP50_95
    client = MlflowClient(tracking_uri=train_env.tracking_uri)
    assert client.get_metric_history(run.info.run_id, "metrics/mAP50") == []


@pytest.mark.parametrize(
    ("snapshot", "expected_artifacts"),
    [
        pytest.param(None, {"dataset.yaml"}, id="before-setup"),
        pytest.param(RESOLVED_SNAPSHOT, {"dataset.yaml", "resolved_config.yaml"}, id="after-setup"),
    ],
)
def test_train_model_marks_failed_on_error(
    train_env: _TrainEnv,
    tmp_path: Path,
    snapshot: dict[str, Any] | None,
    expected_artifacts: set[str],
) -> None:
    """Verifies trainer errors mark the run FAILED and upload resolved_config.yaml only when available."""
    with pytest.raises(RuntimeError, match="cuda oom"):
        _run_tracked(train_env, train_error=RuntimeError("cuda oom"), resolved_snapshot=snapshot)

    assert mlflow.active_run() is None
    run = _single_run(train_env)
    assert run.info.status == "FAILED"
    assert _run_artifacts(train_env, run.info.run_id) == expected_artifacts
    if snapshot is not None:
        client = MlflowClient(tracking_uri=train_env.tracking_uri)
        downloaded = Path(client.download_artifacts(run.info.run_id, "resolved_config.yaml", str(tmp_path)))
        assert yaml.safe_load(downloaded.read_text(encoding="utf-8")) == snapshot


def test_train_model_warns_on_resolved_config_error_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies resolved_config.yaml upload errors after a training crash warn without masking the crash."""
    _fail_resolved_config_upload(monkeypatch)
    caplog.set_level(logging.WARNING)

    with pytest.raises(RuntimeError, match="cuda oom"):
        _run_tracked(train_env, train_error=RuntimeError("cuda oom"), resolved_snapshot=RESOLVED_SNAPSHOT)

    assert "Skipping resolved_config.yaml logging after training error" in caplog.text
    run = _single_run(train_env)
    assert run.info.status == "FAILED"
    assert _run_artifacts(train_env, run.info.run_id) == {"dataset.yaml"}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ({"bad": Path("a/b")}, False, "Failed to write resolved_config.yaml", yaml.YAMLError),
            id="yaml-write-error",
        ),
        pytest.param(
            (RESOLVED_SNAPSHOT, True, "Failed to log MLflow artifact", OSError),
            id="upload-error",
        ),
    ],
)
def test_train_model_fails_on_resolved_config_error(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    case: tuple[dict[str, Any], bool, str, type[Exception]],
) -> None:
    """Verifies resolved_config.yaml errors after clean training raise RuntimeError after uploading best.pt."""
    snapshot, fail_upload, expected_match, expected_cause = case
    if fail_upload:
        _fail_resolved_config_upload(monkeypatch)

    with pytest.raises(RuntimeError, match=expected_match) as exc_info:
        _run_tracked(train_env, resolved_snapshot=snapshot)

    assert isinstance(exc_info.value.__cause__, expected_cause)
    run = _single_run(train_env)
    assert run.info.status == "FAILED"
    assert _run_artifacts(train_env, run.info.run_id) == {"dataset.yaml", "best.pt"}


# --------------------------------------------------------------------------- #
# Lineage and hardware tag resolution (tested through train_model)
# --------------------------------------------------------------------------- #
def test_train_model_unquoted_dvc_remote(train_env: _TrainEnv) -> None:
    """Verifies lineage reads unquoted DVC remote sections from .dvc/config."""
    write_dvc_metadata(train_env.project_root, quoted_section=False)

    run = _run_tracked(train_env)
    assert run.data.tags["dataset.remote"] == DVC_REMOTE


def test_train_model_percent_encoded_remote(train_env: _TrainEnv) -> None:
    """Verifies percent-encoded URLs in .dvc/config are read verbatim without ConfigParser interpolation."""
    write_dvc_metadata(train_env.project_root, remote_url=DVC_PERCENT_REMOTE)

    run = _run_tracked(train_env)
    assert run.data.tags["dataset.remote"] == DVC_PERCENT_REMOTE


def test_train_model_invalid_utf8_dvc_config(
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies unreadable non-UTF-8 .dvc/config bytes log a warning and record dataset.remote as unknown."""
    write_dvc_config(train_env.project_root, b"\xff\xfe\x00invalid")
    caplog.set_level(logging.WARNING)

    run = _run_tracked(train_env)
    assert run.data.tags["dataset.remote"] == "unknown"
    assert "Could not parse" in caplog.text


def test_train_model_missing_lineage_defaults(train_env: _TrainEnv) -> None:
    """Verifies missing DVC files, unset env vars, and unavailable torch all fall back to 'unknown'."""
    run = _run_tracked(train_env)

    expected_tags = {
        "dataset.name": DATASET_NAME,
        "run.profile": RUN_PROFILE,
        "dataset.dvc_md5": "unknown",
        "dataset.remote": "unknown",
        "git.commit": "unknown",
        "git.dirty": "unknown",
        "docker.image_digest": "unknown",
        "hardware.gpu_count": "unknown",
        "hardware.gpu_names": "unknown",
        "hardware.cuda_version": "unknown",
    }
    assert {key: run.data.tags[key] for key in expected_tags} == expected_tags


@dataclass(frozen=True)
class _EnvTagCase:
    """Test case for an environment-driven lineage tag."""

    env_value: str | None
    expected_tag: str
    expected_warning: str | None = None


@dataclass(frozen=True)
class _HardwareCase:
    """Test case for PyTorch hardware lineage tags."""

    torch_module: types.ModuleType | None
    expected_tags: dict[str, str]
    expected_warning: str | None = None


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_EnvTagCase(None, "unknown", "GIT_DIRTY is not set"), id="unset"),
        pytest.param(_EnvTagCase("  TRUE  ", "true"), id="uppercase-true"),
        pytest.param(_EnvTagCase("maybe", "unknown", "GIT_DIRTY must be 'true' or 'false'"), id="invalid"),
    ],
)
def test_train_model_git_dirty_tag(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
    case: _EnvTagCase,
) -> None:
    """Verifies GIT_DIRTY accepts case-insensitive true/false and falls back to unknown otherwise."""
    if case.env_value is not None:
        monkeypatch.setenv("GIT_DIRTY", case.env_value)
    caplog.set_level(logging.WARNING)

    run = _run_tracked(train_env)
    assert run.data.tags["git.dirty"] == case.expected_tag
    if case.expected_warning is not None:
        assert case.expected_warning in caplog.text


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_EnvTagCase(VALID_IMAGE_DIGEST, VALID_IMAGE_DIGEST), id="valid-digest"),
        pytest.param(
            _EnvTagCase(
                "ghcr.io/repo-owner/repo-name:latest",
                "unknown",
                "IMAGE_DIGEST must have the form",
            ),
            id="tag-instead-of-digest",
        ),
        pytest.param(
            _EnvTagCase(
                f"ghcr.io/org/repo@sha256:{'A' * 64}",
                "unknown",
                "IMAGE_DIGEST must have the form",
            ),
            id="uppercase-hex",
        ),
    ],
)
def test_train_model_image_digest_tag(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
    case: _EnvTagCase,
) -> None:
    """Verifies IMAGE_DIGEST accepts valid sha256 digest references and warns on malformed values."""
    assert case.env_value is not None
    monkeypatch.setenv("IMAGE_DIGEST", case.env_value)
    caplog.set_level(logging.WARNING)

    run = _run_tracked(train_env)
    assert run.data.tags["docker.image_digest"] == case.expected_tag
    if case.expected_warning is not None:
        assert case.expected_warning in caplog.text


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _HardwareCase(
                None,
                {"hardware.gpu_count": "unknown", "hardware.gpu_names": "unknown", "hardware.cuda_version": "unknown"},
                "Could not read GPU information from PyTorch",
            ),
            id="torch-missing",
        ),
        pytest.param(
            _HardwareCase(
                _make_fake_torch(["RTX 4090", "RTX 4090"], CUDA_VERSION),
                {
                    "hardware.gpu_count": "2",
                    "hardware.gpu_names": "RTX 4090, RTX 4090",
                    "hardware.cuda_version": CUDA_VERSION,
                },
            ),
            id="two-gpus",
        ),
        pytest.param(
            _HardwareCase(
                _make_fake_torch([], None),
                {"hardware.gpu_count": "0", "hardware.gpu_names": "none", "hardware.cuda_version": "none"},
            ),
            id="zero-gpus-cpu-build",
        ),
    ],
)
def test_train_model_hardware_tags(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    caplog: pytest.LogCaptureFixture,
    case: _HardwareCase,
) -> None:
    """Verifies hardware tags report missing torch, multi-GPU hosts, and CPU-only builds accurately."""
    monkeypatch.setitem(sys.modules, "torch", case.torch_module)
    caplog.set_level(logging.WARNING)

    run = _run_tracked(train_env)
    assert {key: run.data.tags[key] for key in case.expected_tags} == case.expected_tags
    if case.expected_warning is not None:
        assert case.expected_warning in caplog.text


@pytest.mark.parametrize(
    ("lock_content", "dvc_config_content", "git_commit"),
    [
        pytest.param("stages: [broken\n", "not-an-ini-section\n", "   ", id="malformed-files"),
        pytest.param(
            yaml.safe_dump({
                "stages": {
                    "non_mapping_stage": "invalid",
                    "no_outs": {"outs": "not-a-list"},
                    "bad_entries": {"outs": ["not-a-dict", {"path": f"data/processed/{DATASET_NAME}", "md5": "   "}]},
                },
            }),
            "[core]\n    remote = origin\n",
            GIT_SHA,
            id="unmatched-entries",
        ),
        pytest.param(
            yaml.safe_dump({"schema": "2.0"}),
            "[core]\n    analytics = false\n",
            GIT_SHA,
            id="incomplete-files",
        ),
    ],
)
def test_train_model_dvc_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
    lock_content: str,
    dvc_config_content: str,
    git_commit: str,
) -> None:
    """Verifies malformed, unmatched, and incomplete DVC metadata and blank GIT_COMMIT fall back to unknown."""
    (train_env.project_root / "dvc.lock").write_text(lock_content, encoding="utf-8")
    write_dvc_config(train_env.project_root, dvc_config_content)
    monkeypatch.setenv("GIT_COMMIT", git_commit)

    run = _run_tracked(train_env)
    assert run.data.tags["dataset.dvc_md5"] == "unknown"
    assert run.data.tags["dataset.remote"] == "unknown"
    assert run.data.tags["git.commit"] == ("unknown" if not git_commit.strip() else git_commit)


# --------------------------------------------------------------------------- #
# CLI entry point (main)
# --------------------------------------------------------------------------- #
def test_main_tracked_with_weights_override(
    monkeypatch: pytest.MonkeyPatch,
    train_env: _TrainEnv,
) -> None:
    """Verifies main loads config, overrides weights, builds trainer and real tracker, and logs the run."""
    monkeypatch.setenv("GIT_COMMIT", GIT_SHA)
    config_path = write_profile_config(experiment_name=train_env.experiment_name, epochs=EPOCHS)
    created_trainers = _patch_yolo_trainer(monkeypatch)
    _set_cli_argv(monkeypatch, config_path, "--weights", OVERRIDE_WEIGHTS)

    main()

    assert len(created_trainers) == 1
    assert created_trainers[0].config.weights == OVERRIDE_WEIGHTS
    assert created_trainers[0].dataset_dir == train_env.dataset_dir

    run = _single_run(train_env)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == RUN_PROFILE
    assert run.data.params["weights"] == OVERRIDE_WEIGHTS
    assert run.data.params["architecture"] == ARCHITECTURE


def test_main_no_track(
    monkeypatch: pytest.MonkeyPatch,
    experiment_name: str,
    processed_dataset_dir: Path,
) -> None:
    """Verifies --no-track bypasses MlflowTracker construction and runs trainer without callback."""
    config_path = write_profile_config(experiment_name=experiment_name)
    created_trainers = _patch_yolo_trainer(monkeypatch)

    def unexpected_tracker() -> Any:
        raise AssertionError("MlflowTracker must not be instantiated when --no-track is passed")

    monkeypatch.setattr(train_module, "MlflowTracker", unexpected_tracker)
    _set_cli_argv(monkeypatch, config_path, "--no-track")

    main()

    assert len(created_trainers) == 1
    assert created_trainers[0].received_callbacks == [None]


def test_main_unsupported_architecture(
    monkeypatch: pytest.MonkeyPatch,
    experiment_name: str,
    processed_dataset_dir: Path,
) -> None:
    """Verifies main raises NotImplementedError for an unsupported trainer architecture."""
    config_path = write_profile_config(architecture="faster_rcnn", experiment_name=experiment_name)
    _set_cli_argv(monkeypatch, config_path, "--no-track")

    with pytest.raises(NotImplementedError, match="faster_rcnn"):
        main()


def test_main_missing_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies main logs and re-raises FileNotFoundError when the training config is absent."""
    caplog.set_level(logging.ERROR)
    _set_cli_argv(monkeypatch, tmp_path / "missing.yaml")

    with pytest.raises(FileNotFoundError):
        main()

    assert f"Training pipeline failed for {DATASET_NAME}/{RUN_PROFILE}" in caplog.text


@pytest.mark.parametrize(
    ("config_payload", "extra_args", "match"),
    [
        pytest.param({}, [], "Dataset 'loco' not found", id="unknown-dataset"),
        pytest.param({DATASET_NAME: "not-a-dict"}, [], "Dataset 'loco' not found or invalid", id="non-mapping-dataset"),
        pytest.param({DATASET_NAME: {}}, [], "Run profile 'smoke' not found", id="unknown-profile"),
        pytest.param(
            {DATASET_NAME: {RUN_PROFILE: "not-a-dict"}},
            [],
            "Run profile 'smoke' not found or invalid",
            id="non-mapping-profile",
        ),
        pytest.param(
            {
                DATASET_NAME: {
                    RUN_PROFILE: {
                        "architecture": ARCHITECTURE,
                        "weights": WEIGHTS,
                        "experiment_name": "loco_smoke",
                        "epochs": 0,
                    },
                },
            },
            [],
            "Invalid training configuration",
            id="invalid-pydantic-field",
        ),
        pytest.param(
            {
                DATASET_NAME: {
                    RUN_PROFILE: {
                        "architecture": ARCHITECTURE,
                        "weights": WEIGHTS,
                        "experiment_name": "loco_smoke",
                    },
                },
            },
            ["--weights", "   "],
            "Invalid training configuration",
            id="blank-weights-override",
        ),
    ],
)
def test_main_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
    config_payload: dict[str, Any],
    extra_args: list[str],
    match: str,
) -> None:
    """Verifies main raises ValueError for missing or malformed datasets, profiles, or fields."""
    config_path = write_train_config(config_payload)
    _set_cli_argv(monkeypatch, config_path, *extra_args)

    with pytest.raises(ValueError, match=match):
        main()


@pytest.mark.parametrize(
    "unsafe_dataset",
    [
        pytest.param("../escape", id="parent-escape"),
        pytest.param(".", id="current-dir"),
    ],
)
def test_main_unsafe_dataset_name(
    monkeypatch: pytest.MonkeyPatch,
    unsafe_dataset: str,
) -> None:
    """Verifies main raises PermissionError when --dataset resolves outside PROCESSED_DATA_DIR."""
    config_path = write_profile_config(dataset=unsafe_dataset)
    _set_cli_argv(monkeypatch, config_path, "--no-track", dataset=unsafe_dataset)

    with pytest.raises(PermissionError, match="Dataset name resolves outside"):
        main()


def test_main_missing_dataset_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies main raises FileNotFoundError when the processed dataset directory is missing."""
    config_path = write_profile_config()
    _set_cli_argv(monkeypatch, config_path, "--no-track")

    with pytest.raises(FileNotFoundError, match="Processed dataset directory does not exist"):
        main()
