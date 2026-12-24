"""Model training CLI and experiment tracking orchestration.

Usage example:

    python -m src.models.train --dataset loco --run smoke
"""

import argparse
import configparser
import importlib
import logging
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from src import paths
from src.models.base_trainer import BaseModelTrainer, TrainConfigModel, TrainingResult
from src.models.yolo_trainer import YoloDetectionTrainer
from src.tracking.tracker import ExperimentTracker, MlflowTracker
from src.utils import file_ops

_logger = logging.getLogger(__name__)

_UNKNOWN_LINEAGE = "unknown"
# Recorded when the hardware has no GPU or the PyTorch build has no CUDA
_NOT_PRESENT = "none"
_IMAGE_DIGEST_PATTERN = re.compile(r"\S+@sha256:[0-9a-f]{64}")


def _read_dvc_md5(project_root: Path, dataset_name: str) -> str:
    """Reads the processed dataset MD5 hash from dvc.lock, falling back to 'unknown'."""
    dvc_lock_path = project_root / "dvc.lock"
    if not dvc_lock_path.is_file():
        _logger.warning(f"dvc.lock not found at {dvc_lock_path}, recording dataset.dvc_md5 as {_UNKNOWN_LINEAGE}.")
        return _UNKNOWN_LINEAGE

    try:
        lock_data = file_ops.load_yaml_config(dvc_lock_path)
    except (OSError, ValueError) as e:
        _logger.warning(f"Could not read {dvc_lock_path}: {e}")
        return _UNKNOWN_LINEAGE

    target_path = f"data/processed/{dataset_name}"
    stages = lock_data.get("stages")
    if isinstance(stages, Mapping):
        for stage in stages.values():
            outs = stage.get("outs") if isinstance(stage, Mapping) else None
            if not isinstance(outs, list):
                continue
            for entry in outs:
                if not isinstance(entry, Mapping):
                    continue
                if Path(str(entry.get("path", ""))).as_posix() == target_path:
                    md5 = entry.get("md5")
                    if isinstance(md5, str) and md5.strip():
                        return md5.strip()

    _logger.warning(f"No dvc.lock output entry matched {target_path}, recording dataset.dvc_md5 as {_UNKNOWN_LINEAGE}.")
    return _UNKNOWN_LINEAGE


def _read_dvc_remote(project_root: Path) -> str:
    """Reads the active DVC remote URL from .dvc/config, falling back to 'unknown'."""
    dvc_config_path = project_root / ".dvc" / "config"
    if not dvc_config_path.is_file():
        _logger.warning(f"DVC config not found at {dvc_config_path}, recording dataset.remote as {_UNKNOWN_LINEAGE}.")
        return _UNKNOWN_LINEAGE

    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(dvc_config_path, encoding="utf-8")
    except (OSError, configparser.Error, UnicodeDecodeError) as e:
        _logger.warning(f"Could not parse {dvc_config_path}: {e}")
        return _UNKNOWN_LINEAGE

    remote_name = parser.get("core", "remote", fallback="").strip()
    if remote_name:
        for section in (f'\'remote "{remote_name}"\'', f'remote "{remote_name}"'):
            url = parser.get(section, "url", fallback="").strip()
            if url:
                return url

    _logger.warning(f"No remote URL found in {dvc_config_path}, recording dataset.remote as {_UNKNOWN_LINEAGE}.")
    return _UNKNOWN_LINEAGE


def _read_git_commit() -> str:
    """Reads the Git commit from the GIT_COMMIT environment variable, falling back to 'unknown'."""
    env_commit = os.getenv("GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit

    _logger.warning(f"GIT_COMMIT is not set, recording git.commit as {_UNKNOWN_LINEAGE}.")
    return _UNKNOWN_LINEAGE


def _read_git_dirty_status() -> str:
    """Reads the Git dirty status from the GIT_DIRTY environment variable, falling back to 'unknown'."""
    env_dirty = os.getenv("GIT_DIRTY", "").strip().lower()
    if env_dirty in {"true", "false"}:
        return env_dirty

    if env_dirty:
        _logger.warning(f"GIT_DIRTY must be 'true' or 'false', got {env_dirty!r}, "
                        f"recording git.dirty as {_UNKNOWN_LINEAGE}.")
    else:
        _logger.warning(f"GIT_DIRTY is not set, recording git.dirty as {_UNKNOWN_LINEAGE}.")
    return _UNKNOWN_LINEAGE


def _read_image_digest() -> str:
    """Reads the container image digest reference from the IMAGE_DIGEST environment variable.

    Returns the reference when it has the form <repository>@sha256:<64 lowercase hex digits>, and "unknown"
    otherwise.
    """
    env_digest = os.getenv("IMAGE_DIGEST", "").strip()
    if _IMAGE_DIGEST_PATTERN.fullmatch(env_digest):
        return env_digest

    if env_digest:
        _logger.warning(
            f"IMAGE_DIGEST must have the form <repository>@sha256:<digest>, got {env_digest!r}, "
            f"recording docker.image_digest as {_UNKNOWN_LINEAGE}."
        )
    else:
        _logger.warning(f"IMAGE_DIGEST is not set, recording docker.image_digest as {_UNKNOWN_LINEAGE}.")
    return _UNKNOWN_LINEAGE


def _read_hardware() -> dict[str, str]:
    """Reads the visible GPU count, the GPU names, and the CUDA version of the installed PyTorch build.

    GPU names are "none" when no GPU is visible, and the CUDA version is "none" for a PyTorch build
    without CUDA. All three values are "unknown" when PyTorch cannot be imported or queried.

    Returns:
        dict[str, str]: Mapping containing hardware.gpu_count, hardware.gpu_names, and hardware.cuda_version.
    """
    try:
        # Imported on demand, as PyTorch is installed only with the training requirements
        torch = importlib.import_module("torch")
        gpu_count = int(torch.cuda.device_count())
        gpu_names = ", ".join(str(torch.cuda.get_device_name(index)) for index in range(gpu_count))
        cuda_version = torch.version.cuda
    except Exception as e:
        _logger.warning(
            f"Could not read GPU information from PyTorch, recording hardware tags as {_UNKNOWN_LINEAGE}: {e}"
        )
        return {
            "hardware.gpu_count": _UNKNOWN_LINEAGE,
            "hardware.gpu_names": _UNKNOWN_LINEAGE,
            "hardware.cuda_version": _UNKNOWN_LINEAGE,
        }

    return {
        "hardware.gpu_count": str(gpu_count),
        "hardware.gpu_names": gpu_names or _NOT_PRESENT,
        "hardware.cuda_version": str(cuda_version) if cuda_version else _NOT_PRESENT,
    }


def _load_train_config(
    config_path: Path,
    dataset_name: str,
    run_profile: str,
    weights_override: str | None = None,
) -> TrainConfigModel:
    """Loads and validates a named training profile from a YAML configuration file.

    Args:
        config_path (Path): Path to the training configuration YAML file.
        dataset_name (str): Top-level dataset key in the configuration file.
        run_profile (str): Named run profile under the dataset key.
        weights_override (str | None): Optional weights path or identifier overriding the profile value.

    Returns:
        TrainConfigModel: Validated training configuration.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If the YAML file, dataset key, run profile, or resulting configuration is invalid.
    """
    full_config = file_ops.load_yaml_config(config_path)

    dataset_profiles = full_config.get(dataset_name)
    if not isinstance(dataset_profiles, Mapping):
        raise ValueError(f"Dataset '{dataset_name}' not found or invalid in training configuration: {config_path}")

    raw_profile = dataset_profiles.get(run_profile)
    if not isinstance(raw_profile, Mapping):
        raise ValueError(
            f"Run profile '{run_profile}' not found or invalid for dataset '{dataset_name}' in {config_path}"
        )

    profile: dict[str, Any] = dict(raw_profile)
    if weights_override is not None:
        profile["weights"] = weights_override

    try:
        return TrainConfigModel.model_validate(profile)
    except ValidationError as e:
        raise ValueError(f"Invalid training configuration for {dataset_name}/{run_profile}: {e}") from e


def _collect_lineage_tags(
    dataset_name: str,
    run_profile: str,
) -> dict[str, str]:
    """Collects dataset, DVC, Git, container image, and hardware lineage tags for experiment tracking.

    Missing or unreadable metadata falls back to "unknown" with a warning instead of raising.

    Args:
        dataset_name (str): Name of the processed dataset.
        run_profile (str): Name of the training run profile.

    Returns:
        dict[str, str]: Mapping containing dataset.name, run.profile, dataset.dvc_md5, dataset.remote,
            git.commit, git.dirty, docker.image_digest, hardware.gpu_count, hardware.gpu_names,
            and hardware.cuda_version.
    """
    root = paths.PROJECT_ROOT
    return {
        "dataset.name": dataset_name,
        "run.profile": run_profile,
        "dataset.dvc_md5": _read_dvc_md5(root, dataset_name),
        "dataset.remote": _read_dvc_remote(root),
        "git.commit": _read_git_commit(),
        "git.dirty": _read_git_dirty_status(),
        "docker.image_digest": _read_image_digest(),
        **_read_hardware(),
    }


def _log_resolved_config(trainer: BaseModelTrainer, tracker: ExperimentTracker) -> None:
    """Logs trainer.resolved_config() as resolved_config.yaml when a snapshot is available.

    Args:
        trainer (BaseModelTrainer): Trainer providing the resolved training configuration.
        tracker (ExperimentTracker): Active experiment tracker receiving the artifact.

    Raises:
        RuntimeError: If serialising or uploading resolved_config.yaml fails.
    """
    snapshot = trainer.resolved_config()
    if snapshot is None:
        return

    with tempfile.TemporaryDirectory() as tmp_dir:
        resolved_path = Path(tmp_dir) / "resolved_config.yaml"
        try:
            with open(resolved_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(snapshot, f, default_flow_style=False, sort_keys=True)
        except (OSError, yaml.YAMLError) as e:
            raise RuntimeError(f"Failed to write resolved_config.yaml: {e}") from e

        tracker.log_artifact(resolved_path)


def _resolve_dataset_dir(dataset_name: str) -> Path:
    """Resolves and validates a processed dataset directory under PROCESSED_DATA_DIR.

    Args:
        dataset_name (str): Name of the processed dataset directory.

    Returns:
        Path: Existing processed dataset directory inside PROCESSED_DATA_DIR.

    Raises:
        PermissionError: If dataset_name resolves outside PROCESSED_DATA_DIR.
        FileNotFoundError: If the processed dataset directory does not exist.
    """
    dataset_dir = paths.PROCESSED_DATA_DIR / dataset_name
    if (
        not file_ops.is_safe_path(paths.PROCESSED_DATA_DIR, dataset_dir)
        or dataset_dir.resolve() == paths.PROCESSED_DATA_DIR.resolve()
    ):
        raise PermissionError(f"Dataset name resolves outside {paths.PROCESSED_DATA_DIR}: {dataset_name}")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Processed dataset directory does not exist: {dataset_dir}")
    return dataset_dir


def _get_trainer(
    config: TrainConfigModel,
    dataset_dir: Path,
    architecture: str,
) -> BaseModelTrainer:
    """Factory returning a concrete model trainer for the requested architecture.

    Args:
        config (TrainConfigModel): Validated training configuration.
        dataset_dir (Path): Processed dataset directory containing dataset.yaml and splits.
        architecture (str): Detector family identifier (currently only 'yolo' is supported).

    Returns:
        BaseModelTrainer: Concrete trainer bound to config and dataset_dir.

    Raises:
        NotImplementedError: If architecture is not supported.
    """
    if architecture == "yolo":
        return YoloDetectionTrainer(config, dataset_dir)
    raise NotImplementedError(f"Model architecture '{architecture}' is currently not supported.")


def train_model(
    trainer: BaseModelTrainer,
    dataset_name: str,
    run_profile: str,
    tracker: ExperimentTracker | None = None,
) -> TrainingResult:
    """Runs model training and optionally logs lineage, metrics, and artifacts to a tracker.

    When tracking is enabled and the trainer provides a resolved configuration snapshot,
    resolved_config.yaml is uploaded on both completed runs and runs that fail after
    training setup. If logging resolved_config.yaml fails after a training error, a
    warning is logged without masking the original error.

    Args:
        trainer (BaseModelTrainer): Concrete trainer bound to its config and processed dataset.
        dataset_name (str): Name of the processed dataset, used for lineage tags.
        run_profile (str): Name of the run profile, used as the tracked run name and tag.
        tracker (ExperimentTracker | None): Optional experiment tracker. Tracking is skipped when None.

    Returns:
        TrainingResult: Saved checkpoint path and best validation metrics.

    Raises:
        FileNotFoundError: If dataset.yaml or the saved checkpoint file is missing.
        RuntimeError: If training or experiment tracking fails.
    """
    if tracker is None:
        return trainer.train()

    tags = _collect_lineage_tags(dataset_name, run_profile)

    with tracker.start_run(trainer.config.experiment_name, run_profile):
        def _on_epoch_callback(epoch: int, metrics: dict[str, float]) -> None:
            try:
                tracker.log_metrics(metrics=metrics, step=epoch)
            except Exception as e:
                _logger.warning(f"Failed to log metrics for epoch {epoch}: {e}")

        tracker.set_tags(tags)
        tracker.log_artifact(trainer.dataset_dir / "dataset.yaml")
        tracker.log_params(trainer.config.model_dump(exclude_none=True))

        failed = False
        try:
            result = trainer.train(_on_epoch_callback)
            tracker.log_metrics({f"best/{k}": v for k, v in result.metrics.items()})
            tracker.log_artifact(result.checkpoint_path)
        except BaseException:
            failed = True
            raise
        finally:
            try:
                _log_resolved_config(trainer, tracker)
            except Exception as e:
                if not failed:
                    raise
                _logger.warning(f"Skipping resolved_config.yaml logging after training error: {e}")

        return result


def main() -> None:
    """Parses CLI arguments and executes a model training run.

    Raises:
        Exception: Any error raised during configuration loading, training, or tracking,
            logged and re-raised unchanged.
    """
    default_config_path = paths.CONFIG_DIR / "train_config.yaml"
    parser = argparse.ArgumentParser(description="Train a detection model.")
    parser.add_argument("--dataset", type=str, required=True, help="Name of the processed dataset to train on")
    parser.add_argument("--run", type=str, required=True, help="Run profile name in the training config")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path,
        help="Path to the training configuration YAML file",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional weights path or model identifier overriding the profile value",
    )
    parser.add_argument("--no-track", action="store_true", help="Disable experiment tracking")
    args = parser.parse_args()

    try:
        config = _load_train_config(
            config_path=args.config,
            dataset_name=args.dataset,
            run_profile=args.run,
            weights_override=args.weights,
        )
        dataset_dir = _resolve_dataset_dir(args.dataset)
        trainer = _get_trainer(config, dataset_dir, config.architecture)
        tracker: ExperimentTracker | None = None if args.no_track else MlflowTracker()

        result = train_model(
            trainer=trainer,
            dataset_name=args.dataset,
            run_profile=args.run,
            tracker=tracker,
        )
        _logger.info(f"Training completed for {args.dataset}/{args.run}. Best checkpoint: {result.checkpoint_path}")
    except Exception:
        _logger.exception(f"Training pipeline failed for {args.dataset}/{args.run}.")
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
