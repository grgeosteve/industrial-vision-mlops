"""YOLO object detection training.

Trains a YOLO detector on a processed YOLO dataset, copies the best checkpoint
into the models directory, and returns its validation metrics.
"""

import copy
import importlib
import logging
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse, urlunparse

import yaml
from pydantic import ValidationError

from src import paths
from src.datatypes import YoloDatasetDocument
from src.models.base_trainer import BaseModelTrainer, EpochCallback, TrainConfigModel, TrainingResult
from src.utils import file_ops

logger = logging.getLogger(__name__)

# YOLO.train arguments the trainer sets or must not receive, so the training configuration cannot override them
_RESERVED_TRAIN_ARGS = frozenset({
    "cfg", "data", "exist_ok", "model", "name", "project", "resume", "save_dir", "trainer",
})
# Local-path keys omitted from the sanitised resolved training configuration
_EXCLUDED_RESOLVED_ARGS = frozenset({"data", "project", "save_dir"})


@runtime_checkable
class _DetectionMetrics(Protocol):
    """Structural contract for detection metrics returned by Ultralytics."""

    @property
    def results_dict(self) -> Mapping[str, Any]:
        """Aggregate metric values keyed by metric name."""
        ...

    @property
    def ap_class_index(self) -> Sequence[Any]:
        """Class indices present in the validation ground truth."""
        ...

    @property
    def names(self) -> Mapping[int, str]:
        """Class names keyed by integer class index."""
        ...

    def class_result(self, i: int) -> tuple[Any, Any, Any, Any]:
        """Returns precision, recall, mAP50, and mAP50-95 for one class position."""
        ...


def _normalise_metric_key(key: str) -> str:
    """Strips Ultralytics' '(B)' box-task suffix so metric names stay backend-agnostic and MLflow-valid."""
    return key.replace("(B)", "")


def _sanitise_arg_value(value: Any) -> Any:
    """Strips credentials, query, and fragment from a URL and shortens an absolute path.

    An absolute path becomes relative to PROJECT_ROOT, or its file name when outside it. Any other
    value is returned unchanged.
    """
    if not isinstance(value, str):
        return value
    if "://" in value:
        parsed = urlparse(value)
        netloc = parsed.netloc.rsplit("@", 1)[-1]
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
    if not Path(value).is_absolute():
        return value
    resolved = Path(value).resolve()
    try:
        return resolved.relative_to(paths.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


class YoloDetectionTrainer(BaseModelTrainer):
    """Trains a YOLO detector on a processed dataset."""

    def __init__(
        self,
        config: TrainConfigModel,
        dataset_dir: Path,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        """Binds the trainer to its configuration, processed dataset, and optional model loader.

        Args:
            config (TrainConfigModel): Validated training configuration.
            dataset_dir (Path): Directory containing dataset.yaml and the splits.
            model_factory (Callable[[str], Any] | None): Optional callable returning a YOLO model
                instance for a weights path or identifier. When None, the default YOLO backend is loaded lazily.
        """
        super().__init__(config, dataset_dir)
        self._model_factory = model_factory
        self._resolved_config: dict[str, Any] | None = None

    def train(self, on_epoch_end: EpochCallback | None = None) -> TrainingResult:
        """Trains a detector and returns its saved checkpoint and validation metrics.

        Training outputs are written under MODELS_DIR/runs/<experiment_name>/<run>, and the best
        checkpoint is copied to MODELS_DIR/<experiment_name>/<run>/best.pt.

        Args:
            on_epoch_end (EpochCallback | None): Optional callback invoked after each completed
                epoch with the epoch index and that epoch's metric mapping. Callback errors are
                logged as warnings and do not abort training.

        Returns:
            TrainingResult: Saved checkpoint path and validation metrics of the best checkpoint.

        Raises:
            ValueError: If the training configuration sets a reserved argument or dataset.yaml is invalid.
            PermissionError: If the experiment name or checkpoint destination resolves outside MODELS_DIR.
            FileNotFoundError: If dataset.yaml or the produced best checkpoint is missing.
            FileExistsError: If the destination checkpoint file already exists.
            RuntimeError: If loading the model, registering a training callback, or training fails,
                metrics, resolved arguments, or checkpoint paths are missing or invalid, or writing
                the temporary config or destination checkpoint fails.
        """
        self._resolved_config = None
        train_args = self._build_train_args()
        runs_dir = self._resolve_runs_dir()
        dataset_document = self._load_dataset_document()

        logger.info(
            f"Training {self.config.weights} on {self.dataset_dir} "
            f"for experiment {self.config.experiment_name}"
        )

        # The resolved dataset configuration must exist for the whole call, as the final
        # validation of the best checkpoint reloads it from disk.
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_config_path = self._write_resolved_dataset_config(dataset_document, Path(tmp_dir))
            model = self._load_model(self.config.weights)

            try:
                model.add_callback("on_pretrain_routine_end", self._make_resolved_config_hook())
                if on_epoch_end is not None:
                    model.add_callback("on_fit_epoch_end", self._make_epoch_hook(on_epoch_end))
            except Exception as e:
                raise RuntimeError(f"Failed to register training callback: {e}") from e

            try:
                metrics = model.train(
                    data=str(data_config_path),
                    project=str(runs_dir.resolve()),
                    **train_args,
                )
            except Exception as e:
                raise RuntimeError(f"YOLO training failed: {e}") from e

        trainer = getattr(model, "trainer", None)
        if trainer is None or not isinstance(metrics, _DetectionMetrics):
            raise RuntimeError("Training returned no detection metrics for the best checkpoint.")

        # Training can change arguments after setup, such as halving the batch after an out-of-memory error
        self._resolved_config = self._sanitise_resolved_config(getattr(trainer, "args", None))
        checkpoint_path = self._save_best_checkpoint(trainer)
        return TrainingResult(checkpoint_path=checkpoint_path, metrics=self._extract_metrics(metrics))

    def resolved_config(self) -> dict[str, Any] | None:
        """Returns the sanitised Ultralytics training configuration for the latest run.

        Returns None before train() runs or after a run that fails before backend setup
        completes. Once setup completes, the snapshot remains available even if training
        later fails or is interrupted. After training completes, it records any arguments
        the backend changed during training, such as a reduced batch size. Omits the dataset,
        project, and save directory paths, strips credentials, query, and fragment from URLs,
        and records an absolute path relative to PROJECT_ROOT, or as its file name outside it,
        so no absolute host path is returned.

        Returns:
            dict[str, Any] | None: Sanitised copy of the resolved Ultralytics training
                arguments, or None if backend setup has not completed for the latest run.
        """
        if self._resolved_config is None:
            return None
        return copy.deepcopy(self._resolved_config)

    def _build_train_args(self) -> dict[str, Any]:
        """Builds forwarded training arguments and rejects arguments controlled by the trainer."""
        train_args: dict[str, Any] = self.config.model_dump(
            exclude={"weights", "experiment_name", "architecture"},
            exclude_none=True,
        )
        reserved = _RESERVED_TRAIN_ARGS.intersection(train_args)
        if reserved:
            raise ValueError(f"Training configuration sets arguments controlled by the trainer: {sorted(reserved)}")
        return train_args

    def _resolve_runs_dir(self) -> Path:
        """Resolves and validates the experiment runs directory inside MODELS_DIR/runs."""
        runs_root = paths.MODELS_DIR / "runs"
        runs_dir = runs_root / self.config.experiment_name
        if not file_ops.is_safe_path(runs_root, runs_dir) or runs_dir.resolve() == runs_root.resolve():
            raise PermissionError(
                f"Experiment name resolves outside {runs_root}: {self.config.experiment_name}"
            )
        return runs_dir

    def _load_model(self, weights: str) -> Any:
        """Instantiates the YOLO model via the injected factory or lazy Ultralytics import."""
        if self._model_factory is not None:
            try:
                return self._model_factory(weights)
            except Exception as e:
                raise RuntimeError(f"Failed to load YOLO model '{weights}': {e}") from e

        try:
            ultralytics = importlib.import_module("ultralytics")
        except ImportError as e:
            raise RuntimeError("ultralytics is required to run YoloDetectionTrainer.") from e

        try:
            # Prevent Ultralytics' built-in MLflow hook from colliding with explicit tracking
            ultralytics.settings.update({"mlflow": False})
            return ultralytics.YOLO(weights)
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model '{weights}': {e}") from e

    def _save_best_checkpoint(self, trainer: Any) -> Path:
        """Copies best.pt from the trainer run directory into MODELS_DIR/<experiment>/<run>/best.pt."""
        try:
            best_checkpoint = Path(trainer.best)
            save_dir = Path(trainer.save_dir)
        except (AttributeError, TypeError) as e:
            raise RuntimeError(f"Training backend returned an invalid checkpoint or save path: {e}") from e

        if not best_checkpoint.is_file():
            raise FileNotFoundError(f"Training produced no best checkpoint: {best_checkpoint}")

        run_name = save_dir.name
        if not run_name or run_name in {".", ".."}:
            raise PermissionError(f"Invalid trainer save directory: {save_dir}")

        checkpoint_path = paths.MODELS_DIR / self.config.experiment_name / run_name / "best.pt"
        if not file_ops.is_safe_path(paths.MODELS_DIR, checkpoint_path):
            raise PermissionError(f"Checkpoint path resolves outside {paths.MODELS_DIR}: {checkpoint_path}")

        if checkpoint_path.exists():
            raise FileExistsError(f"Checkpoint already exists: {checkpoint_path}")

        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_checkpoint, checkpoint_path)
        except OSError as e:
            checkpoint_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to save best checkpoint to {checkpoint_path}: {e}") from e

        logger.info(f"Best checkpoint saved to {checkpoint_path}")
        return checkpoint_path

    def _make_resolved_config_hook(self) -> Callable[[Any], None]:
        """Creates an on_pretrain_routine_end callback capturing resolved training arguments."""

        def _on_pretrain_routine_end(trainer: Any) -> None:
            self._resolved_config = self._sanitise_resolved_config(getattr(trainer, "args", None))

        return _on_pretrain_routine_end

    def _make_epoch_hook(self, on_epoch_end: EpochCallback) -> Callable[[Any], None]:
        """Creates an on_fit_epoch_end callback forwarding metrics to on_epoch_end."""

        def _on_fit_epoch_end(trainer: Any) -> None:
            try:
                epoch_metrics = self._collect_epoch_metrics(trainer)
                on_epoch_end(int(trainer.epoch), epoch_metrics)
            except Exception as e:
                logger.warning(f"Epoch callback failed at epoch {getattr(trainer, 'epoch', '?')}: {e}")

        return _on_fit_epoch_end

    def _collect_epoch_metrics(self, trainer: Any) -> dict[str, float]:
        """Collects train losses, learning rates, val losses, and aggregate and per-class val metrics."""
        epoch_metrics: dict[str, float] = {}

        tloss = getattr(trainer, "tloss", None)
        if tloss is not None:
            for key, value in trainer.label_loss_items(tloss).items():
                epoch_metrics[_normalise_metric_key(key)] = float(value)

        lr = getattr(trainer, "lr", None) or {}
        for key, value in lr.items():
            epoch_metrics[_normalise_metric_key(key)] = float(value)

        raw_metrics = getattr(trainer, "metrics", None) or {}
        for key, value in raw_metrics.items():
            if key != "fitness":
                epoch_metrics[_normalise_metric_key(key)] = float(value)

        validator = getattr(trainer, "validator", None)
        val_metrics = getattr(validator, "metrics", None)
        if isinstance(val_metrics, _DetectionMetrics):
            epoch_metrics.update(self._extract_per_class_metrics(val_metrics))

        return epoch_metrics

    def _load_dataset_document(self) -> YoloDatasetDocument:
        """Loads and validates the processed dataset configuration.

        Returns:
            YoloDatasetDocument: The validated dataset configuration.

        Raises:
            FileNotFoundError: If the processed dataset configuration is missing.
            ValueError: If the processed dataset configuration cannot be loaded or is invalid.
        """
        dataset_config_path = self.dataset_dir / "dataset.yaml"
        if not dataset_config_path.is_file():
            raise FileNotFoundError(f"Processed dataset configuration missing: {dataset_config_path}")

        try:
            dataset_config = file_ops.load_yaml_config(dataset_config_path)
        except ValueError as e:
            raise ValueError(f"Could not load YOLO dataset config: {dataset_config_path}") from e

        try:
            return YoloDatasetDocument.model_validate(dataset_config)
        except ValidationError as e:
            raise ValueError(f"Invalid YOLO dataset config: {dataset_config_path}") from e

    def _write_resolved_dataset_config(self, dataset_document: YoloDatasetDocument, output_dir: Path) -> Path:
        """Writes a copy of the dataset configuration with an absolute dataset root.

        Creates output_dir if it does not exist.

        Args:
            dataset_document (YoloDatasetDocument): The validated dataset configuration.
            output_dir (Path): Directory that receives the resolved configuration file.

        Returns:
            Path: The resolved configuration file.

        Raises:
            FileExistsError: If dataset.yaml already exists in output_dir.
            RuntimeError: If output_dir cannot be created or the configuration file cannot be written.
        """
        resolved_config = dataset_document.model_dump(exclude_none=True)
        resolved_config["path"] = str(self.dataset_dir.resolve())

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise RuntimeError(f"Failed to create output directory for resolved YOLO dataset config: {e}") from e

        resolved_config_path = output_dir / "dataset.yaml"
        try:
            with open(resolved_config_path, "x", encoding="utf-8") as f:
                yaml.safe_dump(resolved_config, f, default_flow_style=False)
        except FileExistsError as e:
            raise FileExistsError(f"Resolved YOLO dataset config already exists: {resolved_config_path}") from e
        except (OSError, yaml.YAMLError) as e:
            resolved_config_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to write resolved YOLO dataset config: {e}") from e

        return resolved_config_path

    @staticmethod
    def _extract_per_class_metrics(metrics: _DetectionMetrics) -> dict[str, float]:
        """Flattens per-class validation metrics with backend-agnostic keys.

        Classes absent from the validation ground truth have no per-class entries.

        Args:
            metrics (_DetectionMetrics): Detection validation metrics.

        Returns:
            dict[str, float]: Per-class metric values keyed by metric name.

        Raises:
            RuntimeError: If per-class metrics cannot be extracted into float values.
        """
        results: dict[str, float] = {}
        try:
            for position, class_index in enumerate(metrics.ap_class_index):
                class_name = metrics.names[int(class_index)]
                precision, recall, map50, map50_95 = metrics.class_result(position)
                results[f"metrics/precision_{class_name}"] = float(precision)
                results[f"metrics/recall_{class_name}"] = float(recall)
                results[f"metrics/mAP50_{class_name}"] = float(map50)
                results[f"metrics/mAP50-95_{class_name}"] = float(map50_95)
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise RuntimeError(f"Failed to extract per-class detection metrics: {e}") from e

        return results

    @staticmethod
    def _extract_metrics(metrics: _DetectionMetrics) -> dict[str, float]:
        """Flattens aggregate and per-class validation metrics with backend-agnostic keys.

        Classes absent from the validation ground truth have no per-class entries.

        Args:
            metrics (_DetectionMetrics): Detection validation metrics.

        Returns:
            dict[str, float]: Metric values keyed by normalised metric name.

        Raises:
            RuntimeError: If metrics cannot be extracted into float values.
        """
        try:
            # Fitness duplicates mAP50-95 in Ultralytics and is not a distinct validation metric
            results = {
                _normalise_metric_key(key): float(value)
                for key, value in metrics.results_dict.items()
                if key != "fitness"
            }
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise RuntimeError(f"Failed to extract detection metrics: {e}") from e

        results.update(YoloDetectionTrainer._extract_per_class_metrics(metrics))
        return results

    @staticmethod
    def _sanitise_resolved_config(raw_args: Any) -> dict[str, Any]:
        """Omits the dataset, project, and save directory paths and sanitises the remaining arguments."""
        if not hasattr(raw_args, "__dict__"):
            raise RuntimeError("Training backend returned no resolved training arguments.")

        return {
            key: _sanitise_arg_value(value)
            for key, value in vars(raw_args).items()
            if key not in _EXCLUDED_RESOLVED_ARGS
        }

