import builtins
import logging
import shutil
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import paths
from src.models.base_trainer import TrainConfigModel
from src.models.yolo_trainer import YoloDetectionTrainer

CHECKPOINT_BYTES = b"fake-yolo-weights"
EXISTING_BYTES = b"existing-checkpoint"
EPOCHS = 30
IMGSZ = 640
BATCH = 16
SEED = 13
MAX_DET = 500
FREEZE = 10
EPOCH_INDEX = 2

PRECISION = 0.85
RECALL = 0.78
MAP50 = 0.82
MAP50_95 = 0.61
FITNESS = 0.61
CLASS_PRECISION = 0.90
CLASS_RECALL = 0.75
CLASS_MAP50 = 0.80
CLASS_MAP50_95 = 0.58
TRAIN_BOX_LOSS = 0.42
VAL_BOX_LOSS = 0.39
LR_PG0 = 0.001
ADJUSTED_MAP50 = 0.88
WEIGHT_DECAY = 0.0005


class _FakeDetMetrics:
    """Minimal stand-in matching _DetectionMetrics."""

    def __init__(
        self,
        results_dict: dict[str, Any] | None = None,
        ap_class_index: list[int] | None = None,
        names: dict[int, str] | None = None,
        per_class: list[tuple[Any, Any, Any, Any]] | None = None,
    ) -> None:
        self._results_dict: dict[str, Any] = (
            {
                "metrics/precision(B)": PRECISION,
                "metrics/recall(B)": RECALL,
                "metrics/mAP50(B)": MAP50,
                "metrics/mAP50-95(B)": MAP50_95,
                "fitness": FITNESS,
            }
            if results_dict is None
            else results_dict
        )
        self._ap_class_index = [0, 1] if ap_class_index is None else ap_class_index
        self.names = {0: "pallet", 1: "forklift"} if names is None else names
        self._per_class = (
            [
                (CLASS_PRECISION, CLASS_RECALL, CLASS_MAP50, CLASS_MAP50_95),
                (CLASS_PRECISION, CLASS_RECALL, CLASS_MAP50, CLASS_MAP50_95),
            ]
            if per_class is None
            else per_class
        )

    @property
    def results_dict(self) -> dict[str, Any]:
        return self._results_dict

    @property
    def ap_class_index(self) -> list[int]:
        return self._ap_class_index

    def class_result(self, i: int) -> tuple[Any, Any, Any, Any]:
        return self._per_class[i]


class _FakeValidator:
    """Minimal stand-in for Ultralytics DetectionValidator."""

    def __init__(self, metrics: Any) -> None:
        self.metrics = metrics


class _FakeSettings:
    """Minimal stand-in for ultralytics.settings."""

    def __init__(self) -> None:
        """Initialises settings with mlflow as true by default."""
        self.settings: dict[str, Any] = {"mlflow": True}

    def update(self, values: dict[str, Any]) -> None:
        self.settings.update(values)


@dataclass
class _FakeUltralyticsTrainer:
    """Minimal stand-in for Ultralytics BaseTrainer."""

    best: Path
    save_dir: Path
    epoch: int = EPOCH_INDEX
    tloss: Any = (TRAIN_BOX_LOSS,)
    lr: dict[str, float] = field(default_factory=lambda: {"lr/pg0": LR_PG0})
    metrics: dict[str, float] = field(
        default_factory=lambda: {
            "val/box_loss": VAL_BOX_LOSS,
            "metrics/precision(B)": PRECISION,
            "metrics/recall(B)": RECALL,
            "metrics/mAP50(B)": ADJUSTED_MAP50,
            "metrics/mAP50-95(B)": MAP50_95,
            "fitness": FITNESS,
        }
    )
    validator: Any = None
    args: Any = field(default_factory=lambda: types.SimpleNamespace(model="yolo26s.pt", mode="train"))

    def label_loss_items(self, loss: Any, prefix: str = "train") -> dict[str, float]:
        return {f"{prefix}/box_loss": float(loss[0])}


@dataclass
class _FakeYoloModel:
    """Minimal stand-in for ultralytics.YOLO."""

    best_path: Path
    save_dir: Path
    write_best: bool = True
    metrics: Any = field(default_factory=_FakeDetMetrics)
    trainer_override: Any = ...
    trainer_args: Any = ...
    args_after_setup: dict[str, Any] = field(default_factory=dict)
    epoch_trainer: Any = None
    train_error: Exception | None = None
    post_setup_error: BaseException | None = None
    add_callback_error: Exception | None = None
    callbacks: dict[str, list[Callable[[Any], None]]] = field(default_factory=dict)
    train_calls: list[dict[str, Any]] = field(default_factory=list)
    observed_data_config: dict[str, Any] | None = None
    observed_data_path: Path | None = None
    trainer: Any = None

    def add_callback(self, event: str, func: Callable[[Any], None]) -> None:
        if self.add_callback_error is not None:
            raise self.add_callback_error
        self.callbacks.setdefault(event, []).append(func)

    def train(self, **kwargs: Any) -> Any:
        self.train_calls.append(kwargs)
        data_path = Path(kwargs["data"])
        self.observed_data_path = data_path
        self.observed_data_config = yaml.safe_load(data_path.read_text(encoding="utf-8"))

        if self.train_error is not None:
            raise self.train_error

        if self.trainer_override is ...:
            default_args = {"model": "yolo26s.pt", **kwargs, "mode": "train", "save_dir": str(self.save_dir)}
            resolved_args = types.SimpleNamespace(**default_args) if self.trainer_args is ... else self.trainer_args
            self.trainer = _FakeUltralyticsTrainer(
                best=self.best_path,
                save_dir=self.save_dir,
                validator=_FakeValidator(_FakeDetMetrics()),
                args=resolved_args,
            )
        else:
            self.trainer = self.trainer_override

        if self.trainer is not None:
            for callback in self.callbacks.get("on_pretrain_routine_end", []):
                callback(self.trainer)

        if self.post_setup_error is not None:
            raise self.post_setup_error

        # Ultralytics changes some arguments during training, such as the batch after an out-of-memory error
        if self.trainer is not None and self.args_after_setup:
            vars(self.trainer.args).update(self.args_after_setup)

        if self.write_best:
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            self.best_path.write_bytes(CHECKPOINT_BYTES)

        hook_trainer = self.trainer if self.epoch_trainer is None else self.epoch_trainer
        for callback in self.callbacks.get("on_fit_epoch_end", []):
            callback(hook_trainer)

        return self.metrics


@pytest.fixture
def yolo_dataset_dir() -> Path:
    """Writes a valid processed YOLO dataset.yaml inside the isolated processed dir."""
    dataset_dir = paths.PROCESSED_DATA_DIR / "loco"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": "loco",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pallet", 1: "forklift"},
    }
    (dataset_dir / "dataset.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return dataset_dir


def make_config(**overrides: Any) -> TrainConfigModel:
    """Returns a valid TrainConfigModel with optional overrides."""
    payload: dict[str, Any] = {
        "architecture": "yolo",
        "weights": "yolo26s.pt",
        "experiment_name": "loco_yolo26s",
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "max_det": MAX_DET,
        "freeze": FREEZE,
    }
    payload.update(overrides)
    return TrainConfigModel.model_validate(payload)


def make_fake_model(tmp_path: Path, **kwargs: Any) -> _FakeYoloModel:
    """Creates a _FakeYoloModel writing best.pt under a temporary run folder."""
    save_dir = tmp_path / "runs" / "train"
    best_path = save_dir / "weights" / "best.pt"
    return _FakeYoloModel(best_path=best_path, save_dir=save_dir, **kwargs)


class _FakeUltralyticsModule(types.ModuleType):
    """A stand in for the ultralytics module"""

    def __init__(
            self,
            model: _FakeYoloModel,
            settings: _FakeSettings | None = None,
            load_error: Exception | None = None,
        ) -> None:
        super().__init__("ultralytics")

        if settings is None:
            self.settings = _FakeSettings()
        else:
            self.settings = settings

        self.loaded_weights: list[str] = []

        def _load_yolo(weights: str) -> _FakeYoloModel:
            if load_error is not None:
                raise load_error

            self.loaded_weights.append(weights)
            return model

        self.YOLO: Callable[[str], _FakeYoloModel] = _load_yolo


def _install_fake_ultralytics(
        monkeypatch: pytest.MonkeyPatch,
        model: _FakeYoloModel,
        settings: _FakeSettings | None = None,
        load_error: Exception | None = None,
    ) -> _FakeUltralyticsModule:
    """Exposes a fake ultralytics module."""
    fake_module = _FakeUltralyticsModule(model=model, settings=settings, load_error=load_error)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)
    return fake_module


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #
def test_train_runs_backend_copies_checkpoint_and_returns_metrics(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path)

    ultralytics = _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)
    result = trainer.train()

    assert ultralytics.loaded_weights == ["yolo26s.pt"]
    assert "on_fit_epoch_end" not in fake_model.callbacks
    assert len(fake_model.train_calls) == 1

    call_kwargs = fake_model.train_calls[0]
    assert call_kwargs["project"] == str((paths.MODELS_DIR / "runs" / "loco_yolo26s").resolve())
    assert call_kwargs["epochs"] == EPOCHS
    assert call_kwargs["imgsz"] == IMGSZ
    assert call_kwargs["batch"] == BATCH
    assert call_kwargs["seed"] == SEED
    assert call_kwargs["max_det"] == MAX_DET
    assert call_kwargs["freeze"] == FREEZE
    assert "architecture" not in call_kwargs
    assert "weights" not in call_kwargs
    assert "experiment_name" not in call_kwargs
    assert "device" not in call_kwargs

    assert fake_model.observed_data_config is not None
    assert fake_model.observed_data_config["path"] == str(yolo_dataset_dir.resolve())
    assert fake_model.observed_data_path is not None
    assert not fake_model.observed_data_path.exists()

    expected_checkpoint = paths.MODELS_DIR / "loco_yolo26s" / "train" / "best.pt"
    assert result.checkpoint_path == expected_checkpoint
    assert expected_checkpoint.read_bytes() == CHECKPOINT_BYTES
    assert "fitness" not in result.metrics
    assert result.metrics == {
        "metrics/precision": PRECISION,
        "metrics/recall": RECALL,
        "metrics/mAP50": MAP50,
        "metrics/mAP50-95": MAP50_95,
        "metrics/precision_pallet": CLASS_PRECISION,
        "metrics/recall_pallet": CLASS_RECALL,
        "metrics/mAP50_pallet": CLASS_MAP50,
        "metrics/mAP50-95_pallet": CLASS_MAP50_95,
        "metrics/precision_forklift": CLASS_PRECISION,
        "metrics/recall_forklift": CLASS_RECALL,
        "metrics/mAP50_forklift": CLASS_MAP50,
        "metrics/mAP50-95_forklift": CLASS_MAP50_95,
    }


def test_resolved_config_returns_none_before_train(yolo_dataset_dir: Path) -> None:
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    assert trainer.resolved_config() is None


def test_resolved_config_returns_isolated_copy_of_backend_args(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_imgsz = 320
    trainer_args = types.SimpleNamespace(
        model="yolo26s.pt",
        mode="train",
        data="/tmp/secret/dataset.yaml",
        project="/tmp/secret/runs",
        save_dir=str(tmp_path / "runs" / "train"),
        imgsz=checkpoint_imgsz,
        epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        pretrained=True,
        classes=[0, 1],
    )
    fake_model = make_fake_model(tmp_path, trainer_args=trainer_args)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved == {
        "model": "yolo26s.pt",
        "mode": "train",
        "imgsz": checkpoint_imgsz,
        "epochs": EPOCHS,
        "weight_decay": WEIGHT_DECAY,
        "pretrained": True,
        "classes": [0, 1],
    }
    assert resolved is not None
    resolved["classes"].append(99)
    second = trainer.resolved_config()
    assert second is not None
    assert second["classes"] == [0, 1]


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        pytest.param(
            "https://example.com/weights/yolo26s.pt?signature=SYNTHETIC#frag",
            "https://example.com/weights/yolo26s.pt",
            id="signed-https",
        ),
        pytest.param(
            "https://user:secret@example.com:8443/weights/yolo26s.pt?token=abc",
            "https://example.com:8443/weights/yolo26s.pt",
            id="userinfo-https",
        ),
    ],
)
def test_resolved_config_strips_credentials_and_query_from_pretrained_urls(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    raw_url: str,
    expected_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(
        tmp_path,
        trainer_args=types.SimpleNamespace(model="yolo26s.pt", pretrained=raw_url, epochs=EPOCHS),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(
        make_config(pretrained=raw_url),
        yolo_dataset_dir,
    )

    trainer.train()

    assert trainer.resolved_config() == {"model": "yolo26s.pt", "pretrained": expected_url, "epochs": EPOCHS}


def test_resolved_config_uses_file_name_for_absolute_checkpoint_outside_repo(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside_ckpt = tmp_path / "weights" / "fixture.pt"

    fake_model = make_fake_model(
        tmp_path,
        trainer_args=types.SimpleNamespace(model=str(outside_ckpt), epochs=EPOCHS),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(
        make_config(weights=str(outside_ckpt)),
        yolo_dataset_dir,
    )

    trainer.train()

    assert trainer.resolved_config() == {"model": "fixture.pt", "epochs": EPOCHS}


def test_resolved_config_uses_relative_path_for_absolute_checkpoint_inside_repo(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    in_project_ckpt = paths.PROJECT_ROOT / "models" / "stage1" / "best.pt"

    fake_model = make_fake_model(
        tmp_path,
        trainer_args=types.SimpleNamespace(model=str(in_project_ckpt), epochs=EPOCHS),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(
        make_config(weights=str(in_project_ckpt)),
        yolo_dataset_dir,
    )

    trainer.train()

    assert trainer.resolved_config() == {"model": "models/stage1/best.pt", "epochs": EPOCHS}


def test_resolved_config_records_arguments_changed_during_training(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reduced_batch = BATCH // 2
    fake_model = make_fake_model(
        tmp_path,
        trainer_args=types.SimpleNamespace(model="yolo26s.pt", batch=BATCH, epochs=EPOCHS),
        args_after_setup={"batch": reduced_batch},
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    trainer.train()

    assert trainer.resolved_config() == {"model": "yolo26s.pt", "batch": reduced_batch, "epochs": EPOCHS}


def test_train_rejects_missing_backend_args_before_saving_checkpoint(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path, trainer_args=None)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="returned no resolved training arguments"):
        trainer.train()

    destination = paths.MODELS_DIR / "loco_yolo26s" / "train" / "best.pt"
    assert not destination.parent.exists()
    assert trainer.resolved_config() is None


def test_resolved_config_clears_previous_snapshot_when_train_fails_before_setup(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_model = make_fake_model(tmp_path / "run1")
    second_model = make_fake_model(tmp_path / "run2", train_error=OSError("cuda oom"))
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    _install_fake_ultralytics(monkeypatch=monkeypatch, model=first_model)
    trainer.train()
    assert trainer.resolved_config() is not None

    _install_fake_ultralytics(monkeypatch=monkeypatch, model=second_model)
    with pytest.raises(RuntimeError, match="YOLO training failed"):
        trainer.train()

    assert trainer.resolved_config() is None


@pytest.mark.parametrize(
    ("interruption", "expected_error"),
    [
        pytest.param(OSError("cuda oom"), RuntimeError, id="runtime-failure"),
        pytest.param(KeyboardInterrupt(), KeyboardInterrupt, id="keyboard-interrupt"),
    ],
)
def test_resolved_config_keeps_current_snapshot_when_train_fails_after_setup(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    interruption: BaseException,
    expected_error: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interrupted_imgsz = 320
    first_model = make_fake_model(
        tmp_path / "run1",
        trainer_args=types.SimpleNamespace(model="yolo26s.pt", imgsz=IMGSZ, epochs=EPOCHS),
    )
    second_model = make_fake_model(
        tmp_path / "run2",
        trainer_args=types.SimpleNamespace(model="yolo26s.pt", imgsz=interrupted_imgsz, epochs=EPOCHS),
        post_setup_error=interruption,
    )
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    _install_fake_ultralytics(monkeypatch=monkeypatch, model=first_model)
    trainer.train()
    first_resolved = trainer.resolved_config()
    assert first_resolved is not None
    assert first_resolved["imgsz"] == IMGSZ

    _install_fake_ultralytics(monkeypatch=monkeypatch, model=second_model)
    with pytest.raises(expected_error):
        trainer.train()

    interrupted_resolved = trainer.resolved_config()
    assert interrupted_resolved == {
        "model": "yolo26s.pt",
        "imgsz": interrupted_imgsz,
        "epochs": EPOCHS,
    }


# --------------------------------------------------------------------------- #
# Configuration and path validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "reserved_key",
    ["cfg", "data", "exist_ok", "model", "name", "project", "resume", "save_dir", "trainer"],
)
def test_train_rejects_reserved_train_arguments(yolo_dataset_dir: Path, reserved_key: str) -> None:
    cfg = make_config(**{reserved_key: "override"})
    trainer = YoloDetectionTrainer(cfg, yolo_dataset_dir)

    with pytest.raises(ValueError, match="controlled by the trainer"):
        trainer.train()


@pytest.mark.parametrize(
    "experiment_name",
    [
        pytest.param("..", id="parent-dir"),
        pytest.param("../escape", id="parent-escape"),
        pytest.param("/tmp/abs", id="absolute-path"),
        pytest.param(".", id="current-dir"),
        pytest.param("nested/../../escape", id="nested-escape"),
    ],
)
def test_train_rejects_unsafe_experiment_name(yolo_dataset_dir: Path, experiment_name: str) -> None:
    cfg = make_config(experiment_name=experiment_name)
    trainer = YoloDetectionTrainer(cfg, yolo_dataset_dir)

    with pytest.raises(PermissionError, match="Experiment name resolves outside"):
        trainer.train()


def test_train_missing_dataset_yaml_raises(tmp_path: Path) -> None:
    trainer = YoloDetectionTrainer(make_config(), tmp_path)

    with pytest.raises(FileNotFoundError, match="Processed dataset configuration missing"):
        trainer.train()


def test_train_malformed_dataset_yaml_raises(tmp_path: Path) -> None:
    (tmp_path / "dataset.yaml").write_text("path: [broken\n", encoding="utf-8")
    trainer = YoloDetectionTrainer(make_config(), tmp_path)

    with pytest.raises(ValueError, match="Could not load YOLO dataset config"):
        trainer.train()


def test_train_invalid_dataset_yaml_schema_raises(tmp_path: Path) -> None:
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({"path": "loco"}), encoding="utf-8")
    trainer = YoloDetectionTrainer(make_config(), tmp_path)

    with pytest.raises(ValueError, match="Invalid YOLO dataset config"):
        trainer.train()


def test_train_wraps_temp_config_write_failure(
    yolo_dataset_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_open = builtins.open

    def failing_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "x" in mode and str(file).endswith("dataset.yaml"):
            raise OSError("disk full")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to write resolved YOLO dataset config"):
        trainer.train()


def test_train_wraps_temp_config_dump_error(
    yolo_dataset_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_dump(*args: Any, **kwargs: Any) -> None:
        raise yaml.YAMLError("serialisation failed")

    monkeypatch.setattr(yaml, "safe_dump", failing_dump)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to write resolved YOLO dataset config") as exc_info:
        trainer.train()

    assert isinstance(exc_info.value.__cause__, yaml.YAMLError)


# --------------------------------------------------------------------------- #
# Backend loading and training failures
# --------------------------------------------------------------------------- #
def test_train_raises_when_ultralytics_missing(
    yolo_dataset_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="ultralytics is required"):
        trainer.train()


def test_train_disables_ultralytics_mlflow_and_runs(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path)
    ultralytics = _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    assert ultralytics.settings.settings == {"mlflow": True}

    result = YoloDetectionTrainer(make_config(), yolo_dataset_dir).train()

    assert ultralytics.settings.settings == {"mlflow": False}
    assert result.checkpoint_path.is_file()


def test_train_wraps_yolo_constructor_error(
    tmp_path: Path,
    yolo_dataset_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(
        monkeypatch=monkeypatch,
        model=fake_model,
        load_error=OSError("bad_weights"),
    )
    with pytest.raises(RuntimeError, match="Failed to load YOLO model"):
        YoloDetectionTrainer(make_config(), yolo_dataset_dir).train()


def test_train_wraps_callback_registration_error(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path, add_callback_error=ValueError("bad event"))
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to register training callback"):
        trainer.train()


def test_train_wraps_backend_train_error(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path, train_error=OSError("cuda oom"))
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="YOLO training failed"):
        trainer.train()


@pytest.mark.parametrize(
    ("trainer_override", "metrics_override"),
    [
        pytest.param(None, _FakeDetMetrics(), id="missing-trainer"),
        pytest.param(..., object(), id="non-metrics-return"),
    ],
)
def test_train_raises_on_missing_trainer_or_invalid_metrics(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trainer_override: Any,
    metrics_override: Any,
) -> None:
    fake_model = make_fake_model(tmp_path, trainer_override=trainer_override, metrics=metrics_override)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="returned no detection metrics"):
        trainer.train()


# --------------------------------------------------------------------------- #
# Checkpoint saving and failure modes
# --------------------------------------------------------------------------- #
def test_train_missing_best_checkpoint_raises(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path, write_best=False)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(FileNotFoundError, match="Training produced no best checkpoint"):
        trainer.train()


@pytest.mark.parametrize(
    "bad_trainer",
    [
        pytest.param(
            types.SimpleNamespace(args=types.SimpleNamespace(model="yolo26s.pt")),
            id="missing-attributes",
        ),
        pytest.param(
            types.SimpleNamespace(
                best=None,
                save_dir=Path("runs/train"),
                args=types.SimpleNamespace(model="yolo26s.pt"),
            ),
            id="none-best",
        ),
        pytest.param(
            types.SimpleNamespace(
                best=Path("best.pt"),
                save_dir=None,
                args=types.SimpleNamespace(model="yolo26s.pt"),
            ),
            id="none-save-dir",
        ),
    ],
)
def test_train_wraps_invalid_trainer_checkpoint_paths(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_trainer: Any,
) -> None:
    fake_model = make_fake_model(tmp_path, trainer_override=bad_trainer)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="invalid checkpoint or save path"):
        trainer.train()


def test_train_rejects_empty_save_dir_name(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    best_path = tmp_path / "best.pt"
    best_path.write_bytes(CHECKPOINT_BYTES)
    fake_model = _FakeYoloModel(
        best_path=best_path,
        save_dir=Path("/"),
        write_best=False,
        trainer_override=_FakeUltralyticsTrainer(best=best_path, save_dir=Path("/")),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(PermissionError, match="Invalid trainer save directory"):
        trainer.train()


def test_train_rejects_checkpoint_path_escaping_models_dir(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (paths.MODELS_DIR / "loco_yolo26s").symlink_to(outside_dir)

    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(PermissionError, match="Checkpoint path resolves outside"):
        trainer.train()

    assert not any(outside_dir.iterdir())


def test_train_existing_destination_checkpoint_raises_without_overwrite(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = paths.MODELS_DIR / "loco_yolo26s" / "train" / "best.pt"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(EXISTING_BYTES)

    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(FileExistsError, match="Checkpoint already exists"):
        trainer.train()

    assert existing.read_bytes() == EXISTING_BYTES


def test_train_cleans_up_partial_checkpoint_on_copy_error(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_copy2(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        Path(dst).write_bytes(b"partial")
        raise OSError("disk full during copy")

    monkeypatch.setattr(shutil, "copy2", failing_copy2)
    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to save best checkpoint"):
        trainer.train()

    destination = paths.MODELS_DIR / "loco_yolo26s" / "train" / "best.pt"
    assert not destination.exists()


# --------------------------------------------------------------------------- #
# Epoch callback and metrics extraction
# --------------------------------------------------------------------------- #
def test_train_invokes_epoch_callback_with_losses_lr_and_per_class_metrics(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    recorded: list[tuple[int, dict[str, float]]] = []

    def on_epoch_end(epoch: int, metrics: dict[str, float]) -> None:
        recorded.append((epoch, metrics))

    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)
    trainer.train(on_epoch_end=on_epoch_end)

    assert len(recorded) == 1
    epoch, epoch_metrics = recorded[0]
    assert epoch == EPOCH_INDEX
    assert "fitness" not in epoch_metrics
    assert epoch_metrics["train/box_loss"] == TRAIN_BOX_LOSS
    assert epoch_metrics["lr/pg0"] == LR_PG0
    assert epoch_metrics["val/box_loss"] == VAL_BOX_LOSS
    # Preserves trainer.metrics aggregate value without overwrite from validator.metrics
    assert epoch_metrics["metrics/mAP50"] == ADJUSTED_MAP50
    assert epoch_metrics["metrics/mAP50_forklift"] == CLASS_MAP50
    assert epoch_metrics["metrics/mAP50-95_pallet"] == CLASS_MAP50_95


def test_train_epoch_callback_handles_sparse_trainer_attributes(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sparse_trainer = _FakeUltralyticsTrainer(
        best=tmp_path / "runs" / "train" / "weights" / "best.pt",
        save_dir=tmp_path / "runs" / "train",
        tloss=None,
        lr={},
        metrics={},
        validator=None,
    )
    fake_model = make_fake_model(tmp_path, epoch_trainer=sparse_trainer)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)
    recorded: list[tuple[int, dict[str, float]]] = []

    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)
    trainer.train(on_epoch_end=lambda epoch, metrics: recorded.append((epoch, metrics)))

    assert recorded == [(EPOCH_INDEX, {})]


def test_train_logs_warning_and_continues_when_epoch_callback_fails(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_model = make_fake_model(tmp_path)
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    def failing_callback(epoch: int, metrics: dict[str, float]) -> None:
        raise RuntimeError("mlflow temporarily unreachable")

    caplog.set_level(logging.WARNING)
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)
    result = trainer.train(on_epoch_end=failing_callback)

    assert result.checkpoint_path.is_file()
    assert "Epoch callback failed" in caplog.text


def test_train_handles_empty_ap_class_index(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(tmp_path, metrics=_FakeDetMetrics(ap_class_index=[], per_class=[]))
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    result = YoloDetectionTrainer(make_config(), yolo_dataset_dir).train()

    assert result.metrics == {
        "metrics/precision": PRECISION,
        "metrics/recall": RECALL,
        "metrics/mAP50": MAP50,
        "metrics/mAP50-95": MAP50_95,
    }


def test_train_wraps_malformed_aggregate_metrics(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(
        tmp_path,
        metrics=_FakeDetMetrics(results_dict={"metrics/mAP50(B)": "not-a-float"}),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    with pytest.raises(RuntimeError, match="Failed to extract detection metrics"):
        YoloDetectionTrainer(make_config(), yolo_dataset_dir).train()


def test_train_wraps_missing_per_class_name(
    yolo_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = make_fake_model(
        tmp_path,
        metrics=_FakeDetMetrics(ap_class_index=[99], names={0: "pallet"}),
    )
    _install_fake_ultralytics(monkeypatch=monkeypatch, model=fake_model)

    with pytest.raises(RuntimeError, match="Failed to extract per-class detection metrics"):
        YoloDetectionTrainer(make_config(), yolo_dataset_dir).train()
