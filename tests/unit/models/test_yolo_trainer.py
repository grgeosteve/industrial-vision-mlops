"""Unit tests for YoloDetectionTrainer."""

import builtins
import importlib
import logging
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from src import paths
from src.models.base_trainer import TrainConfigModel
from src.models.yolo_trainer import YoloDetectionTrainer

EXPERIMENT_NAME = "loco_yolo26n"
EXISTING_BYTES = b"existing-checkpoint"
EPOCHS = 2
IMGSZ = 64
CHECKPOINT_IMGSZ = 96
BATCH = 1
SEED = 13
MAX_DET = 500
YOLO26N_FREEZE = 10
IMAGE_SIZE = 64
GREY_PIXEL = (128, 128, 128)
EXCLUDED_KEYS = {"architecture", "weights", "experiment_name", "data", "project", "save_dir"}


pytestmark = pytest.mark.usefixtures("isolated_ultralytics")


@pytest.fixture(scope="session")
def tiny_model_yaml(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Writes a minimal 4-layer YOLO detection YAML for fast CPU unit tests."""
    spec = {
        "nc": 2,
        "backbone": [[-1, 1, "Conv", [8, 3, 2]], [-1, 1, "Conv", [8, 3, 2]], [-1, 1, "Conv", [8, 3, 2]]],
        "head": [[[-1], 1, "Detect", ["nc"]]],
    }
    model_path = tmp_path_factory.mktemp("tiny_model") / "tiny.yaml"
    model_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return model_path


@pytest.fixture(scope="session")
def tiny_checkpoint(
    tmp_path_factory: pytest.TempPathFactory,
    tiny_model_yaml: Path,
    isolated_ultralytics: Path,
) -> Path:
    """Saves a tiny YOLO .pt checkpoint with train_args once per test session."""
    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")
    ckpt_path = tmp_path_factory.mktemp("tiny_ckpt") / "fixture.pt"
    base_model = ultralytics.YOLO(str(tiny_model_yaml))
    torch.save({"model": base_model.model, "train_args": {"imgsz": CHECKPOINT_IMGSZ}}, ckpt_path)
    return ckpt_path


@pytest.fixture
def yolo_dataset_dir() -> Path:
    """Writes a minimal two-split YOLO dataset with images, labels, and dataset.yaml."""
    dataset_dir = paths.PROCESSED_DATA_DIR / "loco"
    for split in ("train", "val"):
        image_path = dataset_dir / "images" / split / "sample.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), GREY_PIXEL).save(image_path)

        label_path = dataset_dir / "labels" / split / "sample.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n", encoding="utf-8")

    payload = {
        "path": "loco",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pallet", 1: "forklift"},
    }
    (dataset_dir / "dataset.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return dataset_dir


def make_config(weights: str | Path = "yolo26n.yaml", **overrides: Any) -> TrainConfigModel:
    """Returns a valid CPU-ready TrainConfigModel with optional overrides."""
    payload: dict[str, Any] = {
        "architecture": "yolo",
        "weights": str(weights),
        "experiment_name": EXPERIMENT_NAME,
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "max_det": MAX_DET,
        "device": "cpu",
        "workers": 0,
        "plots": False,
        "verbose": False,
    }
    payload.update(overrides)
    return TrainConfigModel.model_validate(payload)


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #
def test_train_runs_backend_copies_checkpoint_and_returns_metrics(
    yolo_dataset_dir: Path,
) -> None:
    trainer = YoloDetectionTrainer(make_config(freeze=YOLO26N_FREEZE), yolo_dataset_dir)
    result = trainer.train()

    expected_checkpoint = paths.MODELS_DIR / EXPERIMENT_NAME / "train" / "best.pt"
    assert result.checkpoint_path == expected_checkpoint
    assert result.checkpoint_path.is_file()
    assert "fitness" not in result.metrics
    assert result.metrics.keys() == {
        "metrics/precision",
        "metrics/recall",
        "metrics/mAP50",
        "metrics/mAP50-95",
        "metrics/precision_pallet",
        "metrics/recall_pallet",
        "metrics/mAP50_pallet",
        "metrics/mAP50-95_pallet",
        "metrics/precision_forklift",
        "metrics/recall_forklift",
        "metrics/mAP50_forklift",
        "metrics/mAP50-95_forklift",
    }
    assert all(isinstance(v, float) and math.isfinite(v) for v in result.metrics.values())

    resolved = trainer.resolved_config()
    assert resolved is not None
    expected_args = {
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "max_det": MAX_DET,
        "freeze": YOLO26N_FREEZE,
    }
    assert {key: resolved[key] for key in expected_args} == expected_args
    assert EXCLUDED_KEYS.isdisjoint(resolved)
    assert not any(isinstance(v, str) and Path(v).is_absolute() for v in resolved.values())


def test_resolved_config_returns_none_before_train(yolo_dataset_dir: Path) -> None:
    trainer = YoloDetectionTrainer(make_config(), yolo_dataset_dir)

    assert trainer.resolved_config() is None


def test_resolved_config_returns_isolated_copy_of_backend_args(
    yolo_dataset_dir: Path,
    tiny_checkpoint: Path,
) -> None:
    trainer = YoloDetectionTrainer(
        make_config(tiny_checkpoint, imgsz=None, classes=[0, 1]),
        yolo_dataset_dir,
    )

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved is not None
    assert resolved["imgsz"] == CHECKPOINT_IMGSZ
    assert resolved["classes"] == [0, 1]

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
def test_resolved_config_strips_credentials_and_query_from_urls(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    raw_url: str,
    expected_url: str,
) -> None:
    trainer = YoloDetectionTrainer(
        make_config(tiny_model_yaml, source=raw_url),
        yolo_dataset_dir,
    )

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved is not None
    assert resolved["source"] == expected_url


def test_resolved_config_uses_file_name_for_absolute_checkpoint_outside_repo(
    yolo_dataset_dir: Path,
    tiny_checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", fake_repo)

    outside_ckpt = tmp_path / "outside" / "fixture.pt"
    outside_ckpt.parent.mkdir()
    shutil.copy2(tiny_checkpoint, outside_ckpt)

    trainer = YoloDetectionTrainer(make_config(outside_ckpt), yolo_dataset_dir)

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved is not None
    assert resolved["model"] == "fixture.pt"


def test_resolved_config_uses_relative_path_for_absolute_checkpoint_inside_repo(
    yolo_dataset_dir: Path,
    tiny_checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = tmp_path / "repo"
    in_project_ckpt = fake_repo / "models" / "stage1" / "best.pt"
    in_project_ckpt.parent.mkdir(parents=True)
    shutil.copy2(tiny_checkpoint, in_project_ckpt)
    monkeypatch.setattr(paths, "PROJECT_ROOT", fake_repo)

    trainer = YoloDetectionTrainer(make_config(in_project_ckpt), yolo_dataset_dir)

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved is not None
    assert resolved["model"] == "models/stage1/best.pt"


def test_resolved_config_records_arguments_changed_during_training(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updated_batch = BATCH + 1
    detect_module = importlib.import_module("ultralytics.models.yolo.detect")
    real_preprocess_batch = detect_module.DetectionTrainer.preprocess_batch

    def mutate_batch(self: Any, batch: Any) -> Any:
        self.args.batch = updated_batch
        return real_preprocess_batch(self, batch)

    monkeypatch.setattr(detect_module.DetectionTrainer, "preprocess_batch", mutate_batch)
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    trainer.train()
    resolved = trainer.resolved_config()

    assert resolved is not None
    assert resolved["batch"] == updated_batch


def test_resolved_config_clears_previous_snapshot_when_train_fails_before_setup(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)
    trainer.train()
    assert trainer.resolved_config() is not None

    ultralytics = importlib.import_module("ultralytics")

    def failing_train(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise OSError("cuda oom")

    monkeypatch.setattr(ultralytics.YOLO, "train", failing_train)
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
    tiny_model_yaml: Path,
    interruption: BaseException,
    expected_error: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)
    trainer.train()
    first_resolved = trainer.resolved_config()
    assert first_resolved is not None
    assert first_resolved["imgsz"] == IMGSZ

    detect_module = importlib.import_module("ultralytics.models.yolo.detect")

    def interrupt_batch(self: Any, batch: Any) -> Any:
        raise interruption

    monkeypatch.setattr(detect_module.DetectionTrainer, "preprocess_batch", interrupt_batch)
    trainer.config = make_config(tiny_model_yaml, imgsz=CHECKPOINT_IMGSZ)

    with pytest.raises(expected_error):
        trainer.train()

    interrupted_resolved = trainer.resolved_config()
    assert interrupted_resolved is not None
    assert interrupted_resolved["imgsz"] == CHECKPOINT_IMGSZ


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
    tiny_model_yaml: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="ultralytics is required"):
        trainer.train()


def test_train_disables_ultralytics_mlflow_and_runs(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
) -> None:
    ultralytics = importlib.import_module("ultralytics")
    ultralytics.settings.update({"mlflow": True})

    result = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir).train()

    assert not ultralytics.settings["mlflow"]
    assert result.checkpoint_path.is_file()


def test_train_wraps_yolo_constructor_error(
    tmp_path: Path,
    yolo_dataset_dir: Path,
) -> None:
    corrupt_weights = tmp_path / "corrupt.pt"
    corrupt_weights.write_bytes(b"not-a-valid-checkpoint")

    with pytest.raises(RuntimeError, match="Failed to load YOLO model"):
        YoloDetectionTrainer(make_config(corrupt_weights), yolo_dataset_dir).train()


def test_train_wraps_callback_registration_error(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ultralytics = importlib.import_module("ultralytics")

    def failing_add_callback(self: Any, event: str, func: Any) -> None:
        raise ValueError("bad event")

    monkeypatch.setattr(ultralytics.YOLO, "add_callback", failing_add_callback)
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to register training callback"):
        trainer.train()


# --------------------------------------------------------------------------- #
# Checkpoint saving and failure modes
# --------------------------------------------------------------------------- #
def test_train_rejects_checkpoint_symlink_escaping_models_dir(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    tmp_path: Path,
) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (paths.MODELS_DIR / EXPERIMENT_NAME).symlink_to(outside_dir)

    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    with pytest.raises(PermissionError, match="Checkpoint path resolves outside"):
        trainer.train()

    assert not any(outside_dir.iterdir())


def test_train_existing_destination_checkpoint_raises_without_overwrite(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
) -> None:
    existing = paths.MODELS_DIR / EXPERIMENT_NAME / "train" / "best.pt"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(EXISTING_BYTES)

    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    with pytest.raises(FileExistsError, match="Checkpoint already exists"):
        trainer.train()

    assert existing.read_bytes() == EXISTING_BYTES


def test_train_cleans_up_partial_checkpoint_on_copy_error(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written_paths: list[Path] = []

    def failing_copy2(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        target = Path(dst)
        target.write_bytes(b"partial")
        written_paths.append(target)
        raise OSError("disk full during copy")

    monkeypatch.setattr(shutil, "copy2", failing_copy2)
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)

    with pytest.raises(RuntimeError, match="Failed to save best checkpoint"):
        trainer.train()

    destination = paths.MODELS_DIR / EXPERIMENT_NAME / "train" / "best.pt"
    assert written_paths == [destination]
    assert not destination.exists()


# --------------------------------------------------------------------------- #
# Epoch callback and metrics extraction
# --------------------------------------------------------------------------- #
def test_train_invokes_epoch_callback_with_losses_lr_and_per_class_metrics(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
) -> None:
    recorded: list[tuple[int, dict[str, float]]] = []

    def on_epoch_end(epoch: int, metrics: dict[str, float]) -> None:
        recorded.append((epoch, metrics))

    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)
    trainer.train(on_epoch_end=on_epoch_end)

    epoch, epoch_metrics = recorded[0]
    assert epoch == 0
    assert "fitness" not in epoch_metrics

    expected_metrics = {
        "train/box_loss",
        "lr/pg0",
        "val/box_loss",
        "metrics/mAP50",
        "metrics/mAP50_forklift",
        "metrics/mAP50-95_pallet",
    }
    assert expected_metrics.issubset(epoch_metrics.keys())
    assert all(isinstance(v, float) and math.isfinite(v) for v in epoch_metrics.values())
    assert all("(B)" not in k for k in epoch_metrics.keys())


def test_train_invokes_epoch_callback_once_per_completed_epoch(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
) -> None:
    recorded_epochs: list[int] = []

    def on_epoch_end(epoch: int, metrics: dict[str, float]) -> None:
        recorded_epochs.append(epoch)

    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)
    trainer.train(on_epoch_end=on_epoch_end)

    assert recorded_epochs == list(range(EPOCHS))


def test_train_logs_warning_and_continues_when_epoch_callback_fails(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failing_callback(epoch: int, metrics: dict[str, float]) -> None:
        raise RuntimeError("mlflow temporarily unreachable")

    caplog.set_level(logging.WARNING)
    trainer = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir)
    result = trainer.train(on_epoch_end=failing_callback)

    assert result.checkpoint_path.is_file()
    assert "Epoch callback failed" in caplog.text


def test_train_omits_per_class_metrics_on_unlabelled_val_split(
    yolo_dataset_dir: Path,
    tiny_model_yaml: Path,
) -> None:
    val_label_path = yolo_dataset_dir / "labels" / "val" / "sample.txt"
    val_label_path.write_text("", encoding="utf-8")
    result = YoloDetectionTrainer(make_config(tiny_model_yaml), yolo_dataset_dir).train()

    expected_metrics = {
        "metrics/precision",
        "metrics/recall",
        "metrics/mAP50",
        "metrics/mAP50-95",
    }
    assert expected_metrics == result.metrics.keys()
    assert all(v == 0 for v in result.metrics.values())
