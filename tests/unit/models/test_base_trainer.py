from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import pytest
from pydantic import ValidationError

from src.models.base_trainer import BaseModelTrainer, EpochCallback, TrainConfigModel, TrainingResult

Mutate: TypeAlias = Callable[[dict[str, Any]], Any]

EPOCHS = 30
IMGSZ = 640
BATCH = 16
SEED = 13
ZERO_SEED = 0
MAX_DET = 500
FREEZE = 10
GPU_INDEX = 0
MAP50 = 0.72


def valid_train_config() -> dict[str, Any]:
    """Returns a minimal valid training configuration payload."""
    return {
        "architecture": "yolo",
        "weights": "yolo26s.pt",
        "experiment_name": "loco_yolo26s",
    }


class _StubTrainer(BaseModelTrainer):
    """Minimal concrete trainer returning a fixed TrainingResult."""

    def train(self, on_epoch_end: EpochCallback | None = None) -> TrainingResult:
        return TrainingResult(
            checkpoint_path=self.dataset_dir / "best.pt",
            metrics={"metrics/mAP50": MAP50},
        )


# --------------------------------------------------------------------------- #
# TrainConfigModel
# --------------------------------------------------------------------------- #
def test_train_config_accepts_minimal_config() -> None:
    cfg = TrainConfigModel.model_validate(valid_train_config())

    assert cfg.architecture == "yolo"
    assert cfg.weights == "yolo26s.pt"
    assert cfg.experiment_name == "loco_yolo26s"
    assert cfg.epochs is None
    assert cfg.batch is None
    assert cfg.seed is None
    assert cfg.device is None


@pytest.mark.parametrize("device", [pytest.param(GPU_INDEX, id="int-device"), pytest.param("cpu", id="str-device")])
def test_train_config_accepts_full_config_and_extras(device: str | int) -> None:
    payload = {
        **valid_train_config(),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": ZERO_SEED,
        "device": device,
        "max_det": MAX_DET,
        "freeze": FREEZE,
        "optimizer": "AdamW",
    }

    cfg = TrainConfigModel.model_validate(payload)

    assert cfg.epochs == EPOCHS
    assert cfg.batch == BATCH
    assert cfg.seed == ZERO_SEED
    assert cfg.device == device
    dumped = cfg.model_dump()
    assert dumped["imgsz"] == IMGSZ
    assert dumped["max_det"] == MAX_DET
    assert dumped["freeze"] == FREEZE
    assert dumped["optimizer"] == "AdamW"


def test_train_config_strips_required_string_fields() -> None:
    cfg = TrainConfigModel(
        architecture="  yolo  ",
        weights="  yolo26s.pt  ",
        experiment_name="\tloco_yolo26s\n",
        seed=SEED,
    )

    assert cfg.architecture == "yolo"
    assert cfg.weights == "yolo26s.pt"
    assert cfg.experiment_name == "loco_yolo26s"


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.pop("architecture"), id="missing-architecture"),
        pytest.param(lambda d: d.update(architecture=""), id="empty-architecture"),
        pytest.param(lambda d: d.update(architecture="   "), id="whitespace-architecture"),
        pytest.param(lambda d: d.pop("weights"), id="missing-weights"),
        pytest.param(lambda d: d.update(weights=""), id="empty-weights"),
        pytest.param(lambda d: d.update(weights="   "), id="whitespace-weights"),
        pytest.param(lambda d: d.pop("experiment_name"), id="missing-experiment-name"),
        pytest.param(lambda d: d.update(experiment_name=""), id="empty-experiment-name"),
        pytest.param(lambda d: d.update(experiment_name="\t \n"), id="whitespace-experiment-name"),
        pytest.param(lambda d: d.update(epochs=0), id="zero-epochs"),
        pytest.param(lambda d: d.update(epochs=-1), id="negative-epochs"),
        pytest.param(lambda d: d.update(batch=0), id="zero-batch"),
        pytest.param(lambda d: d.update(seed=-1), id="negative-seed"),
    ],
)
def test_train_config_rejects_invalid_fields(mutate: Mutate) -> None:
    payload = valid_train_config()
    mutate(payload)

    with pytest.raises(ValidationError):
        TrainConfigModel.model_validate(payload)


# --------------------------------------------------------------------------- #
# TrainingResult and BaseModelTrainer
# --------------------------------------------------------------------------- #
def test_training_result_stores_checkpoint_and_metrics(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.pt"
    metrics = {"metrics/mAP50": MAP50}

    result = TrainingResult(checkpoint_path=checkpoint, metrics=metrics)

    assert result.checkpoint_path == checkpoint
    assert result.metrics == metrics


def test_base_model_trainer_cannot_be_instantiated_directly(tmp_path: Path) -> None:
    cfg = TrainConfigModel.model_validate(valid_train_config())

    with pytest.raises(TypeError):
        BaseModelTrainer(cfg, tmp_path)  # type: ignore[abstract]


def test_concrete_trainer_binds_inputs_and_returns_result(tmp_path: Path) -> None:
    cfg = TrainConfigModel.model_validate(valid_train_config())
    trainer = _StubTrainer(cfg, tmp_path)

    assert trainer.config is cfg
    assert trainer.dataset_dir == tmp_path

    result = trainer.train()
    assert result.checkpoint_path == tmp_path / "best.pt"
    assert result.metrics == {"metrics/mAP50": MAP50}


def test_base_trainer_resolved_config_excludes_unset_fields(tmp_path: Path) -> None:
    payload = {
        **valid_train_config(),
        "epochs": EPOCHS,
        "freeze": FREEZE,
    }
    trainer = _StubTrainer(TrainConfigModel.model_validate(payload), tmp_path)

    assert trainer.resolved_config() == {
        "architecture": "yolo",
        "weights": "yolo26s.pt",
        "experiment_name": "loco_yolo26s",
        "epochs": EPOCHS,
        "freeze": FREEZE,
    }
