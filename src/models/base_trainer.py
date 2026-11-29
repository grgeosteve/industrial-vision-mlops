"""Training configuration, result, and trainer contracts.

Concrete trainer classes must subclass BaseModelTrainer and implement the train method.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

EpochCallback: TypeAlias = Callable[[int, dict[str, float]], None]

class TrainConfigModel(BaseModel):
    """Validates the training configuration."""

    # Permits additional framework-specific training arguments, which the concrete trainer
    # forwards to the training backend. Unset training arguments fall back to the backend defaults.
    model_config = ConfigDict(extra="allow")

    weights: str = Field(min_length=1)
    experiment_name: str = Field(min_length=1)
    epochs: int | None = Field(default=None, gt=0)
    imgsz: int | None = Field(default=None, gt=0)
    batch: int | None = Field(default=None, gt=0)
    seed: int | None = Field(default=None, ge=0)
    device: str | int | None = None
    max_det: int | None = Field(default=None, gt=0)

    @field_validator("weights", "experiment_name")
    @classmethod
    def _strip_and_require_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Must not be blank or whitespace.")
        return stripped


@dataclass
class TrainingResult:
    """Stores the saved checkpoint path and its validation metrics."""

    checkpoint_path: Path
    metrics: dict[str, float]


class BaseModelTrainer(ABC):
    """Defines the contract for model trainers."""

    def __init__(self,
        config: TrainConfigModel,
        dataset_dir: Path) -> None:
        """Binds the trainer to its configuration and processed dataset.

        Args:
            config (TrainConfigModel): Validated training configuration.
            dataset_dir (Path): Directory containing dataset.yaml and the splits.
        """
        self.config = config
        self.dataset_dir = dataset_dir

    @abstractmethod
    def train(self, on_epoch_end: EpochCallback | None = None) -> TrainingResult:
        """Trains the model and returns its saved checkpoint and metrics.

        Args:
            on_epoch_end (EpochCallback | None): Optional callback invoked at the end of
                each epoch with the epoch index and that epoch's metric mapping.

        Returns:
            TrainingResult: Saved checkpoint path and validation metrics.
        """
        pass

