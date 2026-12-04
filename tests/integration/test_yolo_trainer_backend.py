"""Real Ultralytics backend integration tests for YoloDetectionTrainer."""

import argparse
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from src import paths
from src.models.base_trainer import TrainConfigModel
from src.models.yolo_trainer import YoloDetectionTrainer

CHECKPOINT_IMGSZ = 320
IMAGE_SIZE = 64
GREY_PIXEL = (128, 128, 128)


def _create_tiny_yolo_dataset(dataset_dir: Path) -> Path:
    """Creates a minimal offline two-split YOLO dataset on disk."""
    for split in ("train", "val"):
        image_path = dataset_dir / "images" / split / "sample.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), GREY_PIXEL).save(image_path)
        label_path = dataset_dir / "labels" / split / "sample.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    payload = {
        "path": dataset_dir.name,
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pallet"},
    }
    (dataset_dir / "dataset.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return dataset_dir


def _run_backend_check(
    fake_repo: Path,
    dataset_dir: Path,
    outside_cwd: Path,
    output_file: Path,
    *,
    interrupt_first_batch: bool,
) -> None:
    """Executes real Ultralytics training inside an isolated child process."""
    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")

    paths.PROJECT_ROOT = fake_repo
    paths.MODELS_DIR = fake_repo / "models"

    ckpt_path = outside_cwd / "weights" / "fixture.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    base_model = ultralytics.YOLO("yolo26n.yaml")
    torch.save(
        {
            "model": base_model.model,
            "train_args": {"imgsz": CHECKPOINT_IMGSZ},
        },
        ckpt_path,
    )

    cfg = TrainConfigModel.model_validate(
        {
            "architecture": "yolo",
            "weights": "weights/fixture.pt",
            "experiment_name": "real_backend_check",
            "epochs": 1,
            "batch": 1,
            "device": "cpu",
            "workers": 0,
            "plots": False,
            "val": True,
        }
    )
    trainer = YoloDetectionTrainer(cfg, dataset_dir)
    if trainer.resolved_config() is not None:
        raise AssertionError("Expected resolved_config() to be None before train().")

    if interrupt_first_batch:
        detect_module = importlib.import_module("ultralytics.models.yolo.detect")

        def _interrupt_batch(self: Any, batch: Any) -> Any:
            raise RuntimeError("interrupted at first batch")

        detect_module.DetectionTrainer.preprocess_batch = _interrupt_batch
        try:
            trainer.train()
        except RuntimeError as exc:
            if "interrupted at first batch" not in str(exc):
                raise
        else:
            raise AssertionError("Expected train() to fail on first-batch interruption.")
    else:
        result = trainer.train()
        if not result.checkpoint_path.is_file():
            raise AssertionError(f"Missing saved checkpoint: {result.checkpoint_path}")

    resolved = trainer.resolved_config()
    if resolved is None:
        raise AssertionError("Expected resolved_config() to be populated.")
    output_file.write_text(yaml.safe_dump(resolved, sort_keys=True), encoding="utf-8")


def _run_isolated_subprocess(
    tmp_path: Path,
    *,
    interrupt_first_batch: bool,
) -> tuple[str, dict[str, Any], Path]:
    """Runs _run_backend_check in a child process with an isolated YOLO_CONFIG_DIR."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("ultralytics") is None:
        pytest.skip("torch and ultralytics are required for real-backend integration tests.")

    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    dataset_dir = _create_tiny_yolo_dataset(tmp_path / "dataset")
    outside_cwd = tmp_path / "outside"
    outside_cwd.mkdir()
    yolo_config_dir = tmp_path / "yolo_config"
    yolo_config_dir.mkdir()
    output_file = tmp_path / "resolved_config.yaml"

    env = os.environ.copy()
    env["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{paths.PROJECT_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(paths.PROJECT_ROOT)
    )

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--fake-repo",
        str(fake_repo),
        "--dataset-dir",
        str(dataset_dir),
        "--outside-cwd",
        str(outside_cwd),
        "--output-file",
        str(output_file),
    ]
    if interrupt_first_batch:
        command.append("--interrupt-first-batch")

    completed = subprocess.run(
        command,
        cwd=outside_cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"

    dumped = output_file.read_text(encoding="utf-8")
    resolved = yaml.safe_load(dumped)
    assert isinstance(resolved, dict)
    return dumped, resolved, yolo_config_dir


@pytest.mark.parametrize(
    "interrupt_first_batch",
    [
        pytest.param(False, id="completed-run"),
        pytest.param(True, id="first-batch-failure"),
    ],
)
def test_yolo_trainer_resolved_config_captures_real_training_arguments(
    tmp_path: Path,
    interrupt_first_batch: bool,
) -> None:
    """Verifies resolved_config() records sanitised real Ultralytics arguments after a completed or failed run."""
    dumped, resolved, yolo_config_dir = _run_isolated_subprocess(
        tmp_path,
        interrupt_first_batch=interrupt_first_batch,
    )

    assert resolved["imgsz"] == CHECKPOINT_IMGSZ
    assert resolved["model"] == "weights/fixture.pt"
    assert "data" not in resolved
    assert "project" not in resolved
    assert "save_dir" not in resolved
    assert str(tmp_path) not in dumped
    assert list(yolo_config_dir.rglob("settings.json"))


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated real-backend YOLO trainer check.")
    parser.add_argument("--fake-repo", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--outside-cwd", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--interrupt-first-batch", action="store_true")
    args = parser.parse_args()
    _run_backend_check(
        args.fake_repo,
        args.dataset_dir,
        args.outside_cwd,
        args.output_file,
        interrupt_first_batch=args.interrupt_first_batch,
    )


if __name__ == "__main__":
    _main()
