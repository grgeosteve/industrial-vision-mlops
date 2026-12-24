"""Shared fixtures for model training unit tests."""

import shutil
import sys
from collections.abc import Generator
from pathlib import Path

import matplotlib
import pytest


@pytest.fixture(scope="session")
def isolated_ultralytics(tmp_path_factory: pytest.TempPathFactory) -> Generator[Path]:
    """Redirects Ultralytics settings to a temp dir and keeps it offline."""
    config_dir = tmp_path_factory.mktemp("ultralytics_config")
    ultralytics_dir = config_dir / "Ultralytics"
    ultralytics_dir.mkdir()
    shutil.copy2(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
                 ultralytics_dir / "Arial.ttf")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("YOLO_CONFIG_DIR", str(config_dir))
        mp.setenv("YOLO_OFFLINE", "1")
        mp.setenv("YOLO_AUTOINSTALL", "0")

        assert "ultralytics" not in sys.modules

        yield ultralytics_dir
