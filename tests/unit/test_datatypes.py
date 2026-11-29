from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import pytest
from pydantic import ValidationError

from src.datatypes import YoloDatasetDocument

Mutate: TypeAlias = Callable[[dict[str, Any]], Any]


def valid_yolo_dataset() -> dict[str, Any]:
    """Returns a minimal valid YOLO dataset.yaml payload."""
    return {
        "path": "loco",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "small_load_carrier", 1: "forklift"},
    }


def test_yolo_dataset_document_accepts_minimal_config() -> None:
    doc = YoloDatasetDocument.model_validate(valid_yolo_dataset())

    assert doc.path == Path("loco")
    assert doc.train == "images/train"
    assert doc.val == "images/val"
    assert doc.test is None
    assert doc.names == {0: "small_load_carrier", 1: "forklift"}


def test_yolo_dataset_document_accepts_test_split() -> None:
    payload = valid_yolo_dataset()
    payload["test"] = "images/test"

    doc = YoloDatasetDocument.model_validate(payload)

    assert doc.test == "images/test"


def test_yolo_dataset_document_rejects_extra_keys() -> None:
    payload = valid_yolo_dataset()
    payload["unexpected"] = "value"

    with pytest.raises(ValidationError):
        YoloDatasetDocument.model_validate(payload)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.pop("path"), id="missing-path"),
        pytest.param(lambda d: d.pop("train"), id="missing-train"),
        pytest.param(lambda d: d.pop("val"), id="missing-val"),
        pytest.param(lambda d: d.pop("names"), id="missing-names"),
        pytest.param(lambda d: d.update(train=""), id="empty-train"),
        pytest.param(lambda d: d.update(val=""), id="empty-val"),
        pytest.param(lambda d: d.update(test=""), id="empty-test"),
        pytest.param(lambda d: d.update(names={}), id="empty-names"),
        pytest.param(lambda d: d.update(names={"bad": "forklift"}), id="non-int-class-key"),
    ],
)
def test_yolo_dataset_document_rejects_invalid_fields(mutate: Mutate) -> None:
    payload = valid_yolo_dataset()
    mutate(payload)

    with pytest.raises(ValidationError):
        YoloDatasetDocument.model_validate(payload)
