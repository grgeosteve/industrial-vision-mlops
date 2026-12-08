# Third-Party and Dataset Licences

Direct and directly imported dependencies and datasets currently used in this repository are licensed as follows:

| Component | Licence |
| --- | --- |
| Ultralytics | AGPL-3.0 (commercial licence available separately) |
| DVC, `dvc-s3`, MLflow, ONNX, `boto3`, `botocore`, `aiobotocore`, `requests`, `responses`, `marimo`, `types-requests`, `types-PyYAML` | Apache-2.0 |
| PyTorch | BSD-3-Clause (modified) |
| `torchvision`, `s3fs`, NumPy | BSD-3-Clause |
| Pydantic, PyYAML, `setuptools`, `pytest`, `pytest-cov`, `mypy`, `ruff` | MIT |
| `tqdm` | MPL-2.0 and MIT |
| `opencv-python` | MIT wrapper / Apache-2.0 OpenCV (PyPI wheels bundle LGPL-2.1+ FFmpeg) |
| Matplotlib | PSF-based |
| Pillow | MIT-CMU (HPND) |
| TUM LOCO dataset | CC0-1.0 (Public Domain) |

Ultralytics states that its AGPL-3.0 terms also apply to trained YOLO weights and exported models unless covered by a separate commercial licence. GPU training builds of PyTorch (`cu126`) additionally pull NVIDIA CUDA libraries governed by NVIDIA's licence terms.
