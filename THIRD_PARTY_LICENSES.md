# Third-Party and Dataset Licences

Direct and directly imported dependencies and datasets currently used in this repository are licensed as follows:

| Component | Licence |
| --- | --- |
| Ultralytics | AGPL-3.0 (commercial licence available separately) |
| `aiobotocore`, `boto3`, `botocore`, DVC, `dvc-s3`, `faster-coco-eval`, `marimo`, MLflow, ONNX, `requests`, `responses`, `types-PyYAML`, `types-requests` | Apache-2.0 |
| PyTorch | BSD-3-Clause (modified) |
| NumPy, `s3fs`, `torchvision` | BSD-3-Clause |
| `mypy`, `onnxruntime`, `onnxruntime-gpu`, Pydantic, `pytest`, `pytest-cov`, PyYAML, `ruff`, `setuptools` | MIT |
| `tqdm` | MPL-2.0 and MIT |
| `opencv-python-headless` | MIT wrapper / Apache-2.0 OpenCV (PyPI wheels bundle LGPL-2.1+ FFmpeg) |
| Matplotlib | PSF-based |
| Pillow | MIT-CMU (HPND) |
| TUM LOCO dataset | CC0-1.0 (Public Domain) |

Ultralytics states that its AGPL-3.0 terms also apply to trained YOLO weights and exported models unless covered by a separate commercial licence. GPU builds (`cu126` PyTorch training and `cuda` `onnxruntime-gpu` inference) additionally use NVIDIA CUDA and cuDNN libraries governed by NVIDIA's licence terms.
