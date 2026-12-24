# industrial-vision-mlops

[![CI Gates](https://github.com/grgeosteve/industrial-vision-mlops/actions/workflows/gates.yml/badge.svg)](https://github.com/grgeosteve/industrial-vision-mlops/actions/workflows/gates.yml)
[![Licence](https://img.shields.io/badge/licence-AGPL--3.0-blue.svg)](LICENSE)

Reproducible MLOps pipeline for warehouse object detection on the [TUM LOCO](https://github.com/tum-fml/loco) dataset, covering versioned COCO-to-YOLO data processing, exploratory analysis, and containerised [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 training with MLflow lineage tracking. Built for centralised GPU training and containerised inference instead of edge deployment or multi-GPU DDP training.

> **Status:** Active development. Data ingestion, pre-flight validation, YOLO conversion, EDA, MLflow-tracked training, and Dockerised GPU training with a two-stage LOCO baseline are implemented. ONNX export, evaluation, and serving are planned.

## Quick Start

**Prerequisites:** Linux (`x86_64`), `git`, [uv](https://docs.astral.sh/uv/) (manages Python 3.13 from [.python-version](.python-version), `requires-python = ">=3.13"`), and an optional NVIDIA CUDA 12.6 GPU for GPU training.

```bash
git clone https://github.com/grgeosteve/industrial-vision-mlops.git
cd industrial-vision-mlops
uv python install
```

Sync **one** environment profile from the locked [uv.lock](uv.lock) workspace lockfile (`cpu` and `cu126` extras are mutually exclusive, as are `cpu` and `cuda` on `industrial-vision-inference` and `industrial-vision-api`):

| Environment | Command |
| --- | --- |
| Data pipeline only | `uv sync --locked --no-dev` |
| Unit tests, linting, typing, EDA, and CPU ONNX tools (matches CI) | `uv sync --locked --extra cpu` |
| GPU training runtime only (CUDA 12.6, no dev/EDA tools) | `uv sync --locked --no-dev --extra cu126` |
| GPU training (CUDA 12.6), tests, and EDA | `uv sync --locked --extra cu126` |
| Inference package only (CPU or CUDA 13.0 ONNX Runtime) | `uv sync --locked --no-dev --package industrial-vision-inference --extra cpu` (or `--extra cuda`) |

Run the local pipeline end to end without external credentials. Ingestion and processing work with any of the four root profiles above, while training requires `--extra cu126` (GPU) or `--extra cpu` (slow on CPU over the full LOCO split):

```bash
uv run python -m src.data.ingest_data --dataset loco --config configs/data_config.yaml
uv run dvc repro
uv run python -m src.models.train --dataset loco --run smoke --no-track
```

## Usage

Run all commands below from the repository root.

### Data Pipeline and EDA

- **Pull versioned data** (requires credentials for a configured DVC remote): `uv run dvc pull` retrieves both the pinned raw and processed datasets (`data/raw/loco/` and `data/processed/loco/`) ready for training without running `uv run dvc repro`. Rebuilding via `ingest_data` fetches upstream TUM URLs instead of the DVC-pinned snapshot.
- **Bypass DVC when processing:** `uv run python -m src.data.process_dataset --dataset loco --config configs/data_config.yaml` (add `--overwrite` to replace a non-empty `data/processed/loco/` directory). Processing produces 2,820 train and 2,277 validation image-label pairs across 5 classes in `data/processed/loco/`, writing any validation failures to `logs/validation.log`.
- **Exploratory analysis (Marimo, requires dev dependencies via `uv sync --locked --extra cpu` or `--extra cu126`):**

```bash
uv run marimo edit notebooks/01_EDA_raw_loco.py
uv run marimo edit notebooks/02_EDA_processed_loco.py
```

### Model Training

Training runs are selected by profile name from [configs/train_config.yaml](configs/train_config.yaml) (`--config` overrides the file path):

- `smoke`: short end-to-end verification of training and tracking.
- `stage1_frozen`: frozen-backbone warmup baseline.
- `stage2_finetune`: higher-resolution full fine-tuning, initialised from the Stage 1 checkpoint via `--weights`.

All LOCO profiles raise `max_det` to 500 because dense warehouse images contain up to 333 (train) and 345 (val) objects, and log per-class metrics alongside aggregate mAP because `forklift` represents 0.55% of train boxes and 0.19% of val boxes.

Tracked runs require `MLFLOW_TRACKING_URI` (see [Configuration](#configuration)) and stop before training if it is unset. Export `GIT_COMMIT` and `GIT_DIRTY` after each commit or edit (unset `GIT_COMMIT`, `GIT_DIRTY`, or `IMAGE_DIGEST` values fall back to `unknown` with a warning):

```bash
export GIT_COMMIT="$(git rev-parse HEAD)"
export GIT_DIRTY="$(git diff --quiet HEAD && echo false || echo true)"

# Smoke run
uv run python -m src.models.train --dataset loco --run smoke

# Two-stage baseline
uv run python -m src.models.train --dataset loco --run stage1_frozen
uv run python -m src.models.train --dataset loco --run stage2_finetune --weights models/loco_yolo26s/<stage1_run>/best.pt
```

Best checkpoints are copied to `models/<experiment_name>/<run>/best.pt`, with raw Ultralytics outputs under `models/runs/<experiment_name>/<run>/`. Add `--no-track` to train without MLflow.

**Dockerised GPU training** ([docker/Dockerfile.train](docker/Dockerfile.train), CUDA 12.6 with baked SHA-256-verified weights, and fixed `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG` for reproducible runs): pushing a `train-*` tag triggers [.github/workflows/build-train-image.yml](.github/workflows/build-train-image.yml) to publish the image to GHCR and output its `IMAGE_DIGEST`. To build and run locally with a read-only dataset mount (so no `.cache` files are written into `data/processed/`):

```bash
docker build -f docker/Dockerfile.train --build-arg GIT_COMMIT="$(git rev-parse HEAD)" --build-arg GIT_DIRTY="$(git diff --quiet HEAD && echo false || echo true)" -t industrial-vision-train:local .
docker run --rm --gpus all --shm-size=2g --env-file .env -v "$(pwd)/data/processed:/app/data/processed:ro" -v "$(pwd)/models:/app/models" industrial-vision-train:local python -m src.models.train --dataset loco --run smoke
```

**Cloud GPU training with SkyPilot** ([configs/sky_train.yaml](configs/sky_train.yaml)): runs the GHCR training image on one GCP NVIDIA L4 VM (`g2-standard-8`, 100 GB disk). SkyPilot picks the cheapest zone with capacity and fails over to the next zone when one is out of L4s. The VM pulls `data/processed/loco` with DVC once per launch and is deleted after 10 idle minutes, since a stopped GCP VM still bills its disk.

Requirements: a GCP project with billing, quota for one L4 (`GPUS_ALL_REGIONS` and `NVIDIA_L4_GPUS`), and the Compute Engine, Cloud Resource Manager, and IAM APIs enabled.

```bash
uv tool install --with pip "skypilot[gcp]==0.14.3"
gcloud auth application-default login
sky check gcp
```

Export `IMAGE_DIGEST` (`ghcr.io/<owner>/industrial-vision-mlops-train@sha256:<digest>`, from the image workflow summary) and the private registry login `SKYPILOT_DOCKER_SERVER` (`ghcr.io`), `SKYPILOT_DOCKER_USERNAME`, and `SKYPILOT_DOCKER_PASSWORD` (a GitHub token with `read:packages`) in the launching shell, not in `.env`. `.env` must point `MLFLOW_TRACKING_URI` at a server the VM can reach and set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` for the DVC remote for the VM to pull the dataset from.

```bash
SECRETS=(--secret-file .env --secret SKYPILOT_DOCKER_SERVER --secret SKYPILOT_DOCKER_USERNAME --secret SKYPILOT_DOCKER_PASSWORD)

# Provision the VM, pull the dataset, and run the smoke profile
sky launch -c loco-train configs/sky_train.yaml "${SECRETS[@]}" --image-id "docker:$IMAGE_DIGEST" --env IMAGE_DIGEST

# Queue the two-stage baseline on the same VM
sky exec loco-train -d configs/sky_train.yaml "${SECRETS[@]}" --env IMAGE_DIGEST --env RUN_PROFILE=stage1_frozen
sky exec loco-train -d configs/sky_train.yaml "${SECRETS[@]}" --env IMAGE_DIGEST --env RUN_PROFILE=stage2_finetune --env WEIGHTS=models/loco_yolo26s/train/best.pt
```

`WEIGHTS` points at the Stage 1 checkpoint inside the VM (`train` is the first run directory on a fresh VM). Add `--retry-until-up` to `sky launch` to keep retrying when no zone has L4 capacity. Follow jobs with `sky queue loco-train` and `sky logs loco-train <job_id>`, and stop early with `sky down loco-train`. 10 minutes (`idle_minutes`) after the last job ends, confirm that `sky status -r` no longer lists the cluster and that no VM or disk from it remains in `gcloud compute instances list --project=<your-project-id>` and `gcloud compute disks list --project=<your-project-id>`.

**Operational notes:**
- Bare-metal runs download pretrained weights (such as `yolo26n.pt`) into the repository working directory on first use and write `data/processed/loco/labels/*.cache` inside the DVC-tracked directory (`rm -f data/processed/loco/labels/*.cache` before checking DVC status).
- The trainer disables Ultralytics' built-in MLflow integration in the user settings file to prevent duplicate runs, which also persists for other Ultralytics projects on the same host.

### Baseline Training Results

| Model | mAP50 | mAP50-95 |
| --- | ---: | ---: |
| Stage 1: YOLO26s, 640 px, `freeze: 10` | 0.337 | 0.153 |
| Stage 2: YOLO26s, 1024 px, fine-tuned from Stage 1 | 0.416 | 0.187 |
| YOLOv4-608 from the LOCO paper | 0.410 | not reported |

Scores are on the official LOCO validation split (subsets 1 and 4, 2,277 images) using YOLO26's native NMS-free head (`nms: false`). LOCO has no test set, so `best.pt` is selected and scored on the same split. Per-class scores, metric definitions, and MLflow run IDs are in [RESULTS.md](RESULTS.md).

## Configuration

The training CLI reads standard MLflow and AWS/S3 variables from the process environment rather than loading `.env` directly. Copy [.env.example](.env.example) to `.env` (Git-ignored, unquoted values with no inline comments for Bash and Docker compatibility), set `MLFLOW_TRACKING_URI` to a local SQLite store (`sqlite:///mlflow.db`), a running local MLflow server, or a hosted server (such as DagsHub), and export the file:

```bash
cp .env.example .env
set -a
source ./.env
set +a
```

Tracked `.dvc/config` defines the default `origin` S3-compatible remote (DagsHub S3). To point DVC at your own S3-compatible bucket without modifying tracked files, add a Git-ignored local override:

```bash
uv run dvc remote add --local -d myremote s3://your-bucket/path
uv run dvc remote modify --local myremote endpointurl https://your-s3-endpoint  # Non-AWS S3 hosts only
uv run dvc remote modify --local myremote region <your-region>  # Optional if AWS_DEFAULT_REGION is set
```

## Architecture

```mermaid
flowchart TD
    A["TUM LOCO (COCO)"] --> B["ingest_data (raw LOCO)"]
    B --> C["process_dataset (COCO to YOLO)"]
    C --> D["Marimo EDA"]
    C --> E["src.models.train (YOLO26)"]
    E --> F["Best checkpoint (best.pt)"]
    E --> G["MLflow (metrics and artifacts)"]
    F -.-> H["ONNX export and eval (planned)"]
    H -.-> I["FastAPI + Streamlit (planned)"]
```

Each pipeline stage is decoupled behind an abstract contract (`src/handlers/`, `src/validators/`, `src/converters/`, `src/writers/`, `src/models/`), with tracking abstracted behind the `ExperimentTracker` protocol (`src/tracking/tracker.py`). `CocoDatasetValidator` runs 9 pre-flight checks that collect all failures into `logs/validation.log` and abort before any processed file is written. Tracked runs log code, DVC dataset, container, and hardware lineage tags, requested profile parameters, per-epoch and `best/*` metrics (overall and per class), and `dataset.yaml`, `best.pt`, and sanitised `resolved_config.yaml` artifacts to any MLflow server. Dataset lineage tags (`dataset.dvc_md5` and `dataset.remote`) are read from tracked `dvc.lock` and `.dvc/config`, so `--local` DVC overrides and untracked `process_dataset` edits are not reflected in those tags.

## Development and Testing

CI runs three mandatory gates in [.github/workflows/gates.yml](.github/workflows/gates.yml) on every push and pull request (enforcing 90% branch coverage across `src/`):

```bash
uv run ruff check src/ packages/ services/ tests/
uv run mypy src/ packages/ services/ tests/
uv run pytest tests/unit/ --cov=src --cov-branch --cov-fail-under=90 --cov-report=term-missing
```

Unit tests run offline in isolated temporary directories using a local SQLite MLflow store and real CPU Ultralytics models (`YOLO_OFFLINE=1`). To verify live tracking and artifact round-trip persistence (requires `MLFLOW_TRACKING_URI` and any auth variables to be exported, and creates a verification run on that server), run the integration test manually:

```bash
uv run pytest tests/integration
```

## Roadmap

- [x] Raw LOCO ingestion, 9-check COCO pre-flight validation, YOLO conversion (DVC), and Marimo EDA
- [x] Ultralytics YOLO26 training CLI with vendor-agnostic MLflow lineage tracking
- [x] Reproducible CUDA training container and two-stage LOCO baseline on a cloud GPU (GCP via SkyPilot)
- [ ] ONNX export (`max_det=500`), parity check, and quantitative evaluation
- [ ] Containerised FastAPI GPU inference service (`onnxruntime-gpu`) and Streamlit demo UI

## Citation

If you use the LOCO dataset, please cite the original TUM authors:

> Mayershofer, C., Holm, D.-M., Molter, B., & Fottner, J. (2020). *LOCO: Logistics Objects in Context.* IEEE International Conference on Machine Learning and Applications (ICMLA). <https://github.com/tum-fml/loco>

## Licence

This project's code and model weights are licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

Third-party dependency and dataset licences, including Ultralytics AGPL-3.0 model-weight terms and NVIDIA CUDA library terms, are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
