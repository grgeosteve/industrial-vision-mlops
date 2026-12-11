# Results

Detection results on the [TUM LOCO](https://github.com/tum-fml/loco) dataset. Training commands are in the [README](README.md#model-training).

## Baseline Training (validation split)

Validation scores of the best checkpoint from each training stage, computed by Ultralytics at the end of training.

### Setup

| Item | Value |
| --- | --- |
| Model | YOLO26s (Ultralytics 8.4.230, PyTorch 2.14.1, CUDA 12.6) |
| Hardware | 1x NVIDIA L4 (GCP `g2-standard-8`) |
| Commit | `f8f6656` |
| Image (private GHCR, rebuild from `docker/Dockerfile.train`) | `ghcr.io/grgeosteve/industrial-vision-mlops-train@sha256:25344c169da21d61cd37f1b442d7fa8b0d412bdfe7df3febf006e5455c319cd0` |
| Dataset | `data/processed/loco`, DVC hash `46e8946743354a60b5a1660e3ecb9da3.dir` |
| Training split | Subsets 2, 3, and 5 (2,820 images) |
| Validation split | Subsets 1 and 4 (2,277 images, 64,492 boxes) |

### Per-Class Results

| Class | Stage 1 mAP50 | Stage 2 mAP50 | Δ | Stage 1 mAP50-95 | Stage 2 mAP50-95 | Δ | Paper mAP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 0.382 | 0.436 | +0.054 | 0.174 | 0.198 | +0.024 | 0.410 |
| small_load_carrier | 0.327 | 0.442 | +0.115 | 0.140 | 0.188 | +0.048 | 0.277 |
| forklift | 0.236 | 0.257 | +0.021 | 0.114 | 0.113 | -0.001 | 0.313 |
| pallet | 0.585 | 0.691 | +0.106 | 0.244 | 0.296 | +0.052 | 0.650 |
| stillage | 0.450 | 0.512 | +0.062 | 0.252 | 0.290 | +0.038 | 0.531 |
| pallet_truck | 0.310 | 0.275 | -0.035 | 0.118 | 0.103 | -0.015 | 0.281 |

- **mAP50:** mean average precision at an intersection over union (IoU) of 0.50, computed by Ultralytics. For a single class, it is that class's AP at IoU 0.50.
- **mAP50-95:** average precision averaged over 10 IoU thresholds from 0.50 to 0.95 in steps of 0.05.
- **Stage 1:** `stage1_frozen` profile, `yolo26s.pt` at 640 px with `freeze: 10`, 30 epochs. MLflow run [`91ee9d69186e4c14914c78cd6b364659`](https://dagshub.com/grgeosteve/industrial-vision-mlops.mlflow/#/experiments/3/runs/91ee9d69186e4c14914c78cd6b364659).
- **Stage 2:** `stage2_finetune` profile, fine-tuned from the Stage 1 `best.pt` at 1024 px. Stopped early at epoch 54 of 120 (patience 25), best epoch 29, 1.6 h of training. MLflow run [`a7b73f37d31c41c1a6e857fb5b09c0c6`](https://dagshub.com/grgeosteve/industrial-vision-mlops.mlflow/#/experiments/3/runs/a7b73f37d31c41c1a6e857fb5b09c0c6).
- **Δ:** Stage 2 minus Stage 1.
- **Paper mAP50:** YOLOv4-608 trained and evaluated on the same split, from Table II of the LOCO paper (see [Citation](README.md#citation)). For reference only, as the model, input size, training framework (Darknet), and evaluation code differ.

### Limitations

- LOCO has no test set, so `best.pt` is selected and scored on the same validation split, which makes these scores optimistic.
- `forklift` has only 124 validation boxes, so its scores are the least stable. Its low precision (0.141 against 0.435 recall in Stage 2) means many false positives.
- Two `smoke` runs back to back on the same L4 gave identical metrics, parameters, and lineage tags. Identical results on other GPU models are not tested.
