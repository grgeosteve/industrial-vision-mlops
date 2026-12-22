# Results

Detection results on the [TUM LOCO](https://github.com/tum-fml/loco) dataset. Training commands are in the [README](README.md#model-training).

## Baseline Training (validation split)

Validation scores of the best checkpoint from each training stage, computed by Ultralytics at the end of training.

### Setup

| Item | Value |
| --- | --- |
| Model | YOLO26s, NMS-free head (`nms: false`, Ultralytics 8.4.230, PyTorch 2.14.1, CUDA 12.6) |
| Hardware | 1x NVIDIA L4 (GCP `g2-standard-8`) |
| Commit | `a7b5315` |
| Image (private GHCR, rebuild from `docker/Dockerfile.train`) | `ghcr.io/grgeosteve/industrial-vision-mlops-train@sha256:768d63e1554123602f556a384f514fb7f4c7fe2bdc894f2842eeb9f47b614688` |
| Dataset | `data/processed/loco`, DVC hash `46e8946743354a60b5a1660e3ecb9da3.dir` |
| Training split | Subsets 2, 3, and 5 (2,820 images) |
| Validation split | Subsets 1 and 4 (2,277 images, 64,492 boxes) |

### Per-Class Results

| Class | Stage 1 mAP50 | Stage 2 mAP50 | Δ | Stage 1 mAP50-95 | Stage 2 mAP50-95 | Δ | Paper mAP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 0.337 | 0.416 | +0.079 | 0.153 | 0.187 | +0.034 | 0.410 |
| small_load_carrier | 0.304 | 0.409 | +0.105 | 0.130 | 0.179 | +0.049 | 0.277 |
| forklift | 0.174 | 0.287 | +0.113 | 0.088 | 0.134 | +0.046 | 0.313 |
| pallet | 0.556 | 0.663 | +0.107 | 0.227 | 0.281 | +0.054 | 0.650 |
| stillage | 0.403 | 0.457 | +0.054 | 0.225 | 0.243 | +0.018 | 0.531 |
| pallet_truck | 0.248 | 0.262 | +0.014 | 0.093 | 0.098 | +0.005 | 0.281 |

- **mAP50:** mean average precision at an intersection over union (IoU) of 0.50, computed by Ultralytics. For a single class, it is that class's AP at IoU 0.50.
- **mAP50-95:** average precision averaged over 10 IoU thresholds from 0.50 to 0.95 in steps of 0.05.
- **Stage 1:** `stage1_frozen` profile, `yolo26s.pt` at 640 px with `freeze: 10` and `nms: false`, 30 epochs, 20.2 min. MLflow run [`9da5815db5bb470d8bd5cff46b8f86e6`](https://dagshub.com/grgeosteve/industrial-vision-mlops.mlflow/#/experiments/3/runs/9da5815db5bb470d8bd5cff46b8f86e6).
- **Stage 2:** `stage2_finetune` profile, fine-tuned from the Stage 1 `best.pt` at 1024 px with `nms: false`. Stopped early at epoch 57 of 120 (patience 25), best epoch 32, 1.7 h of training. MLflow run [`f115b5eeaa3e40719ffe965b6fdce8b3`](https://dagshub.com/grgeosteve/industrial-vision-mlops.mlflow/#/experiments/3/runs/f115b5eeaa3e40719ffe965b6fdce8b3).
- **Δ:** Stage 2 minus Stage 1.
- **Paper mAP50:** YOLOv4-608 trained and evaluated on the same split, from Table II of the LOCO paper (see [Citation](README.md#citation)). For reference only, as the model, input size, training framework (Darknet), and evaluation code differ.

### Limitations

- LOCO has no test set, so `best.pt` is selected and scored on the same validation split, which makes these scores optimistic.
- `forklift` has only 124 validation boxes, so its scores are the least stable. Its low precision (0.273 against 0.460 recall in Stage 2) still means many false positives.
- Two `smoke` runs back to back on the same L4 gave identical metrics, parameters, and lineage tags. Identical results on other GPU models are not tested.
