# inspection-service

Visual quality inspection service: detects defects in product images with an
unsupervised anomaly-detection model (PatchCore) trained only on good parts, and
serves predictions with a heatmap through an API.

> Work in progress. Full README (results, latency numbers, architecture) comes later.

## Quick start

```bash
uv sync --extra cu126                         # laptop with NVIDIA GPU (use --extra cpu without one)
uv run python scripts/download_data.py        # ~1 GB: bottle, carpet, metal_nut -> data/mvtec_ad/
uv run python scripts/make_splits.py          # writes splits/mvtec_ad_splits.csv
uv run pytest
uv run python scripts/train.py --config configs/patchcore_bottle.yaml
uv run python scripts/train_all.py            # all 3 categories -> reports/results.md
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
```

## Training

- **Model:** PatchCore from [anomalib](https://github.com/open-edge-platform/anomalib), pinned to 2.7.x.
- **Config:** `configs/patchcore_bottle.yaml`. Every value is logged to MLflow as a param,
  together with the git commit, the split-file hash, the torch version and the device.
- **Data flow:** `train/` good images build the memory bank. The **val** split picks the
  anomaly-score threshold. The **test** split is scored once, and those numbers are reported.
- **Two torch builds:** `--extra cu126` for GPU training on the laptop, `--extra cpu` for CI,
  Docker and serving. They are declared as conflicting, so uv never mixes them.

## Data

- **Dataset:** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
  by MVTec Software GmbH, licensed under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).
  Paper: P. Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
  Anomaly Detection", CVPR 2019.
- Images are downloaded into the git-ignored `data/` folder and are **never committed**.
- **Categories used:** `bottle`, `carpet`, `metal_nut` (two objects and one texture).

### Validation / test split

MVTec AD has no validation set: `train/` holds only good images and `test/` holds good and
defective ones. `scripts/make_splits.py` splits each category's `test/` folder into
`val` (35 %) and `test` (65 %):

- **stratified by defect type**, with `good` as its own type, so every defect type is in both parts;
- **fixed seed (42)** and sorted inputs, so the split is the same on every machine;
- saved as `splits/mvtec_ad_splits.csv` with **relative paths**, committed to git.

Thresholds and hyper-parameters are tuned on `val` only. Final numbers are reported once on `test`.

## Results

Filled in by `scripts/train_all.py` (see `reports/results.md`). All numbers are on the
held-out **test** split; the threshold was chosen on **val**.

_Pending the first full run._

Worst false positives and false negatives per category are saved to `reports/errors/`
(git-ignored, because they contain MVTec images) and logged to MLflow under `errors/`.

## Service

FastAPI app with two endpoints:

| Endpoint | Returns |
| --- | --- |
| `GET /health` | `status`, `model_loaded`, `model_file` |
| `POST /predict` (multipart `file`) | `anomaly_score` (0–1), `is_anomalous`, `threshold` (0.5), `heatmap_png_base64`, `inference_ms` |

```bash
# local
MODEL_PATH=models/bottle/export/weights/torch/model.pt \
    uv run uvicorn inspection.service.app:app --port 8000
curl -F file=@data/mvtec_ad/bottle/test/broken_large/000.png localhost:8000/predict

# Docker (CPU-only torch, no training tools, non-root; the model is mounted, not baked in)
docker build -t inspection-service .
docker run -p 8000:8000 \
    -v "$PWD/models/bottle/export/weights/torch:/app/models:ro" inspection-service
```

Scores are normalised by anomalib so that the threshold chosen on the val split maps to 0.5.

## Latency

`scripts/benchmark_latency.py` measures the model call on CPU and writes `reports/latency.md`
with p50/p95 **and** the conditions (CPU, threads, image size, runs).

_Pending the first measurement._
