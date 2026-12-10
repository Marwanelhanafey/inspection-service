# inspection-service

Visual quality inspection service: detects defects in product images with an
unsupervised anomaly-detection model (PatchCore) trained only on good parts, and
serves predictions with a heatmap through an API.

> Work in progress. Full README (results, latency numbers, architecture) comes later.

## Quick start

```bash
uv sync                                       # install exactly what uv.lock pins
uv run python scripts/download_data.py        # ~1 GB: bottle, carpet, metal_nut -> data/mvtec_ad/
uv run python scripts/make_splits.py          # writes splits/mvtec_ad_splits.csv
uv run pytest
```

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
