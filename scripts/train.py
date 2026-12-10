"""Train and evaluate PatchCore on one MVTec AD category; log everything to MLflow.

Usage:
    uv run python scripts/train.py --config configs/patchcore_bottle.yaml
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000

Flow:
    1. train  = all good images in train/  -> builds the PatchCore memory bank (no gradients)
    2. val    = our val split              -> anomalib picks the score threshold here
    3. test   = our test split             -> final numbers, computed once
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from inspection.config import TrainConfig
from inspection.train import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/patchcore_bottle.yaml"))
    parser.add_argument("--category", help="override data.category from the config")
    args = parser.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    if args.category:
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, category=args.category))
    metrics = run(cfg, args.config)
    for k, v in sorted(metrics.items()):
        print(f"{k:28s} {v:.4f}")


if __name__ == "__main__":
    main()
