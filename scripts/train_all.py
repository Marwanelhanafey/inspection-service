"""Train + evaluate PatchCore on every category, then write reports/results.md.

Usage:
    uv run python scripts/train_all.py
    uv run python scripts/train_all.py --categories bottle metal_nut

Same config for every category (only data.category changes), so the numbers are comparable.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from inspection.config import TrainConfig
from inspection.data.splits import CATEGORIES
from inspection.report import write_results
from inspection.train import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/patchcore_bottle.yaml"))
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--out", type=Path, default=Path("reports/results.md"))
    args = parser.parse_args()

    base = TrainConfig.from_yaml(args.config)
    results = {}
    for category in args.categories:
        print(f"\n=== {category} ===")
        cfg = dataclasses.replace(base, data=dataclasses.replace(base.data, category=category))
        results[category] = run(cfg, args.config)

    m = base.model
    note = (
        f"Backbone `{m.backbone}` {list(m.layers)}, {m.image_size} px, "
        f"coreset ratio {m.coreset_sampling_ratio}, seed {base.seed}. "
        "Threshold chosen on the val split; every number here is on the held-out test split."
    )
    write_results(results, args.out, note)
    print(f"\nwrote {args.out}")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
