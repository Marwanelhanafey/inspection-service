"""Write the committed validation/test split file for the MVTec AD test sets.

Usage:
    uv run python scripts/make_splits.py
Output:
    splits/mvtec_ad_splits.csv  (commit this file; it is tiny and makes results reproducible)
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from inspection.data.splits import (
    CATEGORIES,
    DEFAULT_SEED,
    DEFAULT_VAL_FRACTION,
    build_rows,
    list_test_images,
    write_split_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--out", type=Path, default=Path("splits/mvtec_ad_splits.csv"))
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    rows = []
    for category in args.categories:
        paths = list_test_images(args.root, category)
        cat_rows = build_rows(category, paths, args.val_fraction, args.seed)
        counts = Counter(r.split for r in cat_rows)
        print(
            f"{category:10s} total={len(paths):4d}  "
            f"val={counts['val']:4d}  test={counts['test']:4d}"
        )
        rows.extend(cat_rows)

    write_split_csv(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
