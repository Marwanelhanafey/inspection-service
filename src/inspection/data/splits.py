"""Split the MVTec AD *test* set into a validation part and a final test part.

Why: MVTec AD ships only `train/` (good images) and `test/` (good + defects).
We tune thresholds and hyper-parameters on `val` and report numbers once on `test`,
so the reported numbers are not tuned on the data they are measured on.

The split is stratified by defect type ("good" counts as its own type), so every
defect type appears in both parts in roughly the same proportion.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("bottle", "carpet", "metal_nut")
DEFAULT_VAL_FRACTION = 0.35
DEFAULT_SEED = 42
GOOD = "good"
CSV_FIELDS = ("category", "split", "defect_type", "label", "path")


@dataclass(frozen=True)
class SplitRow:
    category: str
    split: str  # "val" or "test"
    defect_type: str  # "good" or a defect name such as "broken_large"
    label: int  # 0 = good, 1 = anomalous
    path: str  # relative to the dataset root, POSIX style, e.g. "bottle/test/good/000.png"


def list_test_images(data_root: Path, category: str) -> list[str]:
    """Return all test image paths of one category, relative to `data_root`, sorted."""
    test_dir = data_root / category / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"{test_dir} not found. Run scripts/download_data.py first.")
    return sorted(p.relative_to(data_root).as_posix() for p in test_dir.glob("*/*.png"))


def defect_type_of(path: str) -> str:
    """'bottle/test/broken_large/000.png' -> 'broken_large'."""
    return Path(path).parent.name


def stratified_split(
    paths: list[str], val_fraction: float = DEFAULT_VAL_FRACTION, seed: int = DEFAULT_SEED
) -> tuple[list[str], list[str]]:
    """Split paths into (val, test), stratified by defect type, reproducible for a given seed.

    Each defect type with at least 2 images gets at least 1 image in each part.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    by_type: dict[str, list[str]] = defaultdict(list)
    for p in sorted(paths):  # sort first: result must not depend on file-system order
        by_type[defect_type_of(p)].append(p)

    rng = random.Random(seed)
    val: list[str] = []
    test: list[str] = []
    for defect_type in sorted(by_type):
        group = by_type[defect_type][:]
        rng.shuffle(group)
        n_val = round(len(group) * val_fraction)
        if len(group) >= 2:
            n_val = min(max(n_val, 1), len(group) - 1)
        val.extend(group[:n_val])
        test.extend(group[n_val:])
    return sorted(val), sorted(test)


def build_rows(category: str, paths: list[str], val_fraction: float, seed: int) -> list[SplitRow]:
    val, test = stratified_split(paths, val_fraction, seed)
    rows = []
    for split, part in (("val", val), ("test", test)):
        for p in part:
            dt = defect_type_of(p)
            rows.append(SplitRow(category, split, dt, int(dt != GOOD), p))
    return rows


def write_split_csv(rows: list[SplitRow], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_FIELDS)
        for r in sorted(rows, key=lambda r: (r.category, r.split, r.path)):
            writer.writerow([r.category, r.split, r.defect_type, r.label, r.path])


def read_split_csv(split_file: Path) -> list[SplitRow]:
    with split_file.open(newline="") as f:
        return [
            SplitRow(r["category"], r["split"], r["defect_type"], int(r["label"]), r["path"])
            for r in csv.DictReader(f)
        ]
