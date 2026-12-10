"""Download selected MVTec AD categories into data/mvtec_ad/ (git-ignored).

Idempotent: a category that is already extracted is skipped, so it is safe to re-run.

Dataset: MVTec AD, (c) MVTec Software GmbH, licence CC BY-NC-SA 4.0
(non-commercial use only). Images are never committed to this repository.

Usage:
    uv run python scripts/download_data.py                    # default 3 categories
    uv run python scripts/download_data.py --categories bottle
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from inspection.data.splits import CATEGORIES

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
DEFAULT_ROOT = Path("data/mvtec_ad")


def is_complete(category_dir: Path) -> bool:
    """A category counts as downloaded when train/good and test/good contain images."""
    return all(any((category_dir / sub / "good").glob("*.png")) for sub in ("train", "test"))


def download(url: str, dest: Path) -> None:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def fetch_category(category: str, root: Path) -> None:
    target = root / category
    if is_complete(target):
        print(f"[skip] {category}: already in {target}")
        return

    print(f"[get]  {category}")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / f"{category}.tar.xz"
        download(f"{BASE_URL}/{category}.tar.xz", archive)
        print("  extracting ...")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")  # "data" filter blocks path-traversal tricks
        extracted = Path(tmp) / category
        if not extracted.is_dir():
            found = sorted(p.name for p in Path(tmp).iterdir())
            sys.exit(f"[fail] {category}: archive has no '{category}/' folder, found {found}")
        # Move into place only after a full extract, so a crash never leaves half a category.
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(extracted), target)

    if not is_complete(target):
        sys.exit(f"[fail] {category}: extracted, but train/good or test/good is empty")
    print(f"[done] {category} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    for category in args.categories:
        fetch_category(category, args.root)


if __name__ == "__main__":
    main()
