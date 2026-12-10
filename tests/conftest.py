from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspection.data.splits import build_rows, list_test_images, write_split_csv


def _png(path: Path, rng: np.random.Generator, size: int, defect: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = rng.integers(0, 8, (size, size, 3), dtype=np.uint8)
    img = np.full((size, size, 3), 128, dtype=np.uint8) + noise
    if defect:
        img[size // 4 : size // 2, size // 4 : size // 2] = 255
    Image.fromarray(img).save(path)


def _mask(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = np.zeros((size, size), dtype=np.uint8)
    m[size // 4 : size // 2, size // 4 : size // 2] = 255
    Image.fromarray(m).save(path)


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> tuple[Path, Path]:
    """A tiny MVTec-shaped dataset: category 'toy', 8 train good, 6 test good, 6 test 'scratch'.

    Returns (data_root, split_file).
    """
    rng = np.random.default_rng(0)
    size = 64
    cat = tmp_path / "data" / "toy"
    for i in range(8):
        _png(cat / "train" / "good" / f"{i:03d}.png", rng, size)
    for i in range(6):
        _png(cat / "test" / "good" / f"{i:03d}.png", rng, size)
        _png(cat / "test" / "scratch" / f"{i:03d}.png", rng, size, defect=True)
        _mask(cat / "ground_truth" / "scratch" / f"{i:03d}_mask.png", size)

    root = tmp_path / "data"
    split_file = tmp_path / "splits.csv"
    rows = build_rows("toy", list_test_images(root, "toy"), 0.5, 42)
    write_split_csv(rows, split_file)
    return root, split_file
