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


def make_fake_mvtec(tmp_path: Path) -> tuple[Path, Path]:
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


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> tuple[Path, Path]:
    return make_fake_mvtec(tmp_path)


@pytest.fixture(scope="session")
def exported_model(tmp_path_factory) -> tuple[Path, Path]:
    """Train + export a tiny untrained-backbone PatchCore once per test session.

    Returns (model_file, data_root).
    """
    from inspection.config import DataConfig, MlflowConfig, ModelConfig, TrainConfig, TrainerConfig
    from inspection.train import run

    base = tmp_path_factory.mktemp("exported")
    root, split_file = make_fake_mvtec(base)
    cfg = TrainConfig(
        data=DataConfig(root=root, category="toy", split_file=split_file, num_workers=0),
        model=ModelConfig(backbone="resnet18", pre_trained=False, image_size=64),
        trainer=TrainerConfig(accelerator="cpu", results_dir=str(base / "results")),
        mlflow=MlflowConfig(tracking_uri=f"sqlite:///{base / 'mlflow.db'}", experiment="fixture"),
    )
    run(cfg, models_dir=base / "models", reports_dir=base / "reports")
    return base / "models" / "toy" / "export" / "weights" / "torch" / "model.pt", root
