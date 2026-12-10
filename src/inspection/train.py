"""PatchCore training + evaluation with MLflow logging (used by scripts/train.py)."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import time
from pathlib import Path

import mlflow
import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore
from lightning.pytorch import seed_everything
from torch.utils.data import DataLoader

from inspection.config import TrainConfig
from inspection.data.mvtec import build_datasets


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def run(cfg: TrainConfig, config_path: Path | None = None) -> dict[str, float]:
    seed_everything(cfg.seed, workers=True)
    d, m = cfg.data, cfg.model

    train_ds, val_ds, test_ds = build_datasets(d.root, d.category, d.split_file)

    def loader(ds, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=d.num_workers,
            collate_fn=ds.collate_fn,
        )

    model = Patchcore(
        backbone=m.backbone,
        layers=list(m.layers),
        pre_trained=m.pre_trained,
        coreset_sampling_ratio=m.coreset_sampling_ratio,
        num_neighbors=m.num_neighbors,
        pre_processor=Patchcore.configure_pre_processor(image_size=(m.image_size, m.image_size)),
    )
    engine = Engine(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        logger=False,  # we log to MLflow ourselves, so we control exactly what is recorded
        default_root_dir=Path(cfg.trainer.results_dir) / d.category,
    )

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=f"patchcore-{d.category}"):
        mlflow.log_params(cfg.flat_params())
        mlflow.set_tags(
            {
                "git_commit": git_commit(),
                "split_file_sha256": file_sha256(d.split_file),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "python": platform.python_version(),
            }
        )
        mlflow.log_params({"n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds)})
        if config_path is not None:
            mlflow.log_artifact(str(config_path))

        t0 = time.perf_counter()
        engine.fit(
            model,
            train_dataloaders=loader(train_ds, d.train_batch_size, shuffle=True),
            val_dataloaders=loader(val_ds, d.eval_batch_size, shuffle=False),
        )
        fit_seconds = time.perf_counter() - t0

        results = engine.test(
            model, dataloaders=loader(test_ds, d.eval_batch_size, shuffle=False), verbose=True
        )[0]
        metrics = {f"test_{k}": float(v) for k, v in results.items()}
        metrics["fit_seconds"] = fit_seconds
        mlflow.log_metrics(metrics)
    return metrics
