"""Typed training config, loaded from YAML.

Dataclasses instead of a raw dict: a typo in a key fails at load time, not halfway
through a training run, and editors can autocomplete the fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/mvtec_ad")
    category: str = "bottle"
    split_file: Path = Path("splits/mvtec_ad_splits.csv")
    train_batch_size: int = 32
    eval_batch_size: int = 32
    num_workers: int = 4


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    pre_trained: bool = True
    coreset_sampling_ratio: float = 0.1
    num_neighbors: int = 9
    image_size: int = 256


@dataclass(frozen=True)
class TrainerConfig:
    accelerator: str = "auto"
    devices: int = 1
    results_dir: str = "results"


@dataclass(frozen=True)
class MlflowConfig:
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "patchcore-baseline"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainConfig:
        raw = dict(raw)
        data = dict(raw.pop("data", {}))
        for key in ("root", "split_file"):
            if key in data:
                data[key] = Path(data[key])
        model = dict(raw.pop("model", {}))
        if "layers" in model:
            model["layers"] = tuple(model["layers"])
        return cls(
            data=DataConfig(**data),
            model=ModelConfig(**model),
            trainer=TrainerConfig(**raw.pop("trainer", {})),
            mlflow=MlflowConfig(**raw.pop("mlflow", {})),
            **raw,  # unknown top-level keys raise TypeError here
        )

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        with path.open() as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def flat_params(self) -> dict[str, str]:
        """Flatten to {'model.backbone': 'wide_resnet50_2', ...} for MLflow params."""
        out: dict[str, str] = {}

        def walk(prefix: str, value: Any) -> None:
            if isinstance(value, dict):
                for k, v in value.items():
                    walk(f"{prefix}.{k}" if prefix else k, v)
            else:
                out[prefix] = str(list(value) if isinstance(value, tuple) else value)

        walk("", asdict(self))
        return out
