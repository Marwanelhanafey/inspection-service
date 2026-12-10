from pathlib import Path

import pytest

from inspection.config import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_config_loads():
    cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "patchcore_bottle.yaml")
    assert cfg.data.category == "bottle"
    assert cfg.model.layers == ("layer2", "layer3")
    assert cfg.data.split_file == Path("splits/mvtec_ad_splits.csv")


def test_typo_in_config_fails_fast():
    with pytest.raises(TypeError):
        TrainConfig.from_dict({"model": {"backbon": "resnet18"}})


def test_flat_params_for_mlflow():
    params = TrainConfig().flat_params()
    assert params["model.backbone"] == "wide_resnet50_2"
    assert params["model.layers"] == "['layer2', 'layer3']"
    assert params["seed"] == "42"
