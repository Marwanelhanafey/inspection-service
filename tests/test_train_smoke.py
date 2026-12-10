"""End-to-end smoke test: fit + test PatchCore on a tiny fake dataset, on CPU, in seconds.

Uses an untrained resnet18 (pre_trained=False) so CI needs no weight download.
It checks the pipeline runs and logs to MLflow, not that the model is any good.
"""

import mlflow

from inspection.config import DataConfig, MlflowConfig, ModelConfig, TrainConfig, TrainerConfig
from inspection.train import run


def test_train_runs_and_logs_to_mlflow(fake_mvtec, tmp_path):
    root, split_file = fake_mvtec
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = TrainConfig(
        data=DataConfig(root=root, category="toy", split_file=split_file, num_workers=0),
        model=ModelConfig(backbone="resnet18", pre_trained=False, image_size=64),
        trainer=TrainerConfig(accelerator="cpu", results_dir=str(tmp_path / "results")),
        mlflow=MlflowConfig(tracking_uri=tracking, experiment="smoke"),
    )
    metrics = run(cfg, models_dir=tmp_path / "models", reports_dir=tmp_path / "reports")

    assert "test_image_AUROC" in metrics
    assert 0.0 <= metrics["test_image_AUROC"] <= 1.0

    mlflow.set_tracking_uri(tracking)
    runs = mlflow.search_runs(experiment_names=["smoke"])
    assert len(runs) == 1
    assert runs.iloc[0]["params.data.category"] == "toy"
    assert "metrics.test_image_AUROC" in runs.columns

    model_file = tmp_path / "models" / "toy" / "export" / "weights" / "torch" / "model.pt"
    assert model_file.exists()
    assert runs.iloc[0]["tags.model_file"] == str(model_file)
