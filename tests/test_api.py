import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from inspection.service.app import create_app
from inspection.service.predictor import PredictionResult, Predictor, heatmap_to_png_base64


class FakePredictor:
    def predict(self, image: Image.Image) -> PredictionResult:
        return PredictionResult(0.9, True, heatmap_to_png_base64(np.eye(4)), 1.0)


def _png_bytes(size: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_without_model_reports_not_loaded(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    with TestClient(create_app()) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_predict_without_model_is_503(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    with TestClient(create_app()) as client:
        r = client.post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert r.status_code == 503


def test_predict_returns_score_label_and_heatmap():
    with TestClient(create_app(FakePredictor())) as client:
        r = client.post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["anomaly_score"] == 0.9
    assert body["is_anomalous"] is True
    assert body["threshold"] == 0.5
    heatmap = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png_base64"])))
    assert heatmap.size == (4, 4)


def test_non_image_upload_is_400():
    with TestClient(create_app(FakePredictor())) as client:
        r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_real_model_end_to_end(exported_model, monkeypatch):
    """Load a real exported model through MODEL_PATH, exactly like the Docker container does."""
    model_file, data_root = exported_model
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    defect = data_root / "toy" / "test" / "scratch" / "000.png"
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is True
        r = client.post("/predict", files={"file": ("d.png", defect.read_bytes(), "image/png")})
    assert r.status_code == 200
    assert 0.0 <= r.json()["anomaly_score"] <= 1.0


def test_predictor_direct(exported_model):
    model_file, data_root = exported_model
    p = Predictor(model_file)
    res = p.predict(Image.open(data_root / "toy" / "test" / "good" / "000.png"))
    assert isinstance(res.is_anomalous, bool)
    assert res.inference_ms > 0
