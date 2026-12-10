"""Load an exported PatchCore model once and score single images with it.

The API layer only talks to `Predictor`, so tests can swap in a fake one and the
web code never needs to know about anomalib or torch.
"""

from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PredictionResult:
    anomaly_score: float  # 0..1, normalised so that the val-chosen threshold is 0.5
    is_anomalous: bool
    heatmap_png_base64: str  # anomaly map as a grayscale PNG, model input size
    inference_ms: float


def heatmap_to_png_base64(anomaly_map: np.ndarray) -> str:
    """Scale a float map to 0..255 and encode it as a base64 PNG."""
    m = np.asarray(anomaly_map, dtype=np.float32)
    lo, hi = float(m.min()), float(m.max())
    scaled = np.zeros_like(m) if hi - lo < 1e-12 else (m - lo) / (hi - lo)
    buf = io.BytesIO()
    Image.fromarray((scaled * 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Predictor:
    """Wraps anomalib's TorchInferencer for one exported model file."""

    THRESHOLD = 0.5  # anomalib normalises scores so the threshold picked on val maps to 0.5

    def __init__(self, model_file: Path, device: str = "cpu") -> None:
        from anomalib.deploy import TorchInferencer  # heavy import, only when really loading

        # The exported .pt file is a pickle, and unpickling can run code. anomalib refuses
        # unless TRUST_REMOTE_CODE=1. We only load model files we trained ourselves.
        os.environ.setdefault("TRUST_REMOTE_CODE", "1")
        self.model_file = Path(model_file)
        self._inferencer = TorchInferencer(path=self.model_file, device=device)

    def predict(self, image: Image.Image) -> PredictionResult:
        array = np.asarray(image.convert("RGB"))
        t0 = time.perf_counter()
        out = self._inferencer.predict(array)
        ms = (time.perf_counter() - t0) * 1000
        score = float(out.pred_score.reshape(-1)[0])
        return PredictionResult(
            anomaly_score=score,
            is_anomalous=bool(out.pred_label.reshape(-1)[0]),
            heatmap_png_base64=heatmap_to_png_base64(out.anomaly_map.squeeze().cpu().numpy()),
            inference_ms=ms,
        )
