"""Error analysis: save the test images the model gets most wrong, with their heatmaps.

Numbers like AUROC say how often the model is wrong. Looking at the worst cases says
why (lighting? a defect type it never flags? a mask that is too small?), and that is
what you talk about in an interview.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed: write PNG files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


@dataclass(frozen=True)
class Prediction:
    image_path: str
    score: float  # normalised by anomalib: the val threshold maps to 0.5
    pred_label: int  # 0 = good, 1 = anomalous
    gt_label: int
    anomaly_map: np.ndarray  # H x W, same size as the model input


def collect_predictions(batches) -> list[Prediction]:
    """Flatten anomalib's predict() output (a list of ImageBatch) into Prediction rows."""
    out = []
    for b in batches:
        for i, path in enumerate(b.image_path):
            out.append(
                Prediction(
                    image_path=str(path),
                    score=float(b.pred_score[i]),
                    pred_label=int(b.pred_label[i]),
                    gt_label=int(b.gt_label[i]),
                    anomaly_map=b.anomaly_map[i].squeeze().cpu().numpy(),
                )
            )
    return out


def worst_cases(preds: list[Prediction], k: int = 5) -> dict[str, list[Prediction]]:
    """False positives = good parts with the HIGHEST score; false negatives = defects with
    the LOWEST score. Only real mistakes (wrong predicted label) are returned."""
    fps = [p for p in preds if p.gt_label == 0 and p.pred_label == 1]
    fns = [p for p in preds if p.gt_label == 1 and p.pred_label == 0]
    return {
        "false_positive": sorted(fps, key=lambda p: p.score, reverse=True)[:k],
        "false_negative": sorted(fns, key=lambda p: p.score)[:k],
    }


def save_figure(pred: Prediction, out_file: Path) -> None:
    """Image | heatmap overlay, side by side, with score and labels in the title."""
    image = Image.open(pred.image_path).convert("RGB")
    h, w = pred.anomaly_map.shape
    image = np.asarray(image.resize((w, h)))
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(image)
    axes[0].set_title("input")
    axes[1].imshow(image)
    axes[1].imshow(pred.anomaly_map, cmap="jet", alpha=0.45)
    axes[1].set_title(f"score {pred.score:.2f}")
    for ax in axes:
        ax.axis("off")
    rel = Path(*Path(pred.image_path).parts[-3:]).as_posix()
    fig.suptitle(f"{rel}  (true={pred.gt_label}, pred={pred.pred_label})", fontsize=8)
    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=100)
    plt.close(fig)


def save_worst_cases(preds: list[Prediction], out_dir: Path, k: int = 5) -> list[Path]:
    written = []
    for kind, cases in worst_cases(preds, k).items():
        for rank, p in enumerate(cases, start=1):
            f = out_dir / f"{kind}_{rank}.png"
            save_figure(p, f)
            written.append(f)
    return written
