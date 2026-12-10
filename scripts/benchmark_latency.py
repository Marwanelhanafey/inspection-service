"""Measure single-image CPU latency of the exported model (model call only, no HTTP).

Usage:
    uv run python scripts/benchmark_latency.py \
        --model models/bottle/export/weights/torch/model.pt \
        --images data/mvtec_ad/bottle/test --threads 4 --runs 100

Before running: laptop plugged in, fixed power mode, nothing else heavy running.
Writes reports/latency.md with the numbers AND the conditions they were measured under.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import time
from pathlib import Path

import torch
from PIL import Image

from inspection.service.predictor import Predictor


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="folder, searched recursively")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("reports/latency.md"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    predictor = Predictor(args.model, device="cpu")
    paths = sorted(args.images.rglob("*.png"))
    if not paths:
        raise SystemExit(f"no .png images under {args.images}")
    images = [Image.open(p).convert("RGB") for p in paths[: min(len(paths), 20)]]

    for i in range(args.warmup):  # first calls are slow (allocations, lazy init): not counted
        predictor.predict(images[i % len(images)])

    times = []
    for i in range(args.runs):
        t0 = time.perf_counter()
        predictor.predict(images[i % len(images)])
        times.append((time.perf_counter() - t0) * 1000)

    p50, p95 = percentile(times, 50), percentile(times, 95)
    mean = statistics.mean(times)
    size = f"{images[0].width}x{images[0].height}"
    report = f"""# CPU latency

| p50 (ms) | p95 (ms) | mean (ms) | runs | warm-up |
| --- | --- | --- | --- | --- |
| {p50:.1f} | {p95:.1f} | {mean:.1f} | {args.runs} | {args.warmup} |

Conditions: CPU `{cpu_name()}`, torch threads {args.threads}, input image {size} px
(resized by the model's pre-processor), torch {torch.__version__}, Python
{platform.python_version()}, model `{args.model}`. Single image per call, model call only
(no HTTP, no image decoding).
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
