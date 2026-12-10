"""Turn per-category metrics into the results table that goes into the README."""

from __future__ import annotations

from pathlib import Path

COLUMNS = (
    ("test_image_AUROC", "Image AUROC"),
    ("test_image_F1Score", "Image F1"),
    ("test_pixel_AUROC", "Pixel AUROC"),
    ("test_pixel_F1Score", "Pixel F1"),
    ("fit_seconds", "Fit time (s)"),
)


def results_markdown(results: dict[str, dict[str, float]]) -> str:
    """{'bottle': {'test_image_AUROC': 0.99, ...}, ...} -> a markdown table with a mean row."""
    header = "| Category | " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "| --- " * (len(COLUMNS) + 1) + "|"
    lines = [header, sep]

    def fmt(key: str, value: float | None) -> str:
        if value is None:
            return "–"
        return f"{value:.1f}" if key == "fit_seconds" else f"{value:.3f}"

    for cat in sorted(results):
        cells = [fmt(k, results[cat].get(k)) for k, _ in COLUMNS]
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    if len(results) > 1:
        means = []
        for k, _ in COLUMNS:
            vals = [r[k] for r in results.values() if k in r]
            means.append(fmt(k, sum(vals) / len(vals) if vals else None))
        lines.append("| **mean** | " + " | ".join(means) + " |")
    return "\n".join(lines) + "\n"


def write_results(results: dict[str, dict[str, float]], out_file: Path, note: str = "") -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    body = "# Test results (PatchCore)\n\n"
    if note:
        body += note.strip() + "\n\n"
    out_file.write_text(body + results_markdown(results))
