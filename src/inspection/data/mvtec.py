"""Build anomalib datasets for one MVTec AD category, using OUR split file.

anomalib's MVTecAD datamodule would carve its own validation set out of the test
folder. We want every number to come from the committed split file instead, so we
load anomalib's dataset (which already pairs images with masks and labels) and then
keep only the rows our split file assigns to "val" or "test".
"""

from __future__ import annotations

from pathlib import Path

from anomalib.data.datasets.image.mvtecad import MVTecADDataset

from inspection.data.splits import read_split_csv


def _relative_key(image_path: str) -> str:
    """'/abs/.../data/mvtec_ad/bottle/test/good/000.png' -> 'bottle/test/good/000.png'."""
    return Path(*Path(image_path).parts[-4:]).as_posix()


def build_datasets(
    root: Path, category: str, split_file: Path
) -> tuple[MVTecADDataset, MVTecADDataset, MVTecADDataset]:
    """Return (train, val, test) datasets. train = all good images in train/."""
    train = MVTecADDataset(root=root, category=category, split="train")

    rows = [r for r in read_split_csv(split_file) if r.category == category]
    if not rows:
        raise ValueError(f"No rows for category '{category}' in {split_file}")
    wanted = {"val": {r.path for r in rows if r.split == "val"}}
    wanted["test"] = {r.path for r in rows if r.split == "test"}

    parts = []
    for name in ("val", "test"):
        ds = MVTecADDataset(root=root, category=category, split="test")
        keys = ds.samples.image_path.map(_relative_key)
        missing = wanted[name] - set(keys)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} {name} images from {split_file} not found under {root}, "
                f"e.g. {sorted(missing)[0]}"
            )
        ds.samples = ds.samples[keys.isin(wanted[name])].reset_index(drop=True)
        parts.append(ds)
    return train, parts[0], parts[1]
