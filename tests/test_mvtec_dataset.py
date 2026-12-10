from pathlib import Path

import pytest

from inspection.data.mvtec import build_datasets
from inspection.data.splits import read_split_csv


def _keys(ds) -> set[str]:
    return {Path(*Path(p).parts[-4:]).as_posix() for p in ds.samples.image_path}


def test_val_and_test_follow_the_split_file(fake_mvtec):
    root, split_file = fake_mvtec
    train, val, test = build_datasets(root, "toy", split_file)
    rows = read_split_csv(split_file)

    assert len(train) == 8
    assert _keys(val) == {r.path for r in rows if r.split == "val"}
    assert _keys(test) == {r.path for r in rows if r.split == "test"}
    assert _keys(val).isdisjoint(_keys(test))


def test_anomalous_images_keep_their_masks(fake_mvtec):
    root, split_file = fake_mvtec
    _, val, _ = build_datasets(root, "toy", split_file)
    bad = val.samples[val.samples.label_index == 1]
    assert len(bad) > 0
    assert all(Path(p).exists() for p in bad.mask_path)


def test_unknown_category_raises(fake_mvtec):
    root, split_file = fake_mvtec
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        build_datasets(root, "nope", split_file)
