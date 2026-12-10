from collections import Counter
from pathlib import Path

import pytest

from inspection.data.splits import (
    build_rows,
    defect_type_of,
    list_test_images,
    read_split_csv,
    stratified_split,
    write_split_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = REPO_ROOT / "splits" / "mvtec_ad_splits.csv"
DATA_ROOT = REPO_ROOT / "data" / "mvtec_ad"


def fake_paths() -> list[str]:
    """A small fake 'bottle' test set: 20 good, 10 broken_large, 7 contamination, 1 rare."""
    counts = {"good": 20, "broken_large": 10, "contamination": 7, "rare": 1}
    return [f"bottle/test/{t}/{i:03d}.png" for t, n in counts.items() for i in range(n)]


def test_split_is_disjoint_and_complete():
    paths = fake_paths()
    val, test = stratified_split(paths, 0.35, seed=42)
    assert set(val).isdisjoint(test)
    assert sorted(val + test) == sorted(paths)


def test_split_is_stratified():
    val, test = stratified_split(fake_paths(), 0.35, seed=42)
    val_types = Counter(defect_type_of(p) for p in val)
    test_types = Counter(defect_type_of(p) for p in test)
    # every type with >= 2 images appears on both sides
    for t in ("good", "broken_large", "contamination"):
        assert val_types[t] >= 1 and test_types[t] >= 1
    assert val_types["good"] == 7  # round(20 * 0.35)


def test_split_is_reproducible_and_order_independent():
    paths = fake_paths()
    assert stratified_split(paths, seed=1) == stratified_split(list(reversed(paths)), seed=1)
    assert stratified_split(paths, seed=1) != stratified_split(paths, seed=2)


def test_bad_fraction_raises():
    with pytest.raises(ValueError):
        stratified_split(fake_paths(), 1.0)


def test_csv_round_trip_and_labels(tmp_path):
    rows = build_rows("bottle", fake_paths(), 0.35, 42)
    out = tmp_path / "splits.csv"
    write_split_csv(rows, out)
    back = read_split_csv(out)
    assert sorted(back, key=lambda r: r.path) == sorted(rows, key=lambda r: r.path)
    assert all(r.label == (0 if r.defect_type == "good" else 1) for r in back)


def test_list_test_images_reads_folder(tmp_path):
    for p in fake_paths()[:3]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).touch()
    assert list_test_images(tmp_path, "bottle") == sorted(fake_paths()[:3])


@pytest.mark.skipif(not SPLIT_FILE.exists(), reason="split file not generated yet")
def test_committed_split_file_is_disjoint():
    rows = read_split_csv(SPLIT_FILE)
    val = {r.path for r in rows if r.split == "val"}
    test = {r.path for r in rows if r.split == "test"}
    assert val and test
    assert val.isdisjoint(test)
    assert all(not Path(r.path).is_absolute() for r in rows)


@pytest.mark.skipif(
    not (SPLIT_FILE.exists() and DATA_ROOT.exists()), reason="needs local data and split file"
)
def test_committed_split_covers_whole_test_set():
    rows = read_split_csv(SPLIT_FILE)
    for category in sorted({r.category for r in rows}):
        in_file = {r.path for r in rows if r.category == category}
        assert in_file == set(list_test_images(DATA_ROOT, category))
