from pathlib import Path

import pytest

from hasar.data.resplit import resplit_by_source
from hasar.data.verify_dataset import source_id, verify_yolo_dataset

POLYGON = "0 0.1 0.1 0.5 0.1 0.5 0.5\n"


def make_leaky_dataset(root: Path, n_sources: int = 10, copies: int = 3) -> None:
    """Her kaynağın kopyaları kasıtlı olarak farklı bölümlere dağıtılır (sızıntı)."""
    splits = ["train", "val", "test"]
    for s in range(n_sources):
        for c in range(copies):
            split = splits[(s + c) % 3]
            name = f"car{s}_jpg.rf.v{c}"
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "images" / split / f"{name}.jpg").write_bytes(b"x")
            (root / "labels" / split / f"{name}.txt").write_text(POLYGON)


def names_per_split(root: Path) -> dict[str, list[str]]:
    return {
        d.name: sorted(p.name for p in d.iterdir())
        for d in sorted((root / "images").iterdir())
    }


def test_no_source_in_two_splits(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_leaky_dataset(src)
    assert verify_yolo_dataset(src, 3).cross_split_duplicates != []  # kurulum gerçekten sızıntılı
    resplit_by_source(src, dst)
    assert verify_yolo_dataset(dst, 3).cross_split_duplicates == []


def test_all_pairs_preserved(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_leaky_dataset(src)
    counts = resplit_by_source(src, dst)
    assert sum(counts.values()) == 30
    report = verify_yolo_dataset(dst, 3)
    assert sum(report.images.values()) == 30
    assert report.missing_labels == []


def test_deterministic_with_seed(tmp_path):
    src = tmp_path / "src"
    make_leaky_dataset(src)
    resplit_by_source(src, tmp_path / "a", seed=7)
    resplit_by_source(src, tmp_path / "b", seed=7)
    assert names_per_split(tmp_path / "a") == names_per_split(tmp_path / "b")


def test_ratios_approximate(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_leaky_dataset(src, n_sources=10)
    resplit_by_source(src, dst, ratios=(0.7, 0.15, 0.15))
    train_sources = {source_id(n) for n in names_per_split(dst)["train"]}
    assert len(train_sources) == 7


def test_non_empty_destination_rejected(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_leaky_dataset(src)
    dst.mkdir()
    (dst / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        resplit_by_source(src, dst)
