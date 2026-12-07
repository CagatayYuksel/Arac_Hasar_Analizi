from pathlib import Path
from hasar.data.verify_dataset import source_id, verify_yolo_dataset

POLYGON = "0 0.1 0.1 0.5 0.1 0.5 0.5\n"

def make_pair(root: Path, split: str, name: str, label_text: str | None = POLYGON):
    """
    Sahte bir görüntü ve etiket çifti oluşturur. label_text = None -> etiket dosyası yok."""
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (root / "images" / split / f"{name}.jpg").write_bytes(b"x")
    if label_text is not None:
        (root / "labels" / split / f"{name}.txt").write_text(label_text)

def test_source_id():
    assert source_id("car10_jpg.rf.abc.jpg")=="car10_jpg"
    assert source_id("plain.jpg")=="plain"

def test_counts_images_per_split(tmp_path):
    make_pair(tmp_path, "train", "a")
    make_pair(tmp_path, "train", "b")
    make_pair(tmp_path, "val", "c")
    report = verify_yolo_dataset(tmp_path, num_classes=3)
    assert report.images == {"train": 2, "val": 1}

def test_missing_label_reported(tmp_path):
    make_pair(tmp_path, "train", "a", label_text=None)
    report = verify_yolo_dataset(tmp_path, num_classes=3)
    assert report.missing_labels == ["a.jpg"]


def test_empty_label_counted_not_error(tmp_path):
    make_pair(tmp_path, "train", "a", label_text="")
    report = verify_yolo_dataset(tmp_path, num_classes=3)
    assert report.empty_labels == 1
    assert report.missing_labels == []


def test_bad_class_id_reported(tmp_path):
    make_pair(tmp_path, "train", "a", label_text="7 0.1 0.1 0.5 0.1 0.5 0.5\n")
    report = verify_yolo_dataset(tmp_path, num_classes=3)
    assert report.bad_class_ids == ["a.txt"]


def test_cross_split_duplicate_reported(tmp_path):
    make_pair(tmp_path, "train", "car10_jpg.rf.aaa")
    make_pair(tmp_path, "val", "car10_jpg.rf.bbb")
    report = verify_yolo_dataset(tmp_path, num_classes=3)
    assert report.cross_split_duplicates == ["car10_jpg"]


def test_path_with_spaces(tmp_path):
    root = tmp_path / "Arac Hasar Analizi"
    make_pair(root, "train", "a")
    report = verify_yolo_dataset(root, num_classes=3)
    assert report.images == {"train": 1}

