import json

import cv2
import numpy as np
import pytest

from hasar.data.coco_to_yolo import coco_to_yolo_seg

TRIANGLE = [10, 5, 50, 5, 50, 25]
CLASSES = ["dent", "scratch"]


def make_coco(tmp_path, annotations, categories=None, width=100, height=50, create_image=True):
    """100x50 piksellik tek görüntülü küçük bir COCO veri seti kurar."""
    images_dir = tmp_path / "src"
    images_dir.mkdir()
    if create_image:
        cv2.imwrite(str(images_dir / "a.jpg"), np.zeros((50, 100, 3), np.uint8))
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": width, "height": height}],
        "categories": categories or [{"id": 1, "name": "dent"}],
        "annotations": [
            {"id": i, "image_id": 1, "category_id": 1, **a} for i, a in enumerate(annotations)
        ],
    }
    coco_json = tmp_path / "instances.json"
    coco_json.write_text(json.dumps(coco), encoding="utf-8")
    return coco_json, images_dir


def convert(tmp_path, coco_json, images_dir):
    return coco_to_yolo_seg(coco_json, images_dir, tmp_path / "out", "train", CLASSES)


def label_lines(tmp_path):
    return (tmp_path / "out" / "labels" / "train" / "a.txt").read_text().splitlines()


def test_polygon_is_normalized(tmp_path):
    stats = convert(tmp_path, *make_coco(tmp_path, [{"segmentation": [TRIANGLE]}]))
    [line] = label_lines(tmp_path)
    assert line.split()[0] == "0"
    assert [float(v) for v in line.split()[1:]] == [0.1, 0.1, 0.5, 0.1, 0.5, 0.5]
    assert (stats.images, stats.instances, stats.skipped_instances) == (1, 1, 0)
    assert (tmp_path / "out" / "images" / "train" / "a.jpg").exists()


def test_class_id_follows_name_not_category_id(tmp_path):
    data = make_coco(
        tmp_path,
        [{"category_id": 7, "segmentation": [TRIANGLE]}],
        categories=[{"id": 7, "name": "scratch"}],
    )
    convert(tmp_path, *data)
    assert label_lines(tmp_path)[0].split()[0] == "1"


def test_unknown_category_raises(tmp_path):
    data = make_coco(
        tmp_path, [{"segmentation": [TRIANGLE]}], categories=[{"id": 1, "name": "rust"}]
    )
    with pytest.raises(ValueError, match="rust"):
        convert(tmp_path, *data)


def test_multipart_instance_stays_one_line(tmp_path):
    second = [60, 30, 90, 30, 90, 45]
    stats = convert(tmp_path, *make_coco(tmp_path, [{"segmentation": [TRIANGLE, second]}]))
    assert len(label_lines(tmp_path)) == 1
    assert stats.instances == 1


def test_coordinates_are_clipped(tmp_path):
    outside = [-10, -5, 120, 5, 50, 80]
    convert(tmp_path, *make_coco(tmp_path, [{"segmentation": [outside]}]))
    values = [float(v) for v in label_lines(tmp_path)[0].split()[1:]]
    assert values == [0.0, 0.0, 1.0, 0.1, 0.5, 1.0]


def test_rle_and_degenerate_are_counted(tmp_path):
    rle = {"counts": [5000], "size": [50, 100]}
    stats = convert(
        tmp_path,
        *make_coco(tmp_path, [{"segmentation": rle}, {"segmentation": [[1, 1, 2, 2]]}]),
    )
    assert stats.skipped_instances == 2
    assert stats.instances == 0
    assert label_lines(tmp_path) == []


def test_image_without_annotations_gets_empty_label(tmp_path):
    stats = convert(tmp_path, *make_coco(tmp_path, []))
    assert label_lines(tmp_path) == []
    assert stats.images == 1


def test_size_mismatch_raises(tmp_path):
    data = make_coco(tmp_path, [], width=50, height=100)  # döndürülmüş boyut
    with pytest.raises(ValueError, match="a.jpg"):
        convert(tmp_path, *data)


def test_missing_image_raises(tmp_path):
    data = make_coco(tmp_path, [], create_image=False)
    with pytest.raises(FileNotFoundError):
        convert(tmp_path, *data)


def test_refuses_to_overwrite_split(tmp_path):
    data = make_coco(tmp_path, [{"segmentation": [TRIANGLE]}])
    convert(tmp_path, *data)
    with pytest.raises(FileExistsError):
        convert(tmp_path, *data)
