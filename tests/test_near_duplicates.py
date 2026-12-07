import cv2
import numpy as np

from hasar.data.near_duplicates import find_cross_split_near_duplicates


def left_half_white():
    image = np.zeros((120, 160, 3), np.uint8)
    image[:, :80] = 255
    return image


def top_half_white():
    image = np.zeros((120, 160, 3), np.uint8)
    image[:60, :] = 255
    return image


def save(root, split, name, image, **kwargs):
    folder = root / "images" / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    cv2.imwrite(str(path), image, kwargs.get("params", []))
    return path


def test_resized_recompressed_copy_across_splits_is_found(tmp_path):
    original = save(tmp_path, "train", "a.png", left_half_white())
    copy = save(
        tmp_path,
        "test",
        "b.jpg",
        cv2.resize(left_half_white(), (80, 60)),
        params=[cv2.IMWRITE_JPEG_QUALITY, 50],
    )
    [(first, second, distance)] = find_cross_split_near_duplicates(tmp_path)
    assert {first, second} == {original, copy}
    assert distance <= 4


def test_different_images_are_not_reported(tmp_path):
    save(tmp_path, "train", "a.png", left_half_white())
    save(tmp_path, "test", "b.png", top_half_white())
    assert find_cross_split_near_duplicates(tmp_path) == []


def test_copies_within_one_split_are_ignored(tmp_path):
    save(tmp_path, "train", "a.png", left_half_white())
    save(tmp_path, "train", "b.png", left_half_white())
    assert find_cross_split_near_duplicates(tmp_path) == []
