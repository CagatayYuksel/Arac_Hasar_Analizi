import numpy as np

from hasar.data.explore import class_distribution, draw_polygons, load_class_names

POLYGON = "0 0.1 0.1 0.5 0.1 0.5 0.5\n"


def test_class_distribution_counts(tmp_path):
    (tmp_path / "x.txt").write_text(POLYGON + "1 0.2 0.2 0.6 0.2 0.6 0.6\n")
    (tmp_path / "y.txt").write_text("0 0.3 0.3 0.7 0.3 0.7 0.7\n")
    (tmp_path / "empty.txt").write_text("")
    assert class_distribution(tmp_path, ["a", "b", "c"]) == {"a": 2, "b": 1, "c": 0}


def test_draw_polygons_returns_copy(tmp_path):
    label = tmp_path / "l.txt"
    label.write_text(POLYGON)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_polygons(image, label, ["a"])
    assert out.shape == image.shape
    assert image.sum() == 0  # girdi değişmedi
    assert out.sum() > 0  # çıktıya çizim yapıldı


def test_draw_polygons_empty_label_unchanged(tmp_path):
    label = tmp_path / "l.txt"
    label.write_text("")
    image = np.full((50, 50, 3), 7, dtype=np.uint8)
    out = draw_polygons(image, label, ["a"])
    assert np.array_equal(out, image)
    assert out is not image


def test_draw_polygons_ignores_malformed_lines(tmp_path):
    label = tmp_path / "l.txt"
    label.write_text("0 0.1 0.1\n" + POLYGON)  # ilk satır eksik koordinat
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_polygons(image, label, ["a"])
    assert out.sum() > 0


def test_load_class_names_ordered(tmp_path):
    yaml_file = tmp_path / "d.yaml"
    yaml_file.write_text("names:\n  1: b\n  0: a\n  2: c\n", encoding="utf-8")
    assert load_class_names(yaml_file) == ["a", "b", "c"]
