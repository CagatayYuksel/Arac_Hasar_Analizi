from hasar.evaluate_parts import split_image_dir, weakest_classes


def test_split_image_dir_resolves_relative_to_yaml(tmp_path):
    config = tmp_path / "configs" / "d.yaml"
    config.parent.mkdir()
    config.write_text("path: ../data/x\ntest: images/test\n", encoding="utf-8")
    assert split_image_dir(config, "test") == (tmp_path / "data" / "x" / "images" / "test").resolve()


def test_weakest_classes_sorted():
    per_class = {"a": 0.9, "b": 0.2, "c": 0.5}
    assert weakest_classes(per_class, k=2) == [("b", 0.2), ("c", 0.5)]


def test_weakest_classes_k_larger_than_len():
    per_class = {"a": 0.9, "b": 0.2, "c": 0.5}
    result = weakest_classes(per_class, k=10)
    assert len(result) == 3
    assert result[0] == ("b", 0.2)
