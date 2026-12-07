from hasar.evaluate_parts import weakest_classes


def test_weakest_classes_sorted():
    per_class = {"a": 0.9, "b": 0.2, "c": 0.5}
    assert weakest_classes(per_class, k=2) == [("b", 0.2), ("c", 0.5)]


def test_weakest_classes_k_larger_than_len():
    per_class = {"a": 0.9, "b": 0.2, "c": 0.5}
    result = weakest_classes(per_class, k=10)
    assert len(result) == 3
    assert result[0] == ("b", 0.2)
