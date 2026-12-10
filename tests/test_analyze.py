from types import SimpleNamespace

import numpy as np
import pytest

from hasar.analyze import Detection, analyze, detections_from_result, severity


def box(label, top, left, bottom, right, confidence=1.0, shape=(100, 100)):
    mask = np.zeros(shape, bool)
    mask[top:bottom, left:right] = True
    return Detection(label, mask, confidence)


@pytest.mark.parametrize(
    "percent, expected",
    [(0.1, "hafif"), (4.99, "hafif"), (5.0, "orta"), (19.99, "orta"), (20.0, "ağır"), (100, "ağır")],
)
def test_severity_thresholds(percent, expected):
    assert severity(percent) == expected


def test_damage_goes_to_most_overlapping_part_with_percent():
    parts = [box("front_door", 0, 0, 100, 50), box("back_door", 0, 50, 100, 100)]
    damage = box("dent", 0, 40, 10, 80, confidence=0.7)  # 100 px önde, 300 px arkada
    [finding] = analyze([damage], parts).findings
    assert (finding.damage, finding.part, finding.confidence) == ("dent", "back_door", 0.7)
    assert finding.percent == pytest.approx(6.0)  # 300 / 5000
    assert finding.severity == "orta"


def test_damage_without_part_is_still_reported():
    [finding] = analyze([box("dent", 0, 0, 10, 10)], [box("hood", 50, 50, 90, 90)]).findings
    assert (finding.part, finding.percent, finding.severity) == (None, None, None)


def test_barely_touching_part_is_not_assigned():
    parts = [box("hood", 0, 0, 10, 10)]
    damage = box("scratch", 9, 9, 40, 40)  # alanının binde biri parçada
    assert analyze([damage], parts).findings[0].part is None


def test_tie_prefers_the_smaller_part():
    parts = [box("front_door", 0, 0, 100, 100), box("left_mirror", 0, 0, 20, 20)]
    [finding] = analyze([box("crack", 0, 0, 10, 10)], parts).findings
    assert finding.part == "left_mirror"
    assert finding.percent == pytest.approx(25.0)


def test_object_class_is_not_treated_as_a_part():
    parts = [box("object", 0, 0, 20, 20), box("hood", 0, 0, 100, 100)]
    assert analyze([box("dent", 0, 0, 10, 10)], parts).findings[0].part == "hood"


def test_part_summary_does_not_count_overlapping_damage_twice():
    parts = [box("hood", 0, 0, 100, 100)]
    damages = [box("dent", 0, 0, 20, 20), box("scratch", 10, 0, 30, 20)]
    [summary] = analyze(damages, parts).parts
    assert summary.part == "hood"
    assert summary.damages == ["dent", "scratch"]
    assert summary.percent == pytest.approx(6.0)  # birleşim 600 px
    assert summary.severity == "orta"


def test_two_wheels_are_summarised_separately():
    parts = [box("wheel", 0, 0, 20, 20), box("wheel", 0, 50, 20, 70)]
    damages = [box("tire flat", 0, 0, 20, 20), box("scratch", 0, 50, 2, 70)]
    summaries = analyze(damages, parts).parts
    assert [s.percent for s in summaries] == [pytest.approx(100.0), pytest.approx(10.0)]


def test_empty_damage_mask_is_ignored():
    empty = Detection("dent", np.zeros((100, 100), bool))
    assert analyze([empty], []).findings == []


def test_mask_size_mismatch_raises():
    with pytest.raises(ValueError):
        analyze([box("dent", 0, 0, 5, 5)], [box("hood", 0, 0, 5, 5, shape=(50, 50))])


def test_detections_from_result_draws_polygons_at_original_size():
    square = np.array([[10, 10], [29, 10], [29, 19], [10, 19]], dtype=np.float32)
    result = SimpleNamespace(
        orig_shape=(40, 60),
        names={3: "hood"},
        masks=SimpleNamespace(xy=[square, np.zeros((0, 2), np.float32)]),
        boxes=SimpleNamespace(cls=[3.0, 3.0], conf=[0.8, 0.5]),
    )
    [detection] = detections_from_result(result)  # boş çokgen atlanır
    assert (detection.label, detection.confidence) == ("hood", pytest.approx(0.8))
    assert detection.mask.shape == (40, 60)
    assert detection.mask.sum() == 200


def test_detections_from_result_without_masks():
    result = SimpleNamespace(orig_shape=(40, 60), names={}, masks=None, boxes=None)
    assert detections_from_result(result) == []
