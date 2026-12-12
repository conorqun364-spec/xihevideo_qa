import importlib

import pytest


def evaluator():
    name = 'xihevideo_causal_qa.road_training.evaluation'
    assert importlib.util.find_spec(name), 'shared road evaluation is missing'
    return importlib.import_module(name)


def prediction(cls=0, score=.9, box=None):
    return dict(class_id=cls, confidence=score, bbox=box or [0, 0, 1, 1])


def test_perfect_detection_has_perfect_ap():
    result = evaluator().score_detections(
        {'a': [(0, [0, 0, 1, 1]), (1, [0, 0, 1, 1])]},
        {'a': [prediction(), prediction(1)]},
    )
    assert result['map50_95'] == pytest.approx(1)
    assert result['classes']['person']['recall'] == 1


def test_duplicate_detection_counts_as_false_positive():
    result = evaluator().score_detections({'a': [(0, [0, 0, 1, 1])]}, {'a': [prediction(), prediction()]})
    assert result['classes']['person']['precision'] == .5
    assert result['classes']['person']['false_positives'] == 1
    assert result['classes']['vehicle']['ap50'] is None


def test_high_confidence_false_positive_reduces_ap():
    result = evaluator().score_detections({'a': [(0, [0, 0, 1, 1])], 'negative': []},
                                        {'a': [prediction(score=.8)], 'negative': [prediction(score=.9)]})
    assert result['classes']['person']['ap50'] == pytest.approx(.5)


def test_missed_objects_and_wrong_classes_are_not_matches():
    result = evaluator().score_detections({'a': [(0, [0, 0, 1, 1])]}, {'a': [prediction(1)]})
    assert result['map50'] == 0
    assert result['classes']['person']['false_negatives'] == 1
    assert result['classes']['vehicle']['false_positives'] == 1


def test_low_confidence_target_affects_ap_but_not_operating_recall():
    result = evaluator().score_detections({'a': [(0, [0, 0, 1, 1])]}, {'a': [prediction(score=.1)]}, confidence=.25)
    assert result['classes']['person']['ap50'] == 1
    assert result['classes']['person']['recall'] == 0


def test_matching_uses_unmatched_ground_truth_at_each_iou_threshold():
    targets = {'a': [(0, [0, 0, 1, 1]), (0, [.1, 0, 1.1, 1])]}
    result = evaluator().score_detections(targets, {'a': [prediction(), prediction(box=[.1, 0, 1.1, 1])]})
    assert result['map50_95'] == 1


def test_coco_mapping_uses_names_and_excludes_cycles():
    mapping = evaluator().class_mapping({0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}, 'coco')
    assert mapping == {0: 0, 2: 1, 5: 1, 7: 1}
    assert evaluator().class_mapping({0: 'person', 1: 'vehicle'}, 'road') == {0: 0, 1: 1}
    with pytest.raises(ValueError):
        evaluator().class_mapping({0: 'vehicle', 1: 'person'}, 'road')


def test_rejects_nonfinite_prediction_and_unknown_image():
    with pytest.raises(ValueError):
        evaluator().score_detections({'a': []}, {'a': [prediction(score=float('nan'))]})
    with pytest.raises(ValueError):
        evaluator().score_detections({'a': []}, {'other': [prediction()]})


def test_zero_area_box_after_letterbox_clipping_is_false_positive():
    result = evaluator().score_detections({'a': [(0, [0, 0, 1, 1])]},
                                        {'a': [prediction(box=[0, 0, 0, .5])]})
    assert result['classes']['person']['false_positives'] == 1
    assert result['classes']['person']['ap50'] == 0
