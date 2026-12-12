import importlib

import pytest


def selection():
    name = 'xihevideo_causal_qa.road_training.selection'
    assert importlib.util.find_spec(name), 'validation-only selection helper is missing'
    return importlib.import_module(name)


def test_threshold_curve_matches_evaluator_including_duplicates_and_ties():
    from xihevideo_causal_qa.road_training.evaluation import score_detections
    targets = {'a': [(0, [0, 0, 1, 1])], 'b': [(0, [0, 0, 1, 1])], 'empty': []}
    def box(score):
        return dict(class_id=0, confidence=score, bbox=[0, 0, 1, 1])
    predictions = {'a': [box(.8), box(.8)], 'b': [box(.3)], 'empty': [box(.4)]}
    rows = selection().person_operating_points(targets, predictions)
    assert [r['confidence'] for r in rows] == [.3, .4, .8, 1.0]
    for row in rows:
        expected = score_detections(targets, predictions, confidence=row['confidence'])['classes']['person']
        for key in ['true_positives', 'false_positives', 'false_negatives', 'precision', 'recall']:
            assert row[key] == expected[key]


def test_selection_maximizes_recall_without_increasing_false_positives():
    baseline = dict(precision=.75, recall=.5, false_positives=3)
    rows = [dict(confidence=.2, precision=.8, recall=.9, false_positives=4),
            dict(confidence=.3, precision=.78, recall=.7, false_positives=3),
            dict(confidence=.4, precision=.9, recall=.6, false_positives=1)]
    assert selection().select_person_threshold(rows, baseline, split='val')['confidence'] == .3


def test_selection_rejects_test_split_and_does_not_relax_empty_gate():
    baseline = dict(precision=.9, recall=.8, false_positives=1)
    rows = [dict(confidence=.2, precision=.88, recall=.9, false_positives=1)]
    with pytest.raises(ValueError, match='validation'):
        selection().select_person_threshold(rows, baseline, split='test')
    assert selection().select_person_threshold(rows, baseline, split='val') is None


def test_empty_predictions_keep_zero_recall():
    rows = selection().person_operating_points({'a': [(0, [0, 0, 1, 1])]}, {'a': []})
    assert len(rows) == 1 and rows[0]['recall'] == 0 and rows[0]['false_positives'] == 0
