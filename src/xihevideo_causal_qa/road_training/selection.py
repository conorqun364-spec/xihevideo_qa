"""Validation-only operating-point selection under a fixed false-positive budget."""
from collections import defaultdict
from itertools import groupby
import math

from .evaluation import iou


def person_operating_points(targets: dict, predictions: dict) -> list[dict]:
    if not predictions.keys() <= targets.keys():
        raise ValueError('Predictions contain unknown image IDs')
    truth = {key: [box for cls, box in rows if cls == 0] for key, rows in targets.items()}
    total = sum(map(len, truth.values()))
    if not total:
        raise ValueError('Person selection requires labeled people')
    detections = []
    for key, objects in predictions.items():
        for obj in objects:
            cls, score, box = obj['class_id'], obj['confidence'], obj['bbox']
            if (cls not in (0, 1) or len(box) != 4 or
                    not all(math.isfinite(v) for v in [score, *box]) or
                    not 0 <= score <= 1 or box[0] > box[2] or box[1] > box[3]):
                raise ValueError('Invalid prediction')
            if cls == 0:
                detections.append((score, key, box))
    detections.sort(key=lambda row: (-row[0], row[1]))
    used, rows, tp, count = defaultdict(set), [], 0, 0
    if not detections or detections[0][0] < 1:
        rows.append(dict(confidence=1., true_positives=0, false_positives=0,
                         false_negatives=total, precision=0., recall=0.))
    for score, group in groupby(detections, key=lambda row: row[0]):
        for _, key, box in group:
            overlaps = [(iou(box, target), index) for index, target in enumerate(truth[key])
                        if index not in used[key]]
            available = [(overlap, index) for overlap, index in overlaps if overlap + 1e-12 >= .5]
            if available:
                # Match evaluator's first target on equal IoU.
                used[key].add(max(available, key=lambda pair: (pair[0], -pair[1]))[1])
                tp += 1
            count += 1
        rows.append(dict(confidence=score, true_positives=tp, false_positives=count-tp,
                         false_negatives=total-tp, precision=tp/count, recall=tp/total))
    return sorted(rows, key=lambda row: row['confidence'])


def select_person_threshold(rows: list[dict], baseline: dict, *, split: str) -> dict | None:
    if split != 'val':
        raise ValueError('Thresholds must be selected using validation only')
    eligible = [row for row in rows
                if row['false_positives'] <= baseline['false_positives']
                and row['precision'] >= baseline['precision'] - .01]
    return max(eligible, key=lambda row: (row['recall'], row['precision'], row['confidence'])) if eligible else None
