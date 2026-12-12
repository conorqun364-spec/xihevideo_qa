"""Shared two-class AP101 protocol for baseline and fine-tuned detectors.

Confidence-ordered greedy, one-to-one matching at IoU .50:.05:.95.
101 recall-point interpolated AP, without COCO crowd/area/maxDet categories.
This is a project comparison metric, not the official MIO challenge evaluator.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict

from .common import NAMES

PROTOCOL = 'road-ap101-v1'


def class_mapping(names: dict | list, label_space: str) -> dict[int, int]:
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if label_space == 'road':
        if names != dict(enumerate(NAMES)):
            raise ValueError('Road checkpoint must have exactly person=0, vehicle=1')
        return {0: 0, 1: 1}
    if label_space != 'coco':
        raise ValueError('label_space must be road or coco')
    wanted = {'person': 0, 'car': 1, 'bus': 1, 'truck': 1}
    if not wanted.keys() <= set(names.values()):
        raise ValueError('COCO baseline needs person, car, bus and truck classes')
    return {key: wanted[name] for key, name in names.items() if name in wanted}


def iou(a, b) -> float:
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _average_precision(matches: list[bool], total: int) -> float:
    if not matches:
        return 0.0
    tp = 0
    precisions, recalls = [], []
    for index, matched in enumerate(matches, 1):
        tp += matched
        precisions.append(tp / index)
        recalls.append(tp / total)
    for index in range(len(precisions)-2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index+1])
    result = 0.0
    for step in range(101):
        index = bisect.bisect_left(recalls, step / 100)
        result += precisions[index] if index < len(precisions) else 0
    return result / 101


def score_detections(targets: dict, predictions: dict, *, confidence: float = .25) -> dict:
    if not 0 <= confidence <= 1 or not predictions.keys() <= targets.keys():
        raise ValueError('Invalid confidence or predictions for an unknown image')
    by_class = defaultdict(list)
    for image_id, objects in predictions.items():
        for detection in objects:
            cls, score, box = detection['class_id'], detection['confidence'], detection['bbox']
            if cls not in (0, 1) or len(box) != 4 or not all(math.isfinite(x) for x in [score, *box]):
                raise ValueError('Invalid prediction class/coordinates/score')
            # Letterbox padding can clip a real runtime prediction to zero area.
            # Keep it as a false positive (IoU zero), as with any unmatched box.
            if not 0 <= score <= 1 or box[0] > box[2] or box[1] > box[3]:
                raise ValueError('Invalid prediction box or confidence')
            by_class[cls].append((score, image_id, box))
    classes = {}
    for cls, name in enumerate(NAMES):
        ground_truth = {key: [box for target_cls, box in rows if target_cls == cls] for key, rows in targets.items()}
        total = sum(len(rows) for rows in ground_truth.values())
        detections = sorted(by_class[cls], key=lambda row: (-row[0], row[1]))
        # Cache overlaps: reuse at all ten IoU thresholds.
        overlaps = [[iou(box, target) for target in ground_truth[key]] for _, key, box in detections]
        aps, operating_tp, operating_count = [], 0, sum(score >= confidence for score, _, _ in detections)
        for step in range(10):
            threshold = .5 + step * .05
            used = defaultdict(set)
            matches = []
            for (score, key, _), candidates in zip(detections, overlaps):
                available = [index for index, overlap in enumerate(candidates)
                             if index not in used[key] and overlap + 1e-12 >= threshold]
                matched = bool(available)
                if matched:
                    used[key].add(max(available, key=lambda index: candidates[index]))
                matches.append(matched)
                if step == 0 and score >= confidence:
                    operating_tp += matched
            aps.append(_average_precision(matches, total) if total else None)
        classes[name] = dict(ground_truth=total, predictions=len(detections), true_positives=operating_tp,
                             false_positives=operating_count-operating_tp, false_negatives=total-operating_tp,
                             precision=operating_tp/operating_count if operating_count else 0.0,
                             recall=operating_tp/total if total else None,
                             ap50=aps[0], ap50_95=sum(aps)/10 if total else None)
    measured = [row for row in classes.values() if row['ground_truth']]
    return dict(protocol=PROTOCOL, confidence=confidence, classes=classes,
                map50=sum(row['ap50'] for row in measured)/len(measured) if measured else None,
                map50_95=sum(row['ap50_95'] for row in measured)/len(measured) if measured else None)
