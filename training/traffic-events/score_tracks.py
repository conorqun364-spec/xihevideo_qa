"""Evaluate one annotated source sequence on an explicit source-frame grid."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


def similarities(truth_boxes, predicted_boxes):
    left = np.asarray(list(truth_boxes.values()), dtype=float).reshape(-1, 1, 4)
    right = np.asarray(list(predicted_boxes.values()), dtype=float).reshape(1, -1, 4)
    overlap = (np.minimum(left[..., 2:], right[..., 2:]) -
               np.maximum(left[..., :2], right[..., :2])).clip(min=0).prod(axis=2)
    area_left = (left[..., 2:] - left[..., :2]).prod(axis=2)
    area_right = (right[..., 2:] - right[..., :2]).prod(axis=2)
    return overlap / (area_left + area_right - overlap)


def score_sequence(truth, prediction, threshold, *, maximum_gap_pts=None, hota=False):
    """Truth keys include every reviewed PTS, even frames with zero visible vehicles."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    pairs, open_ranges, mapping = Counter(), {}, []
    last_identity, unmatched_since = {}, {}
    longest_break = switches = fragments = tp = gt_total = pred_total = 0
    ref_ids = sorted({name for frame in truth.values() for name in frame})
    track_ids = sorted({name for pts in truth for name in prediction.get(pts, {})})
    ref_index = {name: i for i, name in enumerate(ref_ids)}
    track_index = {name: i for i, name in enumerate(track_ids)}
    history = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    previous_pts = None
    for pts in sorted(truth):
        gt, found = truth[pts], prediction.get(pts, {})
        objects, tracks = list(gt), list(found)
        matrix = similarities(gt, found)
        if hota:
            history["gt_ids"].append(np.array([ref_index[k] for k in objects], dtype=int))
            history["tracker_ids"].append(np.array([track_index[k] for k in tracks], dtype=int))
            history["similarity_scores"].append(matrix)
        valid = matrix >= threshold
        for i, j in zip(*np.nonzero(valid), strict=True):
            pairs[objects[i], tracks[j]] += 1
        # Maximize the number of valid pairs first, then the total IoU.
        bonus = min(matrix.shape) + 1
        rows, cols = linear_sum_assignment(np.where(valid, bonus + matrix, 0.), maximize=True)
        matched = {tracks[j]: objects[i] for i, j in zip(rows, cols, strict=True) if valid[i, j]}
        tp += len(matched)
        gt_total += len(gt)
        pred_total += len(found)
        gap = previous_pts is not None and maximum_gap_pts is not None and pts - previous_pts > maximum_gap_pts
        if gap:
            open_ranges.clear()
            last_identity.clear()
            unmatched_since.clear()
        for track in list(open_ranges):
            if matched.get(track) != open_ranges[track]["object_id"]:
                del open_ranges[track]
        for track, obj in matched.items():
            if obj in last_identity and last_identity[obj] != track:
                switches += 1
            if obj in unmatched_since and obj in last_identity:
                fragments += 1
            unmatched_since.pop(obj, None)
            last_identity[obj] = track
            if track not in open_ranges:
                interval = dict(track_id=track, object_id=obj, start_pts=pts, end_pts=pts)
                mapping.append(interval)
                open_ranges[track] = interval
            open_ranges[track]["end_pts"] = pts
        for obj in set(unmatched_since) - gt.keys():
            del unmatched_since[obj]
        for obj in gt.keys() - set(matched.values()):
            unmatched_since.setdefault(obj, pts)
            longest_break = max(longest_break, pts - unmatched_since[obj])
        previous_pts = pts
    counts = np.zeros((len(ref_ids), len(track_ids)), dtype=int)
    for (obj, track), n in pairs.items():
        counts[ref_index[obj], track_index[track]] = n
    rows, cols = linear_sum_assignment(counts, maximize=True)
    idtp = int(counts[rows, cols].sum())
    report = dict(tp=tp, fp=pred_total - tp, fn=gt_total - tp, evaluated_frames=len(truth),
                  precision=tp / pred_total if pred_total else None, recall=tp / gt_total if gt_total else None,
                  idtp=idtp, idfp=pred_total - idtp, idfn=gt_total - idtp,
                  idf1=2 * idtp / (gt_total + pred_total) if gt_total + pred_total else None,
                  id_switches=switches, fragments=fragments, longest_visible_unmatched_span_pts=longest_break)
    if hota:
        from trackeval.metrics import HOTA
        values = HOTA().eval_sequence(dict(**history, num_gt_dets=gt_total, num_tracker_dets=pred_total,
                                           num_gt_ids=len(ref_ids), num_tracker_ids=len(track_ids),
                                           num_timesteps=len(truth)))
        report["hota"] = float(np.mean(values["HOTA"]))
    return report, mapping


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or type(row["pts"]) is not int:
                    raise ValueError("expected an object and integer pts")
                raw_tb = row["time_base"]
                if isinstance(raw_tb, list):
                    if len(raw_tb) != 2 or not all(type(x) is int for x in raw_tb):
                        raise ValueError("invalid time_base")
                    tb = Fraction(*raw_tb)
                else:
                    tb = Fraction(raw_tb)
                source = tuple(row[k] for k in ("camera_id", "source_video_id", "source_sha256"))
                if not all(isinstance(k, str) and k.strip() for k in source) or tb <= 0:
                    raise ValueError("invalid source identity or time_base")
                if not re.fullmatch(r"[0-9a-fA-F]{64}", source[2]):
                    raise ValueError("expected video SHA-256")
            except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
                raise ValueError(f"{path}:{index}: {exc}") from exc
            yield (*source, tb), row


def frame_grid(path, *, expected_source=None):
    observed = {}
    previous = None
    for identity, frame in read_rows(path):
        if expected_source is None:
            expected_source = identity
        if identity != expected_source:
            raise ValueError(f"{path}: source or time base changed")
        pts = frame["pts"]
        if previous is not None and pts <= previous:
            raise ValueError(f"{path}: frame grid is not strictly ordered at {pts}")
        previous = pts
        status = frame.get("status")
        if status not in {"ok", "error"}:
            raise ValueError(f"{path}: expected frame status ok/error")
        observed[pts] = status
    if not observed:
        raise ValueError(f"Empty frame grid: {path}")
    return observed, expected_source


def load_boxes(path, source, frame_status, keep_pts):
    frames = {}
    for identity, row in read_rows(path):
        pts = row["pts"]
        if identity != source or frame_status.get(pts) != "ok":
            raise ValueError(f"{path}: source/coverage mismatch at {pts}")
        if not row.get("observed", True) or pts not in keep_pts:
            continue
        track = row["track_id"]
        if type(track) not in (str, int) or not str(track).strip():
            raise ValueError(f"{path}: invalid track id at {pts}")
        x1, y1, x2, y2 = row["bbox_xyxy"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"{path}: invalid normalized box at {pts}")
        objects = frames.setdefault(pts, {})
        if str(track) in objects:
            raise ValueError(f"{path}: duplicate track {track} at {pts}")
        objects[str(track)] = (x1, y1, x2, y2)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("annotated-frames", "truth", "frames", "tracks", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--iou", type=float, default=.5)
    parser.add_argument("--max-gap-seconds", type=Fraction, default=Fraction(1))
    parser.add_argument("--hota", action="store_true", help="Requires the optional TrackEval package")
    args = parser.parse_args()
    if args.max_gap_seconds <= 0 or not 0 < args.iou <= 1:
        parser.error("Invalid max-gap-seconds or iou")
    if args.output.exists():
        parser.error("Output directory already exists")
    annotations, source = frame_grid(args.annotated_frames)
    seen, _ = frame_grid(args.frames, expected_source=source)
    sampled = {pts for pts, status in annotations.items() if status == "ok"}
    if not sampled:
        parser.error("No reviewed source frames")
    truth = load_boxes(args.truth, source, annotations, sampled)
    tracks = load_boxes(args.tracks, source, seen, sampled)
    for pts in sampled:
        truth.setdefault(pts, {})
    report, mapping = score_sequence(truth, tracks, args.iou,
                                     maximum_gap_pts=args.max_gap_seconds / source[-1], hota=args.hota)
    report.update(camera_id=source[0], source_video_id=source[1], source_sha256=source[2],
                  time_base=str(source[-1]), iou_threshold=args.iou,
                  failed_or_unexamined=sum(seen.get(pts) != "ok" for pts in sampled),
                  longest_visible_unmatched_span_seconds=float(report["longest_visible_unmatched_span_pts"] * source[-1]))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (args.output / "object-map-candidates.jsonl").open("x", encoding="utf-8") as out:
        for item in mapping:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
