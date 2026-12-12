"""Calibrate and evaluate fire/smoke event timing from exported original-PTS detections."""

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import deque
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from itertools import product
from pathlib import Path

from fire_utils import NAMES, read_json, write_json


CLASSES = tuple(NAMES)
DEFAULT_PROTOCOL = {
    "association_iou": 0.15, "truth_iou": 0.1, "max_association_gap_seconds": 0.6,
    "max_strong_gap_seconds": 0.5, "tail_grace_seconds": 0.0,
    "background_limit_per_hour": 0.1,
}
DEFAULT_GRID = {
    "candidate_threshold": [0.1, 0.25], "confirmation_threshold": [0.45, 0.65],
    "min_duration_seconds": [0.25, 0.5, 1.0],
}
VERSION = 1
IDENTITY_KEYS = ("source_video_id", "source_sha256", "camera_id", "group_id")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, low=0.0, high=math.inf):
    require(type(value) in (int, float) and math.isfinite(value)
            and low <= value <= high, f"invalid {name}: {value!r}")
    return value


def integer(value, name):
    require(type(value) is int, f"{name} must be an integer")
    return value


def identifier(value, name):
    require(isinstance(value, str) and bool(value.strip()), f"missing {name}")
    return value


def digest(value, name):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            f"{name} must be a lowercase SHA-256 digest")
    return value


def time_base(value):
    require(isinstance(value, list) and len(value) == 2
            and all(type(n) is int and n > 0 for n in value), "invalid time_base")
    return Fraction(*value)


def checked_box(value):
    require(isinstance(value, list) and len(value) == 4, "expected xyxy")
    x1, y1, x2, y2 = (number(x, "xyxy coordinate", 0, 1) for x in value)
    require(x1 < x2 and y1 < y2, "xyxy must have positive area")
    return (x1, y1, x2, y2)


def iou(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return intersection / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection)


def ticks(seconds, base):
    return Fraction(str(seconds)) / base


@dataclass(frozen=True, slots=True)
class Hit:
    frame_id: str
    pts: int
    score: float
    xyxy: tuple


@dataclass(slots=True)
class Frame:
    pts: int
    reset: bool
    hits: dict


@dataclass(slots=True)
class Sequence:
    meta: dict
    base: Fraction
    frames: list
    coverage: dict
    truths: dict


def validate_truths(meta):
    require(isinstance(meta["events"], list), "events must be an exhaustive list")
    truths = {label: [] for label in CLASSES}
    ids = set()
    for truth in meta["events"]:
        event_id = identifier(truth["event_id"], "event_id")
        require(event_id not in ids, f"duplicate event_id {event_id}")
        ids.add(event_id)
        label = truth["class"]
        require(label in CLASSES, f"unknown truth class {label}")
        start = integer(truth["start_pts"], "start_pts")
        end = integer(truth["end_pts"], "end_pts")
        require(meta["start_pts"] <= start <= end <= meta["end_pts"], "truth outside sequence")
        latest = integer(truth.get("onset_latest_pts", start), "onset_latest_pts")
        require(start <= latest <= end, "invalid onset uncertainty interval")
        require(type(truth.get("left_truncated", False)) is bool, "invalid left_truncated")
        checked_box(truth["xyxy"])
        truths[label].append(truth)
    return truths


def load_sequence(meta, manifest, directory):
    """Load one recording at a time. Unreadable frames are explicit discontinuities."""
    base = time_base(meta["time_base"])
    start = integer(meta["start_pts"], "start_pts")
    end = integer(meta["end_pts"], "end_pts")
    require(end > start, "sequence end_pts must exceed start_pts")
    max_gap = math.floor(ticks(manifest["max_observation_gap_seconds"], base))
    truths = validate_truths(meta)
    frames, runs, gaps, errors = [], [], [], []
    frame_ids = set()
    sample_hash = hashlib.sha256()
    previous_pts = last_ok = previous_segment = None
    had_error = False
    path = directory / meta["frames"]
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                for name in ("source_video_id", "source_sha256"):
                    require(row[name] == meta[name], f"inconsistent {name}")
                if "camera_id" in row:
                    require(row["camera_id"] == meta["camera_id"], "inconsistent camera_id")
                for name in ("weights_sha256", "detector_profile_sha256", "collection_confidence"):
                    require(row[name] == manifest[name], f"inconsistent {name}")
                require(time_base(row["time_base"]) == base, "time_base changed")
                pts = integer(row["pts"], "PTS")
                require(start <= pts <= end and (previous_pts is None or pts > previous_pts),
                        "PTS must be within source bounds and strictly increasing")
                previous_pts = pts
                segment = None
                if "segment" in row:
                    segment = integer(row["segment"], "segment")
                    require(segment >= 0, "segment must be nonnegative")
                sample_hash.update(f"{pts} {row['status']} {segment}\n".encode("ascii"))
                frame_id = identifier(row["frame_id"], "frame_id")
                require(frame_id not in frame_ids, f"duplicate frame_id {frame_id}")
                frame_ids.add(frame_id)
                boxes = row["detections"]
                require(isinstance(boxes, list), "detections must be a list")
                if row["status"] == "error":
                    require(not boxes, "failed frame contains detections")
                    errors.append({"pts": pts, "frame_id": frame_id})
                    had_error = True
                    continue
                require(row["status"] == "ok", "unrecognized status")
                if last_ok is not None:
                    require((segment is None) == (previous_segment is None),
                            "segment must be consistently present on successful frames")
                hits = {label: [] for label in CLASSES}
                for box in boxes:
                    label = box["class"]
                    require(label in CLASSES, f"unknown class {label}")
                    score = number(box["score"], "score", 0, 1)
                    hits[label].append(Hit(frame_id, pts, score, checked_box(box["xyxy"])))
                segment_changed = last_ok is not None and segment != previous_segment
                reset = last_ok is None or had_error or segment_changed or pts - last_ok > max_gap
                if reset:
                    gap_start = start if last_ok is None else last_ok
                    if pts > gap_start:
                        if had_error:
                            reason = "failed_frame"
                        elif segment_changed:
                            reason = "segment_break"
                        else:
                            reason = "unchecked_prefix" if last_ok is None else "sample_interval"
                        gaps.append({"start_pts": gap_start, "end_pts": pts, "reason": reason})
                    runs.append([pts, pts])
                else:
                    runs[-1][1] = pts
                frames.append(Frame(pts, reset, hits))
                last_ok, previous_segment, had_error = pts, segment, False
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if last_ok is None or end > last_ok:
        gaps.append({"start_pts": start if last_ok is None else last_ok, "end_pts": end,
                     "reason": "failed_frame" if had_error else "unchecked_suffix"})
    observed = sum(right - left for left, right in runs)
    coverage = {
        "ok_frames": len(frames), "error_frames": errors, "observed_spans_pts": runs,
        "observed_span_seconds": float(observed * base),
        "gap_seconds": float((end - start - observed) * base), "gaps": gaps,
        "sample_status_sha256": sample_hash.hexdigest(),
    }
    return Sequence(meta, base, frames, coverage, truths)


@dataclass(frozen=True, slots=True)
class Rule:
    candidate_threshold: float
    confirmation_threshold: float
    min_duration_seconds: float

    def validate(self, floor):
        number(self.candidate_threshold, "candidate_threshold", floor, 1)
        number(self.confirmation_threshold, "confirmation_threshold", self.candidate_threshold, 1)
        number(self.min_duration_seconds, "min_duration_seconds")


@dataclass(slots=True)
class Event:
    event_id: str
    label: str
    first: Hit
    last: Hit
    confirmed: Hit | None = None
    strong_start: int | None = None
    last_strong: int | None = None
    hits: int = 0

    def update(self, hit, rule, duration_ticks, strong_gap):
        self.last = hit
        self.hits += 1
        if hit.score < rule.confirmation_threshold or self.confirmed is not None:
            return
        if self.last_strong is None or hit.pts - self.last_strong > strong_gap:
            self.strong_start = hit.pts
        elif hit.pts - self.strong_start >= duration_ticks:
            self.confirmed = hit
        self.last_strong = hit.pts


def aggregate(sequence, label, rule, protocol):
    max_gap = math.floor(ticks(protocol["max_association_gap_seconds"], sequence.base))
    strong_gap = math.floor(ticks(protocol["max_strong_gap_seconds"], sequence.base))
    duration = math.ceil(ticks(rule.min_duration_seconds, sequence.base))
    all_events, active = [], []
    for frame in sequence.frames:
        if frame.reset:
            active = []
        else:
            active = [e for e in active if frame.pts - e.last.pts <= max_gap]
        hits = [hit for hit in frame.hits[label] if hit.score >= rule.candidate_threshold]
        # Each spatial group can consume at most one box in a source frame.
        pairs = []
        for idx, event in enumerate(active):
            for j, hit in enumerate(hits):
                overlap = iou(event.last.xyxy, hit.xyxy)
                if overlap >= protocol["association_iou"]:
                    pairs.append((-overlap, -hit.score, idx, j))
        taken_events, taken_hits = set(), set()
        for _, _, idx, j in sorted(pairs):
            if idx not in taken_events and j not in taken_hits:
                active[idx].update(hits[j], rule, duration, strong_gap)
                taken_events.add(idx)
                taken_hits.add(j)
        for j, hit in enumerate(hits):
            if j in taken_hits:
                continue
            event = Event(f"{label}-{len(all_events) + 1}", label, hit, hit)
            event.update(hit, rule, duration, strong_gap)
            all_events.append(event)
            active.append(event)
    return all_events


def event_record(event):
    return {
        "event_id": event.event_id, "class": event.label,
        "first_detected_pts": event.first.pts, "first_detected_frame": asdict(event.first),
        "confirmed_pts": event.confirmed.pts if event.confirmed else None,
        "confirmed_frame": asdict(event.confirmed) if event.confirmed else None,
        "last_support": asdict(event.last), "support_frames": event.hits,
        "first_visible_interval": None, "status": "temporal_confirmation"
        if event.confirmed else "candidate_only",
    }


def match_edges(edges):
    """Maximum-cardinality bipartite matching, with stable preference order per alert."""
    by_pred, by_truth = {}, {}
    for root in range(len(edges)):
        queue, parents = deque([root]), {}
        found = None
        while queue and found is None:
            pred = queue.popleft()
            for truth in edges[pred]:
                if truth in parents:
                    continue
                parents[truth] = pred
                if truth not in by_truth:
                    found = truth
                    break
                queue.append(by_truth[truth])
        while found is not None:
            pred = parents[found]
            previous = by_pred.get(pred)
            by_pred[pred], by_truth[found] = found, pred
            found = previous
    return by_pred


def ratio(a, b):
    return a / b if b else None


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[math.ceil(p * len(values)) - 1]


@dataclass
class Stats:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    background_fp: int = 0
    background_seconds: float = 0
    background_gap_seconds: float = 0
    delays: list = field(default_factory=list)
    candidate_errors: list = field(default_factory=list)

    def add(self, other):
        for key in ("tp", "fp", "fn", "background_fp", "background_seconds", "background_gap_seconds"):
            setattr(self, key, getattr(self, key) + getattr(other, key))
        self.delays.extend(other.delays)
        self.candidate_errors.extend(other.candidate_errors)

    def metrics(self):
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": ratio(self.tp, self.tp + self.fp), "recall": ratio(self.tp, self.tp + self.fn),
            "background_false_alarms": self.background_fp,
            "background_observed_hours": self.background_seconds / 3600,
            "background_gap_hours": self.background_gap_seconds / 3600,
            "background_false_alarms_per_hour": ratio(self.background_fp * 3600, self.background_seconds),
            "timed_matches": len(self.delays),
            "confirmation_delay_p50_seconds": percentile(self.delays, 0.5),
            "confirmation_delay_p95_seconds": percentile(self.delays, 0.95),
            "candidate_onset_distance_p95_seconds": percentile(self.candidate_errors, 0.95),
        }


def score(seq, label, events, protocol):
    predictions = [e for e in events if e.confirmed]
    truths = seq.truths[label]
    grace = math.floor(ticks(protocol["tail_grace_seconds"], seq.base))
    edges = []
    for event in predictions:
        compatible = []
        for idx, truth in enumerate(truths):
            pts = event.confirmed.pts
            if truth["start_pts"] <= pts <= truth["end_pts"] + grace:
                overlap = iou(event.confirmed.xyxy, truth["xyxy"])
                if overlap >= protocol["truth_iou"]:
                    compatible.append((-overlap, pts - truth["start_pts"], idx))
        edges.append([idx for _, _, idx in sorted(compatible)])
    assigned = match_edges(edges)
    matched_ids = set(assigned.values())
    stats = Stats(tp=len(assigned), fp=len(predictions) - len(assigned), fn=len(truths) - len(assigned))
    if not any(seq.truths.values()):
        stats.background_fp = stats.fp
        stats.background_seconds = seq.coverage["observed_span_seconds"]
        stats.background_gap_seconds = seq.coverage["gap_seconds"]
    matches = []
    for pred_idx, truth_idx in sorted(assigned.items()):
        event, truth = predictions[pred_idx], truths[truth_idx]
        start = truth["start_pts"]
        latest = truth.get("onset_latest_pts", start)
        delay = candidate_error = None
        if not truth.get("left_truncated", False):
            # Upper bound for onset uncertainty; also preserve both bounds per match.
            delay = [float(max(0, event.confirmed.pts - latest) * seq.base),
                     float((event.confirmed.pts - start) * seq.base)]
            stats.delays.append(delay[1])
            candidate_error = float(max(start - event.first.pts, event.first.pts - latest, 0) * seq.base)
            stats.candidate_errors.append(candidate_error)
        matches.append({"prediction": event.event_id, "truth": truth["event_id"],
                        "confirmation_delay_bounds_seconds": delay,
                        "candidate_onset_distance_seconds": candidate_error})
    detail = {"matches": matches,
              "unmatched_predictions": [e.event_id for i, e in enumerate(predictions) if i not in assigned],
              "unmatched_truths": [t["event_id"] for i, t in enumerate(truths) if i not in matched_ids]}
    return stats, detail


def identity(meta):
    keys = ["source_video_id", "source_sha256", "camera_id"]
    if "group_id" in meta:
        keys.append("group_id")
    return {key: identifier(meta[key], key) for key in keys}


def check_disjoint(left, right):
    excluded = {key: {meta[key] for meta in left if key in meta} for key in IDENTITY_KEYS}
    check_excluded(excluded, right, "validation/test")


def check_excluded(excluded, right, description):
    for key in IDENTITY_KEYS:
        second = {meta[key] for meta in right if key in meta}
        overlap = sorted(second.intersection(excluded[key]))
        require(not overlap, f"{description} overlap in {key}: {overlap[:5]}")


def image_sources(paths):
    """Persist available source identity fields from earlier image training/selection."""
    groups = {split: {key: set() for key in IDENTITY_KEYS} for split in ("train", "val")}
    hashes = []
    for path in paths:
        sha = hashlib.sha256()
        training_rows = 0
        with path.open("rb") as stream:
            for n, raw in enumerate(stream, 1):
                sha.update(raw)
                try:
                    row = json.loads(raw.decode("utf-8-sig"))
                    split = row["split"]
                    require(split in ("train", "val", "test"), "unknown image split")
                    if split == "test":
                        continue
                    training_rows += split == "train"
                    keys = [key for key in IDENTITY_KEYS if key in row]
                    require(keys, "no source/group identity")
                    for key in keys:
                        groups[split][key].add(identifier(row[key], key))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc
        require(training_rows, f"no training rows in image manifest {path}")
        hashes.append(sha.hexdigest())
    return {"manifest_sha256": hashes, "identities":
            {split: {key: sorted(vals) for key, vals in values.items()} for split, values in groups.items()}}


def read_manifest(path):
    doc = read_json(path)
    digest(doc["weights_sha256"], "weights_sha256")
    digest(doc["detector_profile_sha256"], "detector_profile_sha256")
    number(doc["collection_confidence"], "collection_confidence", 0, 1)
    require(number(doc["max_observation_gap_seconds"], "max_observation_gap_seconds") > 0,
            "max_observation_gap_seconds must be positive")
    require(isinstance(doc["sequences"], list) and doc["sequences"], "no sequences")
    splits = {"val": [], "test": []}
    used_ids, used_hashes = set(), set()
    for meta in doc["sequences"]:
        identity(meta)
        require(meta["split"] in splits, "sequence split must be val or test")
        digest(meta["source_sha256"], "source_sha256")
        require(meta["source_video_id"] not in used_ids and meta["source_sha256"] not in used_hashes,
                "duplicate source_video_id or source_sha256")
        used_ids.add(meta["source_video_id"])
        used_hashes.add(meta["source_sha256"])
        splits[meta["split"]].append(meta)
    check_disjoint(splits["val"], splits["test"])
    return doc, splits


def detector_contract(manifest):
    keys = ("weights_sha256", "detector_profile_sha256", "collection_confidence",
            "max_observation_gap_seconds")
    return {key: manifest[key] for key in keys}


def checked_protocol(changes):
    require(isinstance(changes, dict) and changes.keys() <= DEFAULT_PROTOCOL.keys(),
            "unrecognized protocol setting")
    protocol = DEFAULT_PROTOCOL | changes
    for name, value in protocol.items():
        if name.endswith("_iou"):
            require(number(value, name, 0, 1) > 0, f"{name} must be positive")
        else:
            number(value, name)
    return protocol


def rule_grid(grid, label, floor):
    overrides = grid.get("classes", {})
    require(isinstance(overrides, dict) and overrides.keys() <= set(CLASSES), "unknown grid class")
    settings = overrides.get(label, {})
    require(isinstance(settings, dict) and settings.keys() <= DEFAULT_GRID.keys(), "unknown grid option")
    values = DEFAULT_GRID | settings
    for key, choices in values.items():
        require(isinstance(choices, list) and choices, f"expected nonempty grid list: {key}")
        for value in choices:
            if key == "min_duration_seconds":
                number(value, key)
            else:
                number(value, key, floor, 1)
    rules = []
    for candidate, strong, duration in product(*(values[key] for key in DEFAULT_GRID)):
        if candidate <= strong:
            rule = Rule(candidate, strong, duration)
            if rule not in rules:
                rules.append(rule)
    require(rules, f"no candidate_threshold <= confirmation_threshold for {label}")
    return rules


def rank(metrics, limit):
    rate = metrics["background_false_alarms_per_hour"]
    feasible = rate <= limit
    precision = metrics["precision"]
    delay = metrics["confirmation_delay_p95_seconds"]
    onset = metrics["candidate_onset_distance_p95_seconds"]
    return (feasible, 0 if feasible else -rate, metrics["recall"],
            precision if precision is not None else -1,
            -onset if onset is not None else -math.inf, -delay if delay is not None else -math.inf,
            -rate)


def calibrate(args):
    manifest, splits = read_manifest(args.sequences)
    require(splits["val"], "no validation sequences")
    image_data = image_sources(args.training_manifest)
    check_excluded(image_data["identities"]["train"], splits["val"], "image train/video val")
    grid = read_json(args.grid) if args.grid else {}
    require(isinstance(grid, dict) and grid.keys() <= {"protocol", "classes"}, "invalid grid")
    protocol = checked_protocol(grid.get("protocol", {}))
    search = {label: {rule: Stats() for rule in rule_grid(grid, label, manifest["collection_confidence"])}
              for label in CLASSES}
    cohort = []
    for meta in sorted(splits["val"], key=lambda s: s["source_video_id"]):
        seq = load_sequence(meta, manifest, args.sequences.parent)
        cohort.append(cohort_source(seq))
        for label, candidates in search.items():
            for rule, total in candidates.items():
                events = aggregate(seq, label, rule, protocol)
                stats, _ = score(seq, label, events, protocol)
                total.add(stats)
    classes = {}
    limit = protocol["background_limit_per_hour"]
    for label, candidates in search.items():
        rows = [{"rule": asdict(rule), "validation_metrics": total.metrics()}
                for rule, total in candidates.items()]
        sample = rows[0]["validation_metrics"]
        require(sample["recall"] is not None, f"no labeled validation events for {label}")
        require(sample["background_observed_hours"] > 0, "no observed event-free validation hours")
        winner = max(rows, key=lambda row: rank(row["validation_metrics"], limit))
        classes[label] = {**winner, "validation_background_gate_passed":
                          winner["validation_metrics"]["background_false_alarms_per_hour"] <= limit,
                          "grid_results": rows}
    return {"kind": "fire-smoke-temporal-profile", "schema_version": VERSION, "seed": args.seed,
            "detector": detector_contract(manifest), "protocol": protocol,
            "validation_sources": [identity(s) for s in splits["val"]], "image_sources": image_data,
            "validation_cohort_sha256": canonical_hash(cohort), "classes": classes}


def canonical_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def cohort_source(seq):
    meta = seq.meta
    return {**identity(meta), "time_base": meta["time_base"], "start_pts": meta["start_pts"],
            "end_pts": meta["end_pts"], "sample_status_sha256": seq.coverage["sample_status_sha256"],
            "events": sorted(meta["events"], key=lambda t: t["event_id"])}


def evaluate(args):
    manifest, splits = read_manifest(args.sequences)
    profile = read_json(args.profile)
    require(profile["kind"] == "fire-smoke-temporal-profile" and profile["schema_version"] == VERSION,
            "unrecognized temporal profile")
    require(detector_contract(manifest) == profile["detector"],
            "detector fingerprint, confidence floor or coverage policy changed")
    require(splits["test"], "no held-out test sequences")
    check_disjoint(profile["validation_sources"], splits["test"])
    for split, excluded in profile["image_sources"]["identities"].items():
        check_excluded(excluded, splits["test"], f"image {split}/video test")
    protocol = checked_protocol(profile["protocol"])
    rules = {label: Rule(**profile["classes"][label]["rule"]) for label in CLASSES}
    for rule in rules.values():
        rule.validate(manifest["collection_confidence"])
    totals = {label: Stats() for label in CLASSES}
    records, cohort = [], []
    for meta in sorted(splits["test"], key=lambda s: s["source_video_id"]):
        seq = load_sequence(meta, manifest, args.sequences.parent)
        record = {**identity(meta), "time_base": meta["time_base"], "frames": meta["frames"],
                  "coverage": seq.coverage, "start_pts": meta["start_pts"], "end_pts": meta["end_pts"],
                  "classes": {}, "truths": meta["events"]}
        cohort.append(cohort_source(seq))
        for label in CLASSES:
            events = aggregate(seq, label, rules[label], protocol)
            stats, detail = score(seq, label, events, protocol)
            totals[label].add(stats)
            record["classes"][label] = {**detail, "events": [event_record(e) for e in events],
                                       "metrics": stats.metrics()}
        records.append(record)
    return {"kind": "fire-smoke-temporal-test", "schema_version": VERSION,
            "seed": profile.get("seed"), "profile_sha256": canonical_hash(profile),
            "detector": profile["detector"], "protocol": protocol, "test_cohort_sha256": canonical_hash(cohort),
            "rules": {label: asdict(rule) for label, rule in rules.items()},
            "validation_background_gate_passed": {
                label: profile["classes"][label]["validation_background_gate_passed"] for label in CLASSES},
            "metrics": {label: stats.metrics() for label, stats in totals.items()}, "sequences": records}


def summarize(args):
    reports = [read_json(path) for path in args.reports]
    require(len(reports) >= 2, "at least two independent seed reports are required")
    seeds, weights = set(), set()
    first = reports[0]
    for report in reports:
        require(report["kind"] == "fire-smoke-temporal-test" and report["schema_version"] == VERSION,
                "only held-out evaluation reports can be summarized")
        require(report["protocol"] == first["protocol"]
                and report["test_cohort_sha256"] == first["test_cohort_sha256"]
                and report["detector"]["max_observation_gap_seconds"]
                == first["detector"]["max_observation_gap_seconds"]
                and report["detector"]["collection_confidence"] == first["detector"]["collection_confidence"],
                "different test cohort, sampling schedule or evaluation protocol")
        seed = integer(report["seed"], "declared training seed")
        weight = report["detector"]["weights_sha256"]
        require(seed not in seeds and weight not in weights, "duplicate seed or detector weights")
        seeds.add(seed)
        weights.add(weight)
    metrics = {}
    for label in CLASSES:
        metrics[label] = {}
        for name in ("precision", "recall", "background_false_alarms_per_hour",
                     "confirmation_delay_p95_seconds", "candidate_onset_distance_p95_seconds"):
            raw = [report["metrics"][label][name] for report in reports]
            vals = [v for v in raw if v is not None]
            metrics[label][name] = {"mean": statistics.mean(vals) if vals else None,
                                    "sample_std": statistics.stdev(vals) if len(vals) > 1 else None,
                                    "available_seeds": len(vals), "missing_seeds": len(raw) - len(vals)}
    return {"kind": "fire-smoke-temporal-seeds", "schema_version": VERSION,
            "test_cohort_sha256": first["test_cohort_sha256"], "metrics": metrics,
            "runs": [{"report": str(path), "seed": r["seed"], "weights_sha256": r["detector"]["weights_sha256"],
                      "profile_sha256": r["profile_sha256"]} for path, r in zip(args.reports, reports)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("calibrate", help="select class-specific rules on validation videos")
    fit.add_argument("--sequences", type=Path, required=True)
    fit.add_argument("--grid", type=Path)
    fit.add_argument("--training-manifest", type=Path, action="append", default=[],
                     help="prepared image manifest.jsonl for split-overlap checks (repeat per training stage)")
    fit.add_argument("--seed", type=int, help="training seed of this detector")
    fit.set_defaults(run=calibrate)
    test = commands.add_parser("evaluate", help="evaluate a frozen profile on unseen test videos")
    test.add_argument("--sequences", type=Path, required=True)
    test.add_argument("--profile", type=Path, required=True)
    test.set_defaults(run=evaluate)
    summary = commands.add_parser("summarize", help="report held-out variation across training seeds")
    summary.add_argument("--reports", type=Path, nargs="+", required=True)
    summary.set_defaults(run=summarize)
    for command in (fit, test, summary):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = args.run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
