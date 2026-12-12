"""Validated manifest, original-PTS tracks, event labels and reviewed ID maps."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from traffic_metrics import DIRECTIONS, KINDS
from traffic_rules import Sample, point


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def json_lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for n, text in enumerate(stream, 1):
            if text.strip():
                try:
                    row = json.loads(text)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                    yield row
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}, line {n}: {exc}") from exc


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty identifier, got {value!r}")
    return value


def object_id(value):
    return str(value) if type(value) is int else name(value)


def pts(value):
    if type(value) is not int:
        raise ValueError(f"Original PTS must be integer ticks, got {value!r}")
    return value


def tick(value):
    if not isinstance(value, str):
        raise ValueError("time_base must be a positive rational string")
    result = Fraction(value)
    if result <= 0:
        raise ValueError("time_base must be positive")
    return result


def read_manifest(path):
    manifest = read_json(path)
    name(manifest["version"])
    sequences = []
    groups, sources, cameras = {}, set(), {}
    for raw in manifest["sequences"]:
        s = raw.copy()
        camera, video = name(s["camera_id"]), name(s["source_video_id"])
        group, split = name(s["group_id"]), s["split"]
        sha = s["source_sha256"]
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"{video}: expected lowercase SHA-256")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"{video}: unknown split {split!r}")
        if (camera, video) in sources or sha in sources:
            raise ValueError(f"{video}: duplicate source/hash. Use one manifest row per full source")
        sources.update([(camera, video), sha])
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Group leakage: {group}")
        camera_splits = cameras.setdefault(camera, set())
        camera_splits.add(split)
        if "test" in camera_splits and len(camera_splits) > 1:
            raise ValueError(f"Test camera also used for development: {camera}")
        previous = None
        seen_time = 0
        for first, last in s["coverage_pts"]:
            if pts(last) < pts(first) or (previous is not None and first <= previous):
                raise ValueError(f"{video}: expected sorted, disjoint inclusive coverage intervals")
            previous = last
            seen_time += last-first
        if not seen_time:
            raise ValueError(f"{video}: coverage must include a positive observed duration")
        if not isinstance(s["inputs"], dict) or not s["inputs"]:
            raise ValueError(f"{video}: expected named track inputs")
        s.update(root=Path(path).resolve().parent, tick=tick(s["time_base"]))
        sequences.append(s)
    if not sequences:
        raise ValueError("Empty manifest")
    return sequences


def track_profile(s, source):
    """Exported inputs carry the same detector/tracker recipe on every sequence."""
    if "run" not in source:
        if source.get("same_ids") is True:
            return "shared-annotation-ids"
        raise ValueError("Supply the completed export run.json or explicitly declare same_ids for human tracks")
    run_path = s["root"]/source["run"]
    if (s["root"]/source["tracks"]).resolve() != (run_path.parent/"tracks.jsonl").resolve():
        raise ValueError("Track input must be the tracks.jsonl belonging to the supplied export run")
    meta = read_json(run_path)
    verify_source(s, meta)
    profile = meta["detector_profile_sha256"]
    derived = hashlib.sha256(json.dumps(meta["profile"], sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (meta["status"] != "completed" or meta["task"] != "traffic"
            or meta["profile"]["weights_sha256"] != meta["weights_sha256"] or profile != derived):
        raise ValueError("Expected a completed traffic export with its profile hash")
    # The manifest defines the human-reviewed coverage common to all candidates.
    # Individually missed frames within it remain part of the scoring denominator.
    return profile


def read_tracks(s, source, profile):
    tracks = defaultdict(list)
    previous = None
    path = s["root"]/source["tracks"]
    for row in json_lines(path):
        verify_source(s, row)
        if profile == "shared-annotation-ids" and "detector_profile_sha256" in row:
            raise ValueError(f"{path}: supply run.json for exported tracks")
        if profile != "shared-annotation-ids" and row.get("detector_profile_sha256") != profile:
            raise ValueError(f"{path}: track row belongs to another detector/tracker profile")
        t = pts(row["pts"])
        if previous is not None and previous > t:
            raise ValueError(f"{path}: track rows out of PTS order at {t}")
        previous = t
        intervals = s["coverage_pts"]
        i = bisect_right(intervals, t, key=lambda interval: interval[0]) - 1
        if i < 0 or t > intervals[i][1]:
            continue
        observed = row.get("observed", True)
        if type(observed) is not bool:
            raise ValueError(f"{path}: observed must be boolean")
        if not observed:
            continue
        identity = object_id(row["track_id"])
        coords = row["bbox_xyxy"]
        if not isinstance(coords, list) or len(coords) != 4 or not (point(coords[:2]) and point(coords[2:])):
            raise ValueError(f"{path}: expected normalized xyxy at {t}")
        x1, y1, x2, y2 = coords
        if x1 >= x2 or y1 >= y2 or (tracks[identity] and tracks[identity][-1].pts == t):
            raise ValueError(f"{path}: duplicate observation or invalid box {identity} at {t}")
        tracks[identity].append(Sample(t, (x1+x2)/2, y2))
    return tracks


def verify_source(s, row):
    for key in ("camera_id", "source_video_id", "source_sha256"):
        if row[key] != s[key]:
            raise ValueError(f"{key} mismatch in {s['source_video_id']}")
    if tick(row["time_base"]) != s["tick"]:
        raise ValueError(f"time_base mismatch in {s['source_video_id']}")


def read_truth(s, camera):
    geometries = {kind: set() for kind in KINDS}
    for zone in camera.get("zones", []):
        if "parking_s" in zone:
            geometries["parking"].add(zone["id"])
        if "allowed_direction" in zone:
            geometries["wrong_way"].add(zone["id"])
    geometries["line_crossing"].update(line["id"] for line in camera.get("lines", []))
    events = []
    identities = set()
    for index, row in enumerate(json_lines(s["root"]/s["events"]), 1):
        verify_source(s, row)
        kind = row["event_type"]
        if kind not in geometries or row["roi_or_line_id"] not in geometries[kind]:
            raise ValueError(f"Unknown event class/geometry in {s['source_video_id']}: {kind}, {row['roi_or_line_id']}")
        start, t, end = (pts(row[k]) for k in ("event_start_pts", "eligible_pts", "event_end_pts"))
        if not start <= t <= end or not any(first <= start and end <= last for first, last in s["coverage_pts"]):
            raise ValueError(f"Clip/split event {index} to a covered source interval and mark censoring")
        if kind == "line_crossing" and (row.get("direction") not in DIRECTIONS or not start == t == end):
            raise ValueError(f"Crossing {index} requires direction and a single reference PTS")
        if kind != "line_crossing" and row.get("direction") is not None:
            raise ValueError(f"Unexpected direction on {kind} event {index}")
        lo, hi = row.get("eligible_range_pts", [t,t])
        if not pts(lo) <= t <= pts(hi) or not any(first <= lo and hi <= last for first, last in s["coverage_pts"]):
            raise ValueError(f"Invalid eligibility uncertainty interval on event {index}")
        identity = object_id(row["object_id"])
        key = (kind, row["roi_or_line_id"], row.get("direction"), identity, start, t, end)
        if key in identities:
            raise ValueError(f"Duplicate annotated event {index} in {s['source_video_id']}")
        identities.add(key)
        events.append(dict(row, object_id=identity))
    return events


def resolve_identities(s, source, predictions):
    same = source.get("same_ids", False)
    if type(same) is not bool or same == ("object_map" in source):
        raise ValueError("Scoring requires exactly one of same_ids:true or object_map")
    if same:
        for e in predictions:
            e["object_id"] = e["track_id"]
        return
    mapping = defaultdict(list)
    for row in json_lines(s["root"]/source["object_map"]):
        if any(key in row and row[key] != s[key] for key in ("camera_id", "source_video_id", "source_sha256")):
            raise ValueError("Object map source mismatch")
        start, end = pts(row["start_pts"]), pts(row["end_pts"])
        if start > end:
            raise ValueError("Reversed ID map interval")
        mapping[object_id(row["track_id"])].append((start, end, object_id(row["object_id"])))
    for spans in mapping.values():
        spans.sort()
        if any(a[1] >= b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Overlapping ID assignments for a tracker ID")
    for e in predictions:
        spans = mapping.get(e["track_id"], [])
        # Dwell/direction evidence must all belong to a single physical vehicle.
        start = e.get("evidence_start_pts", e["event_start_pts"])
        i = bisect_right(spans, start, key=lambda interval: interval[0]) - 1
        e["object_id"] = spans[i][2] if i >= 0 and e["event_end_pts"] <= spans[i][1] else None
