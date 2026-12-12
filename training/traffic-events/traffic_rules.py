"""Offline vehicle event rules in normalized image coordinates and original PTS."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby


DEFAULTS = {
    "max_gap_s": 0.75,
    "stationary_radius": 0.012,
    "wrong_way_angle_deg": 120.0,
    "wrong_way_step": 0.01,
    "wrong_way_distance": 0.06,
    "wrong_way_duration_s": 2.0,
    "wrong_way_idle_s": 1.0,
    "line_band": 0.015,
    "line_rearm": 0.035,
}


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def parameters(overrides):
    unknown = set(overrides) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown rule parameters: {sorted(unknown)}")
    values = DEFAULTS | overrides
    if not all(number(v) and v > 0 for v in values.values()):
        raise ValueError("Rule parameters must be positive finite numbers")
    if not 90 < values["wrong_way_angle_deg"] <= 180 or values["line_rearm"] < values["line_band"]:
        raise ValueError("Reverse angle must be in (90,180], rearm >= band")
    return values


def point(value):
    return isinstance(value, list) and len(value) == 2 and all(number(v) and 0 <= v <= 1 for v in value)


def polygon(value):
    if not isinstance(value, list) or len(value) < 3 or not all(point(p) for p in value):
        raise ValueError("Polygon requires at least three normalized points")
    area2 = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(value, value[1:] + value[:1]))
    if abs(area2) < 1e-12:
        raise ValueError("Polygon has zero area")


def validate_camera(camera):
    if camera.get("valid_area") is not None:
        polygon(camera["valid_area"])
    for area in camera.get("ignore_areas", []):
        polygon(area)
    ids = set()
    for geometry in camera.get("zones", []) + camera.get("lines", []):
        name = geometry["id"]
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError(f"Invalid or duplicate geometry id {name!r}")
        ids.add(name)
    for zone in camera.get("zones", []):
        polygon(zone["polygon"])
        if not {"parking_s", "allowed_direction"} & zone.keys():
            raise ValueError(f"Zone {zone['id']} needs parking_s or allowed_direction")
        if "parking_s" in zone and not (number(zone["parking_s"]) and zone["parking_s"] > 0):
            raise ValueError("parking_s must be positive")
        if "allowed_direction" in zone:
            d = zone["allowed_direction"]
            if not isinstance(d, list) or len(d) != 2 or not all(number(v) for v in d) or not math.hypot(*d):
                raise ValueError("allowed_direction requires a finite nonzero vector")
    for line in camera.get("lines", []):
        ends = line["points"]
        if not isinstance(ends, list) or len(ends) != 2 or not all(point(p) for p in ends) or ends[0] == ends[1]:
            raise ValueError("Line requires two distinct normalized endpoints")


@dataclass(frozen=True)
class Sample:
    pts: int
    x: float
    y: float


def inside(p, vertices):
    """Ray casting, including points on the polygon boundary."""
    result = False
    a = vertices[-1]
    for b in vertices:
        dx, dy = b[0] - a[0], b[1] - a[1]
        cross = dx * (p.y - a[1]) - dy * (p.x - a[0])
        if abs(cross) <= 1e-12 and min(a[0], b[0]) <= p.x <= max(a[0], b[0]) and min(a[1], b[1]) <= p.y <= max(a[1], b[1]):
            return True
        if (a[1] > p.y) != (b[1] > p.y) and p.x < a[0] + (p.y - a[1]) * dx / dy:
            result = not result
        a = b
    return result


def record(kind, region, start, eligible, end, left=False, right=False, **extra):
    return dict(event_type=kind, roi_or_line_id=region, event_start_pts=start, eligible_pts=eligible,
                event_end_pts=end, left_censored=left, right_censored=right, **extra)


def parking(samples, zone, cfg, tick, left, right):
    anchor = last = samples[0]
    eligible = None
    dwell = Fraction(str(zone["parking_s"]))
    for sample in samples[1:]:
        if math.hypot(sample.x-anchor.x, sample.y-anchor.y) > cfg["stationary_radius"]:
            if eligible is not None:
                yield record("parking", zone["id"], anchor.pts, eligible, last.pts, left)
            anchor, eligible, left = sample, None, False
        elif eligible is None and (sample.pts-anchor.pts)*tick >= dwell:
            eligible = sample.pts
        last = sample
    if eligible is not None:
        yield record("parking", zone["id"], anchor.pts, eligible, last.pts, left, right)


def wrong_way(samples, zone, cfg, tick, left, right):
    dx, dy = zone["allowed_direction"]
    norm = math.hypot(dx, dy)
    ux, uy = dx/norm, dy/norm
    cutoff = math.cos(math.radians(cfg["wrong_way_angle_deg"]))
    idle = Fraction(str(cfg["wrong_way_idle_s"]))
    duration = Fraction(str(cfg["wrong_way_duration_s"]))
    anchor = last_motion = samples[0]
    start = eligible = None
    for previous, sample in zip(samples, samples[1:]):
        if (sample.pts-last_motion.pts)*tick > idle:
            if eligible is not None:
                yield record("wrong_way", zone["id"], start.pts, eligible, last_motion.pts, left)
            anchor = last_motion = previous
            start, eligible, left = None, None, False
        vx, vy = sample.x-anchor.x, sample.y-anchor.y
        length = math.hypot(vx, vy)
        if length < cfg["wrong_way_step"]:
            continue
        if (vx*ux + vy*uy)/length <= cutoff + 1e-12:
            if start is None:
                start = anchor
            reverse_displacement = -(sample.x-start.x)*ux - (sample.y-start.y)*uy
            if (eligible is None and reverse_displacement >= cfg["wrong_way_distance"]
                    and (sample.pts-start.pts)*tick >= duration):
                eligible = sample.pts
        else:
            if eligible is not None:
                yield record("wrong_way", zone["id"], start.pts, eligible, last_motion.pts, left)
            start, eligible, left = None, None, False
        anchor = last_motion = sample
    if eligible is not None:
        yield record("wrong_way", zone["id"], start.pts, eligible, last_motion.pts, left, right)


def crossings(samples, line, cfg):
    a, b = line["points"]
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)

    def signed(p):
        distance = (dx*(p.y-a[1]) - dy*(p.x-a[0]))/length
        return 0.0 if abs(distance) < 1e-12 else distance

    def projects_on_segment(x, y):
        along = ((x-a[0])*dx + (y-a[1])*dy)/(length*length)
        return -1e-12 <= along <= 1 + 1e-12

    origin = 0
    armed = False
    intersection = None
    previous = samples[0]
    prev_dist = signed(previous)
    for sample in samples:
        distance = signed(sample)
        side = 1 if distance > 0 else -1 if distance < 0 else 0
        if origin and side == origin:
            intersection = None
        elif origin and side == -origin and prev_dist * distance < 0:
            fraction = prev_dist/(prev_dist-distance)
            x = previous.x + fraction*(sample.x-previous.x)
            y = previous.y + fraction*(sample.y-previous.y)
            intersection = (previous.pts, sample.pts) if projects_on_segment(x, y) else None
        elif origin and side == 0:
            if projects_on_segment(sample.x, sample.y):
                if intersection is None:
                    intersection = (previous.pts, sample.pts)
            else:
                intersection = None
        if abs(distance) >= cfg["line_band"] and side != origin:
            if armed and intersection is not None:
                before, after = intersection
                direction = "positive_to_negative" if origin == 1 else "negative_to_positive"
                yield record("line_crossing", line["id"], after, after, after, direction=direction,
                             evidence_start_pts=before, confirmed_pts=sample.pts)
            origin, armed, intersection = side, False, None
        if side == origin and abs(distance) >= cfg["line_rearm"]:
            armed = True
        previous, prev_dist = sample, distance


def detected_in_segment(samples, camera, cfg, tick):
    def valid_position(sample):
        area = camera.get("valid_area")
        return ((area is None or inside(sample, area))
                and not any(inside(sample, ignore) for ignore in camera.get("ignore_areas", [])))

    for valid, group in groupby(samples, key=valid_position):
        if not valid:
            continue
        visible = list(group)
        for line in camera.get("lines", []):
            yield from crossings(visible, line, cfg)
        for zone in camera.get("zones", []):
            for included, run in groupby(enumerate(visible), key=lambda pair: inside(pair[1], zone["polygon"])):
                if not included:
                    continue
                run = list(run)
                # Entering/leaving a zone is observed. Track starts, ignored areas and gaps are censored.
                left, right = run[0][0] == 0, run[-1][0] == len(visible)-1
                points = [sample for _, sample in run]
                if "parking_s" in zone:
                    yield from parking(points, zone, cfg, tick, left, right)
                if "allowed_direction" in zone:
                    yield from wrong_way(points, zone, cfg, tick, left, right)


def detect(tracks, camera, cfg, time_base, coverage):
    """Inputs are sorted, observed vehicle samples inside ordered coverage intervals."""
    events = []
    max_gap = Fraction(str(cfg["max_gap_s"]))
    for identity, points in tracks.items():
        run = []
        interval = 0
        for sample in points:
            while interval < len(coverage) and sample.pts > coverage[interval][1]:
                interval += 1
            if interval == len(coverage) or sample.pts < coverage[interval][0]:
                raise ValueError(f"Track observation outside coverage at {sample.pts}")
            if run and (run[-1].pts < coverage[interval][0] or (sample.pts-run[-1].pts)*time_base > max_gap):
                events.extend(dict(e, track_id=identity) for e in detected_in_segment(run, camera, cfg, time_base))
                run = []
            run.append(sample)
        if run:
            events.extend(dict(e, track_id=identity) for e in detected_in_segment(run, camera, cfg, time_base))
    return sorted(events, key=lambda e: (e["eligible_pts"], e["track_id"], e["roi_or_line_id"], e["event_type"]))
