"""Sequence-scoped one-to-one event matching and directional count errors."""
from collections import defaultdict, deque
from math import ceil, sqrt


KINDS = ("parking", "wrong_way", "line_crossing")
DIRECTIONS = ("positive_to_negative", "negative_to_positive")


def eligible_error(pred, truth):
    lo, hi = truth.get("eligible_range_pts", [truth["eligible_pts"]]*2)
    t = pred["eligible_pts"]
    return t-lo if t < lo else t-hi if t > hi else 0


def match_cost(pred, truth, tick):
    if pred["event_type"] == "line_crossing":
        error = abs(eligible_error(pred, truth))*tick
        return error if error <= 1 else None
    a, b = pred["eligible_pts"], pred["event_end_pts"]
    c, d = truth["eligible_pts"], truth["event_end_pts"]
    union = max(b, d) - min(a, c)
    iou = max(0, min(b, d)-max(a, c))/union if union else 1.0
    return 1-iou if iou >= 0.5 else None


def match_events(pred, truth, tick):
    def key(e):
        return e["event_type"], e["roi_or_line_id"], e.get("direction"), e.get("object_id")

    by_target = defaultdict(list)
    for j, event in enumerate(truth):
        by_target[key(event)].append(j)
    neighbors = []
    for event in pred:
        candidates = []
        if event.get("object_id") is not None:
            for j in by_target[key(event)]:
                cost = match_cost(event, truth[j], tick)
                if cost is not None:
                    candidates.append((cost, abs(eligible_error(event, truth[j])), j))
        neighbors.append([j for _, _, j in sorted(candidates)])

    # Augmenting paths maximize the number of valid pairs even with overlapping windows.
    owner, paired = {}, {}
    for initial in range(len(pred)):
        queue = deque([initial])
        reached = {}
        while queue:
            i = queue.popleft()
            free = None
            for j in neighbors[i]:
                if j in reached:
                    continue
                reached[j] = i
                if j not in owner:
                    free = j
                    break
                queue.append(owner[j])
            if free is None:
                continue
            while free is not None:
                i = reached[free]
                previous = paired.get(i)
                paired[i] = free
                owner[free] = i
                free = previous
            break
    return ([(pred[i], truth[j]) for i, j in sorted(paired.items())],
            [e for i, e in enumerate(pred) if i not in paired],
            [e for j, e in enumerate(truth) if j not in owner])


def count_bins(seq, camera, pred, truth):
    tick = seq["tick"]
    start = seq["coverage_pts"][0][0]
    rows = {}
    for first, last in seq["coverage_pts"]:
        lo, hi = (first-start)*tick, (last-start)*tick
        for bin_id in range(int(lo//900), int(hi//900)+1):
            exposure = float(max(0, min(hi, 900*(bin_id+1)) - max(lo, 900*bin_id)))
            for line in camera.get("lines", []):
                for direction in DIRECTIONS:
                    key = bin_id, line["id"], direction
                    row = rows.setdefault(key, dict(bin_start_s=bin_id*900, line_id=line["id"], direction=direction,
                                                    exposure_s=0.0, predicted=0, truth=0))
                    row["exposure_s"] += exposure
    for field, events in (("predicted", pred), ("truth", truth)):
        for event in events:
            if event["event_type"] == "line_crossing":
                bin_id = int(((event["eligible_pts"]-start)*tick)//900)
                row = rows[bin_id, event["roi_or_line_id"], event["direction"]]
                row[field] += 1
    return list(rows.values())


def wilson(success, total):
    if not total:
        return None
    p = success/total
    z = 1.96
    center = p + z*z/(2*total)
    width = z*sqrt(p*(1-p)/total + z*z/(4*total*total))
    scale = 1 + z*z/total
    return [max(0.0, (center-width)/scale), min(1.0, (center+width)/scale)]


def p95(values):
    return sorted(values)[ceil(.95*len(values))-1] if values else None


def summarize(results):
    hours = sum(r["coverage_s"] for r in results)/3600
    metrics = {}
    for kind in KINDS:
        pairs = [m for r in results for m in r["matches"] if m["prediction"]["event_type"] == kind]
        tp = len(pairs)
        fp = sum(e["event_type"] == kind for r in results for e in r["extra"])
        fn = sum(e["event_type"] == kind for r in results for e in r["missed"])
        delay = [m["eligible_error_s"] for m in pairs]
        metrics[kind] = {
            "tp": tp, "fp": fp, "fn": fn, "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None, "f1": 2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
            "precision_wilson95": wilson(tp, tp+fp), "recall_wilson95": wilson(tp, tp+fn),
            "fp_per_camera_hour": fp/hours if hours else None, "absolute_eligible_error_p95_s": p95(list(map(abs, delay))),
            "late_delay_p95_s": p95([max(0, d) for d in delay]), "early_matches": sum(d < 0 for d in delay),
        }
    bins = [row for r in results for row in r["count_bins"] if row["exposure_s"] or row["predicted"] or row["truth"]]
    errors = sum(abs(r["predicted"] - r["truth"]) for r in bins)
    total = sum(r["truth"] for r in bins)
    count = dict(bins=len(bins), truth_crossings=total, predicted_crossings=sum(r["predicted"] for r in bins),
                 mae=errors/len(bins) if bins else None, wape=errors/total if total else None,
                 empty_truth_bins=sum(not r["truth"] for r in bins),
                 false_counts_in_empty_bins=sum(r["predicted"] for r in bins if not r["truth"]))
    return {"camera_hours": hours, "events": metrics, "directional_15min_counts": count}
