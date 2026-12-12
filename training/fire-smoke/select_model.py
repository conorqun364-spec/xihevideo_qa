"""Package a checkpoint and its frozen temporal thresholds using validation data only."""
import argparse
import math
from pathlib import Path
import shutil

from fire_utils import local_model, read_json, sha256, write_json


def rank_metrics(classes, limit):
    rates, recalls, precisions, delays = [], [], [], []
    for label in ("fire", "smoke"):
        m = classes[label]["validation_metrics"]
        rates.append(m["background_false_alarms_per_hour"])
        recalls.append(m["recall"])
        precisions.append(m["precision"] if m["precision"] is not None else 0)
        if m["confirmation_delay_p95_seconds"] is not None:
            delays.append(m["confirmation_delay_p95_seconds"])
    if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in recalls + precisions):
        raise ValueError("Missing or invalid validation P/R")
    if not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in rates + delays):
        raise ValueError("Missing or invalid false alarm rate or timing metric")
    violations = sum(max(0, rate - limit) for rate in rates)
    return (violations == 0, -violations, sum(recalls) / 2, sum(precisions) / 2,
            -max(delays) if len(delays) == 2 else -math.inf)


def select(entries, output):
    reference = best_rank = None
    results = []
    for weights, profile_path in entries:
        weights = local_model(weights)
        profile = read_json(profile_path)
        if profile.get("kind") != "fire-smoke-temporal-profile" or profile.get("schema_version") != 1:
            raise ValueError(f"Expected a validation calibration profile: {profile_path}")
        fingerprint = sha256(weights)
        if fingerprint != profile["detector"]["weights_sha256"]:
            raise ValueError(f"Profile does not belong to {weights}")
        cohort = profile["validation_cohort_sha256"]
        if not isinstance(cohort, str) or len(cohort) != 64:
            raise ValueError("Missing validation cohort hash")
        protocol = (cohort, profile["protocol"], profile["detector"]["max_observation_gap_seconds"])
        if reference is not None and protocol != reference:
            raise ValueError("Validation source frames, annotations or event scoring protocol differ")
        reference = protocol
        classes = profile["classes"]
        ranking = rank_metrics(classes, profile["protocol"]["background_limit_per_hour"])
        results.append(dict(weights=str(weights), weights_sha256=fingerprint, profile=str(profile_path),
                            validation_metrics={k: classes[k]["validation_metrics"] for k in ("fire", "smoke")}))
        if best_rank is None or ranking > best_rank:
            best_rank = ranking
            best_index = len(results) - 1
            chosen = profile
    if not results:
        raise ValueError("Supply at least one checkpoint and its profile")
    output.mkdir(parents=True, exist_ok=False)
    selected = results[best_index]
    destination = output / "selected.pt"
    shutil.copyfile(selected["weights"], destination)
    if sha256(destination) != selected["weights_sha256"]:
        raise ValueError("Selected weight changed while copying")
    write_json(output / "temporal-profile.json", chosen)
    write_json(output / "selection.json", dict(status="validation_selected", selected=best_index,
               validation_cohort_sha256=reference[0], both_background_limits_met=best_rank[0],
               profile_sha256=sha256(output / "temporal-profile.json"), candidates=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", metavar=("WEIGHTS", "VAL_PROFILE"), type=Path,
                        nargs=2, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args.candidate, args.output)
