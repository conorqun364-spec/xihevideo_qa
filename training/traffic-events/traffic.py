"""Predict from offline tracks, calibrate on validation, then score frozen test."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

from traffic_data import digest, name, read_json, read_manifest, read_tracks, read_truth, resolve_identities, track_profile
from traffic_metrics import DIRECTIONS, count_bins, eligible_error, match_events, summarize
from traffic_rules import detect, parameters, validate_camera


def output_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        # Both names are on the same volume. Publishing refuses to overwrite an input or prior run.
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def tool_digests():
    return {f: digest(Path(__file__).with_name(f))
            for f in ("traffic.py", "traffic_data.py", "traffic_rules.py", "traffic_metrics.py")}


def frozen_digest(package):
    keys = ("selected", "rules", "track_profile", "development_ids", "tool_sha256")
    content = json.dumps({k: package[k] for k in keys}, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def candidate(raw):
    if set(raw) - {"name", "input", "parameters"}:
        raise ValueError(f"Unknown candidate fields: {set(raw) - {'name', 'input', 'parameters'}}")
    return {"name": name(raw["name"]), "input": name(raw["input"]), "parameters": parameters(raw.get("parameters", {}))}


def rules_for(rules, sequences):
    name(rules["version"])
    for camera_id in {s["camera_id"] for s in sequences}:
        camera = rules["cameras"][camera_id]
        validate_camera(camera)
        parameters(camera.get("parameters", {}))


def sequences_in(manifest, split):
    selected = [s for s in manifest if s["split"] == split]
    if not selected:
        raise ValueError(f"Manifest has no sequences in {split!r}")
    return selected


def development_ids(manifest):
    development = [s for s in manifest if s["split"] in {"train", "val"}]
    return {key: sorted({s[key] for s in development}) for key in ("camera_id", "group_id", "source_sha256")}


def verify_held_out(sequences, prior):
    for key, values in prior.items():
        overlap = {s[key] for s in sequences}.intersection(values)
        if overlap:
            raise ValueError(f"Held-out sequences reuse development {key}: {sorted(overlap)}")


def run_sequence(s, rules, config, *, score, profile=None):
    camera = rules["cameras"][s["camera_id"]]
    cfg = parameters(config["parameters"] | camera.get("parameters", {}))
    source = s["inputs"][config["input"]]
    if profile is None:
        profile = track_profile(s, source)
    rows = detect(read_tracks(s, source, profile), camera, cfg, s["tick"], s["coverage_pts"])
    metadata = {k: s[k] for k in ("camera_id", "source_video_id", "source_sha256", "time_base", "group_id")}
    metadata["track_profile"] = profile
    coverage_s = float(sum(b-a for a, b in s["coverage_pts"])*s["tick"])
    if not score:
        tally = Counter((r["roi_or_line_id"], r["direction"]) for r in rows if r["event_type"] == "line_crossing")
        counts = [dict(line_id=line["id"], direction=d, count=tally[line["id"], d])
                  for line in camera.get("lines", []) for d in DIRECTIONS]
        return dict(metadata, events=rows, coverage_pts=s["coverage_pts"], directional_counts=counts)
    truth = read_truth(s, camera)
    resolve_identities(s, source, rows)
    pairs, extra, missed = match_events(rows, truth, s["tick"])
    matches = [dict(prediction=p, truth=t, eligible_error_s=float(eligible_error(p,t)*s["tick"])) for p,t in pairs]
    # Preserve raw counts even when an object's ID could not be resolved for event scoring.
    return dict(metadata, coverage_s=coverage_s, matches=matches, extra=extra, missed=missed,
                count_bins=count_bins(s, camera, rows, truth))


def artifacts(sequences, config):
    result = []
    for s in sequences:
        source = s["inputs"][config["input"]]
        paths = {"tracks": source["tracks"], "events": s["events"]}
        if "run" in source:
            paths["run"] = source["run"]
        if "object_map" in source:
            paths["object_map"] = source["object_map"]
        result.append({"source_video_id": s["source_video_id"], "camera_id": s["camera_id"],
                       "sha256": {k: digest(s["root"]/v) for k,v in paths.items()}})
    return result


def calibrate(args, manifest):
    val = sequences_in(manifest, "val")
    rules = read_json(args.rules)
    rules_for(rules, val)
    configs = [candidate(raw) for raw in read_json(args.grid)["candidates"]]
    if not configs or len({c["name"] for c in configs}) != len(configs):
        raise ValueError("Provide at least one candidate and unique candidate names")
    leaderboard = []
    winner = best_rank = winning_profile = None
    for config in configs:
        results = [run_sequence(s, rules, config, score=True) for s in val]
        profiles = {r["track_profile"] for r in results}
        if len(profiles) != 1:
            raise ValueError(f"Track recipe changes between validation sources for {config['name']}")
        summary = summarize(results)
        metrics = summary["events"].values()
        supported = [m["f1"] for m in metrics if m["tp"] + m["fn"] > 0]
        if not supported:
            raise ValueError("Validation has no annotated positive events")
        macro_f1 = sum(supported)/len(supported)
        rank = (macro_f1, -sum(m["fp"] for m in metrics))
        if best_rank is None or rank > best_rank:
            winner, best_rank = config, rank
            winning_profile = profiles.pop()
        leaderboard.append(dict(candidate=config, macro_f1=macro_f1, metrics=summary))
    package = dict(format_version=1, stage="validation_selection", selected=winner, track_profile=winning_profile,
                   rules=rules, development_ids=development_ids(manifest),
                   generated_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=digest(args.manifest),
                   grid_sha256=digest(args.grid), rules_sha256=digest(args.rules), tool_sha256=tool_digests(),
                   validation_inputs=artifacts(val, winner), leaderboard=leaderboard)
    package["frozen_config_sha256"] = frozen_digest(package)
    return package


def load_frozen(args):
    package = read_json(args.frozen)
    if package["format_version"] != 1 or package["stage"] != "validation_selection":
        raise ValueError("Expected a frozen validation package")
    if package["frozen_config_sha256"] != frozen_digest(package):
        raise ValueError("Frozen candidate, geometry or split identifiers have changed")
    if package["tool_sha256"] != tool_digests():
        raise ValueError("Scoring/rule code differs from the frozen validation run")
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("predict", "calibrate", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="New JSON output path")
        if command == "calibrate":
            sub.add_argument("--rules", type=Path, required=True)
            sub.add_argument("--grid", type=Path, required=True)
        elif command == "predict":
            selected = sub.add_mutually_exclusive_group(required=True)
            selected.add_argument("--frozen", type=Path)
            selected.add_argument("--rules", type=Path)
            sub.add_argument("--input", help="Named track input when using --rules")
            sub.add_argument("--split", choices=("train","val","test"), default="val")
        else:
            sub.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        manifest = read_manifest(args.manifest)
        if args.command == "calibrate":
            report = calibrate(args, manifest)
        else:
            if args.frozen:
                if getattr(args, "input", None):
                    raise ValueError("--frozen fixes the input candidate")
                package = load_frozen(args)
                rules, config = package["rules"], candidate(package["selected"])
            else:
                if args.split == "test" or not args.input:
                    raise ValueError("--rules requires --input and a train/val split; test uses --frozen")
                rules = read_json(args.rules)
                config = candidate({"name": args.input, "input": args.input})
            score = args.command == "evaluate"
            split = "test" if score else args.split
            sequences = sequences_in(manifest, split)
            if score:
                verify_held_out(sequences, package["development_ids"])
            rules_for(rules, sequences)
            profiles = [track_profile(s, s["inputs"][config["input"]]) for s in sequences]
            if args.frozen and any(p != package["track_profile"] for p in profiles):
                raise ValueError("Track recipe differs from the validation winner")
            results = [run_sequence(s, rules, config, score=score, profile=p)
                       for s, p in zip(sequences, profiles, strict=True)]
            report = dict(stage=args.command, split=split, selected=config, sequences=results,
                          rule_version=rules["version"], manifest_sha256=digest(args.manifest))
            if args.frozen:
                report["frozen_sha256"] = digest(args.frozen)
            if score:
                cameras = sorted({r["camera_id"] for r in results})
                report.update(metrics=summarize(results), test_inputs=artifacts(sequences, config),
                              by_camera={c: summarize([r for r in results if r["camera_id"] == c]) for c in cameras})
        output_new(args.output, report)
        print(args.output)
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError, OSError) as exc:
        parser.exit(2, f"traffic: {exc}\n")


if __name__ == "__main__":
    main()
