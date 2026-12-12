"""Merge existing prepared splits and build an explicit training sampling list."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import math
import os

from dataset import dataset_config, json_lines, summarize, tally
from fire_utils import NAMES, read_json, sha256, unique_output, write_json


def cohort_fitness(groups):
    if set(groups) != {'dfire-aof', 'FASDD-CV-V9'}:
        raise ValueError('Both surveillance and general validation cohorts are required')
    values = [groups[source][name]['ap50'] for source in groups for name in NAMES]
    if any(value is None or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError('Each validation cohort must have finite AP50 for both classes')
    return sum(values) / len(values)


def verify_schedule(rows, schedule):
    train_images = {row["image"] for row in rows if row["split"] == "train"}
    if set(schedule) != train_images:
        raise ValueError("Sampling must contain every training image and no held-out images")
    if any(type(count) is not int or not 1 <= count <= 12 for count in schedule.values()):
        raise ValueError("Sampling repeat count must be an integer from 1 to 12")


def verify_parent_coverage(root, parents):
    current = {row['image_sha256']: row for row in json_lines(root / 'manifest.jsonl')}
    sources = read_json(root / 'sources.json')
    for parent in parents:
        path = Path(parent['path']).resolve(strict=True)
        for name, suffix in (('manifest', '.jsonl'), ('sources', '.json')):
            if sha256(path / (name + suffix)) != parent['id'][name + '_sha256']:
                raise ValueError('Parent dataset metadata changed')
        for name, source in read_json(path / 'sources.json').items():
            if sources.get(name) != source:
                raise ValueError('Parent source mapping or provenance changed')
        for row in json_lines(path / 'manifest.jsonl'):
            if current.get(row['image_sha256']) != row:
                raise ValueError('Parent image, annotations or train/validation role changed')


def build_schedule(root, rows, hard_negative_ids, hard_smoke_ids=None):
    hard_smoke_ids = hard_smoke_ids or set()
    backgrounds = {row["image_sha256"] for row in rows
                   if row["split"] == "train" and row["review"] == "verified_negative"}
    if not hard_negative_ids <= backgrounds:
        raise ValueError("Hard negatives must be publisher-labelled training backgrounds")
    schedule = {}
    smoke_images = set()
    for row in rows:
        if row["split"] != "train":
            continue
        lines = (root / row["label"]).read_text().splitlines()
        small_smoke = False
        for line in lines:
            category, _, _, width, height = map(float, line.split())
            area = width * row["width"] * height * row["height"]
            area *= (640 / max(row["width"], row["height"])) ** 2
            small_smoke |= category == 1 and area < 32 ** 2
            if category == 1:
                smoke_images.add(row['image_sha256'])
        surveillance = row["source"].startswith("dfire")
        hard = row["image_sha256"] in hard_negative_ids
        if not lines:
            count = (8 if hard else 2) if surveillance else (4 if hard else 1)
        elif small_smoke:
            count = 12 if surveillance else 6
        else:
            count = 8 if surveillance else 1
        if row['image_sha256'] in hard_smoke_ids:
            count = max(count, 12 if surveillance else 4)
        if row.get('derived_kind') == 'smoke_context_crop':
            count = 2
        if row['source'] == 'pyro-sdis-v2':
            count = 3 if small_smoke or not lines else 1
        schedule[row["image"]] = count
    if not hard_smoke_ids <= smoke_images:
        raise ValueError('Missed smoke examples must be labelled training smoke images')
    verify_schedule(rows, schedule)
    return schedule


def merge_prepared(inputs, output, mining, smoke_mining=None):
    output = unique_output(output)
    output.mkdir(parents=True)
    rows, sources, seen, parents = [], {}, set(), []
    counts = defaultdict(Counter)
    for root in inputs:
        root = root.resolve(strict=True)
        summary = read_json(root / "summary.json")
        if summary["names"] != NAMES:
            raise ValueError("Unexpected normalized class names")
        for name in ("manifest", "sources"):
            if sha256(root / (name + (".jsonl" if name == "manifest" else ".json"))) != summary[name + "_sha256"]:
                raise ValueError("Source metadata digest mismatch")
        parents.append(dict(path=str(root), manifest_sha256=summary["manifest_sha256"],
                            sources_sha256=summary["sources_sha256"]))
        for key, source in read_json(root / "sources.json").items():
            if key in sources and sources[key] != source:
                raise ValueError("Conflicting source definitions")
            sources[key] = source
        for row in json_lines(root / "manifest.jsonl"):
            if row["split"] not in ("train", "val", "test"):
                raise ValueError("Unexpected prepared partition")
            if row["pixel_sha256"] in seen:
                raise ValueError("Duplicate pixels across prepared datasets")
            seen.add(row["pixel_sha256"])
            for key in ("image", "label"):
                relative = Path(row[key])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe prepared relative path")
                src = root / relative
                dst = output / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)
            rows.append(row)
            tally(counts, row, (output / row["label"]).read_text().splitlines())
    write_json(output / "merge-inputs.json", parents)
    write_json(output / "sources.json", sources)
    (output / "manifest.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    splits = summarize(counts)
    for split in splits:
        (output / (split + ".txt")).write_text(
            "".join("./" + row["image"] + "\n" for row in rows if row["split"] == split))
    write_json(output / "dataset.yaml", dataset_config(splits))
    summary = dict(format_version=1, names=NAMES, splits=splits,
                   source_inventory_sha256=sha256(output / "merge-inputs.json"),
                   manifest_sha256=sha256(output / "manifest.jsonl"),
                   sources_sha256=sha256(output / "sources.json"))
    write_json(output / "summary.json", summary)
    mined = read_json(mining)
    if mined["split"] != "train":
        raise ValueError("Mining report is not from training data")
    hard_smoke_ids = set()
    if smoke_mining is not None:
        smoke_report = read_json(smoke_mining)
        if smoke_report['split'] != 'train':
            raise ValueError('Missed smoke report must use training data')
        hard_smoke_ids = {row['image_sha256'] for row in smoke_report['hard_smoke']}
    schedule = build_schedule(output, rows, {r["image_sha256"] for r in mined["hard_negatives"]}, hard_smoke_ids)
    sample_dir = output / "sampling"
    sample_dir.mkdir()
    training = sample_dir / "train.txt"
    training.write_text("".join((str(output / image) + "\n") * count for image, count in schedule.items()))
    config = dict(path=str(output), train=str(training), val=str(output / "val.txt"),
                  names=NAMES, cohort_manifest=str(output / "manifest.jsonl"))
    write_json(sample_dir / "dataset.yaml", config)
    weighted = Counter()
    for row in rows:
        if row["split"] == "train":
            weighted[row["source"]] += schedule[row["image"]]
    record = dict(unique_train=splits["train"]["images"], sampled_train_entries=sum(schedule.values()),
                  validation_images=splits["val"]["images"], sampled_by_source=dict(weighted),
                  hard_training_backgrounds=len(mined["hard_negatives"]),
                  hard_training_smoke_images=len(hard_smoke_ids),
                  smoke_mining_sha256=sha256(smoke_mining) if smoke_mining else None,
                  mining_sha256=sha256(mining), mining_weights_sha256=mined["weights_sha256"],
                  counts=schedule,
                  files={name:sha256(output / name) for name in
                         ("sampling/train.txt", "sampling/dataset.yaml", "merge-inputs.json", "manifest.jsonl")})
    write_json(output / "sampling.json", record)
    print(json.dumps({k:v for k,v in record.items() if k not in ("counts","files")}), flush=True)


def verify_sampling(root, expected_sha=None):
    if expected_sha is not None and sha256(root / "sampling.json") != expected_sha:
        raise ValueError("Sampling specification changed")
    record = read_json(root / "sampling.json")
    rows = list(json_lines(root / "manifest.jsonl"))
    verify_schedule(rows, record["counts"])
    for name, digest in record["files"].items():
        if sha256(root / name) != digest:
            raise ValueError("Sampled training file changed: " + name)
    actual = Counter((root / "sampling/train.txt").read_text().splitlines())
    expected = {str(root / image):count for image,count in record["counts"].items()}
    if actual != expected:
        raise ValueError("Sampling list does not match audited training multiplicities")
    config = read_json(root / "sampling/dataset.yaml")
    wanted = dict(path=str(root), train=str(root / "sampling/train.txt"), val=str(root / "val.txt"),
                  names=NAMES, cohort_manifest=str(root / "manifest.jsonl"))
    if config != wanted:
        raise ValueError("Sampled data config differs from prepared train/validation inputs")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mining", type=Path, required=True)
    parser.add_argument("--smoke-mining", type=Path)
    args = parser.parse_args()
    merge_prepared(args.input, args.output.resolve(), args.mining, args.smoke_mining)
