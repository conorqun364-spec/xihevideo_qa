"""Auditable train-only crop supplements for normalized fire/smoke labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

from sliced_detection import tile_windows


def crop_labels(labels, width, height, window):
    """Reject a crop if it would turn a thin/mostly cut object into background."""
    x0, y0, x1, y1 = window
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Crop must be inside its source image")
    result = []
    for category, x, y, w, h in labels:
        if category not in (0, 1) or not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
            raise ValueError("Expected finite normalized fire/smoke labels")
        left, top = (x - w / 2) * width, (y - h / 2) * height
        right, bottom = (x + w / 2) * width, (y + h / 2) * height
        if min(left, top) < -1e-5 or right > width + 1e-5 or bottom > height + 1e-5:
            raise ValueError("Source label extends beyond image")
        a, b, c, d = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
        if c <= a or d <= b:
            continue
        if min(c - a, d - b) < 2 or (c - a) * (d - b) < .5 * (right - left) * (bottom - top) - 1e-8:
            return None
        result.append([int(category), ((a + c) / 2 - x0) / (x1 - x0),
                       ((b + d) / 2 - y0) / (y1 - y0), (c - a) / (x1 - x0), (d - b) / (y1 - y0)])
    return result


def prepare_crops(data, output, mining, max_positive_parents=1200):
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fire-smoke"))
    from dataset import image_signature, json_lines, tally
    from fire_utils import NAMES, read_json, sha256, unique_output, write_json

    data = data.resolve(strict=True)
    output = unique_output(output.resolve())
    rows = list(json_lines(data / "manifest.jsonl"))
    summary = read_json(data / "summary.json")
    if summary["names"] != NAMES or sha256(data / "manifest.jsonl") != summary["manifest_sha256"]:
        raise ValueError("Prepared source metadata changed")
    original_sources = read_json(data / "sources.json")
    if sha256(data / "sources.json") != summary["sources_sha256"]:
        raise ValueError("Prepared source definitions changed")
    mined = read_json(mining)
    if mined["split"] != "train":
        raise ValueError("Hard-negative mining must use training images only")
    hard = {r["image_sha256"] for r in mined["hard_negatives"]}
    negative_ids = {r["image_sha256"] for r in rows if r["split"] == "train" and r["review"] == "verified_negative"}
    if not hard <= negative_ids:
        raise ValueError("Hard negatives are not verified training backgrounds")
    candidates = []
    for row in rows:
        if row["split"] != "train":
            continue
        label = data / row["label"]
        if sha256(label) != row["label_sha256"]:
            raise ValueError("Parent labels changed")
        labels = [list(map(float, line.split())) for line in label.read_text().splitlines()]
        smoke_areas = [v[3] * v[4] * row["width"] * row["height"] * (640 / max(row["width"], row["height"])) ** 2
                       for v in labels if v[0] == 1]
        if max(row["width"], row["height"]) <= 640:
            continue
        if smoke_areas and min(smoke_areas) < 96 ** 2:
            candidates.append((min(smoke_areas), row, labels))
        elif row["image_sha256"] in hard:
            candidates.append((-1, row, labels))
    candidates.sort(key=lambda item: (item[0], item[1]["image_sha256"]))
    output.mkdir(parents=True)
    for kind in ("images", "labels"):
        (output / kind / "train").mkdir(parents=True)
    seen = {r["pixel_sha256"] for r in rows}
    accepted, sources = [], {}
    counts, skipped = defaultdict(Counter), Counter()
    positive_parents = 0
    for area, parent, labels in candidates:
        if area >= 0 and positive_parents >= max_positive_parents:
            continue
        width, height = parent["width"], parent["height"]
        options = []
        for size in (640, 768):
            for window in tile_windows(width, height, size, .2):
                mapped = crop_labels(labels, width, height, window)
                if mapped is None:
                    skipped["partial_or_thin_box"] += 1
                    continue
                # Positives must retain a small/medium source smoke box in full.
                target = any(v[0] == 1 and v[3]*width*v[4]*height*(640/max(width,height))**2 < 96**2
                             and window[0] <= (v[1]-v[3]/2)*width and window[2] >= (v[1]+v[3]/2)*width
                             and window[1] <= (v[2]-v[4]/2)*height and window[3] >= (v[2]+v[4]/2)*height
                             for v in labels)
                if area >= 0 and not target:
                    continue
                options.append((size, window, mapped))
        # Alternate scales; keep at most two distinct windows per original image.
        options.sort(key=lambda item: (sum(v[0] == 1 for v in item[2]) * -1, item[0], item[1]))
        picked = []
        for size in (640, 768):
            option = next((v for v in options if v[0] == size and v[1] not in [p[1] for p in picked]), None)
            if option is not None:
                picked.append(option)
        if not picked:
            skipped["no_safe_window"] += 1
            continue
        source_image = data / parent["image"]
        if sha256(source_image) != parent["image_sha256"]:
            raise ValueError("Parent image changed")
        written = 0
        with Image.open(source_image) as image:
            for size, window, mapped in picked:
                temporary = output / "crop.png"
                image.convert("RGB").crop(window).save(temporary, compress_level=3)
                dimensions, pixels, _, _ = image_signature(temporary)
                if pixels in seen:
                    temporary.unlink()
                    skipped["duplicate_pixels"] += 1
                    continue
                seen.add(pixels)
                digest = sha256(temporary)
                image_rel = f"images/train/{digest}.png"
                label_rel = f"labels/train/{digest}.txt"
                temporary.rename(output / image_rel)
                encoded = "".join(str(v[0]) + " " + " ".join(format(n, ".12g") for n in v[1:]) + "\n" for v in mapped).encode()
                (output / label_rel).write_bytes(encoded)
                source = "crop-" + parent["source"]
                sources[source] = dict(original_sources[parent["source"]],
                    class_map={"0": "fire", "1": "smoke"},
                    version=original_sources[parent["source"]]["version"] + "; train-only crops v1",
                    parent_source=parent["source"], transformation="640/768 grid, 20% overlap; normalized labels; >=50% visibility and >=2px; max 2 crops per parent")
                row = dict(parent, source=source, image=image_rel, label=label_rel,
                    source_image=str(source_image), source_label=str(data / parent["label"]),
                    source_label_sha256=parent["label_sha256"], image_sha256=digest,
                    pixel_sha256=pixels, label_sha256=hashlib.sha256(encoded).hexdigest(),
                    width=dimensions[0], height=dimensions[1],
                    review="complete" if mapped else "verified_negative",
                    annotation_version=parent["annotation_version"] + "; crop-v1",
                    derived_from_sha256=parent["image_sha256"], crop_window=list(window),
                    crop_grid_size=size, derived_kind="smoke_context_crop")
                accepted.append(row)
                tally(counts, row, encoded.decode().splitlines())
                written += 1
        positive_parents += int(area >= 0 and written > 0)
    if not accepted:
        raise ValueError("No suitable training crops")
    write_json(output / "sources.json", sources)
    (output / "manifest.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in accepted))
    (output / "train.txt").write_text("".join("./" + r["image"] + "\n" for r in accepted))
    write_json(output / "dataset.yaml", dict(train="train.txt", names=NAMES))
    c = counts["train"]
    splits = dict(train=dict(images=c["images"], verified_negatives=c["negatives"], both=c["both"],
                            image_only_images=c["image_only"], boxes={n:c[n] for n in NAMES}))
    write_json(output / "summary.json", dict(format_version=1, names=NAMES, splits=splits,
        source_inventory_sha256=summary["manifest_sha256"], manifest_sha256=sha256(output / "manifest.jsonl"),
        sources_sha256=sha256(output / "sources.json")))
    report = dict(status="prepared_train_only_supplement", source_dataset=str(data),
        source_manifest_sha256=summary["manifest_sha256"], mining_sha256=sha256(mining),
        parents=len({r["derived_from_sha256"] for r in accepted}), positive_parents=positive_parents,
        crops=len(accepted), negative_crops=c["negatives"], boxes=splits["train"]["boxes"],
        skipped=dict(skipped), by_source=dict(Counter(r["source"] for r in accepted)),
        note="Derived views, not new independent scenes. Merge with all original full frames before validation/training.")
    write_json(output / "crop-report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mining", type=Path, required=True)
    parser.add_argument("--max-positive-parents", type=int, default=1200)
    args = parser.parse_args()
    prepare_crops(args.data, args.output, args.mining, args.max_positive_parents)
