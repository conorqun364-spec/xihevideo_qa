"""Prepare or audit a source-reviewed, group-split fire/smoke detection dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from fire_utils import NAMES, SPLITS, json_text, read_json, sha256, unique_output, write_json

IDENTITY_MAP = dict(zip(("0", "1"), NAMES))
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".bmp": "BMP"}
GROUP_FIELDS = ("group_id", "camera_id", "source_video_id", "event_id", "source_sha256",
                "image_sha256", "pixel_sha256")

def dataset_config(splits):
    return {**{split: split + ".txt" for split in SPLITS if split in splits}, "names": NAMES}


def required(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Missing or invalid {key!r}")
    return value


def sources_config(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("sources.json must contain a nonempty mapping of source names to definitions")
    for name, source in value.items():
        if not name.strip() or not isinstance(source, dict):
            raise ValueError("Invalid source definition")
        for key in ("access", "license", "version"):
            required(source, key)
        mapping = source.get("class_map")
        if (not isinstance(mapping, dict) or len(mapping) != 2 or set(mapping.values()) != set(NAMES)
                or not all(re.fullmatch(r"0|[1-9][0-9]*", k) for k in mapping)):
            raise ValueError(f"{name}: specify both source label IDs in class_map")
    return value


def json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    yield row
                except ValueError as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc


def metadata(row, sources):
    fields = ("source", "group_id", "split", "review", "reviewer", "annotation_version")
    result = {k: required(row, k) for k in fields}
    if result["source"] not in sources or result["split"] not in SPLITS:
        raise ValueError(f"Unexpected source or split in {result}")
    for key in ("camera_id", "source_video_id", "event_id", "source_sha256", "group_basis"):
        if row.get(key) is not None:
            result[key] = required(row, key)
    if "source_sha256" in result and not re.fullmatch("[0-9a-f]{64}", result["source_sha256"]):
        raise ValueError("source_sha256 must be the lowercase SHA-256 of the original source")
    return result


def convert_labels(path, mapping):
    lines = []
    seen = set()
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            if len(fields) != 5 or fields[0] not in mapping:
                raise ValueError("expected a mapped class and four normalized xywh values")
            x, y, w, h = values = tuple(float(v) for v in fields[1:])
            if not all(math.isfinite(v) for v in values) or not (0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized coordinates or size")
            if min(x - w / 2, y - h / 2) < -1e-8 or max(x + w / 2, y + h / 2) > 1 + 1e-8:
                raise ValueError("box extends outside the image")
            target = str(NAMES.index(mapping[fields[0]]))
            identity = (target, *values)
            if identity in seen:
                raise ValueError("duplicate box")
            seen.add(identity)
            lines.append(" ".join([target, *fields[1:]]))
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return lines


def review_labels(review, lines):
    expected = "complete" if lines else "verified_negative"
    if review != expected:
        raise ValueError(f"review={review!r} conflicts with label contents; expected {expected!r}")


def image_signature(path):
    from PIL import Image

    with Image.open(path) as source:
        if (source.format != FORMATS.get(path.suffix.lower()) or min(source.size) <= 9
                or getattr(source, "n_frames", 1) != 1 or source.getexif().get(274, 1) != 1):
            raise ValueError(f"Expected a single upright image with matching extension and valid size: {path}")
        if source.format == "JPEG":
            with path.open("rb") as stream:
                stream.seek(-2, 2)
                if stream.read() != b"\xff\xd9":
                    raise ValueError(f"JPEG missing end marker: {path}")
        rgb = source.convert("RGB")
        digest = hashlib.sha256(f"{rgb.width}:{rgb.height}:".encode())
        digest.update(rgb.tobytes())
        pixels = list(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
        dhash = 0
        for y in range(8):
            for x in range(8):
                i = y * 9 + x
                dhash = (dhash << 1) | int(pixels[i] > pixels[i + 1])
        thumb = rgb.resize((8, 8), Image.Resampling.LANCZOS).tobytes()
        return rgb.size, digest.hexdigest(), dhash, thumb


class SplitAudit:
    """Known identities plus dHash candidates filtered by aspect ratio and RGB error."""
    def __init__(self):
        self.groups = {}
        self.bands = defaultdict(dict)

    def check_groups(self, row):
        for field in GROUP_FIELDS:
            value = row.get(field)
            if value is None:
                continue
            previous = self.groups.setdefault((field, value), row["split"])
            if previous != row["split"]:
                raise ValueError(f"Cross-split {field}={value!r}: {previous} / {row['split']}")

    def check_visual(self, split, identifier, aspect, dhash, thumb):
        # With <=3 differing bits at least one of the four disjoint bands agrees.
        keys = [(b, (dhash >> (16 * b)) & 0xffff) for b in range(4)]
        seen = set()
        for band in keys:
            for other_split in SPLITS:
                if other_split == split:
                    continue
                for other, (other_aspect, other_hash, other_thumb) in self.bands.get((other_split, band), {}).items():
                    if other in seen:
                        continue
                    seen.add(other)
                    if abs(math.log(aspect / other_aspect)) > .03 or (dhash ^ other_hash).bit_count() > 3:
                        continue
                    if sum(abs(a - b) for a, b in zip(thumb, other_thumb)) <= 5 * len(thumb):
                        raise ValueError(f"Cross-split near-duplicate candidates: {identifier} / {other}. Review groups.")
        for band in keys:
            self.bands[split, band][identifier] = (aspect, dhash, thumb)


def tally(counters, row, lines):
    counts = counters[row["split"]]
    names = [NAMES[int(line.split()[0])] for line in lines]
    counts.update(names)
    counts["images"] += 1
    counts["negatives"] += not lines
    counts["both"] += len(set(names)) == 2
    counts["image_only"] += row.get("group_basis") == "image_only"


def summarize(counters):
    summary = {}
    for split in SPLITS:
        c = counters[split]
        if split == "test" and not c["images"]:
            continue
        if not c["images"]:
            raise ValueError(f"No images in {split} split")
        if split == "train" and not all(c[key] for key in NAMES):
            raise ValueError(f"train needs labelled examples for fire and smoke; counts={dict(c)}")
        summary[split] = dict(images=c["images"], verified_negatives=c["negatives"], both=c["both"],
                              image_only_images=c["image_only"], boxes={name: c[name] for name in NAMES})
    return summary


def prepare(inventory, sources_path, output, dry_run=False):
    output = unique_output(output)
    inventory = inventory.resolve(strict=True)
    sources = sources_config(read_json(sources_path))
    records, seen_pixels = [], set()
    audit, counts = SplitAudit(), defaultdict(Counter)
    if not dry_run:
        output.mkdir(parents=True, exist_ok=False)
        for split in SPLITS:
            for kind in ("images", "labels"):
                (output / kind / split).mkdir(parents=True)
    for source_row in json_lines(inventory):
        row = metadata(source_row, sources)
        image_name, label_name = (required(source_row, k) for k in ("image", "label"))
        image = (inventory.parent / image_name).resolve(strict=True)
        label = (inventory.parent / label_name).resolve(strict=True)
        source_label_sha = sha256(label)
        lines = convert_labels(label, sources[row["source"]]["class_map"])
        if sha256(label) != source_label_sha:
            raise ValueError(f"Label changed while reading: {label}")
        review_labels(row["review"], lines)
        image_sha = sha256(image)
        split = row["split"]
        image_rel = f"images/{split}/{image_sha}{image.suffix.lower()}"
        label_rel = f"labels/{split}/{image_sha}.txt"
        check_image = image
        if not dry_run:
            check_image = output / image_rel
            with image.open("rb") as src, check_image.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256(check_image) != image_sha:
                raise ValueError(f"Source image changed during copy: {image}")
        size, pixels, dhash, thumb = image_signature(check_image)
        encoded = "".join(line + "\n" for line in lines).encode("utf-8")
        row.update(image=image_rel, label=label_rel, source_image=image_name, source_label=label_name,
                   width=size[0], height=size[1], image_sha256=image_sha, pixel_sha256=pixels,
                   source_label_sha256=source_label_sha, label_sha256=hashlib.sha256(encoded).hexdigest())
        audit.check_groups(row)
        audit.check_visual(split, image_name, size[0] / size[1], dhash, thumb)
        if pixels in seen_pixels:
            raise ValueError(f"Repeated image pixels: {image}")
        seen_pixels.add(pixels)
        if not dry_run:
            (output / label_rel).write_bytes(encoded)
        tally(counts, row, lines)
        records.append(row)
    summary = dict(format_version=1, names=NAMES, splits=summarize(counts), source_inventory_sha256=sha256(inventory))
    config = dataset_config(summary["splits"])
    if not dry_run:
        write_json(output / "sources.json", sources)
        manifest = output / "manifest.jsonl"
        with manifest.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        for split in summary["splits"]:
            entries = ["./" + row["image"] for row in records if row["split"] == split]
            (output / config[split]).write_text("\n".join(entries) + "\n", encoding="utf-8")
        write_json(output / "dataset.yaml", config)
        summary.update(manifest_sha256=sha256(manifest), sources_sha256=sha256(output / "sources.json"))
        write_json(output / "summary.json", summary)
    return summary


def validate(root, audit=None):
    root = Path(root).resolve(strict=True)
    summary, sources_path = read_json(root / "summary.json"), root / "sources.json"
    manifest = root / "manifest.jsonl"
    config = dataset_config(summary["splits"])
    if summary["format_version"] != 1 or summary["names"] != NAMES or read_json(root / "dataset.yaml") != config:
        raise ValueError("Unexpected dataset version, class IDs or split configuration")
    if sha256(manifest) != summary["manifest_sha256"] or sha256(sources_path) != summary["sources_sha256"]:
        raise ValueError("Prepared manifest or sources hash mismatch")
    sources = sources_config(read_json(sources_path))
    audit = audit or SplitAudit()
    counts, listed, seen_pixels = defaultdict(Counter), defaultdict(list), set()
    for row in json_lines(manifest):
        metadata(row, sources)
        split = row["split"]
        digest = required(row, "image_sha256")
        suffix = Path(required(row, "image")).suffix
        if (not re.fullmatch("[0-9a-f]{64}", digest) or suffix not in FORMATS
                or row["image"] != f"images/{split}/{digest}{suffix}" or row["label"] != f"labels/{split}/{digest}.txt"):
            raise ValueError(f"Unexpected prepared paths: {row['image']}")
        image, label = (root / row[k] for k in ("image", "label"))
        if sha256(image) != digest or sha256(label) != row["label_sha256"]:
            raise ValueError(f"Prepared image or label changed: {image}")
        size, pixels, dhash, thumb = image_signature(image)
        if pixels != row["pixel_sha256"] or size != (row["width"], row["height"]) or pixels in seen_pixels:
            raise ValueError(f"Duplicate or changed pixels: {image}")
        seen_pixels.add(pixels)
        audit.check_groups(row)
        audit.check_visual(split, str(image), size[0] / size[1], dhash, thumb)
        lines = convert_labels(label, IDENTITY_MAP)
        review_labels(row["review"], lines)
        tally(counts, row, lines)
        listed[split].append("./" + row["image"])
    for split in summary["splits"]:
        if split not in SPLITS or (root / config[split]).read_text(encoding="utf-8-sig").splitlines() != listed[split]:
            raise ValueError(f"{split}: image list differs from manifest")
    if summarize(counts) != summary["splits"]:
        raise ValueError("Dataset summary differs from labels")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("validate")
    p.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (prepare(args.inventory, args.sources, args.output, args.dry_run)
                  if args.command == "prepare" else validate(args.data))
        print(json_text(result), end="")
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"dataset.py: {exc}\n")


if __name__ == "__main__":
    main()
