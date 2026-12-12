"""Build prepare's JSONL inventory from publisher splits. No images or labels are modified."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

from dataset import FORMATS


def read_groups(path):
    if path is None:
        return {}
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        allowed = {"image", "group_id", "split", "camera_id", "source_video_id", "event_id", "source_sha256"}
        if not reader.fieldnames or not {"image", "group_id"} <= set(reader.fieldnames):
            raise ValueError("Group CSV requires image,group_id columns")
        if set(reader.fieldnames) - allowed or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Invalid or duplicated group CSV column")
        for row in reader:
            if None in row or not row["image"] or not row["group_id"]:
                raise ValueError(f"Invalid CSV row at line {reader.line_num}")
            fields = {k: v.strip() for k, v in row.items() if v and v.strip()}
            image = Path(fields.pop("image")).as_posix()
            if image in groups or "group_id" not in fields:
                raise ValueError(f"Invalid or duplicate group for {image}")
            groups[image] = fields
    return groups


def create_inventory(root, source, annotation_version, reviewer, groups):
    if not all(v and v.strip() for v in (source, annotation_version, reviewer)):
        raise ValueError("source, annotation-version and reviewer must be nonempty")
    seen = set()
    split_counts = {k: 0 for k in ("train", "val", "test")}
    for split, aliases in (("train", ["train"]), ("test", ["test"]), ("val", ["val", "valid"])):
        candidates = [(root / alias / "images", root / alias / "labels") for alias in aliases]
        candidates.extend((root / "images" / alias, root / "labels" / alias) for alias in aliases)
        layouts = [(imgs, lbls) for imgs, lbls in candidates if imgs.exists() or lbls.exists()]
        if not layouts:
            continue
        if len(layouts) != 1 or not all(p.is_dir() for p in layouts[0]):
            raise ValueError(f"Ambiguous or incomplete {split} directory layout: {layouts}")
        images, labels = layouts[0]
        matched_labels = set()
        for image in sorted(p for p in images.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS):
            key = image.relative_to(root).as_posix()
            label = (labels / image.relative_to(images)).with_suffix(".txt")
            if not label.is_file():
                raise ValueError(f"Missing label: {label}")
            if label in matched_labels:
                raise ValueError(f"Two images share label file: {label}")
            matched_labels.add(label)
            meta = groups.get(key)
            if groups and meta is None:
                raise ValueError(f"Missing group CSV entry: {key}")
            if meta:
                seen.add(key)
            target = (meta or {}).get("split", split)
            if target not in split_counts or (split == "test" and target != "test"):
                raise ValueError(f"Invalid split override {split} -> {target} for {key}")
            split_counts[target] += 1
            review = "complete" if label.read_text(encoding="utf-8-sig").strip() else "verified_negative"
            fallback_id = hashlib.sha256(key.encode()).hexdigest()
            metadata = dict(meta or {"group_id": f"{source}:image:{fallback_id}"})
            basis = "image_only"
            if meta:
                basis = "camera" if meta.get("camera_id") else "source" if meta.get("source_video_id") else "cluster"
            yield metadata | dict(source=source, group_basis=basis, split=target, review=review, reviewer=reviewer,
                                  annotation_version=annotation_version, image=str(image.resolve()), label=str(label.resolve()))
        orphans = set(labels.rglob("*.txt")) - matched_labels
        if orphans:
            raise ValueError(f"Label has no matching supported image: {min(orphans)}")
    unused = set(groups) - seen
    if unused:
        raise ValueError(f"Group CSV references a missing image: {min(unused)}")
    if not split_counts["train"] or not split_counts["val"]:
        raise ValueError("Need both train and val. Assign training groups to val in --groups, or supply official val.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for key in ("source", "annotation-version", "reviewer"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--accept-source-labels", action="store_true", required=True,
                        help="Use publisher annotations; empty existing labels mean publisher-verified negatives")
    parser.add_argument("--groups", type=Path, help="CSV: image (root-relative POSIX path),group_id; optional "
                        "split,camera_id,source_video_id,event_id,source_sha256. Assign whole training groups to val "
                        "if the publisher provided only train/test. Cover every image listed under --root.")
    args = parser.parse_args()
    groups = read_groups(args.groups)
    if args.groups and not groups:
        parser.error("Empty --groups file")
    root = args.root.resolve(strict=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        parser.error("Choose a new output path")
    temp = tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False, encoding="utf-8")
    try:
        with temp as out:
            for row in create_inventory(root, args.source, args.annotation_version, args.reviewer, groups):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.link(temp.name, args.output)
    finally:
        Path(temp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
