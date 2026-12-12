"""Export YOLO26 at fixed size and compare original-image boxes and validation metrics."""
from __future__ import annotations

import argparse
import ast
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from dataset import IDENTITY_MAP, convert_labels, json_lines, validate
from evaluate import score
from fire_utils import (NAMES, checked_names, environment, json_text, load_model, local_model,
                        sha256, unique_output, write_json)


def parity_images(data, per_group):
    groups = defaultdict(list)
    for row in json_lines(data / "manifest.jsonl"):
        if row["split"] != "val":
            continue
        labels = convert_labels(data / row["label"], IDENTITY_MAP)
        group = "+".join(sorted({NAMES[int(x.split()[0])] for x in labels})) or "negative"
        groups[group].append(row["image"])
    return [p for group in sorted(groups) for p in sorted(groups[group])[:per_group]]


def boxes_in_pixels(result):
    checked_names(result.names)
    height, width = result.orig_shape
    rows = result.boxes.data.cpu().tolist()
    for row in rows:
        if len(row) != 6 or not all(math.isfinite(x) for x in row):
            raise ValueError("Invalid detection result")
        x1, y1, x2, y2, conf, cls = row
        if not (0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height and 0 <= conf <= 1 and cls in (0, 1)):
            raise ValueError(f"Invalid original-image coordinates, confidence or class: {row}")
    return rows


def compare_boxes(reference, exported, xy_tol, conf_tol):
    if len(reference) != len(exported):
        raise ValueError(f"Detection counts differ: {len(reference)} / {len(exported)}")
    unmatched = list(exported)
    max_xy = max_conf = 0.
    for pt in sorted(reference, key=lambda r: -r[4]):
        matches = []
        for i, other in enumerate(unmatched):
            xy = max(abs(a - b) for a, b in zip(pt[:4], other[:4]))
            conf = abs(pt[4] - other[4])
            if pt[5] == other[5] and xy <= xy_tol and conf <= conf_tol:
                matches.append((xy, conf, i))
        if not matches:
            raise ValueError(f"No equivalent ONNX box of class {NAMES[int(pt[5])]} for {pt}")
        xy, conf, i = min(matches)
        unmatched.pop(i)
        max_xy, max_conf = max(max_xy, xy), max(max_conf, conf)
    return max_xy, max_conf


def export(args):
    data = args.data.resolve(strict=True) if args.data else None
    weights = local_model(args.weights)
    output = unique_output(args.output)
    if args.imgsz < 32 or args.imgsz % 32 or args.images_per_group < 1:
        raise ValueError("imgsz must be a positive multiple of 32, images-per-group must be positive")
    if not all(math.isfinite(v) and v >= 0 for v in (args.xy_tol, args.conf_tol, args.ap_tol)):
        raise ValueError("Expected finite nonnegative parity tolerances")
    summary = validate(data) if data else None
    images = parity_images(data, args.images_per_group) if data else []
    report = dict(status="dry_run" if args.dry_run else "running", names=NAMES, imgsz=args.imgsz,
                  weights_sha256=sha256(weights), manifest_sha256=summary["manifest_sha256"] if data else None,
                  sources_sha256=summary["sources_sha256"] if data else None, coordinate_conf=.1, split="val" if data else None,
                  tolerances=dict(xy_px=args.xy_tol, conf=args.conf_tol, abs_ap=args.ap_tol),
                  parity_images=images, opset=17, device="cpu", batch=1)
    if args.dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    report_file = output / "export.json"
    write_json(report_file, report)
    try:
        import onnx

        report["environment"] = environment()
        graph = output / "model.onnx"
        # Ultralytics places the graph beside its .pt; stage a copy to protect caller files.
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staged = Path(temp) / "candidate.pt"
            shutil.copyfile(weights, staged)
            if sha256(staged) != report["weights_sha256"]:
                raise ValueError("Weights changed during export")
            py_model = load_model(staged)
            result = Path(py_model.export(format="onnx", imgsz=args.imgsz, opset=17, device="cpu", batch=1,
                                          half=False, dynamic=False, simplify=False, nms=False)).resolve()
            if result != staged.with_suffix(".onnx") or not result.is_file():
                raise RuntimeError("ONNX exporter returned an unexpected path")
            result.rename(graph)
        descriptor = onnx.load(str(graph))
        onnx.checker.check_model(descriptor)
        meta = {p.key: p.value for p in descriptor.metadata_props}
        checked_names(ast.literal_eval(meta["names"]))
        report["onnx_sha256"] = sha256(graph)
        if data is None:
            report["status"] = "exported_without_runtime_parity"
            return report
        if not all(summary["splits"]["val"]["boxes"].values()):
            raise ValueError("Full parity evaluation requires labelled fire and smoke on validation images")
        from ultralytics import YOLO

        py_model, onnx_model = load_model(weights), YOLO(str(graph), task="detect")
        counts, examples = Counter(), []
        for rel in images:
            use = dict(source=str(data / rel), imgsz=args.imgsz, rect=False, device="cpu",
                       conf=.1, iou=.7, max_det=300, verbose=False, save=False)
            pt = py_model.predict(**use)[0]
            ort = onnx_model.predict(**use)[0]
            if pt.orig_shape != ort.orig_shape:
                raise ValueError(f"{rel}: input shape mismatch")
            reference = boxes_in_pixels(pt)
            try:
                xy, conf = compare_boxes(reference, boxes_in_pixels(ort), args.xy_tol, args.conf_tol)
            except ValueError as exc:
                raise ValueError(f"{rel}: {exc}") from exc
            counts.update(NAMES[int(box[5])] for box in reference)
            examples.append(dict(image=rel, boxes=len(reference), max_xy_error_px=xy, max_conf_error=conf))
        report.update(comparisons=examples, compared_boxes=dict(counts))
        if not all(counts[name] for name in NAMES):
            raise ValueError("Parity sample needs positive predictions for both classes; increase --images-per-group")
        reference = score(py_model, data, "val", output / "pytorch-val", args.imgsz)
        exported = score(onnx_model, data, "val", output / "onnx-val", args.imgsz)
        report.update(pytorch=reference, onnx=exported)
        for name in NAMES:
            for metric in ("ap50", "ap50_95"):
                diff = abs(reference["per_class"][name][metric] - exported["per_class"][name][metric])
                if not math.isfinite(diff) or diff > args.ap_tol:
                    raise ValueError(f"{name} {metric} changed by {diff}, tolerance {args.ap_tol}")
        report["status"] = "parity_passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(report_file, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Prepared dataset for box and validation AP comparison")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--images-per-group", type=int, default=16)
    parser.add_argument("--xy-tol", type=float, default=1.)
    parser.add_argument("--conf-tol", type=float, default=.001)
    parser.add_argument("--ap-tol", type=float, default=.005)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        print(json_text(export(args)), end="")
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"export_onnx.py: {exc}\n")


if __name__ == "__main__":
    main()
