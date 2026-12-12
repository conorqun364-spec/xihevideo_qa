"""Evaluate a two-class PyTorch checkpoint on a prepared validation or frozen test split."""
from __future__ import annotations

import argparse
from pathlib import Path

from dataset import validate
from fire_utils import (NAMES, checked_names, device_arg, environment, json_text, load_model,
                        local_model, per_class_metrics, sha256, unique_output, write_json)


def score(model, data, split, output, imgsz, batch=1, device="cpu"):
    results = model.val(data=str(data / "dataset.yaml"), split=split, imgsz=imgsz,
                        batch=batch, device=device, rect=False, workers=0, half=False,
                        conf=.001, iou=.7, max_det=300, plots=False, save_json=False,
                        project=str(output.parent), name=output.name, exist_ok=True)
    checked_names(results.names)
    return dict(per_class=per_class_metrics(results),
                speed_ms_per_image={k: float(v) for k, v in results.speed.items()})


def evaluate(args):
    data, weights = args.data.resolve(strict=True), local_model(args.weights)
    output = unique_output(args.output)
    if args.imgsz < 32 or args.imgsz % 32 or args.batch < 1:
        raise ValueError("imgsz must be a positive multiple of 32, batch must be positive")
    summary = validate(data)
    if args.split not in summary["splits"]:
        raise ValueError(f"Dataset has no {args.split} split")
    report = dict(names=NAMES, weights_sha256=sha256(weights), split=args.split, imgsz=args.imgsz,
                  data=str(data), manifest_sha256=summary["manifest_sha256"], sources_sha256=summary["sources_sha256"],
                  split_counts=summary["splits"][args.split], batch=args.batch, device=args.device,
                  collection_conf=.001, iou=.7, max_det=300, status="dry_run" if args.dry_run else "running")
    if args.dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", report)
    try:
        model = load_model(weights)
        report.update(environment=environment(), **score(model, data, args.split, output,
                                                        args.imgsz, args.batch, args.device))
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "data", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=device_arg, default="0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        print(json_text(evaluate(args)), end="")
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"evaluate.py: {exc}\n")


if __name__ == "__main__":
    main()
