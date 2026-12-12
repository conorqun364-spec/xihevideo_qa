"""Shared I/O and model contracts for this standalone Python 3.11+ package."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import tempfile
from pathlib import Path

NAMES = ["fire", "smoke"]
SPLITS = ("train", "val", "test")
ULTRALYTICS_VERSION = "8.4.0"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    # Keep the previous valid report if an interruption occurs during an update.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        pending = Path(stream.name)
        try:
            stream.write(json_text(value))
            stream.flush()
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def local_model(path):
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError(f"Expected a local detection checkpoint (.pt): {path}")
    return path


def checked_names(names):
    if names != dict(enumerate(NAMES)) and names != NAMES:
        raise ValueError(f"Expected 0=fire, 1=smoke. Checkpoint names: {names}")


def load_model(path, *, fire_classes=True):
    path = local_model(path)
    if importlib.metadata.version("ultralytics") != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected ultralytics=={ULTRALYTICS_VERSION}")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO

    model = YOLO(str(path))
    if model.task != "detect":
        raise ValueError(f"Expected a detection checkpoint, got {model.task}")
    if fire_classes:
        checked_names(model.names)
    return model


def environment():
    packages = ("ultralytics", "torch", "torchvision", "Pillow", "numpy", "opencv-python",
                "PyYAML", "onnx", "onnxruntime")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info = dict(python=platform.python_version(), platform=platform.platform(),
                executable=sys.executable, versions=versions)
    if versions["torch"]:
        import torch
        info.update(cuda_runtime=torch.version.cuda,
                    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    return info


def device_arg(value):
    if value != "cpu" and not value.isdecimal():
        raise argparse.ArgumentTypeError("Expected cpu or a single CUDA index, e.g. 0")
    return value


def per_class_metrics(metrics):
    columns = ("precision", "recall", "ap50", "ap50_95")
    by_id = {int(class_id): idx for idx, class_id in enumerate(metrics.ap_class_index)}
    result = {}
    for class_id, name in enumerate(NAMES):
        n = int(metrics.nt_per_class[class_id])
        if n and class_id not in by_id:
            raise RuntimeError(f"Metrics missing for {name} with {n} labelled objects")
        values = [float(x) for x in metrics.class_result(by_id[class_id])] if n else [None] * 4
        if n and not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite metric for {name}")
        result[name] = dict(instances=n, **dict(zip(columns, values, strict=True)))
    return result


def unique_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    return path
