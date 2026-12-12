"""Standalone person/vehicle YOLO trainer (Python 3.11+).

Copy this file and a prepared YOLO dataset to another machine; no application
package imports are needed. --check-env and --dry-run never start training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

NAMES = ['person', 'vehicle']
PRETRAINED = {'yolo26n.pt', 'yolo26s.pt'}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_runtime():
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Training dependencies missing; run setup-env.ps1 or install requirements.txt in a training venv') from exc
    return torch, YOLO


def environment_info() -> dict:
    import numpy as np
    import onnx
    import onnxruntime
    import torch
    import torchvision
    from ultralytics import YOLO
    tensor = torch.from_numpy(np.ones((2, 2), dtype=np.float32))
    assert torch.equal(tensor @ tensor, torch.full((2, 2), 2.0))
    kept = torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([.9]), .5)
    assert kept.tolist() == [0]
    return dict(status='ready', python=platform.python_version(), executable=sys.executable,
                versions={name: importlib.metadata.version(name) for name in
                          ('torch', 'torchvision', 'ultralytics', 'numpy', 'Pillow', 'onnx', 'onnxruntime')},
                cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda,
                devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                recommended_device='0' if torch.cuda.is_available() else 'cpu',
                onnx_providers=onnxruntime.get_available_providers(), tensor_and_nms='passed')


def dataset_config(data: Path) -> tuple[dict, dict]:
    data = data.resolve()
    if data.is_dir():
        data = data / 'dataset.yaml'
    try:
        text = data.read_text(encoding='utf-8-sig')
        try:
            config = json.loads(text)
        except json.JSONDecodeError:
            import yaml
            config = yaml.safe_load(text)
        if not isinstance(config, dict):
            raise ValueError('Dataset YAML must be a mapping')
        names = config.get('names')
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i))) for i in range(len(names))]
        if names != NAMES:
            raise ValueError('Dataset classes must be exactly person=0, vehicle=1')
        base = Path(config.get('path') or data.parent)
        base = base.resolve() if base.is_absolute() else (data.parent / base).resolve()
        resolved = {'names': NAMES}
        summary, all_images, fingerprint = {}, set(), hashlib.sha256()
        for split in ('train', 'val', 'test'):
            if not config.get(split):
                if split == 'test':
                    continue
                raise ValueError(f'Missing dataset {split} split')
            values = config[split] if isinstance(config[split], list) else [config[split]]
            entries, images = [], []
            for entry in values:
                if not isinstance(entry, str) or '://' in entry:
                    raise ValueError('Dataset paths must be local files or directories')
                path = (base / entry).resolve()
                entries.append(str(path))
                if path.is_dir():
                    images.extend(sorted(p.resolve() for p in path.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES))
                elif path.is_file() and path.suffix == '.txt':
                    for line in path.read_text(encoding='utf-8-sig').splitlines():
                        if not line.strip():
                            continue
                        image = Path(line.strip())
                        # Relative list entries are resolved against the list itself.
                        images.append((path.parent / image).resolve())
                else:
                    raise ValueError(f'Missing image directory or image list: {path}')
            if not images:
                raise ValueError(f'{split}: empty image set')
            counts = [0, 0]
            for image in images:
                if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError(f'Missing or invalid image: {image}')
                if image in all_images:
                    raise ValueError(f'Duplicate image or cross-split path: {image}')
                all_images.add(image)
                parts = list(image.parts)
                if 'images' not in parts:
                    raise ValueError('YOLO layout requires an images directory and corresponding labels directory')
                index = len(parts) - 1 - parts[::-1].index('images')
                parts[index] = 'labels'
                label = Path(*parts).with_suffix('.txt')
                if not label.is_file():
                    raise ValueError(f'Missing label (use an empty file for a verified negative): {label}')
                for number, line in enumerate(label.read_text(encoding='utf-8').splitlines(), 1):
                    fields = line.split()
                    if len(fields) != 5 or fields[0] not in {'0', '1'}:
                        raise ValueError(f'{label}:{number}: expected detection class and xywh')
                    x, y, w, h = map(float, fields[1:])
                    if not all(math.isfinite(v) for v in (x,y,w,h)) or not (0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(f'{label}:{number}: invalid normalized box')
                    if min(x-w/2, y-h/2) < -1e-8 or max(x+w/2,y+h/2) > 1+1e-8:
                        raise ValueError(f'{label}:{number}: box outside image')
                    counts[int(fields[0])] += 1
                fingerprint.update(f'{split}:{digest(image)}:{digest(label)}\n'.encode())
            if not all(counts):
                raise ValueError(f'{split}: both person and vehicle need labelled instances')
            summary[split] = dict(images=len(images), objects=dict(zip(NAMES, counts)))
            # Write concrete image lists in the run directory to avoid loader-dependent
            # path resolution. No untrusted `download`/other YAML code is forwarded.
            resolved[split] = [str(path) for path in images]
        return resolved, dict(source=str(data), dataset_sha256=fingerprint.hexdigest(), splits=summary)
    except (OSError, TypeError, KeyError) as exc:
        raise ValueError(f'Invalid dataset: {exc}') from exc


def run_training(*, data: Path, output: Path, model: str = 'yolo26s.pt',
                 device: str = 'auto', epochs: int = 80, imgsz: int = 640,
                 batch: int = 4, workers: int = 0, patience: int = 15,
                 seed: int = 42, dry_run: bool = False, preset: str = 'default') -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if preset not in {'default', 'person-focus'}:
        raise ValueError(f'Unknown training preset: {preset}')
    for key, value, minimum in [('epochs',epochs,1), ('imgsz',imgsz,32), ('batch',batch,1),
                                ('workers',workers,0), ('patience',patience,0), ('seed',seed,0)]:
        if type(value) is not int or value < minimum:
            raise ValueError(f'Invalid {key}: {value}')
    if imgsz % 32:
        raise ValueError('imgsz must be divisible by 32')
    if not model.endswith('.pt') or (model not in PRETRAINED and not Path(model).is_file()):
        raise ValueError('Use yolo26n.pt/yolo26s.pt or an existing local .pt checkpoint')
    device = str(device).strip().lower()
    if device not in {'cpu', 'auto'} and not device.isdecimal():
        raise ValueError('device must be auto, cpu, or a single CUDA index (e.g. 0)')
    resolved, dataset = dataset_config(Path(data))
    parameters = dict(epochs=epochs, imgsz=imgsz, batch=batch, workers=workers, patience=patience,
                      seed=seed, deterministic=True, cache=False, device=device,
                      project=str(output.parent), name=output.name, exist_ok=True,
                      save=True, val=True, plots=False, amp=False, single_cls=False)
    if preset == 'person-focus':
        parameters.update(optimizer='AdamW', lr0=.00015, lrf=.1, cos_lr=True,
                          warmup_epochs=1., warmup_bias_lr=0., mosaic=.25, close_mosaic=min(4, epochs),
                          scale=.2, translate=.05)
    report = dict(status='dry_run' if dry_run else 'running', names=NAMES, model=model,
                  dataset=dataset, parameters=parameters, preset=preset,
                  validation_scope='file/label validation and path leakage check; use the dataset preparation tool for group/pixel checks')
    if dry_run:
        return report
    torch, YOLO = load_runtime()
    selected_device = ('0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    if selected_device != 'cpu' and (not torch.cuda.is_available() or int(selected_device) >= torch.cuda.device_count()):
        raise RuntimeError(f'CUDA device {selected_device} is unavailable; use --device cpu or a GPU environment')
    parameters['device'] = selected_device
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'run.json', report)
    try:
        prepared = dict(names=NAMES)
        for split, paths in resolved.items():
            if split == 'names':
                continue
            image_list = output / f'{split}-images.txt'
            image_list.write_text('\n'.join(paths)+'\n', encoding='utf-8')
            prepared[split] = str(image_list)
        write_json(output/'dataset.yaml', prepared)
        parameters['data'] = str(output/'dataset.yaml')
        local_weights = Path(model).resolve()
        if not local_weights.is_file():
            local_weights = output/'pretrained'/model
            local_weights.parent.mkdir()
        detector = YOLO(str(local_weights))
        if detector.task != 'detect':
            raise ValueError('Expected a detect checkpoint')
        report.update(environment=environment_info(), initial_weights_sha256=digest(local_weights))
        write_json(output/'run.json', report)
        detector.train(**parameters)
        if detector.names != dict(enumerate(NAMES)):
            raise RuntimeError('Trained model class names differ from person/vehicle')
        best = Path(detector.trainer.best).resolve()
        if not best.is_file() or not best.is_relative_to(output):
            raise RuntimeError('No best checkpoint produced inside the requested output directory')
        report.update(status='completed', best_weights=str(best), best_weights_sha256=digest(best))
        write_json(output/'run.json', report)
        return report
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        write_json(output/'run.json', report)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Prepared dataset.yaml or its parent directory')
    parser.add_argument('--output', type=Path, help='New run directory; never overwrites existing runs')
    parser.add_argument('--model', default='yolo26s.pt')
    parser.add_argument('--preset', choices=['default', 'person-focus'], default='default',
                        help='person-focus: conservative fine-tuning of an existing checkpoint')
    parser.add_argument('--device', default='auto', help='auto, cpu, or CUDA device index')
    for name, default in [('epochs',80),('imgsz',640),('batch',4),('workers',0),('patience',15),('seed',42)]:
        parser.add_argument('--'+name, type=int, default=default)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-env', action='store_true')
    options = vars(parser.parse_args(argv))
    check = options.pop('check_env')
    if not check and (options['data'] is None or options['output'] is None):
        parser.error('--data and --output are required unless --check-env is used')
    try:
        result = environment_info() if check else run_training(**options)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'train.py: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
