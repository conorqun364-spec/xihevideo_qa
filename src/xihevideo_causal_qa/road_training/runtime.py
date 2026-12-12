from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import shutil
import tempfile
import time
import tomllib
from pathlib import Path

from .common import NAMES, read_json, sha256, write_json
from .evaluation import PROTOCOL, class_mapping, score_detections
from .validation import read_labels, split_records, validate_dataset

DEFAULTS = dict(model='yolo26s.pt', imgsz=640, epochs=80, batch=-1, device='0',
                workers=4, patience=15, seed=42, deterministic=True, cache=False)
PRETRAINED = {'yolo26n.pt', 'yolo26s.pt'}


def _require_detector(model) -> None:
    if model.task != 'detect':
        raise ValueError('This workflow requires a detect model, not classification/segmentation/pose weights')


def _prediction_record(class_id: int, score: float, box: list[float]) -> dict:
    if len(box) != 4 or not all(math.isfinite(value) for value in [score, *box]) or not 0 <= score <= 1:
        raise ValueError('Invalid numeric runtime prediction')
    record = dict(class_id=class_id, confidence=float(score), bbox=box)
    if box[0] > box[2] or box[1] > box[3]:
        # A malformed model output must never become a match or disappear from AP.
        # Preserve its raw geometry and confidence, but give it zero overlap.
        record.update(raw_bbox=box, invalid_geometry='inverted_corners',
                      bbox=[box[0], box[1], box[0], box[1]])
    return record


def _yolo_factory():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Install training/road-detector/requirements.txt in a separate training environment') from exc
    return YOLO


def _runtime_info() -> dict:
    return dict(python=platform.python_version(), platform=platform.platform(),
                **{name: importlib.metadata.version(name) for name in ('ultralytics', 'torch')})


def _weight_path(model: str, cache: Path) -> Path:
    path = Path(model)
    if path.is_file():
        return path.resolve()
    if model not in PRETRAINED:
        raise ValueError(f'Checkpoint does not exist: {model}; use a local .pt file or yolo26n.pt/yolo26s.pt')
    cache.mkdir(parents=True, exist_ok=True)
    return cache / model


def _settings(config: Path | None, overrides: dict) -> dict:
    settings = dict(DEFAULTS)
    if config is not None:
        with Path(config).open('rb') as stream:
            raw = tomllib.load(stream)
        if set(raw) != {'train'} or not isinstance(raw['train'], dict):
            raise ValueError('Training config requires exactly one [train] section')
        if raw['train'].keys() - DEFAULTS.keys():
            raise ValueError('Unknown training parameter: ' + ', '.join(sorted(raw['train'].keys() - DEFAULTS.keys())))
        settings.update(raw['train'])
    settings.update({key: value for key, value in overrides.items() if value is not None})
    for key in ('imgsz', 'epochs', 'workers', 'patience', 'seed'):
        value = settings[key]
        if type(value) is not int or value < (1 if key in ('imgsz', 'epochs') else 0):
            raise ValueError(f'Invalid {key}')
    if settings['imgsz'] % 32:
        raise ValueError('imgsz must be divisible by 32')
    batch = settings['batch']
    if type(batch) is not int or (batch != -1 and batch < 1):
        raise ValueError('batch must be -1 or a positive integer')
    for key in ('cache', 'deterministic'):
        if type(settings[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if not isinstance(settings['device'], (str, int)) or isinstance(settings['device'], bool):
        raise ValueError('device must be cpu, mps or a GPU identifier')
    settings['device'] = str(settings['device'])
    if not isinstance(settings['model'], str) or not settings['model'].endswith('.pt'):
        raise ValueError('Fine-tuning requires pretrained .pt weights')
    if settings['model'] not in PRETRAINED and not Path(settings['model']).is_file():
        raise ValueError('Configured checkpoint does not exist')
    return settings


def train(data: Path, config: Path | None, output: Path, *, dry_run: bool = False,
          model: str | None = None, device: str | None = None, epochs: int | None = None,
          batch: int | None = None, imgsz: int | None = None) -> dict:
    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    settings = _settings(config, dict(model=model, device=device, epochs=epochs, batch=batch, imgsz=imgsz))
    checked = validate_dataset(data)
    requested_model = settings.pop('model')
    parameters = dict(settings, data=str(data / 'dataset.yaml'), project=str(output.parent),
                      name=output.name, exist_ok=True, save=True, val=True)
    report = dict(status='dry_run' if dry_run else 'running', model=requested_model,
                  dataset_sha256=checked['dataset_sha256'], parameters=parameters,
                  names=NAMES, warnings=checked['warnings'])
    if dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'run.json', report)
    try:
        weights = _weight_path(requested_model, output / 'pretrained')
        detector = _yolo_factory()(str(weights))
        _require_detector(detector)
        report.update(runtime=_runtime_info(), initial_weights_sha256=sha256(weights))
        write_json(output / 'run.json', report)
        detector.train(**parameters)
        class_mapping(detector.names, 'road')
        best = Path(detector.trainer.best).resolve()
        if not best.is_file() or not best.is_relative_to(output):
            raise RuntimeError('Training did not produce a checkpoint in the requested run directory')
        report.update(status='completed', best_weights=str(best), best_weights_sha256=sha256(best))
        write_json(output / 'run.json', report)
        return report
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        write_json(output / 'run.json', report)
        raise


def evaluate(data: Path, model: str, output: Path, *, label_space: str,
             split: str = 'test', device: str = '0', imgsz: int = 640,
             batch: int = 16, confidence: float = .25, prediction_confidence: float = .001) -> dict:
    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if batch < 1 or imgsz < 32 or imgsz % 32 or not 0 <= prediction_confidence <= confidence <= 1:
        raise ValueError('Invalid batch, imgsz or confidence thresholds')
    checked = validate_dataset(data)
    records = split_records(data, split)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', dataset_sha256=checked['dataset_sha256'], split=split,
                  protocol=PROTOCOL, label_space=label_space, names=NAMES, images=len(records),
                  settings=dict(imgsz=imgsz, batch=batch, device=device, confidence=confidence,
                                prediction_confidence=prediction_confidence, iou=.7, max_det=300),
                  warnings=checked['warnings'])
    write_json(output / 'evaluation.json', report)
    try:
        weights = _weight_path(model, output / 'pretrained')
        detector = _yolo_factory()(str(weights))
        _require_detector(detector)
        mapping = class_mapping(detector.names, label_space)
        report.update(model=model, weights_sha256=sha256(weights), runtime=_runtime_info(), class_mapping=mapping)
        parameters = dict(imgsz=imgsz, device=device, conf=prediction_confidence,
                          iou=.7, max_det=300, verbose=False, stream=True,
                          classes=list(mapping), save=False, rect=False)
        # Exclude first-call model setup/warmup from measured inference time.
        list(detector.predict(source=[str(data / records[0]['image'])], **parameters))
        predictions, targets = {}, {}
        inference_seconds = 0.0
        invalid_geometry_predictions = 0
        with (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
            for start in range(0, len(records), batch):
                current = records[start:start+batch]
                paths = [str(data / row['image']) for row in current]
                started = time.perf_counter()
                results = list(detector.predict(source=paths, **parameters))
                inference_seconds += time.perf_counter() - started
                if len(results) != len(current):
                    raise RuntimeError('Model returned incomplete image results')
                for row, result in zip(current, results):
                    if Path(result.path).resolve() != (data / row['image']).resolve():
                        raise RuntimeError('Prediction result order/path does not match its source image')
                    boxes = result.boxes
                    objects = []
                    if boxes is not None:
                        for cls, score, box in zip(boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.xyxyn.cpu().tolist()):
                            if int(cls) in mapping:
                                record = _prediction_record(mapping[int(cls)], score, box)
                                invalid_geometry_predictions += 'invalid_geometry' in record
                                objects.append(record)
                    predictions[row['id']] = objects
                    targets[row['id']] = read_labels(data / row['label'])
                    stream.write(json.dumps(dict(image_id=row['id'], image=row['image'], objects=objects), allow_nan=False) + '\n')
        metrics = score_detections(targets, predictions, confidence=confidence)
        report.update(status='completed', metrics=metrics,
                      invalid_geometry_predictions=invalid_geometry_predictions,
                      invalid_geometry_policy='Preserve finite inverted-corner outputs as zero-IoU false positives; retain raw_bbox.',
                      timing=dict(inference_seconds=inference_seconds,
                                  milliseconds_per_image=1000*inference_seconds/len(records),
                                  scope='warm image decode, preprocessing, model and postprocessing; excludes warmup and scoring; not video throughput'),
                      predictions_sha256=sha256(output / 'predictions.jsonl'))
        write_json(output / 'evaluation.json', report)
        return report
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        write_json(output / 'evaluation.json', report)
        raise


def compare(baseline: Path, candidate: Path) -> dict:
    a, b = read_json(Path(baseline)), read_json(Path(candidate))
    for field in ('status', 'dataset_sha256', 'split', 'protocol', 'names', 'settings'):
        if a[field] != b[field]:
            raise ValueError(f'Cannot compare evaluations with different {field}')
    if a['status'] != 'completed':
        raise ValueError('Only completed evaluations can be compared')
    delta = {key: b['metrics'][key] - a['metrics'][key] for key in ('map50', 'map50_95')}
    delta['classes'] = {name: {key: b['metrics']['classes'][name][key] - a['metrics']['classes'][name][key]
                              for key in ('precision', 'recall', 'ap50', 'ap50_95')} for name in NAMES}
    return dict(dataset_sha256=a['dataset_sha256'], split=a['split'], protocol=a['protocol'],
                baseline=str(Path(baseline).resolve()), candidate=str(Path(candidate).resolve()), delta=delta)


def export(model: str, output: Path, *, imgsz: int = 640, opset: int = 17) -> dict:
    weights, output = Path(model).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not weights.is_file() or weights.suffix != '.pt':
        raise ValueError('Export requires an existing local .pt checkpoint')
    if imgsz < 32 or imgsz % 32 or opset < 13:
        raise ValueError('Invalid export resolution or ONNX opset')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.road-export-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        copied = stage / 'model.pt'
        shutil.copyfile(weights, copied)
        detector = _yolo_factory()(str(copied))
        _require_detector(detector)
        class_mapping(detector.names, 'road')
        result = Path(detector.export(format='onnx', imgsz=imgsz, opset=opset, simplify=False,
                                      dynamic=False, batch=1, device='cpu')).resolve()
        if not result.is_relative_to(stage) or not result.is_file():
            raise RuntimeError('Export artifact was not created in its staging directory')
        report = dict(schema_version=1, status='exported', names=NAMES, task='detect',
                      weights_sha256=sha256(copied), onnx_sha256=sha256(result),
                      weights='model.pt', onnx=result.name, imgsz=imgsz, batch=1, opset=opset,
                      runtime=_runtime_info(), application_provider_activated=False)
        write_json(stage / 'model.json', report)
        stage.rename(output)
    return report
