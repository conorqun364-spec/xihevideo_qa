"""Prepare supplemental detections and train-only replay for road accuracy v3."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import NAMES, SPLITS, read_json, scoped, sha256, write_json
from .person_focus import _publish
from .validation import read_labels, validate_dataset

_VISDRONE_SPLITS = dict(train='train', val='val', test='test-dev')
_VISDRONE_TARGETS = {1: 0, 2: 0, 4: 1, 5: 1, 6: 1, 9: 1}
_IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
_EXCLUDED_REPLAY_CLASSES = {'bicycle', 'motorcycle', 'non-motorized_vehicle'}
# DET names such as 0000001_02999_d_0000006 have a frame suffix. Use
# the full preceding key without inferring a camera ID or adding a split tag.
_DET_FRAME = re.compile(r'([0-9]{7}_[0-9]{5})_d_[0-9]{7}')
_SAFE_STEM = re.compile(r'[A-Za-z0-9_-]+')
_Box = tuple[int, tuple[float, float, float, float]]


def _output_path(output: Path, *inputs: Path) -> Path:
    given = Path(output)
    resolved = given.resolve()
    if any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in inputs):
        raise ValueError('Output must be outside all input trees and cannot contain an input')
    # Resolve ancestors once; do not dereference a destination created later.
    destination = given.parent.resolve() / given.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    return destination


def _dataset_files(root: Path, records: list[dict], summary: dict, *, holdouts: Path | None = None) -> None:
    """Write the shared validator's manifest, counts and lists for staged files."""
    splits = {}
    sources = Counter()
    for split in SPLITS:
        rows = [r for r in records if r['split'] == split]
        objects = Counter()
        negatives = 0
        for row in rows:
            targets = read_labels(root / row['label'])
            objects.update(NAMES[target] for target, _ in targets)
            negatives += not targets
            sources.update(row['source_classes'])
        splits[split] = dict(images=len(rows), negatives=negatives, objects={n: objects[n] for n in NAMES})
        if holdouts is not None and split != 'train':
            shutil.copyfile(holdouts / f'{split}.txt', root / f'{split}.txt')
        else:
            (root / f'{split}.txt').write_text(''.join(f'./{r["image"]}\n' for r in rows), encoding='utf-8')
    write_json(root / 'dataset.yaml', dict(train='train.txt', val='val.txt', test='test.txt', names=NAMES))
    manifest = root / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row, sort_keys=True, allow_nan=False) + '\n' for row in records), encoding='utf-8')
    write_json(root / 'summary.json', dict(summary, splits=splits, source_objects=dict(sources), manifest_sha256=sha256(manifest)))


def _inventory(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f'Missing VisDrone directory: {directory}')
    files = {}
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        key = path.stem.casefold()
        if not _SAFE_STEM.fullmatch(path.stem):
            raise ValueError(f'Unsafe VisDrone identifier: {path.name}')
        if key in files:
            raise ValueError(f'Duplicate VisDrone identifier: {path.name}')
        files[key] = path
    return files


def _visdrone_annotations(data: bytes, source: str) -> tuple[list[_Box], Counter, set[str]]:
    boxes = []
    counts = Counter()
    reasons = set()
    for number, line in enumerate(data.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(',')]
        if len(fields) == 9 and not fields[-1]:
            fields.pop()  # Accept one empty trailing delimiter in source files.
        try:
            if len(fields) != 8:
                raise ValueError('expected 8 annotation columns')
            x, y, width, height = (float(value) for value in fields[:4])
            x2, y2 = x + width, y + height
            if not all(math.isfinite(v) for v in (x, y, width, height, x2, y2)):
                raise ValueError('box coordinates must be finite')
            score, category, _, _ = (int(value) for value in fields[4:])
            if not 0 <= category <= 11:
                raise ValueError(f'unknown category {category}')
            if score not in (0, 1):
                raise ValueError('ground truth score must be 0 or 1')
        except ValueError as exc:
            raise ValueError(f'{source}:{number}: {exc}') from exc
        counts[str(category)] += 1
        if score == 0:
            reasons.add('score_zero')
        if category in (0, 11):
            reasons.add(f'category_{category}')
        if category in _VISDRONE_TARGETS:
            boxes.append((_VISDRONE_TARGETS[category], (x, y, x2, y2)))
    return boxes, counts, reasons


def _image_info(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as image:
        image.load()
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f'{path}: non-upright image orientation')
        width, height = image.size
        pixels = hashlib.sha256(f'{width}:{height}:'.encode() + image.convert('RGB').tobytes()).hexdigest()
    return width, height, pixels


def _visdrone_labels(boxes: list[_Box], width: int, height: int) -> tuple[list[str], int, bool]:
    labels = []
    clipped = 0
    invisible = False
    for target, box in boxes:
        x1, y1, x2, y2 = bounds = (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3]))
        if x2 <= x1 or y2 <= y1:
            invisible = True
            continue
        clipped += bounds != box
        labels.append(f'{target} {(x1+x2)/(2*width):.16g} {(y1+y2)/(2*height):.16g} '
                      f'{(x2-x1)/width:.16g} {(y2-y1)/height:.16g}\n')
    return labels, clipped, invisible


def prepare_visdrone(raw_root: Path, output: Path) -> Path:
    """Convert the official VisDrone DET splits and record all filtered images."""
    raw_root = Path(raw_root).resolve()
    output = _output_path(output, raw_root)
    if not raw_root.is_dir():
        raise ValueError(f'Missing VisDrone source directory: {raw_root}')
    output.parent.mkdir(parents=True, exist_ok=True)
    records, excluded = [], []
    raw_splits = {}
    seen = set()
    with tempfile.TemporaryDirectory(prefix='.visdrone-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        for split, source_split in _VISDRONE_SPLITS.items():
            folder = f'VisDrone2019-DET-{source_split}'
            images = _inventory(scoped(raw_root, f'{folder}/images'), _IMAGE_SUFFIXES)
            annotations = _inventory(scoped(raw_root, f'{folder}/annotations'), {'.txt'})
            missing = sorted(images.keys() - annotations.keys())
            orphans = sorted(annotations.keys() - images.keys())
            if missing or orphans:
                raise ValueError(f'{folder}: unmatched images/annotations; missing={missing[:5]}, orphan={orphans[:5]}')
            raw_splits[split] = len(images)
            for key, path in sorted(images.items()):
                image_id = f'visdrone_{key}'
                if image_id in seen:
                    raise ValueError(f'Duplicate VisDrone identifier across splits: {image_id}')
                seen.add(image_id)
                source_image = f'{folder}/images/{path.name}'
                source_annotation = f'{folder}/annotations/{annotations[key].name}'
                image_path = scoped(raw_root, source_image)
                data = scoped(raw_root, source_annotation).read_bytes()
                boxes, classes, reasons = _visdrone_annotations(data, source_annotation)
                frame = _DET_FRAME.fullmatch(key)
                source_group = f'visdrone_clip_{frame[1]}' if frame else f'visdrone_image_{key}'
                metadata = dict(id=image_id, split=split, source='visdrone2019-det', source_split=source_split,
                                source_image=source_image, source_annotation=source_annotation,
                                source_group=source_group, source_classes=dict(classes),
                                source_annotation_sha256=hashlib.sha256(data).hexdigest())
                if not reasons:
                    width, height, pixel_hash = _image_info(image_path)
                    labels, clipped, invisible = _visdrone_labels(boxes, width, height)
                    if invisible:
                        reasons.add('invisible_target_box')
                if reasons:
                    excluded.append(dict(metadata, reasons=sorted(reasons), image_sha256=sha256(image_path)))
                    continue
                source_name = f'{image_id}{path.suffix.lower()}'
                record = dict(metadata, source_name=source_name, width=width, height=height, pixel_sha256=pixel_hash,
                              clipped_targets=clipped, image=f'images/{split}/{source_name}', label=f'labels/{split}/{image_id}.txt')
                image_dest, label_dest = stage / record['image'], stage / record['label']
                image_dest.parent.mkdir(parents=True, exist_ok=True)
                label_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(image_path, image_dest)
                label_dest.write_text(''.join(labels), encoding='utf-8')
                records.append(dict(record, image_sha256=sha256(image_dest), label_sha256=sha256(label_dest)))
        audit = stage / 'exclusions.json'
        write_json(audit, dict(schema_version=1, raw_split_images=raw_splits, excluded_images=len(excluded),
                               reason_counts=dict(Counter(reason for row in excluded for reason in row['reasons'])),
                               excluded=excluded))
        _dataset_files(stage, records, dict(schema_version=1, source='visdrone2019-det', names=NAMES,
                       mapping={str(key): NAMES[value] for key, value in _VISDRONE_TARGETS.items()},
                       official_splits=_VISDRONE_SPLITS, split_mode='official', exclusions_sha256=sha256(audit),
                       warnings=['Filename clip groups and decoded pixel hashes do not establish independent cameras or scenes.']))
        validate_dataset(stage)
        _publish(stage, output)
    return output


def _jsonl(data: bytes, source: Path):
    for number, line in enumerate(data.decode('utf-8-sig').splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f'{source}:{number}: invalid JSONL record') from exc
        if not isinstance(row, dict):
            raise ValueError(f'{source}:{number}: expected a JSON object')
        yield row


def _manifest(root: Path) -> list[dict]:
    path = root / 'manifest.jsonl'
    return list(_jsonl(path.read_bytes(), path))


def _mined_scores(data: bytes, mining: Path, originals: dict[str, dict]) -> dict[str, float]:
    scores = {}
    for row in _jsonl(data, mining):
        key, score = row.get('id'), row.get('score')
        if not isinstance(key, str) or not key:
            raise ValueError('Mining id must be a nonempty string')
        if key in scores:
            raise ValueError(f'Mining contains duplicate id: {key}')
        if key not in originals:
            raise ValueError(f'Mining contains unknown original id: {key}')
        if originals[key]['split'] != 'train':
            raise ValueError(f'Mining contains held-out id: {key}')
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f'{key}: mining score must be a finite number in [0, 1]')
        scores[key] = score
    return scores


def _stable_key(seed: int, key: str) -> bytes:
    return hashlib.sha256(f'{seed}:{key}'.encode()).digest()


def _rank_backgrounds(base: Path, originals: dict[str, dict], scores: dict[str, float], focus_ids: set[str],
                      excluded: set[str], seed: int) -> tuple[list[str], Counter]:
    candidates = []
    reasons = Counter()
    for key in scores:
        row = originals[key]
        classes = row['source_classes']
        if key in excluded:
            reasons['manually_excluded'] += 1
        elif key in focus_ids:
            reasons['already_in_focus'] += 1
        elif _EXCLUDED_REPLAY_CLASSES.intersection(k for k, n in classes.items() if n):
            reasons['rider_category'] += 1
        elif classes.get('pedestrian') or any(target == 0 for target, _ in read_labels(base / row['label'])):
            reasons['person_positive'] += 1
        else:
            candidates.append(key)
    candidates.sort(key=lambda key: (-scores[key], _stable_key(seed, key), key))
    return candidates, reasons


def _reject_cross_source_holdouts(mio: list[dict], external: list[dict]) -> None:
    by_pixel = {}
    for row in mio:
        pixel = row['pixel_sha256']
        if pixel not in by_pixel or row['split'] != 'train':
            by_pixel[pixel] = row
    for row in external:
        other = by_pixel.get(row['pixel_sha256'])
        if other and (row['split'] != 'train' or other['split'] != 'train'):
            raise ValueError(f'Cross-source holdout pixel collision: {other["id"]} ({other["split"]}) '
                             f'and {row["id"]} ({row["split"]})')


def _select_external(root: Path, records: list[dict], limit: int, seed: int) -> tuple[list[dict], dict]:
    eligible = []
    for row in records:
        if row['split'] != 'train':
            continue
        labels = read_labels(root / row['label'])
        if len(labels) <= 100 and any(target == 0 for target, _ in labels):
            eligible.append(row)
    eligible.sort(key=lambda row: (_stable_key(seed, row['id']), row['id']))
    selected = eligible[:limit]
    return selected, dict(dataset=str(root), manifest_sha256=sha256(root / 'manifest.jsonl'),
                          requested_train_limit=limit, eligible_train_images=len(eligible),
                          selected_train_ids=[row['id'] for row in selected])


def prepare_refinement(base: Path, focus: Path, mining: Path, output: Path, *, extra_backgrounds: int = 8000,
                       external: Path | None = None, external_train_limit: int = 1500,
                       excluded_ids: tuple[str, ...] = (), seed: int = 42) -> Path:
    """Filter reviewed background exclusions and add eligible training images."""
    base, focus, mining = (Path(p).resolve() for p in (base, focus, mining))
    external = Path(external).resolve() if external is not None else None
    inputs = (base, focus, mining) + ((external,) if external is not None else ())
    output = _output_path(output, *inputs)
    for name, value, maximum in (('extra_backgrounds', extra_backgrounds, 8000),
                                 ('external_train_limit', external_train_limit, 1500), ('seed', seed, None)):
        if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
            raise ValueError(f'{name} must be a nonnegative integer' + (f' up to {maximum}' if maximum is not None else ''))
    if any(not isinstance(key, str) or not key for key in excluded_ids):
        raise ValueError('Excluded ids must be nonempty strings')
    validate_dataset(base)
    validate_dataset(focus)
    originals, focused = _manifest(base), _manifest(focus)
    holdouts = [r for r in focused if r['split'] != 'train']
    if holdouts != [r for r in originals if r['split'] != 'train']:
        raise ValueError('Focus holdout records or their order differ from original MIO')
    original_ids = {r['id']: r for r in originals}
    for row in focused:
        if row['id'] in original_ids and row != original_ids[row['id']]:
            raise ValueError(f'Focus changed original record: {row["id"]}')
    mining_data = mining.read_bytes()
    scores = _mined_scores(mining_data, mining, original_ids)
    excluded = set(excluded_ids)
    focused_by_id = {r['id']: r for r in focused}
    removed_focus = []
    for key in sorted(excluded):
        focus_row = focused_by_id.get(key)
        row = focus_row if focus_row is not None else original_ids.get(key)
        if row is None:
            raise ValueError(f'Excluded id is unknown to original and focus datasets: {key}')
        if row['split'] != 'train':
            raise ValueError(f'Excluded id belongs to a holdout: {key}')
        if focus_row is not None:
            if row['source_classes'].get('pedestrian') or any(
                    target == 0 for target, _ in read_labels(focus / row['label'])):
                raise ValueError(f'Excluded focus id has person annotations: {key}')
            removed_focus.append(key)
    removal_audit = dict(removed_focus_background_ids=removed_focus,
                         removed_focus_background_count=len(removed_focus))
    ranked, rejections = _rank_backgrounds(base, original_ids, scores, set(focused_by_id), excluded, seed)
    selected_backgrounds = ranked[:extra_backgrounds]
    external_rows = []
    external_audit = None
    if external is not None:
        validate_dataset(external)
        external_records = _manifest(external)
        _reject_cross_source_holdouts(originals + focused, external_records)
        external_rows, external_audit = _select_external(external, external_records, external_train_limit, seed)
    entries = ([(focus, row) for row in focused if row['split'] == 'train' and row['id'] not in excluded]
               + [(base, original_ids[key]) for key in selected_backgrounds]
               + [(external, row) for row in external_rows]
               + [(focus, row) for row in holdouts])
    seen = {field: set() for field in ('id', 'image', 'label')}
    for _, row in entries:
        for field, values in seen.items():
            key = row[field].casefold()
            if key in values:
                raise ValueError(f'Duplicate output {field}: {row[field]}')
            values.add(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.road-refinement-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        for root, row in entries:
            for field in ('image', 'label'):
                destination = scoped(stage, row[field])
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(scoped(root, row[field]), destination)
        audit = stage / 'refinement.json'
        write_json(audit, dict(schema_version=1, seed=seed, base=str(base), focus=str(focus), mining=str(mining),
                               original_manifest_sha256=sha256(base / 'manifest.jsonl'),
                               focus_manifest_sha256=sha256(focus / 'manifest.jsonl'),
                               mining_sha256=hashlib.sha256(mining_data).hexdigest(),
                               mined_images=len(scores), background_exclusion_counts=dict(rejections),
                               excluded_ids=sorted(excluded), requested_backgrounds=extra_backgrounds,
                               eligible_backgrounds=len(ranked),
                               added_backgrounds=[dict(id=key, score=scores[key]) for key in selected_backgrounds],
                               external=external_audit, holdouts_preserved=True, **removal_audit))
        summary = dict(read_json(focus / 'summary.json'), source='mio-road-refinement-v3',
                       refinement_sha256=sha256(audit), **removal_audit)
        _dataset_files(stage, [row for _, row in entries], summary, holdouts=focus)
        validate_dataset(stage)
        _publish(stage, output)
    return output
