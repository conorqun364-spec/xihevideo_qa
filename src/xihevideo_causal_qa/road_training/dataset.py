from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .common import NAMES, SPLITS, sha256, write_json

CLASS_MAP = {
    'pedestrian': 0,
    'car': 1, 'bus': 1, 'articulated_truck': 1, 'pickup_truck': 1,
    'single_unit_truck': 1, 'work_van': 1, 'motorized_vehicle': 1,
    'bicycle': None, 'motorcycle': None, 'non-motorized_vehicle': None,
}


def read_annotations(path: Path) -> dict:
    annotations = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for number, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) != 6:
                raise ValueError(f'CSV line {number}: expected 6 columns, no header')
            key, name = row[:2]
            if not re.fullmatch(r'[A-Za-z0-9_-]+', key) or name not in CLASS_MAP:
                raise ValueError(f'CSV line {number}: invalid image id or unknown class: {key}, {name}')
            try:
                box = tuple(int(value) for value in row[2:])
            except ValueError as exc:
                raise ValueError(f'CSV line {number}: expected integer pixel coordinates') from exc
            x1, y1, x2, y2 = box
            if min(box) < 0 or x1 > x2 or y1 > y2:
                raise ValueError(f'CSV line {number}, {key}: invalid inclusive box {box}')
            annotations[key].append((name, box))
    if not annotations:
        raise ValueError('No ground truth annotations found')
    return dict(annotations)


def _groups(path: Path | None, keys: list[str]) -> dict[str, str]:
    if path is None:
        return {key: key for key in keys}
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['image_id', 'group_id']:
            raise ValueError('group CSV header must be image_id,group_id')
        for row in reader:
            key, group = row['image_id'], row['group_id']
            if not key or not group or key in result:
                raise ValueError('group CSV contains empty or duplicate entries')
            result[key] = group
    missing = set(keys) - result.keys()
    if missing:
        raise ValueError(f'group CSV missing image: {min(missing)}')
    return result


def _partition(records: list[dict], ratios: tuple[float, ...], seed: int) -> None:
    # Union groups when identical decoded images are present across source groups.
    parents = {r['source_group']: r['source_group'] for r in records}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    seen = {}
    for row in records:
        other = seen.setdefault(row['pixel_sha256'], row['source_group'])
        parents[find(row['source_group'])] = find(other)
    buckets = defaultdict(list)
    for row in records:
        buckets[find(row['source_group'])].append(row)
    if len(buckets) < 3:
        raise ValueError('Need at least 3 independent groups after duplicate grouping')
    ordered = sorted(buckets)
    random.Random(seed).shuffle(ordered)
    # Large groups first; randomized ties are stable and do not depend on directory order.
    ordered.sort(key=lambda group: len(buckets[group]), reverse=True)
    counts = [0, 0, 0]
    for position, group in enumerate(ordered):
        empty = [i for i, count in enumerate(counts) if count == 0]
        candidates = empty if len(ordered) - position == len(empty) else range(3)
        split = max(candidates, key=lambda i: len(records) * ratios[i] - counts[i])
        for row in buckets[group]:
            row['split'] = SPLITS[split]
        counts[split] += len(buckets[group])


def prepare_mio(
    images: Path, annotations: Path, output: Path, *, groups: Path | None = None,
    allow_image_split: bool = False, max_images: int | None = None,
    seed: int = 42, ratios: tuple[float, float, float] = (.8, .1, .1),
) -> Path:
    images, annotations, output = Path(images).resolve(), Path(annotations).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if not images.is_dir():
        raise ValueError(f'Image directory does not exist: {images}')
    if groups is None and not allow_image_split:
        raise ValueError('Supply a group CSV, or explicitly allow image-only splitting')
    if len(ratios) != 3 or not all(0 < r < 1 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError('Three positive split ratios must sum to 1')
    if max_images is not None and max_images < 3:
        raise ValueError('max_images must be at least 3')
    rows = read_annotations(annotations)
    keys = sorted(rows, key=lambda key: hashlib.sha256(f'{seed}:{key}'.encode()).digest())
    keys = sorted(keys[:max_images])
    group_ids = _groups(Path(groups) if groups else None, keys)
    files = defaultdict(list)
    for file in images.iterdir():
        if file.is_file() and file.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            files[file.stem].append(file)
    records = []
    for key in keys:
        if len(files[key]) != 1:
            raise ValueError(f'{key}: expected exactly one source image, found {len(files[key])}')
        source = files[key][0]
        try:
            with Image.open(source) as image:
                image.load()
                if image.getexif().get(274, 1) != 1:
                    raise ValueError('Non-upright EXIF orientation would change annotation geometry')
                width, height = image.size
                pixels = hashlib.sha256(f'{width}:{height}:'.encode() + image.convert('RGB').tobytes()).hexdigest()
        except (OSError, ValueError) as exc:
            raise ValueError(f'{key}: cannot read source image: {exc}') from exc
        labels, classes = [], Counter()
        unique_rows = list(dict.fromkeys(rows[key]))
        for name, (x1, y1, x2, y2) in unique_rows:
            if x2 >= width or y2 >= height:
                raise ValueError(f'{key}: box outside {width}x{height}: {(x1,y1,x2,y2)}')
            classes[name] += 1
            target = CLASS_MAP[name]
            if target is not None:
                # Official MIO evaluator uses inclusive coordinates (x2-x1+1).
                labels.append(f'{target} {(x1+x2+1)/(2*width):.10f} {(y1+y2+1)/(2*height):.10f} '
                              f'{(x2-x1+1)/width:.10f} {(y2-y1+1)/height:.10f}')
        records.append(dict(id=key, source_name=source.name, source_group=group_ids[key],
                            width=width, height=height, image_sha256=sha256(source), pixel_sha256=pixels,
                            source_classes=dict(classes), duplicate_rows=len(rows[key])-len(unique_rows),
                            _source=source, _labels=labels))
    _partition(records, ratios, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed conversion never publishes a partially usable dataset directory.
    with tempfile.TemporaryDirectory(prefix='.road-prepare-', dir=output.parent) as stage:
        staging = Path(stage) / 'dataset'
        staging.mkdir()
        counts = {split: dict(images=0, objects={name: 0 for name in NAMES}, negatives=0) for split in SPLITS}
        lists = {split: [] for split in SPLITS}
        for row in records:
            split = row['split']
            row['image'] = f'images/{split}/{row["source_name"]}'
            row['label'] = f'labels/{split}/{row["id"]}.txt'
            for name in ('image', 'label'):
                (staging / row[name]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row.pop('_source'), staging / row['image'])
            labels = row.pop('_labels')
            (staging / row['label']).write_text(''.join(line + '\n' for line in labels), encoding='utf-8')
            row['label_sha256'] = sha256(staging / row['label'])
            counts[split]['images'] += 1
            counts[split]['negatives'] += not labels
            for line in labels:
                counts[split]['objects'][NAMES[int(line.split()[0])]] += 1
            lists[split].append('./' + row['image'])
        for split, entries in lists.items():
            (staging / f'{split}.txt').write_text('\n'.join(entries) + '\n', encoding='utf-8')
        # JSON is valid YAML; omit `path` so Ultralytics resolves relative to this file.
        write_json(staging / 'dataset.yaml', dict(train='train.txt', val='val.txt', test='test.txt', names=NAMES))
        (staging / 'manifest.jsonl').write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in records), encoding='utf-8')
        source_counts = Counter()
        for row in records:
            source_counts.update(row['source_classes'])
        summary = dict(schema_version=1, source='mio-tcd-localization', names=NAMES,
                       seed=seed, requested_ratios=ratios, source_annotations_sha256=sha256(annotations),
                       source_groups_sha256=sha256(Path(groups)) if groups else None,
                       split_mode='source_groups' if groups else 'image_only',
                       warnings=[] if groups else ['No camera/video groups supplied. Near-duplicate and scene leakage is unverified; these splits cannot establish cross-camera generalization.'],
                       source_objects=dict(source_counts), mapping=CLASS_MAP, splits=counts,
                       manifest_sha256=sha256(staging / 'manifest.jsonl'))
        write_json(staging / 'summary.json', summary)
        from .validation import validate_dataset
        validate_dataset(staging)
        staging.rename(output)
    return output
