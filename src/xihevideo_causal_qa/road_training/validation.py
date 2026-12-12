from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import NAMES, SPLITS, read_json, scoped, sha256


def read_labels(path: Path) -> list[tuple[int, list[float]]]:
    result = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        fields = line.split()
        try:
            if len(fields) != 5 or fields[0] not in {'0', '1'}:
                raise ValueError('expected class and four coordinates')
            x, y, w, h = values = [float(value) for value in fields[1:]]
            if not all(math.isfinite(v) for v in values) or not (0 < w <= 1 and 0 < h <= 1):
                raise ValueError('non-finite or invalid box size')
            if min(x-w/2, y-h/2) < -1e-8 or max(x+w/2, y+h/2) > 1+1e-8:
                raise ValueError('box outside image')
            result.append((int(fields[0]), [x-w/2, y-h/2, x+w/2, y+h/2]))
        except ValueError as exc:
            raise ValueError(f'{path.name}:{number}: {exc}') from exc
    return result


def validate_dataset(root: Path) -> dict:
    root = Path(root).resolve()
    try:
        summary = read_json(root / 'summary.json')
        config = read_json(root / 'dataset.yaml')
        if config != dict(train='train.txt', val='val.txt', test='test.txt', names=NAMES):
            raise ValueError('Unexpected dataset configuration or class order')
        if summary['manifest_sha256'] != sha256(root / 'manifest.jsonl'):
            raise ValueError('Dataset manifest hash mismatch')
        records = [json.loads(line) for line in (root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        if len({r['id'] for r in records}) != len(records):
            raise ValueError('Duplicate image identifiers')
        groups, pixels = {}, {}
        counts = {split: Counter() for split in SPLITS}
        split_images = {split: [] for split in SPLITS}
        for row in records:
            split = row['split']
            if split not in SPLITS:
                raise ValueError('Invalid split')
            expected_image = f'images/{split}/{row["source_name"]}'
            expected_label = f'labels/{split}/{row["id"]}.txt'
            if row['image'] != expected_image or row['label'] != expected_label:
                raise ValueError('Unexpected image/label layout')
            for key, digest in [('image', 'image_sha256'), ('label', 'label_sha256')]:
                if sha256(scoped(root, row[key])) != row[digest]:
                    raise ValueError(f'{row["id"]}: {key} hash mismatch')
            with Image.open(scoped(root, row['image'])) as image:
                image.load()
                if image.size != (row['width'], row['height']):
                    raise ValueError('Image dimensions changed')
                pixel_hash = hashlib.sha256(f'{image.width}:{image.height}:'.encode() + image.convert('RGB').tobytes()).hexdigest()
            if pixel_hash != row['pixel_sha256']:
                raise ValueError('Pixel digest mismatch')
            for store, key in ((groups, row['source_group']), (pixels, pixel_hash)):
                if store.setdefault(key, split) != split:
                    raise ValueError('Cross-split group or duplicate-image leakage')
            targets = read_labels(scoped(root, row['label']))
            counts[split].update(NAMES[cls] for cls, _ in targets)
            counts[split]['images'] += 1
            counts[split]['negatives'] += not targets
            split_images[split].append('./' + row['image'])
        for split in SPLITS:
            listed = (root / f'{split}.txt').read_text(encoding='utf-8').splitlines()
            if not listed or sorted(listed) != sorted(split_images[split]):
                raise ValueError(f'{split}: empty, duplicated or incorrect image list')
            if any(counts[split][name] == 0 for name in NAMES):
                raise ValueError(f'{split}: both classes need labelled instances; increase subset or improve source groups')
            actual = dict(images=counts[split]['images'], negatives=counts[split]['negatives'],
                          objects={name: counts[split][name] for name in NAMES})
            if actual != summary['splits'][split]:
                raise ValueError(f'{split}: summary counts mismatch')
        return dict(status='valid', images=len(records), names=NAMES, splits=summary['splits'],
                    dataset_sha256=summary['manifest_sha256'], warnings=summary['warnings'])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid dataset: {exc}') from exc


def split_records(root: Path, split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError('Unknown split')
    return [json.loads(line) for line in (root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()
            if json.loads(line)['split'] == split]
