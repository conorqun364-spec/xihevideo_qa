"""Increase pedestrian coverage while retaining the original evaluation splits."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import NAMES, SPLITS, sha256, write_json
from .dataset import CLASS_MAP, read_annotations
from .validation import validate_dataset


def _publish(stage: Path, output: Path) -> None:
    """Publish a directory atomically without replacing a concurrent destination."""
    if os.name == 'nt':
        stage.rename(output)  # Windows rename refuses every existing destination.
        return
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is None:
        raise OSError(errno.ENOSYS, 'Atomic no-replace directory publication unavailable')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(output))


def prepare_person_focus(base: Path, images: Path, annotations: Path, output: Path,
                         *, vehicle_images: int = 6000, seed: int = 42) -> Path:
    base, images, annotations, output = (Path(p).resolve() for p in (base, images, annotations, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(base) or output.is_relative_to(images):
        raise ValueError('Output must be outside all input directory trees')
    if type(vehicle_images) is not int or vehicle_images < 0 or type(seed) is not int or seed < 0:
        raise ValueError('vehicle_images and seed must be nonnegative integers')
    validate_dataset(base)
    original = json.loads((base/'summary.json').read_text(encoding='utf-8'))
    if original['split_mode'] != 'image_only':
        raise ValueError('Additional source camera groups are required for a group-based dataset')
    if sha256(annotations) != original['source_annotations_sha256']:
        raise ValueError('Source annotation identity differs from the original dataset')
    rows = read_annotations(annotations)
    records = [json.loads(line) for line in (base/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    known = {r['id'] for r in records}
    held_pixels = {r['pixel_sha256'] for r in records if r['split'] != 'train'}
    selected, nonperson = [], []
    for record in records:
        if record['split'] != 'train' or record['source_classes'].get('pedestrian', 0):
            selected.append(record)
        elif not (base/record['label']).read_text(encoding='utf-8').strip():
            selected.append(record)  # Retain verified target negatives.
        else:
            nonperson.append(record)
    nonperson.sort(key=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).digest())
    selected.extend(nonperson[:vehicle_images])
    added, excluded = [], []
    additional_ids = sorted(key for key, labels in rows.items()
                            if key not in known and any(name == 'pedestrian' for name, _ in labels))
    sources = {}
    for p in images.iterdir():
        if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            sources.setdefault(p.stem, []).append(p)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.person-focus-', dir=output.parent) as temporary:
        stage = Path(temporary)/'dataset'
        stage.mkdir()
        for key in additional_ids:
            if len(sources.get(key, [])) != 1:
                raise ValueError(f'{key}: expected exactly one source image')
            source = sources[key][0]
            with Image.open(source) as image:
                image.load()
                if image.getexif().get(274, 1) != 1:
                    raise ValueError(f'{key}: non-upright image orientation')
                width, height = image.size
                pixel_hash = hashlib.sha256(f'{width}:{height}:'.encode()+image.convert('RGB').tobytes()).hexdigest()
            if pixel_hash in held_pixels:
                excluded.append(key)
                continue
            labels, counts = [], Counter()
            unique = list(dict.fromkeys(rows[key]))
            for name, (x1, y1, x2, y2) in unique:
                if x2 >= width or y2 >= height:
                    raise ValueError(f'{key}: box outside image')
                counts[name] += 1
                cls = CLASS_MAP[name]
                if cls is not None:
                    labels.append(f'{cls} {(x1+x2+1)/(2*width):.10f} {(y1+y2+1)/(2*height):.10f} '
                                  f'{(x2-x1+1)/width:.10f} {(y2-y1+1)/height:.10f}')
            record = dict(id=key, source_name=source.name, source_group=key, width=width, height=height,
                          image_sha256=sha256(source), pixel_sha256=pixel_hash, source_classes=dict(counts),
                          duplicate_rows=len(rows[key])-len(unique), split='train',
                          image=f'images/train/{source.name}', label=f'labels/train/{key}.txt')
            (stage/record['image']).parent.mkdir(parents=True, exist_ok=True)
            (stage/record['label']).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, stage/record['image'])
            (stage/record['label']).write_text(''.join(line+'\n' for line in labels), encoding='utf-8')
            record['label_sha256'] = sha256(stage/record['label'])
            added.append(record)
        for record in selected:
            for field in ('image', 'label'):
                destination = stage/record[field]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base/record[field], destination)
        # Preserve held-out record order exactly; training order is deterministic.
        combined = sorted([r for r in selected if r['split']=='train']+added, key=lambda r: r['id'])
        combined += [r for r in records if r['split'] != 'train']
        counts = {}; source_counts = Counter()
        for split in SPLITS:
            current = [r for r in combined if r['split']==split]
            objects = Counter(); negatives = 0
            for record in current:
                labels = (stage/record['label']).read_text(encoding='utf-8').splitlines()
                negatives += not labels
                objects.update(NAMES[int(line.split()[0])] for line in labels)
                source_counts.update(record['source_classes'])
            counts[split] = dict(images=len(current), objects={name: objects[name] for name in NAMES}, negatives=negatives)
            (stage/f'{split}.txt').write_text(''.join('./'+r['image']+'\n' for r in current), encoding='utf-8')
        (stage/'manifest.jsonl').write_text(''.join(json.dumps(r, sort_keys=True)+'\n' for r in combined), encoding='utf-8')
        shutil.copyfile(base/'dataset.yaml', stage/'dataset.yaml')
        summary = dict(original, splits=counts, source_objects=dict(source_counts),
                       manifest_sha256=sha256(stage/'manifest.jsonl'))
        write_json(stage/'summary.json', summary)
        write_json(stage/'focus.json', dict(schema_version=1, original_dataset=str(base),
                   original_manifest_sha256=original['manifest_sha256'], seed=seed,
                   requested_vehicle_images=vehicle_images, selected_vehicle_images=min(vehicle_images,len(nonperson)),
                   added_person_images=len(added), added_person_ids=[r['id'] for r in added],
                   excluded_holdout_pixel_duplicates=excluded, holdouts_preserved=True,
                   selection='All original training person images + unused source person images + deterministic vehicle replay + original negatives'))
        validate_dataset(stage)
        _publish(stage, output)
    return output
