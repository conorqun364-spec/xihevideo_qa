"""Train-only smoke context tiles with inherited annotation scope and provenance."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoke_crops import crop_labels
from sliced_detection import tile_windows
from dataset import image_signature, json_lines, tally
from fire_utils import NAMES, read_json, sha256, unique_output, write_json


def refine_sampling(rows, schedule, hard_ids):
    from rebalance import verify_schedule
    verify_schedule(rows, schedule)
    result = dict(schedule)
    for row in rows:
        if row['split'] != 'train' or row['review'] != 'verified_negative':
            continue
        if row['source'] == 'pyro-sdis-v2' and row['image_sha256'] in hard_ids:
            result[row['image']] = max(result[row['image']], 6)
        if row.get('derived_kind') == 'smoke_context_crop' and row.get('hard_negative'):
            result[row['image']] = max(result[row['image']], 4)
    verify_schedule(rows, result)
    return result


def select_training_tiles(parent, labels, *, size=768, detections=()):
    if parent['split'] != 'train':
        raise ValueError('Only training originals may produce training tiles')
    if not labels and parent['review'] != 'verified_negative':
        raise ValueError('Empty labels require verified negative provenance')
    width, height = parent['width'], parent['height']
    candidates = []
    for window in tile_windows(width, height, size, .2):
        mapped = crop_labels(labels, width, height, window)
        if mapped is None:
            continue
        x0, y0, x1, y1 = window
        complete_smoke = sum(
            category == 1 and w * width * h * height * (640 / max(width, height)) ** 2 < 96 ** 2
            and x0 <= (x - w / 2) * width and (x + w / 2) * width <= x1
            and y0 <= (y - h / 2) * height and (y + h / 2) * height <= y1
            for category, x, y, w, h in labels
        )
        if labels and not complete_smoke:
            continue
        false_confidence = max((float(box[4]) for box in detections
                               if box[5] == 1 and x0 <= (box[0] + box[2]) / 2 <= x1
                               and y0 <= (box[1] + box[3]) / 2 <= y1), default=0.)
        stable_order = hashlib.sha256((parent['image_sha256'] + str(window)).encode()).hexdigest()
        candidates.append((-complete_smoke, -false_confidence, stable_order, window, mapped))
    candidates.sort(key=lambda item: item[:3])
    return [(item[3], item[4]) for item in candidates[:2]]


def derive_tile_record(parent, window, *, image_sha, pixel_sha, label_sha, labels):
    if parent['split'] != 'train':
        raise ValueError('A derived tile cannot change a held-out partition')
    return dict(parent, source='crop-v4-' + parent['source'],
                image=f'images/train/{image_sha}.jpg', label=f'labels/train/{image_sha}.txt',
                image_sha256=image_sha, pixel_sha256=pixel_sha, label_sha256=label_sha,
                source_image=parent['image'], source_label=parent['label'],
                source_label_sha256=parent['label_sha256'],
                derived_from_sha256=parent['image_sha256'], crop_window=list(window),
                width=window[2] - window[0], height=window[3] - window[1],
                review='complete' if labels else 'verified_negative',
                annotation_version=parent['annotation_version'] + '; smoke-context-v4',
                derived_kind='smoke_context_crop')


def prepare_tiles(data, output, mining, *, size=768, per_group=400):
    from PIL import Image
    data = Path(data).resolve(strict=True)
    output = unique_output(Path(output).resolve())
    summary = read_json(data / 'summary.json')
    for name, extension in [('manifest', '.jsonl'), ('sources', '.json')]:
        if sha256(data / (name + extension)) != summary[name + '_sha256']:
            raise ValueError('Prepared source metadata changed')
    rows = list(json_lines(data / 'manifest.jsonl'))
    old_sources = read_json(data / 'sources.json')
    mined = read_json(mining)
    if mined['split'] != 'train':
        raise ValueError('Mining must use training backgrounds')
    backgrounds = {row['image_sha256'] for row in rows
                   if row['split'] == 'train' and row['review'] == 'verified_negative'}
    hard_ids = {row['image_sha256'] for row in mined['hard_negatives']}
    if not hard_ids <= backgrounds:
        raise ValueError('Mined negatives must be verified training backgrounds')
    excluded = set(mined.get('excluded_negative_ids', []))
    detections = mined.get('predictions', {})
    if not set(detections) <= backgrounds or not excluded <= backgrounds:
        raise ValueError('Background review references an invalid parent')
    selected = sorted((r for r in rows if r['split'] == 'train'
                       and r['source'] == 'pyro-sdis-v2'), key=lambda r: r['image_sha256'])
    for kind in ('images', 'labels'):
        (output / kind / 'train').mkdir(parents=True)
    seen = {row['pixel_sha256'] for row in rows}
    records, sources = [], {}
    positives_by_group, skipped = Counter(), Counter()
    counts = defaultdict(Counter)
    for index, parent in enumerate(selected):
        labels = [list(map(float, line.split())) for line in (data / parent['label']).read_text().splitlines()]
        if parent['image_sha256'] in excluded:
            skipped['negative_review_exclusion'] += 1
            continue
        if labels and positives_by_group[parent['group_id']] >= per_group:
            skipped['positive_group_cap'] += 1
            continue
        options = select_training_tiles(parent, labels, size=size,
                                        detections=detections.get(parent['image_sha256'], []))
        if not options:
            skipped['no_safe_smoke_window'] += 1
            continue
        if sha256(data / parent['image']) != parent['image_sha256'] or sha256(data / parent['label']) != parent['label_sha256']:
            raise ValueError('Parent image or labels changed')
        written = 0
        with Image.open(data / parent['image']) as image:
            for window, mapped in options:
                temporary = output / 'pending-tile.jpg'
                image.convert('RGB').crop(window).save(temporary, quality=95, subsampling=0)
                _, pixels, _, _ = image_signature(temporary)
                if pixels in seen:
                    temporary.unlink()
                    skipped['duplicate_pixels'] += 1
                    continue
                seen.add(pixels)
                encoded = ''.join(str(v[0]) + ' ' + ' '.join(format(n, '.12g') for n in v[1:]) + '\n' for v in mapped).encode()
                row = derive_tile_record(parent, window, image_sha=sha256(temporary), pixel_sha=pixels,
                                         label_sha=hashlib.sha256(encoded).hexdigest(), labels=mapped)
                row['hard_negative'] = parent['image_sha256'] in hard_ids
                temporary.rename(output / row['image'])
                (output / row['label']).write_bytes(encoded)
                sources[row['source']] = dict(old_sources[parent['source']], class_map={'0': 'fire', '1': 'smoke'},
                    version=old_sources[parent['source']]['version'] + '; context-v4',
                    parent_source=parent['source'],
                    transformation=f'{size}px grid; 20% overlap; max 2 tiles/parent; JPEG95 4:4:4')
                records.append(row)
                tally(counts, row, encoded.decode().splitlines())
                written += 1
        if labels and written:
            positives_by_group[parent['group_id']] += 1
        if index % 250 == 0:
            print('Tile preparation', index, '/', len(selected), 'saved', len(records), flush=True)
    if not records:
        raise ValueError('No usable training tiles')
    write_json(output / 'sources.json', sources)
    (output / 'manifest.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in records))
    (output / 'train.txt').write_text(''.join('./' + r['image'] + '\n' for r in records))
    write_json(output / 'dataset.yaml', dict(train='train.txt', names=NAMES))
    c = counts['train']
    splits = dict(train=dict(images=c['images'], verified_negatives=c['negatives'], both=c['both'],
                            image_only_images=c['image_only'], boxes={n: c[n] for n in NAMES}))
    write_json(output / 'summary.json', dict(format_version=1, names=NAMES, splits=splits,
        source_inventory_sha256=summary['manifest_sha256'], manifest_sha256=sha256(output / 'manifest.jsonl'),
        sources_sha256=sha256(output / 'sources.json')))
    report = dict(status='completed', tiles=len(records), negatives=c['negatives'],
                  positive_parents_by_group=dict(positives_by_group), skipped=dict(skipped),
                  tile_size=size, per_group_cap=per_group, mining_sha256=sha256(mining),
                  source_manifest_sha256=summary['manifest_sha256'],
                  disk_bytes=sum((output / r['image']).stat().st_size for r in records))
    write_json(output / 'tile-report.json', report)
    return report
