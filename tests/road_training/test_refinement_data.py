import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from tests.road_training.test_person_focus import rebuild
from xihevideo_causal_qa.road_training.common import sha256
from xihevideo_causal_qa.road_training.dataset import prepare_mio
from xihevideo_causal_qa.road_training.person_focus import prepare_person_focus
from xihevideo_causal_qa.road_training.validation import read_labels, validate_dataset


def refinement():
    name = 'xihevideo_causal_qa.road_training.refinement_data'
    assert importlib.util.find_spec(name), 'v3 data preparation module missing'
    return importlib.import_module(name)


def manifest(root):
    return [json.loads(line) for line in (root/'manifest.jsonl').read_text().splitlines()]


def source_pair(root, split, stem, color, rows):
    prefix = root/f'VisDrone2019-DET-{split}'
    image = prefix/f'images/{stem}.png'
    annotation = prefix/f'annotations/{stem}.txt'
    image.parent.mkdir(parents=True, exist_ok=True)
    annotation.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (100, 80), color).save(image)
    annotation.write_text(rows, encoding='utf-8')
    return image, annotation


PERSON = '0,1,10,10,1,1,0,0\n'
VEHICLE = '15,15,10,10,1,4,0,0\n'


@pytest.fixture
def drone(tmp_path):
    root = tmp_path/'raw'
    source_pair(root, 'train', '0000001_03000_d_0000002', (1, 2, 3),
                '-4,2,14,10,1,2,1,2\n90,74,20,20,1,9,0,0\n10,10,8,8,1,3,0,0\n')
    source_pair(root, 'train', '0000001_03000_d_0000003', (4, 5, 6), PERSON + VEHICLE)
    source_pair(root, 'val', '0000002_02540_d_0000001', (10, 10, 10), PERSON + VEHICLE)
    source_pair(root, 'test-dev', '0000003_02999_d_0000001', (20, 20, 20), PERSON + VEHICLE)
    return root


def test_visdrone_keeps_official_splits_maps_and_clips_boxes(drone, tmp_path):
    output = refinement().prepare_visdrone(drone, tmp_path/'prepared')
    assert validate_dataset(output)['status'] == 'valid'
    train, next_frame, val, test = manifest(output)
    assert [r['split'] for r in (train, next_frame, val, test)] == ['train', 'train', 'val', 'test']
    assert train['id'] == 'visdrone_0000001_03000_d_0000002'
    assert train['source_group'] == next_frame['source_group']
    assert train['source_group'] != val['source_group']
    assert test['source_split'] == 'test-dev'
    assert all(r['source_name'] == Path(r['image']).name for r in (train, next_frame, val, test))
    for field in ('source_image', 'source_annotation'):
        assert (drone/train[field]).is_file()
    assert train['source_annotation_sha256'] == sha256(drone/train['source_annotation'])
    assert train['image_sha256'] == sha256(drone/train['source_image'])
    labels = read_labels(output/train['label'])
    assert [target for target, _ in labels] == [0, 1]
    assert labels[0][1] == pytest.approx([0, 2/80, .1, 12/80])
    assert labels[1][1] == pytest.approx([.9, 74/80, 1, 1])


def test_visdrone_excludes_entire_images_and_audits_each_reason(drone, tmp_path):
    for i, (suffix, row) in enumerate([
        ('zero', '0,0,1,1,0,2,0,0\n'), ('region', '0,0,1,1,1,0,0,0\n'),
        ('other', '0,0,1,1,1,11,0,0\n'), ('invisible', '200,2,3,3,1,1,0,0\n'),
    ]):
        source_pair(drone, 'train', suffix, (50, i, 50), PERSON + VEHICLE + row)
    source_pair(drone, 'train', 'out_of_scope', (77, 20, 99), '10,0,1,1,1,10,0,0\n')
    output = refinement().prepare_visdrone(drone, tmp_path/'prepared')
    ids = {r['id'] for r in manifest(output)}
    assert not ids.intersection({'visdrone_zero', 'visdrone_region', 'visdrone_other', 'visdrone_invisible'})
    assert 'visdrone_out_of_scope' in ids
    assert (output/'labels/train/visdrone_out_of_scope.txt').read_bytes() == b''
    audit = json.loads((output/'exclusions.json').read_bytes())
    assert audit['reason_counts'] == {'score_zero': 1, 'category_0': 1, 'category_11': 1, 'invisible_target_box': 1}
    for row in audit['excluded']:
        assert row['split'] == 'train'
        assert row['source_annotation_sha256'] == sha256(drone/row['source_annotation'])
    assert not list(drone.rglob('manifest.jsonl'))


@pytest.mark.parametrize(('row', 'error'), [
    ('nan,0,10,10,1,1,0,0\n', 'finite'),
    ('0,0,10,10,1,12,0,0\n', 'category'),
    ('0,0,10,10,1,1,0\n', 'columns'),
    ('0,0,10,10,1,1,0,0,99\n', 'columns'),
    ('1e308,0,1e308,10,1,1,0,0\n', 'finite'),
])
def test_visdrone_rejects_malformed_rows_even_after_ignore(drone, tmp_path, row, error):
    source_pair(drone, 'train', 'broken', (50, 3, 10), '0,0,1,1,0,0,0,0\n' + row)
    output = tmp_path/'prepared'
    with pytest.raises(ValueError, match=error):
        refinement().prepare_visdrone(drone, output)
    assert not output.exists()


@pytest.mark.parametrize('kind', ['clip', 'pixel'])
def test_visdrone_refuses_to_hide_overlapping_official_splits(drone, tmp_path, kind):
    if kind == 'clip':
        source_pair(drone, 'val', '0000001_03000_d_0000099', (99, 3, 10), PERSON + VEHICLE)
    else:
        source_pair(drone, 'val', 'another_filename', (1, 2, 3), PERSON + VEHICLE)
    with pytest.raises(ValueError, match='leakage'):
        refinement().prepare_visdrone(drone, tmp_path/'prepared')


def test_visdrone_output_cannot_overlap_input(drone):
    for output in (drone/'prepared', drone.parent):
        with pytest.raises(ValueError, match='input'):
            refinement().prepare_visdrone(drone, output)
    assert not (drone/'prepared').exists()


def test_visdrone_refuses_concurrent_or_preexisting_output(drone, tmp_path, monkeypatch):
    module = refinement()
    output = tmp_path/'prepared'
    validate = module.validate_dataset

    def race(stage):
        result = validate(stage)
        output.mkdir()
        return result

    monkeypatch.setattr(module, 'validate_dataset', race)
    with pytest.raises(FileExistsError):
        module.prepare_visdrone(drone, output)
    assert output.is_dir() and not list(output.iterdir())
    with pytest.raises(FileExistsError):
        module.prepare_visdrone(drone, output)


@pytest.fixture
def mio(tmp_path):
    source = tmp_path/'images'
    source.mkdir()
    annotations = tmp_path/'mio.csv'
    rows = []
    for i in range(24):
        image_id = f'mio{i:02}'
        Image.new('RGB', (100, 80), (175, i, i+10)).save(source/f'{image_id}.png')
        rows += [f'{image_id},pedestrian,0,0,9,9\n', f'{image_id},car,15,15,24,24\n']
    annotations.write_text(''.join(rows), encoding='utf-8')
    base = prepare_mio(source, annotations, tmp_path/'base', allow_image_split=True)
    all_rows = manifest(base)
    train = [r for r in all_rows if r['split'] == 'train']
    kinds = ('already_focused', 'top', 'tie1', 'tie2', 'bicycle', 'motorcycle', 'non-motorized_vehicle', 'excluded')
    ids = {kind: record['id'] for kind, record in zip(kinds, train)}
    for offset, (kind, record) in enumerate(zip(kinds, train)):
        key = record['id']
        rows = [line for line in rows if not line.startswith(f'{key},pedestrian,')]
        if 4 <= offset <= 6:
            rows.append(f'{key},{kind},0,0,9,9\n')
    annotations.write_text(''.join(rows), encoding='utf-8')
    # Repeat with the same IDs and seed: only the annotations change.
    original = prepare_mio(source, annotations, tmp_path/'original', allow_image_split=True)
    focus = prepare_person_focus(original, source, annotations, tmp_path/'focus', vehicle_images=0)
    focus_rows = manifest(focus)
    focus_rows.insert(0, next(r for r in manifest(original) if r['id'] == ids['already_focused']))
    row = focus_rows[0]
    for key in ('image', 'label'):
        (focus/row[key]).write_bytes((original/row[key]).read_bytes())
    rebuild(focus, focus_rows)
    return original, focus, ids


def mining_file(tmp_path, entries):
    path = tmp_path/'mining.jsonl'
    path.write_text(''.join(json.dumps(dict(id=key, score=score)) + '\n' for key, score in entries), encoding='utf-8')
    return path


def test_refinement_ranks_train_backgrounds_preserves_labels_and_holdouts(mio, tmp_path):
    base, focus, ids = mio
    scores = dict(already_focused=1, top=.8, tie1=.4, tie2=.4, bicycle=1, motorcycle=1)
    scores.update({'non-motorized_vehicle': 1, 'excluded': 1})
    positive = next(r['id'] for r in manifest(base) if r['split'] == 'train' and r['id'] not in ids.values())
    entries = [(ids[k], v) for k, v in scores.items()] + [(positive, 1)]
    mining = mining_file(tmp_path, entries)
    prepare = refinement().prepare_refinement
    args = dict(extra_backgrounds=2, excluded_ids=(ids['excluded'],), seed=27)
    output = prepare(base, focus, mining, tmp_path/'refined', **args)
    before, after = manifest(focus), manifest(output)
    assert validate_dataset(output)['status'] == 'valid'
    assert [r for r in after if r['split'] != 'train'] == [r for r in before if r['split'] != 'train']
    for split in ('val', 'test'):
        assert (focus/f'{split}.txt').read_bytes() == (output/f'{split}.txt').read_bytes()
    added = [r for r in after if r['id'] not in {x['id'] for x in before}]
    tie = min((ids['tie1'], ids['tie2']), key=lambda key: hashlib.sha256(f'27:{key}'.encode()).digest())
    assert [r['id'] for r in added] == [ids['top'], tie]
    assert all((output/r['label']).read_bytes() == (base/r['label']).read_bytes() != b'' for r in added)
    report = json.loads((output/'refinement.json').read_bytes())
    assert report['added_backgrounds'] == [dict(id=ids['top'], score=.8), dict(id=tie, score=.4)]
    reordered_mining = mining_file(tmp_path, reversed(entries))
    assert manifest(prepare(base, focus, reordered_mining, tmp_path/'again', **args)) == after


@pytest.mark.parametrize(('entries', 'error'), [
    ('held', 'held-out'), ('unknown', 'unknown'), ('duplicate', 'duplicate'),
    ([(None, .3)], 'id'), ([(None, True)], 'score'), ([(None, '0.8')], 'score'),
    ([(None, float('inf'))], 'score'), ([(None, float('nan'))], 'score'), ([(None, 1.1)], 'score'),
])
def test_refinement_rejects_invalid_mining(mio, tmp_path, entries, error):
    base, focus, ids = mio
    held_id = next(r['id'] for r in manifest(base) if r['split'] != 'train')
    if isinstance(entries, list):
        entries = [(ids['top'] if score != .3 else key, score) for key, score in entries]
    else:
        entries = {'held': [(held_id, .9)], 'unknown': [('unknown', .9)],
                   'duplicate': [(ids['top'], .2), (ids['top'], .2)]}[entries]
    output = tmp_path/'refined'
    with pytest.raises(ValueError, match=error):
        refinement().prepare_refinement(base, focus, mining_file(tmp_path, entries), output)
    assert not output.exists()


def test_refinement_uses_only_bounded_person_external_train(drone, mio, tmp_path):
    base, focus, _ = mio
    source_pair(drone, 'train', 'vehicle_only', (55, 80, 80), VEHICLE)
    source_pair(drone, 'train', 'crowded', (56, 80, 80), PERSON * 100 + VEHICLE)
    api = refinement()
    external = api.prepare_visdrone(drone, tmp_path/'external')
    output = api.prepare_refinement(base, focus, mining_file(tmp_path, []), tmp_path/'refined',
                                    external=external, external_train_limit=1)
    selected = [r for r in manifest(output) if r['id'].startswith('visdrone_')]
    assert len(selected) == 1
    record, = selected
    assert record['split'] == 'train'
    assert record['id'] in {'visdrone_0000001_03000_d_0000002', 'visdrone_0000001_03000_d_0000003'}
    assert (output/record['label']).read_bytes() == (external/record['label']).read_bytes()
    report = json.loads((output/'refinement.json').read_bytes())
    assert report['external']['eligible_train_images'] == 2
    assert report['external']['selected_train_ids'] == [record['id']]


@pytest.mark.parametrize('duplicate_split', ['train', 'test-dev'])
def test_refinement_rejects_cross_source_holdout_pixels(drone, mio, tmp_path, duplicate_split):
    base, focus, _ = mio
    mio_split = 'val' if duplicate_split == 'train' else 'train'
    row = next(r for r in manifest(base) if r['split'] == mio_split)
    image, _ = source_pair(drone, duplicate_split, 'collides', (45, 80, 80), PERSON + VEHICLE)
    image.write_bytes((base/row['image']).read_bytes())
    api = refinement()
    external = api.prepare_visdrone(drone, tmp_path/'external')
    output = tmp_path/'refined'
    with pytest.raises(ValueError, match='holdout pixel'):
        api.prepare_refinement(base, focus, mining_file(tmp_path, []), output, external=external)
    assert not output.exists()


def test_refinement_rejects_changed_focus_holdout_records(mio, tmp_path):
    base, focus, _ = mio
    records = manifest(focus)
    next(r for r in records if r['split'] != 'train')['source_group'] = 'changed'
    rebuild(focus, records)
    with pytest.raises(ValueError, match='holdout'):
        refinement().prepare_refinement(base, focus, mining_file(tmp_path, []), tmp_path/'refined')


def test_refinement_refuses_output_over_input_and_concurrent_destinations(mio, tmp_path, monkeypatch):
    base, focus, _ = mio
    mining = mining_file(tmp_path, [])
    module = refinement()
    for output in (base/'child', focus/'child', tmp_path):
        with pytest.raises(ValueError, match='input'):
            module.prepare_refinement(base, focus, mining, output)
    output = tmp_path/'refined'
    validate = module.validate_dataset

    def race(path):
        result = validate(path)
        if path not in (base, focus):
            output.mkdir()
        return result

    monkeypatch.setattr(module, 'validate_dataset', race)
    with pytest.raises(FileExistsError):
        module.prepare_refinement(base, focus, mining, output)
    assert output.is_dir() and not list(output.iterdir())


def test_refinement_excludes_reviewed_focus_background_without_readding_it(mio, tmp_path):
    base, focus, ids = mio
    before = manifest(focus)
    removed_id = ids['already_focused']
    removed = next(row for row in before if row['id'] == removed_id)
    mining = mining_file(tmp_path, [(removed_id, .99), (ids['top'], .8)])
    output = refinement().prepare_refinement(base, focus, mining, tmp_path/'refined',
                                             extra_backgrounds=1, excluded_ids=(removed_id,))
    out_rows = manifest(output)
    original_focus_ids = {r['id'] for r in before}
    assert [r for r in out_rows if r['id'] in original_focus_ids] == [r for r in before if r['id'] != removed_id]
    assert [r['id'] for r in out_rows if r['id'] not in original_focus_ids] == [ids['top']]
    for field in ('image', 'label'):
        assert (focus/removed[field]).is_file()
        assert not (output/removed[field]).exists()
    for name in ('summary.json', 'refinement.json'):
        audit = json.loads((output/name).read_bytes())
        assert audit['removed_focus_background_ids'] == [removed_id]
        assert audit['removed_focus_background_count'] == 1


@pytest.mark.parametrize('kind', ['holdout', 'unknown', 'person'])
def test_refinement_rejects_unreviewable_exclusion_ids(mio, tmp_path, kind):
    base, focus, _ = mio
    if kind == 'holdout':
        image_id = next(row['id'] for row in manifest(focus) if row['split'] != 'train')
    elif kind == 'person':
        image_id = next(row['id'] for row in manifest(focus)
                        if row['split'] == 'train' and any(cls == 0 for cls, _ in read_labels(focus/row['label'])))
    else:
        image_id = 'unknown_image'
    output = tmp_path/'refined'
    with pytest.raises(ValueError, match=kind):
        refinement().prepare_refinement(base, focus, mining_file(tmp_path, []), output, excluded_ids=(image_id,))
    assert not output.exists()
