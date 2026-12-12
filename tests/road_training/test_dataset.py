import csv
import importlib
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image


def module():
    name = 'xihevideo_causal_qa.road_training.dataset'
    assert importlib.util.find_spec('xihevideo_causal_qa.road_training'), 'road training package missing'
    return importlib.import_module(name)


def fixture_data(root, count=30):
    images = root / 'source'
    images.mkdir(parents=True)
    rows = []
    for i in range(count):
        key = f'{i:08d}'
        Image.new('RGB', (100, 80), (i * 7 % 256, i * 3 % 256, i)).save(images / f'{key}.png')
        rows += [[key, 'pedestrian', 0, 0, 9, 19], [key, 'car', 20, 20, 39, 39]]
    annotations = root / 'gt_train.csv'
    with annotations.open('w', newline='') as f:
        csv.writer(f).writerows(rows)
    return images, annotations


def prepare(root, **kwargs):
    images, annotations = fixture_data(root)
    return module().prepare_mio(images, annotations, root / 'dataset', allow_image_split=True, **kwargs)


def manifest(path):
    return [json.loads(line) for line in (path / 'manifest.jsonl').read_text().splitlines()]


def test_converts_inclusive_boxes_and_records_provenance(tmp_path):
    output = prepare(tmp_path)
    record = manifest(output)[0]
    lines = (output / record['label']).read_text().splitlines()
    assert [float(x) for x in lines[0].split()] == pytest.approx([0, .05, .125, .1, .25])
    assert [float(x) for x in lines[1].split()] == pytest.approx([1, .3, .375, .2, .25])
    assert len(record['image_sha256']) == 64
    assert len(record['pixel_sha256']) == 64
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['split_mode'] == 'image_only'
    assert summary['warnings']
    assert sum(s['images'] for s in summary['splits'].values()) == 30


def test_maps_motorized_vehicle_and_keeps_known_target_negatives(tmp_path):
    images, ann = fixture_data(tmp_path)
    with ann.open('a') as f:
        f.write('00000000,motorized_vehicle,50,50,50,50\n')
        f.write('negative,bicycle,0,0,9,9\n')
    Image.new('RGB', (100, 80), 'yellow').save(images / 'negative.png')
    Image.new('RGB', (100, 80), 'red').save(images / 'unlabelled.png')
    out = module().prepare_mio(images, ann, tmp_path / 'dataset', allow_image_split=True)
    records = {r['id']: r for r in manifest(out)}
    assert 'unlabelled' not in records
    assert (out / records['negative']['label']).read_text() == ''
    assert len((out / records['00000000']['label']).read_text().splitlines()) == 3


@pytest.mark.parametrize('row', [
    '00000000,unknown,0,0,2,2', '00000000,car,20,0,1,2',
    '00000000,car,0,0,100,2', '00000000,car,nan,0,2,2',
    '../outside,car,0,0,2,2', '00000000,car,0,0,2',
])
def test_rejects_bad_annotations_without_partial_output(tmp_path, row):
    images, ann = fixture_data(tmp_path)
    with ann.open('a') as f:
        f.write(row + '\n')
    with pytest.raises(ValueError):
        module().prepare_mio(images, ann, tmp_path / 'dataset', allow_image_split=True)
    assert not (tmp_path / 'dataset').exists()


def test_missing_positive_image_fails(tmp_path):
    images, ann = fixture_data(tmp_path)
    (images / '00000000.png').unlink()
    with pytest.raises(ValueError, match='00000000'):
        module().prepare_mio(images, ann, tmp_path / 'dataset', allow_image_split=True)


def test_requires_groups_or_explicit_image_split(tmp_path):
    images, ann = fixture_data(tmp_path)
    with pytest.raises(ValueError, match='group'):
        module().prepare_mio(images, ann, tmp_path / 'dataset')


def test_groups_and_identical_pixels_cannot_cross_splits(tmp_path):
    images, ann = fixture_data(tmp_path)
    shutil.copy2(images / '00000000.png', images / '00000006.png')
    groups = tmp_path / 'groups.csv'
    groups.write_text('image_id,group_id\n' + ''.join(f'{i:08d},camera-{i//3}\n' for i in range(30)))
    out = module().prepare_mio(images, ann, tmp_path / 'dataset', groups=groups)
    seen = {}
    records = manifest(out)
    for r in records:
        assert seen.setdefault(r['source_group'], r['split']) == r['split']
    by_id = {r['id']: r for r in records}
    assert by_id['00000000']['split'] == by_id['00000006']['split']
    assert {r['split'] for r in records} == {'train', 'val', 'test'}


def test_repeatable_subset_and_refuses_existing_output(tmp_path):
    images, ann = fixture_data(tmp_path)
    a = module().prepare_mio(images, ann, tmp_path / 'a', max_images=15, allow_image_split=True)
    b = module().prepare_mio(images, ann, tmp_path / 'b', max_images=15, allow_image_split=True)
    assert manifest(a) == manifest(b)
    with pytest.raises(FileExistsError):
        module().prepare_mio(images, ann, a, allow_image_split=True)


@pytest.mark.parametrize('corruption', ['label', 'image', 'leak', 'empty_split'])
def test_validation_catches_tampering_and_leakage(tmp_path, corruption):
    out = prepare(tmp_path)
    validate = importlib.import_module('xihevideo_causal_qa.road_training.validation').validate_dataset
    assert validate(out)['status'] == 'valid'
    records = manifest(out)
    if corruption == 'label':
        (out / records[0]['label']).write_text('0 nan 0.5 0.2 0.2\n')
    elif corruption == 'image':
        (out / records[0]['image']).write_bytes(b'broken')
    elif corruption == 'empty_split':
        (out / 'val.txt').write_text('')
    else:
        train = next(r for r in records if r['split'] == 'train')
        with (out / 'test.txt').open('a') as f:
            f.write('./' + train['image'] + '\n')
    with pytest.raises(ValueError):
        validate(out)
