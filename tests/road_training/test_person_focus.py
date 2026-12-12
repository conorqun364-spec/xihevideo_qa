import csv
import importlib
import json
import shutil

import pytest
from PIL import Image

from tests.road_training.test_dataset import fixture_data, manifest
from xihevideo_causal_qa.road_training.dataset import prepare_mio
from xihevideo_causal_qa.road_training.validation import validate_dataset


def scenario(tmp_path):
    images, annotations = fixture_data(tmp_path)
    rows = list(csv.reader(annotations.open()))
    rows = [r for r in rows if int(r[0]) < 12 or r[1] != 'pedestrian']
    rows += [['extra', 'pedestrian', '1', '1', '8', '20'],
             ['extra', 'car', '30', '30', '50', '50']]
    Image.new('RGB', (100, 80), 'yellow').save(images / 'extra.png')
    rows += [['duplicate', 'pedestrian', '0', '0', '9', '19'],
             ['duplicate', 'car', '20', '20', '39', '39']]
    # Both additions are excluded from the baseline by the deterministic selection.
    with annotations.open('w', newline='') as f:
        csv.writer(f).writerows(rows)
    Image.new('RGB', (100, 80), 'magenta').save(images / 'duplicate.png')
    base = prepare_mio(images, annotations, tmp_path/'base', allow_image_split=True)
    records = manifest(base)
    # Convert the two artificial additions into unused source images while
    # retaining the original annotation identity, as in a real max_images subset.
    records = [r for r in records if r['id'] not in {'extra', 'duplicate'}]
    rebuild(base, records)
    holdout = next(r for r in records if r['split'] != 'train')
    shutil.copyfile(base/holdout['image'], images/'duplicate.png')
    return base, images, annotations


def rebuild(base, records):
    from collections import Counter
    from xihevideo_causal_qa.road_training.common import sha256, write_json
    summary = json.loads((base/'summary.json').read_text())
    for split in ['train', 'val', 'test']:
        selected = [r for r in records if r['split'] == split]
        counts = Counter(); negatives = 0
        for r in selected:
            labels = (base/r['label']).read_text().splitlines()
            negatives += not labels
            counts.update('person' if line.startswith('0 ') else 'vehicle' for line in labels)
        summary['splits'][split] = dict(images=len(selected), negatives=negatives,
                                        objects={c: counts[c] for c in ['person','vehicle']})
        (base/f'{split}.txt').write_text(''.join('./'+r['image']+'\n' for r in selected))
    (base/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    summary['manifest_sha256'] = sha256(base/'manifest.jsonl')
    write_json(base/'summary.json', summary)


def focus():
    import xihevideo_causal_qa.road_training as package
    assert importlib.util.find_spec(package.__name__+'.person_focus'), 'person-focused data preparation missing'
    return importlib.import_module(package.__name__+'.person_focus').prepare_person_focus


def test_preserves_holdouts_and_excludes_added_pixel_leakage(tmp_path):
    prepare = focus()
    base, images, annotations = scenario(tmp_path)
    out = prepare(base, images, annotations, tmp_path/'focus', vehicle_images=3)
    before, after = manifest(base), manifest(out)
    assert [r for r in before if r['split'] != 'train'] == [r for r in after if r['split'] != 'train']
    assert 'extra' in {r['id'] for r in after}
    assert 'duplicate' not in {r['id'] for r in after}
    assert (out/'labels/train/extra.txt').read_text().count('\n') == 2
    assert validate_dataset(out)['status'] == 'valid'
    person_ids = {r['id'] for r in before if r['split']=='train' and r['source_classes'].get('pedestrian',0)}
    assert person_ids <= {r['id'] for r in after}
    assert sum(r['split']=='train' and not r['source_classes'].get('pedestrian',0) for r in after) == 3
    summary = json.loads((out/'focus.json').read_text())
    assert summary['excluded_holdout_pixel_duplicates'] == ['duplicate']


def test_deterministic_and_rejects_overwrite_and_modified_annotations(tmp_path):
    prepare = focus()
    base, images, annotations = scenario(tmp_path)
    a = prepare(base, images, annotations, tmp_path/'a', vehicle_images=2)
    b = prepare(base, images, annotations, tmp_path/'b', vehicle_images=2)
    assert manifest(a) == manifest(b)
    with pytest.raises(FileExistsError):
        prepare(base, images, annotations, a)
    with annotations.open('a') as stream:
        stream.write('extra,car,50,30,60,50\n')
    with pytest.raises(ValueError, match='annotation'):
        prepare(base, images, annotations, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_rejects_missing_additional_image_atomically(tmp_path):
    prepare = focus()
    base, images, annotations = scenario(tmp_path)
    (images/'extra.png').unlink()
    with pytest.raises(ValueError, match='extra'):
        prepare(base, images, annotations, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('parent', ['base', 'images'])
def test_output_cannot_modify_an_input_tree(tmp_path, parent):
    prepare = focus()
    base, images, annotations = scenario(tmp_path)
    root = base if parent == 'base' else images
    before = set(root.rglob('*'))
    with pytest.raises(ValueError, match='input'):
        prepare(base, images, annotations, root/'nested'/'focused')
    assert set(root.rglob('*')) == before


def test_output_created_during_preparation_is_not_replaced(tmp_path, monkeypatch):
    prepare = focus()
    module = importlib.import_module(prepare.__module__)
    base, images, annotations = scenario(tmp_path)
    output = tmp_path/'raced-output'
    validate = module.validate_dataset
    def race(path):
        result = validate(path)
        if path != base:
            output.mkdir()
        return result
    monkeypatch.setattr(module, 'validate_dataset', race)
    with pytest.raises(FileExistsError):
        prepare(base, images, annotations, output)
    assert output.is_dir() and not list(output.iterdir())
