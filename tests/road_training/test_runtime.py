import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.road_training.test_dataset import prepare


def runtime():
    name = 'xihevideo_causal_qa.road_training.runtime'
    assert importlib.util.find_spec(name), 'training runtime missing'
    return importlib.import_module(name)


def config(tmp_path, extra=''):
    path = tmp_path / 'train.toml'
    path.write_text('[train]\nmodel="yolo26s.pt"\nepochs=2\nimgsz=64\ndevice="cpu"\nworkers=0\nbatch=2\n' + extra)
    return path


class Tensor:
    def __init__(self, value): self.value = value
    def cpu(self): return self
    def tolist(self): return self.value


class FakeModel:
    names = {0: 'person', 1: 'vehicle'}
    task = 'detect'

    def __init__(self, weight):
        self.ckpt_path = weight
        self.calls = []

    def train(self, **kwargs):
        self.calls.append(kwargs)
        root = Path(kwargs['project']) / kwargs['name']
        best = root / 'weights' / 'best.pt'
        best.parent.mkdir()
        best.write_bytes(b'test trained checkpoint')
        self.trainer = SimpleNamespace(best=best)

    def predict(self, source, **kwargs):
        self.calls.append(kwargs)
        for path in source:
            yield SimpleNamespace(path=str(path), boxes=SimpleNamespace(
                cls=Tensor([0, 1]), conf=Tensor([.9, .9]),
                xyxyn=Tensor([[0, 0, .1, .25], [.2, .25, .4, .5]])))

    def export(self, **kwargs):
        out = Path(self.ckpt_path).with_suffix('.onnx')
        out.write_bytes(b'test onnx bytes')
        return str(out)


def fake_runtime(tmp_path, monkeypatch):
    rt = runtime()
    weight = tmp_path / 'input.pt'
    weight.write_bytes(b'test checkpoint')
    models = []
    def factory(path):
        model = FakeModel(path)
        models.append(model)
        return model
    monkeypatch.setattr(rt, '_yolo_factory', lambda: factory)
    monkeypatch.setattr(rt, '_runtime_info', lambda: {'ultralytics': 'test-double'})
    return rt, weight, models


def test_dry_run_never_imports_model_runtime_or_creates_output(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    rt = runtime()
    monkeypatch.setattr(rt, '_yolo_factory', lambda: pytest.fail('Model runtime loaded during dry-run'))
    result = rt.train(data, config(tmp_path), tmp_path / 'run', dry_run=True)
    assert result['status'] == 'dry_run'
    assert result['parameters']['data'] == str(data / 'dataset.yaml')
    assert result['parameters']['device'] == 'cpu'
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('extra', ['typo=1\n', 'patience=-1\n', 'lr0=nan\n'])
def test_unknown_or_invalid_training_parameters_fail_early(tmp_path, extra):
    data = prepare(tmp_path)
    with pytest.raises(ValueError):
        runtime().train(data, config(tmp_path, extra), tmp_path / 'run', dry_run=True)


def test_train_records_dataset_and_real_checkpoint_hash(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    rt, weight, models = fake_runtime(tmp_path, monkeypatch)
    result = rt.train(data, config(tmp_path), tmp_path / 'run', model=str(weight))
    assert result['status'] == 'completed'
    assert result['best_weights_sha256'] != result['initial_weights_sha256']
    assert result['dataset_sha256']
    assert models[0].calls[0]['exist_ok'] is True
    assert json.loads((tmp_path / 'run' / 'run.json').read_text()) == result
    with pytest.raises(FileExistsError):
        rt.train(data, config(tmp_path), tmp_path / 'run', model=str(weight))


def test_training_failure_is_not_published_as_success(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    rt, weight, _ = fake_runtime(tmp_path, monkeypatch)
    def fail(*args, **kwargs): raise RuntimeError('GPU failure')
    monkeypatch.setattr(FakeModel, 'train', fail)
    with pytest.raises(RuntimeError, match='GPU failure'):
        rt.train(data, config(tmp_path), tmp_path / 'run', model=str(weight))
    assert json.loads((tmp_path / 'run' / 'run.json').read_text())['status'] == 'failed'


def test_evaluation_maps_and_persists_predictions_and_comparison(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    rt, weight, _ = fake_runtime(tmp_path, monkeypatch)
    a = rt.evaluate(data, str(weight), tmp_path / 'eval-a', label_space='road', device='cpu', batch=2)
    b = rt.evaluate(data, str(weight), tmp_path / 'eval-b', label_space='road', device='cpu', batch=2)
    assert a['metrics']['map50_95'] == pytest.approx(1)
    assert a['images'] == 3
    assert (tmp_path / 'eval-a' / 'predictions.jsonl').exists()
    comparison = rt.compare(tmp_path / 'eval-a' / 'evaluation.json', tmp_path / 'eval-b' / 'evaluation.json')
    assert comparison['delta']['map50_95'] == 0
    b['dataset_sha256'] = 'different'
    (tmp_path / 'eval-b' / 'evaluation.json').write_text(json.dumps(b))
    with pytest.raises(ValueError, match='dataset'):
        rt.compare(tmp_path / 'eval-a' / 'evaluation.json', tmp_path / 'eval-b' / 'evaluation.json')


def test_export_keeps_source_and_adds_class_metadata(tmp_path, monkeypatch):
    rt, weight, _ = fake_runtime(tmp_path, monkeypatch)
    result = rt.export(str(weight), tmp_path / 'bundle', imgsz=64)
    assert result['names'] == ['person', 'vehicle']
    assert len(result['onnx_sha256']) == 64
    assert not weight.with_suffix('.onnx').exists()
    assert (tmp_path / 'bundle' / 'model.onnx').exists()
    assert json.loads((tmp_path / 'bundle' / 'model.json').read_text()) == result


@pytest.mark.parametrize('box', [[.6,.1,.5,.2],[.1,.6,.2,.5],[.6,.6,.5,.5]])
def test_evaluation_preserves_inverted_runtime_box_as_false_positive(tmp_path,monkeypatch,box):
    data=prepare(tmp_path)
    rt,weight,_=fake_runtime(tmp_path,monkeypatch)
    def predict(self,source,**kwargs):
        for path in source:
            yield SimpleNamespace(path=str(path),boxes=SimpleNamespace(
                cls=Tensor([0]),conf=Tensor([.9]),xyxyn=Tensor([box])))
    monkeypatch.setattr(FakeModel,'predict',predict)
    result=rt.evaluate(data,str(weight),tmp_path/'eval',label_space='road',device='cpu')
    assert result['metrics']['classes']['person']['true_positives']==0
    assert result['metrics']['classes']['person']['false_positives']==result['images']
    assert result['invalid_geometry_predictions']==result['images']
    rows=[json.loads(line) for line in (tmp_path/'eval/predictions.jsonl').read_text().splitlines()]
    for row in rows:
        obj=row['objects'][0]
        assert obj['raw_bbox']==box and obj['invalid_geometry']=='inverted_corners'
        assert obj['bbox']==[box[0],box[1],box[0],box[1]]


@pytest.mark.parametrize('box,score',[([0,0,float('nan'),1],.9),([0,0,1,1],1.1)])
def test_invalid_numeric_runtime_prediction_still_fails(tmp_path,monkeypatch,box,score):
    data=prepare(tmp_path)
    rt,weight,_=fake_runtime(tmp_path,monkeypatch)
    def predict(self,source,**kwargs):
        for path in source:
            yield SimpleNamespace(path=str(path),boxes=SimpleNamespace(
                cls=Tensor([0]),conf=Tensor([score]),xyxyn=Tensor([box])))
    monkeypatch.setattr(FakeModel,'predict',predict)
    with pytest.raises(ValueError):
        rt.evaluate(data,str(weight),tmp_path/'eval',label_space='road',device='cpu')


def test_export_rejects_baseline_class_space(tmp_path, monkeypatch):
    rt, weight, _ = fake_runtime(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeModel, 'names', {0: 'person', 1: 'bicycle', 2: 'car'})
    with pytest.raises(ValueError, match='checkpoint'):
        rt.export(str(weight), tmp_path / 'bundle')
    assert not (tmp_path / 'bundle').exists()


@pytest.mark.parametrize('operation', ['train', 'evaluate', 'export'])
def test_rejects_non_detection_model_task(tmp_path, monkeypatch, operation):
    data = prepare(tmp_path)
    rt, weight, _ = fake_runtime(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeModel, 'task', 'segment')
    with pytest.raises(ValueError, match='detect'):
        if operation == 'train':
            rt.train(data, config(tmp_path), tmp_path / 'run', model=str(weight))
        elif operation == 'evaluate':
            rt.evaluate(data, str(weight), tmp_path / 'eval', label_space='road')
        else:
            rt.export(str(weight), tmp_path / 'bundle')


def test_cli_sources_does_not_import_heavy_runtime():
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(root / 'scripts' / 'road-detector.py'), 'sources']
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    catalog = json.loads(result.stdout)
    assert catalog[0]['id'] == 'mio-tcd-localization'
    assert catalog[0]['implemented'] is True
