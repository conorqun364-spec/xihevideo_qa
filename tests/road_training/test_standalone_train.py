import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'training' / 'road-detector' / 'train.py'


def load_script():
    assert SCRIPT.is_file(), 'standalone train.py is missing'
    spec = importlib.util.spec_from_file_location('standalone_road_train', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_data(root):
    from tests.road_training.test_dataset import prepare
    return prepare(root) / 'dataset.yaml'


def test_single_file_runs_outside_repository_without_project_imports(tmp_path):
    load_script()
    script = tmp_path / 'train.py'
    shutil.copyfile(SCRIPT, script)
    result = subprocess.run([sys.executable, '-I', str(script), '--help'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--check-env' in result.stdout
    assert '--dry-run' in result.stdout
    data = sample_data(tmp_path)
    result = subprocess.run([sys.executable, '-I', str(script), '--data', str(data),
                             '--output', str(tmp_path/'run'), '--dry-run'],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'dry_run'
    assert not (tmp_path/'run').exists()


def test_relative_yaml_root_is_resolved_from_dataset_file(tmp_path):
    module = load_script()
    data = sample_data(tmp_path)
    renamed = data.parent / 'alternative.yaml'
    renamed.write_text('path: .\ntrain: train.txt\nval: val.txt\nnames:\n  0: person\n  1: vehicle\n')
    result = module.run_training(data=renamed, output=tmp_path/'run', dry_run=True)
    assert result['dataset']['splits']['train']['images'] == 24


def test_duplicate_path_between_splits_is_rejected(tmp_path):
    module = load_script()
    data = sample_data(tmp_path)
    train = (data.parent/'train.txt').read_text().splitlines()[0]
    with (data.parent/'val.txt').open('a') as stream:
        stream.write(train+'\n')
    with pytest.raises(ValueError, match='cross-split'):
        module.run_training(data=data, output=tmp_path/'run', dry_run=True)


def test_dry_run_validates_dataset_without_importing_torch_or_yolo(tmp_path, monkeypatch):
    module = load_script()
    data = sample_data(tmp_path)
    monkeypatch.setattr(module, 'load_runtime', lambda: pytest.fail('heavy runtime imported'))
    result = module.run_training(data=data, output=tmp_path / 'run', dry_run=True, device='cpu')
    assert result['status'] == 'dry_run'
    assert result['parameters']['batch'] == 4
    assert result['parameters']['device'] == 'cpu'
    assert result['names'] == ['person', 'vehicle']
    assert not (tmp_path / 'run').exists()


def test_missing_image_list_or_wrong_classes_stop_before_runtime(tmp_path, monkeypatch):
    module = load_script()
    data = sample_data(tmp_path)
    monkeypatch.setattr(module, 'load_runtime', lambda: pytest.fail('heavy runtime imported'))
    (data.parent / 'train.txt').write_text('./missing.jpg\n')
    with pytest.raises(ValueError):
        module.run_training(data=data, output=tmp_path / 'run', dry_run=True)
    raw = json.loads(data.read_text())
    raw['names'] = ['vehicle', 'person']
    data.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='person'):
        module.run_training(data=data, output=tmp_path / 'run', dry_run=True)


@pytest.mark.parametrize('kwargs', [{'epochs':0}, {'batch':0}, {'imgsz':63}, {'workers':-1}, {'model':'unknown.pt'}])
def test_invalid_options_fail_before_training(tmp_path, kwargs):
    module = load_script()
    data = sample_data(tmp_path)
    with pytest.raises(ValueError):
        module.run_training(data=data, output=tmp_path / 'run', dry_run=True, **kwargs)


def fake_model(tmp_path, monkeypatch, cuda=False, fail=False, inherited_single_cls=False):
    module = load_script()
    calls = []
    class Detector:
        task = 'detect'
        names = {0:'person',1:'vehicle'}
        def __init__(self, path):
            self.path = path
            calls.append(('load',path))
        def train(self, **params):
            calls.append(('train',params))
            if fail:
                raise RuntimeError('test training error')
            if params.get('single_cls', inherited_single_cls):
                self.names = {0: 'item'}
            best = Path(params['project']) / params['name'] / 'weights' / 'best.pt'
            best.parent.mkdir()
            best.write_bytes(b'trained-test')
            self.trainer = SimpleNamespace(best=best)
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: int(cuda)))
    monkeypatch.setattr(module, 'load_runtime', lambda: (torch, Detector))
    monkeypatch.setattr(module, 'environment_info', lambda: {'runtime':'test-double'})
    weight = tmp_path / 'local.pt'
    weight.write_bytes(b'initial-test')
    return module, weight, calls


def test_auto_device_resolves_cpu_and_records_verified_checkpoint(tmp_path, monkeypatch):
    module, weight, calls = fake_model(tmp_path, monkeypatch)
    result = module.run_training(data=sample_data(tmp_path), model=str(weight), output=tmp_path/'run')
    assert result['status'] == 'completed'
    params = next(value for key,value in calls if key=='train')
    assert params['device']=='cpu' and params['batch']==4 and params['workers']==0
    assert result['initial_weights_sha256'] != result['best_weights_sha256']
    assert json.loads((tmp_path/'run'/'run.json').read_text())==result


def test_requested_gpu_is_not_silently_changed_to_cpu(tmp_path, monkeypatch):
    module, weight, calls = fake_model(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match='CUDA'):
        module.run_training(data=sample_data(tmp_path), model=str(weight), output=tmp_path/'run', device='0')
    assert calls == []
    assert not (tmp_path/'run').exists()


def test_local_single_class_checkpoint_preserves_both_road_classes(tmp_path, monkeypatch):
    module, weight, calls = fake_model(tmp_path, monkeypatch, inherited_single_cls=True)
    result = module.run_training(data=sample_data(tmp_path), model=str(weight), output=tmp_path/'run')
    assert result['status'] == 'completed'
    assert result['names'] == ['person', 'vehicle']
    assert result['parameters']['single_cls'] is False


def test_existing_output_is_preserved_and_failure_is_recorded(tmp_path, monkeypatch):
    module, weight, calls = fake_model(tmp_path, monkeypatch, fail=True)
    data = sample_data(tmp_path)
    with pytest.raises(RuntimeError, match='test training error'):
        module.run_training(data=data, model=str(weight), output=tmp_path/'run')
    assert json.loads((tmp_path/'run'/'run.json').read_text())['status']=='failed'
    with pytest.raises(FileExistsError):
        module.run_training(data=data, model=str(weight), output=tmp_path/'run')


def test_person_focus_preset_applies_explicit_finetuning_parameters(tmp_path, monkeypatch):
    module, weight, calls = fake_model(tmp_path, monkeypatch)
    result = module.run_training(data=sample_data(tmp_path), model=str(weight),
                                 output=tmp_path/'run', epochs=12, preset='person-focus')
    params = next(value for key,value in calls if key=='train')
    assert params['optimizer'] == 'AdamW'
    assert params['lr0'] == .00015
    assert params['lrf'] == .1 and params['cos_lr'] is True
    assert params['warmup_epochs'] == 1
    assert params['warmup_bias_lr'] == 0.0
    assert params['mosaic'] == .25 and params['close_mosaic'] == 4
    assert params['scale'] == .2 and params['translate'] == .05
    assert params['imgsz'] == 640 and params['single_cls'] is False
    assert result['preset'] == 'person-focus'


def test_invalid_preset_is_rejected_before_runtime(tmp_path):
    with pytest.raises(ValueError, match='preset'):
        load_script().run_training(data=sample_data(tmp_path), output=tmp_path/'run', preset='unknown')
