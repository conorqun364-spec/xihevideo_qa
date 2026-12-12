import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def script():
    path=Path(__file__).resolve().parents[2]/'data/road-detector-verification/remote-session/evaluate-accuracy-v3.py'
    spec=importlib.util.spec_from_file_location('v3_experiment',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_completed_evaluation_is_reused_only_with_same_identity(tmp_path,monkeypatch):
    module=script();assert hasattr(module,'evaluate_cached')
    data=tmp_path/'data';data.mkdir();(data/'manifest.jsonl').write_text('source')
    weights=tmp_path/'best.pt';weights.write_bytes(b'model')
    folder=tmp_path/'eval';folder.mkdir()
    record=dict(status='completed',dataset_sha256=module.sha(data/'manifest.jsonl'),weights_sha256=module.sha(weights),
                split='val',protocol='road-ap101-v1',settings=dict(imgsz=640,batch=8,device='0',confidence=.25,prediction_confidence=.001,iou=.7,max_det=300))
    (folder/'predictions.jsonl').write_text('predictions');record['predictions_sha256']=module.sha(folder/'predictions.jsonl')
    module.dump(folder/'evaluation.json',record)
    monkeypatch.setattr(module,'evaluate',lambda *a,**k:pytest.fail('Completed evaluation should be reused'))
    assert module.evaluate_cached(data,weights,folder,split='val')==record
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError):module.evaluate_cached(data,weights,folder,split='val')


def test_partial_evaluation_is_preserved_before_retry(tmp_path,monkeypatch):
    module=script();assert hasattr(module,'evaluate_cached')
    folder=tmp_path/'eval';folder.mkdir();module.dump(folder/'evaluation.json',dict(status='running'))
    def evaluate(*a,**k):
        assert not folder.exists()
        assert len(list(tmp_path.glob('eval.incomplete-*')))==1
        return dict(status='completed')
    monkeypatch.setattr(module,'evaluate',evaluate)
    assert module.evaluate_cached(tmp_path,tmp_path/'best.pt',folder,split='val')['status']=='completed'


@pytest.mark.parametrize('contents',[b'',b'{',b'\xff'])
def test_truncated_evaluation_is_preserved_before_retry(tmp_path,monkeypatch,contents):
    module=script()
    folder=tmp_path/'eval';folder.mkdir();(folder/'evaluation.json').write_bytes(contents)
    def evaluate(*a,**k):
        assert not folder.exists()
        saved=list(tmp_path.glob('eval.incomplete-*'))
        assert len(saved)==1
        assert (saved[0]/'evaluation.json').read_bytes()==contents
        return dict(status='completed')
    monkeypatch.setattr(module,'evaluate',evaluate)
    assert module.evaluate_cached(tmp_path,tmp_path/'best.pt',folder,split='val')['status']=='completed'


def test_profile_retains_low_score_predictions_for_inclusive_class_filter():
    module=script();assert hasattr(module,'inference_profile')
    result=module.inference_profile(dict(threshold=.2,sha256='digest',passed=True))
    assert result['predict_confidence']==.001
    assert result['class_confidence']=={'0':.2,'1':.25}
