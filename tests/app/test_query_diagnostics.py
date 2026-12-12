import json
from threading import Event
from types import SimpleNamespace

import pytest

from tests.app.test_query_service import fixture


def test_query_timing_is_persisted_and_separates_preparation_and_models(fixture):
    f = fixture
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded'
    shown = f.service.present(f.repository.get_query(f.query['id']))
    metrics = shown['diagnostics']
    assert metrics['complete'] and metrics['elapsed_ms'] > 0
    names = {row['name'] for row in metrics['stages']}
    assert {'query.evidence', 'query.manifest', 'query.workflow', 'objects.read',
            'model.vlm', 'model.agent', 'db.commit'}.issubset(names)
    assert 'fixture.invalid' not in json.dumps(metrics)
    assert 'Why did' not in json.dumps(metrics)
    recreated = type(f.service)(f.settings, f.repository, f.objects, f.models)
    assert recreated.present(f.repository.get_query(f.query['id']))['diagnostics'] == metrics


def test_skip_embedding_never_initializes_milvus(fixture, monkeypatch):
    f = fixture
    def unexpected(*args, **kwargs):
        raise AssertionError('unused vector index was initialized')
    monkeypatch.setattr(f.module, 'build_index_runtime', unexpected)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result
    assert not any(row['name'] == 'query.index' for row in
        f.service.present(f.repository.get_query(f.query['id']))['diagnostics']['stages'])


def test_reading_completed_history_does_not_overwrite_original_latency(fixture):
    f = fixture
    f.service.answer(f.query['id'], Event())
    first = f.service.present(f.repository.get_query(f.query['id']))['diagnostics']
    f.service.answer(f.query['id'], Event())
    assert f.service.present(f.repository.get_query(f.query['id']))['diagnostics'] == first


@pytest.mark.parametrize('close_raises', [False, True])
def test_failed_lazy_binding_closes_each_runtime_before_retry_without_masking_error(fixture, monkeypatch, close_raises):
    f = fixture
    f.models.embedding_policy = 'use_embedding'
    f.models.verify_status = 'unresolved'
    events, failures = [], []
    original_error = ConnectionError('synthetic snapshot binding failure')
    original_lazy = f.module._LazyEmbeddingFacade

    class ObservedLazy(original_lazy):
        def _get(self):
            try:
                return super()._get()
            except Exception as exc:
                failures.append(exc)
                raise

    def build(connection, objects, models, settings, *, root, contract):
        identity = sum(event == 'build' for event, _ in events)
        events.append(('build', identity))

        def bind(*args, **kwargs):
            events.append(('bind', identity))
            raise original_error

        def close():
            events.append(('close', identity))
            if close_raises:
                raise RuntimeError('synthetic cleanup failure')

        return SimpleNamespace(root=root, for_snapshot=bind,
            store=SimpleNamespace(client=SimpleNamespace(close=close))), contract

    monkeypatch.setattr(f.module, '_LazyEmbeddingFacade', ObservedLazy)
    monkeypatch.setattr(f.module, 'build_index_runtime', build)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'failed'
    assert len(failures) == 2 and all(error is original_error for error in failures)
    assert events == [('build', 0), ('bind', 0), ('close', 0),
                      ('build', 1), ('bind', 1), ('close', 1)]
