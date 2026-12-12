import importlib
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
import httpx

from xihevideo_causal_qa.app.model_request_context import CURRENT_MODEL_REQUEST, model_request_scope
from xihevideo_causal_qa.app.providers import ModelClient, ProviderError
from xihevideo_causal_qa.app.query_providers import GuardedModels, QueryCancellation, structured
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY, QueryTelemetry
from xihevideo_causal_qa.query.causal.candidate_ranking import rank_localization
from xihevideo_causal_qa.query.causal.observation_validator import validate_causal_observation
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.asr_adapter import AsrLocalizationAdapter
from xihevideo_causal_qa.tools.causal.contracts import LocalizationRequest
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_INDEX
from tests.causal.test_localization_facade import make_context, observation


def module():
    name = 'xihevideo_causal_qa.app.query_localization'
    assert importlib.util.find_spec(name) is not None, 'Localization must preserve successful sibling batches'
    return importlib.import_module(name)


def rows(count=6):
    return [dict(id=f'evidence-{index}', start_ms=index * 1000, end_ms=(index + 1) * 1000,
                 description='private caption') for index in range(count)]


def value(batch):
    return dict(matches=[dict(evidence_id=row['id'], score=.9, subject='subject') for row in batch])


def run_batches(structured, *, source=None, cancellation=None, **kwargs):
    return list(module().iter_localization_batches(rows() if source is None else source, models=object(),
        question='private question', structured=structured, cancellation=cancellation or QueryCancellation(Event()),
        batch_size=2, **kwargs))


def test_successful_batches_before_and_after_timeout_are_preserved():
    calls = []

    def structured(models, payload, instructions):
        calls.append(payload)
        if len(calls) == 2:
            raise ProviderError('timeout', retryable=True)
        return value(payload['evidence'])

    batches = run_batches(structured)
    assert [item.gap for item in batches] == [None, 'provider_unavailable', None]
    assert [match['evidence_id'] for batch in batches for match in batch.matches] == [
        'evidence-0', 'evidence-1', 'evidence-4', 'evidence-5']
    assert len(calls) == 3


@pytest.mark.parametrize('bad_matches', [
    [dict(evidence_id='foreign', score=.9, subject='person')],
    [dict(evidence_id='evidence-0', score=True, subject='person')],
    [dict(evidence_id='evidence-0', score=float('nan'), subject='person')],
    [dict(evidence_id='evidence-0', score=.9, subject=' ')],
    [dict(evidence_id='evidence-0', score=.9, subject='person', confirmed=True)],
    [dict(evidence_id='evidence-0', score=.9, subject='person')] * 2,
])
def test_invalid_batch_never_promotes_partial_matches(bad_matches):
    calls = []

    def structured(models, payload, instructions):
        calls.append(payload)
        return dict(matches=bad_matches) if len(calls) == 1 else value(payload['evidence'])

    batches = run_batches(structured, source=rows(4))
    assert batches[0].matches == ()
    assert batches[0].gap == 'observation_invalid'
    assert [match['evidence_id'] for match in batches[1].matches] == ['evidence-2', 'evidence-3']


def test_stage_deadline_stops_future_batches_but_retains_valid_siblings(monkeypatch):
    helper = module()
    now = [100.0]
    monkeypatch.setattr(helper, 'monotonic', lambda: now[0])
    calls = []

    def structured(models, payload, instructions):
        calls.append(payload)
        if len(calls) == 2:
            now[0] += 6
            raise ProviderError('timeout', retryable=True)
        return value(payload['evidence'])

    batches = run_batches(structured, stage_timeout_seconds=5)
    assert len(calls) == 2
    assert batches[0].matches
    assert batches[-1].gap == 'stage_deadline'
    assert batches[-1].matches == ()


def test_local_stage_scope_tightens_and_restores_outer_request_scope():
    outer = None
    seen = []

    def structured(models, payload, instructions):
        current = CURRENT_MODEL_REQUEST.get()
        assert current is not outer
        assert current.deadline <= outer.deadline
        assert current.timeout_seconds == .3
        seen.append(current)
        return value(payload['evidence'])

    with model_request_scope(deadline=datetime.now(timezone.utc) + timedelta(seconds=60), timeout_seconds=.3) as outer:
        run_batches(structured, stage_timeout_seconds=5)
        assert CURRENT_MODEL_REQUEST.get() is outer
    assert len(seen) == 3


@pytest.mark.parametrize('error', [ContractError(ErrorCode.REVISION_MISMATCH, 'private lineage'),
                                 ContractError(ErrorCode.DEADLINE_EXCEEDED, 'query deadline'),
                                 ProviderError('cancelled')])
def test_authoritative_stop_and_lineage_errors_are_not_recoverable_batches(error):
    def structured(*args):
        raise error

    with pytest.raises(type(error)) as caught:
        run_batches(structured)
    assert caught.value is error


def test_cancel_after_response_never_yields_its_matches():
    event = Event()

    def structured(models, payload, instructions):
        event.set()
        return value(payload['evidence'])

    with pytest.raises(ContractError) as caught:
        run_batches(structured, cancellation=QueryCancellation(event))
    assert caught.value.code is ErrorCode.CANCELLED


def test_expired_outer_budget_never_starts_localization():
    with model_request_scope(deadline=datetime.now(timezone.utc) - timedelta(seconds=1)):
        with pytest.raises(ProviderError, match='timeout'):
            run_batches(lambda *args: pytest.fail('request started'))


def test_empty_rows_make_no_request_and_last_short_batch_is_preserved():
    assert run_batches(lambda *args: pytest.fail('request started'), source=[]) == []
    batches = run_batches(lambda models, payload, instructions: value(payload['evidence']), source=rows(5))
    assert [len(batch.rows) for batch in batches] == [2, 2, 1]
    assert [len(batch.matches) for batch in batches] == [2, 2, 1]


def test_application_facade_keeps_trusted_siblings_and_exposes_partial_gap():
    context = make_context()
    provider = SimpleNamespace(localization_gaps=['provider_unavailable'], cancellation=QueryCancellation(Event()))
    facade = module().ApplicationLocalizationFacade(
        (ActionLocalizationAdapter('application:descriptions:v1', lambda *_: [observation('action', 1000)]),),
        providers=provider)
    result = facade.locate_video_candidates(LocalizationRequest('partial', ('action',)), context)
    assert result.status is ExecutionStatus.PARTIAL
    assert result.error_code is None
    assert len(result.localization_observations) == len(result.retrieval_seeds) == 1
    assert result.localization_observations[0].coverage_complete is True
    payload = result.to_observation()
    assert payload['coverage'] == dict(complete=False, gaps=('provider_unavailable',))
    assert validate_causal_observation(CAUSAL_TOOL_INDEX['locate_video_candidates'], payload, context).valid
    ranked = rank_localization(payload, context)
    assert len(ranked.candidates) == 1 and ranked.gaps == ('provider_unavailable',)


def test_all_failed_batches_keep_technical_failure_without_promoted_observation():
    context = make_context()
    provider = SimpleNamespace(localization_gaps=['provider_unavailable', 'observation_invalid'], cancellation=QueryCancellation(Event()))
    facade = module().ApplicationLocalizationFacade(
        (ActionLocalizationAdapter('application:descriptions:v1', lambda *_: []),), providers=provider)
    result = facade.locate_video_candidates(LocalizationRequest('failed', ('action',)), context)
    assert result.status is ExecutionStatus.PROVIDER_UNAVAILABLE
    assert result.error_code is ErrorCode.LOCALIZATION_UNAVAILABLE
    assert not result.localization_observations and not result.retrieval_seeds
    payload = result.to_observation()
    assert payload['technical_error']['reason_code'] == 'provider_unavailable'
    assert 'provider_unavailable' in payload['coverage']['gaps']


def test_application_facade_stage_timeout_is_an_explicit_technical_gap():
    provider = SimpleNamespace(localization_gaps=['stage_deadline'], cancellation=QueryCancellation(Event()))
    facade = module().ApplicationLocalizationFacade(
        (ActionLocalizationAdapter('application:descriptions:v1', lambda *_: []),), providers=provider)
    result = facade.locate_video_candidates(LocalizationRequest('expired', ('action',)), make_context())
    assert 'timeout' in result.to_observation()['coverage']['gaps']


def test_localization_facade_copies_request_and_telemetry_context_per_worker(tmp_path):
    barrier = Barrier(2)
    seen = []

    def locate(role):
        def run(*args):
            barrier.wait(timeout=3)
            seen.append((CURRENT_MODEL_REQUEST.get(), CURRENT_TELEMETRY.get()))
            return [observation(role, 1000)]
        return run

    facade = LocalizationFacade((ActionLocalizationAdapter('action', locate('action')),
                                  AsrLocalizationAdapter('asr', locate('asr'))))
    with QueryTelemetry('localized-workers', tmp_path) as metrics, model_request_scope(timeout_seconds=.2) as scope:
        result = facade.locate_video_candidates(LocalizationRequest('contexts', ('action', 'asr')), make_context())
    assert result.status is ExecutionStatus.SUCCEEDED
    assert len(seen) == 2
    assert all(request is scope and telemetry is metrics for request, telemetry in seen)


def test_http_localization_in_worker_inherits_timeout_and_writes_call_diagnostics(tmp_path):
    helper = module()
    seen = []
    cancellation = QueryCancellation(Event())

    def handler(request):
        seen.append(request.extensions['timeout'])
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(value(rows(1)))}}]})

    with QueryTelemetry('http-localize', tmp_path), model_request_scope(timeout_seconds=.2):
        with ModelClient(Settings(model_base_url='https://models.invalid/v1'), transport=httpx.MockTransport(handler)) as client:
            models = GuardedModels(client, cancellation)
            def locate(request, context):
                batches = list(helper.iter_localization_batches(rows(1), models=models, question='private',
                    structured=structured, cancellation=cancellation))
                assert batches[0].matches[0]['evidence_id'] == 'evidence-0'
                return [observation('action', 1000)]
            facade = LocalizationFacade((ActionLocalizationAdapter('action', locate),))
            result = facade.locate_video_candidates(LocalizationRequest('http', ('action',)), make_context())
            assert result.status is ExecutionStatus.SUCCEEDED
    assert len(seen) == 1
    assert all(0 < timeout <= .2 + 1e-8 for timeout in seen[0].values())
    record = json.loads((tmp_path / 'http-localize.calls.jsonl').read_text())
    assert record['task'] == 'localize' and record['http_status'] == 200


def test_generator_does_not_leave_stage_scope_active_between_batches():
    helper = module()
    with model_request_scope(timeout_seconds=.2) as outer:
        iterator = helper.iter_localization_batches(rows(4), models=object(), question='question',
            structured=lambda models, payload, instructions: value(payload['evidence']),
            cancellation=QueryCancellation(Event()), batch_size=2)
        assert next(iterator).matches
        assert CURRENT_MODEL_REQUEST.get() is outer
        iterator.close()
        assert CURRENT_MODEL_REQUEST.get() is outer


def test_application_facade_does_not_swallow_cancelled_worker():
    cancellation = QueryCancellation(Event())
    provider = SimpleNamespace(localization_gaps=[], cancellation=cancellation)
    def cancelled(request, context):
        cancellation.event.set()
        cancellation.guard_new_work()
    facade = module().ApplicationLocalizationFacade(
        (ActionLocalizationAdapter('action', cancelled),), providers=provider)
    with pytest.raises(ContractError) as caught:
        facade.locate_video_candidates(LocalizationRequest('cancel', ('action',)), make_context())
    assert caught.value.code is ErrorCode.CANCELLED


@pytest.mark.parametrize('size', [0, 33, True])
def test_batch_size_is_bounded(size):
    with pytest.raises(ValueError):
        list(module().iter_localization_batches(rows(), models=object(), question='question',
            structured=lambda *args: pytest.fail('request started'),
            cancellation=QueryCancellation(Event()), batch_size=size))
