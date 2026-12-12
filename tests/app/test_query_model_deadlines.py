import importlib
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event, Lock

import httpx
import pytest

from xihevideo_causal_qa.app.providers import ModelClient, ProviderError
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.app.telemetry import QueryTelemetry, read_telemetry


def context_module():
    name = 'xihevideo_causal_qa.app.model_request_context'
    assert importlib.util.find_spec(name) is not None, 'QA calls need a scoped request budget'
    return importlib.import_module(name)


def configured(**kwargs):
    return Settings(**dict(model_base_url='https://models.invalid/v1',
                           model_api_key='secret-credential', **kwargs))


def response():
    return httpx.Response(200, json={'choices': [{'message': {'content': 'answer'}}]})


@pytest.mark.parametrize('stop', ['deadline', 'cancelled'])
def test_no_network_after_scoped_deadline_or_cancellation(stop):
    module = context_module()
    cancellation = Event()
    deadline = datetime.now(timezone.utc) + timedelta(seconds=5)
    if stop == 'deadline':
        deadline -= timedelta(seconds=10)
    else:
        cancellation.set()
    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: pytest.fail('request started'))) as client:
        with module.model_request_scope(deadline=deadline, cancellation=cancellation):
            with pytest.raises(ProviderError) as error:
                client.chat([])
    assert error.value.code == ('timeout' if stop == 'deadline' else 'cancelled')


def test_effective_timeout_uses_remaining_deadline_and_restores_outer_scope():
    module = context_module()
    seen = []

    def handler(request):
        seen.append(request.extensions['timeout'])
        return response()

    with ModelClient(configured(timeout=10), transport=httpx.MockTransport(handler)) as client:
        with module.model_request_scope(timeout_seconds=0.8):
            with module.model_request_scope(deadline=datetime.now(timezone.utc) + timedelta(seconds=0.2)):
                assert client.chat([]) == 'answer'
            assert client.chat([]) == 'answer'
        assert client.chat([]) == 'answer'
    assert all(0 < value <= 0.2 + 1e-8 for value in seen[0].values())
    assert all(0.6 < value <= 0.8 + 1e-8 for value in seen[1].values())
    assert all(9 < value <= 10 + 1e-8 for value in seen[2].values())


def test_cancelled_inflight_response_cannot_be_returned():
    module = context_module()
    cancellation = Event()

    def handler(_):
        cancellation.set()
        return response()

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        with module.model_request_scope(cancellation=cancellation):
            with pytest.raises(ProviderError, match='cancelled'):
                client.chat([])


def test_elapsed_scoped_budget_is_checked_after_response_body_finishes():
    module = context_module()

    class DelayedCompletion(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"choices":[{"message":{"content":"answer"}}]}'
            time.sleep(0.04)

    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=DelayedCompletion()))) as client:
        with module.model_request_scope(timeout_seconds=0.02):
            with pytest.raises(ProviderError, match='timeout'):
                client.chat([])


def test_shared_network_limiter_applies_across_clients_and_query_scopes():
    module = context_module()
    start = Barrier(5)
    lock = Lock()
    state = {'active': 0, 'peak': 0}

    def handler(_):
        with lock:
            state['active'] += 1
            state['peak'] = max(state['peak'], state['active'])
        time.sleep(0.04)
        with lock:
            state['active'] -= 1
        return response()

    settings = configured(max_workers=2)
    with ModelClient(settings, transport=httpx.MockTransport(handler)) as upload, ModelClient(settings, transport=httpx.MockTransport(handler)) as query:
        def run(index):
            start.wait(timeout=3)
            if index % 2:
                with module.model_request_scope(timeout_seconds=2):
                    return query.chat([])
            return upload.chat([])

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run, index) for index in range(4)]
            start.wait(timeout=3)
            assert [future.result(timeout=3) for future in futures] == ['answer'] * 4
    assert state['peak'] == 2


@pytest.mark.parametrize('stop', ['timeout', 'cancelled'])
def test_waiting_for_shared_capacity_consumes_budget_without_sending(stop):
    module = context_module()
    entered, release, cancellation = Event(), Event(), Event()
    sent = []

    def handler(request):
        sent.append(request)
        entered.set()
        assert release.wait(3)
        return response()

    with ModelClient(configured(max_workers=1), transport=httpx.MockTransport(handler)) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.chat, [])
            assert entered.wait(2)
            def queued():
                with module.model_request_scope(timeout_seconds=0.04, cancellation=cancellation):
                    with pytest.raises(ProviderError) as error:
                        client.chat([])
                    return error.value.code
            try:
                second = pool.submit(queued)
                if stop == 'cancelled':
                    cancellation.set()
                assert second.result(timeout=2) == stop
                assert len(sent) == 1
            finally:
                release.set()
            assert first.result(timeout=2) == 'answer'


@pytest.mark.parametrize('status,error_code', [(200, None), (429, 'http_error')])
def test_call_diagnostics_are_safe_and_leave_public_telemetry_schema_unchanged(tmp_path, status, error_code):
    module = context_module()
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'private question'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,private-image'}}]}]
    transport = httpx.MockTransport(lambda _: response() if status == 200 else httpx.Response(status, text='private error secret-credential'))
    with QueryTelemetry('query-safe', tmp_path):
        with ModelClient(configured(), transport=transport) as client:
            with module.model_call_scope('verify_batch', candidate_count=3, image_count=1, retry_count=2):
                if error_code:
                    with pytest.raises(ProviderError):
                        client.chat(messages)
                else:
                    client.chat(messages)
    path = tmp_path / 'query-safe.calls.jsonl'
    assert path.is_file(), 'Per-call diagnostics must persist separately from summary'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record == dict(task='verify_batch', service='vlm', elapsed_ms=record['elapsed_ms'],
                          candidate_count=3, image_count=1, retry_count=2, error_code=error_code, http_status=status)
    assert record['elapsed_ms'] >= 0
    raw = path.read_text()
    assert all(secret not in raw for secret in ('private', 'secret-credential', 'models.invalid', 'data:image', 'http:'))
    assert set(read_telemetry(tmp_path, 'query-safe')) == {'stage', 'elapsed_ms', 'stages', 'complete'}


def test_copied_worker_context_keeps_query_diagnostics_and_budget(tmp_path):
    module = context_module()
    cancellation = Event()
    with QueryTelemetry('worker', tmp_path):
        with module.model_request_scope(cancellation=cancellation, timeout_seconds=0.2), module.model_call_scope('localize', candidate_count=4):
            context = copy_context()
            cancellation.set()
            with ModelClient(configured(), transport=httpx.MockTransport(lambda _: pytest.fail('request started'))) as client:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    with pytest.raises(ProviderError, match='cancelled'):
                        pool.submit(context.run, client.chat, []).result(timeout=3)
    record = json.loads((tmp_path / 'worker.calls.jsonl').read_text())
    assert record['task'] == 'localize'
    assert record['candidate_count'] == 4
    assert record['error_code'] == 'cancelled'
    assert record['http_status'] is None


def test_invalid_response_is_recorded_as_call_failure(tmp_path):
    context_module()
    with QueryTelemetry('invalid', tmp_path), ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json={'choices': []}))) as client:
        with pytest.raises(ProviderError, match='invalid_response'):
            client.chat([])
    record = json.loads((tmp_path / 'invalid.calls.jsonl').read_text())
    assert record['error_code'] == 'invalid_response'
    assert record['http_status'] == 200


def test_diagnostic_error_codes_are_allowlisted_not_exception_content(tmp_path):
    module = context_module()

    class PrivateFailure(RuntimeError):
        code = 'secret-credential'

    with QueryTelemetry('safe-error', tmp_path):
        with pytest.raises(PrivateFailure):
            with module.model_call_diagnostics('vlm'):
                raise PrivateFailure('private prompt and image bytes')
    raw = (tmp_path / 'safe-error.calls.jsonl').read_text()
    assert json.loads(raw)['error_code'] == 'unexpected_error'
    assert 'private' not in raw and 'secret-credential' not in raw


def test_diagnostics_never_read_arbitrary_exception_properties(tmp_path):
    module = context_module()

    class OriginalFailure(RuntimeError):
        @property
        def code(self):
            raise ValueError('diagnostics must not mask original failure')

    with QueryTelemetry('original-error', tmp_path):
        with pytest.raises(OriginalFailure):
            with module.model_call_diagnostics('vlm'):
                raise OriginalFailure('private message')
    assert json.loads((tmp_path / 'original-error.calls.jsonl').read_text())['error_code'] == 'unexpected_error'


def test_parallel_call_records_remain_associated_with_each_request(tmp_path):
    module = context_module()
    arrived = Barrier(2)

    def handler(request):
        arrived.wait(timeout=3)
        status = 503 if request.url.path.endswith('/embeddings') else 200
        return response() if status == 200 else httpx.Response(status, text='private response')

    with QueryTelemetry('parallel-calls', tmp_path), ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        def chat():
            with module.model_call_scope('localize', candidate_count=3):
                return client.chat([])

        def embedding():
            with module.model_call_scope('embedding', candidate_count=1):
                with pytest.raises(ProviderError):
                    client.embed(['private input'])

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(copy_context().run, chat)
            second = pool.submit(copy_context().run, embedding)
            assert first.result(timeout=3) == 'answer'
            second.result(timeout=3)
    records = {row['task']: row for row in map(json.loads, (tmp_path / 'parallel-calls.calls.jsonl').read_text().splitlines())}
    assert records['localize']['http_status'] == 200
    assert records['localize']['error_code'] is None
    assert records['localize']['candidate_count'] == 3
    assert records['embedding']['http_status'] == 503
    assert records['embedding']['error_code'] == 'http_error'
    assert records['embedding']['candidate_count'] == 1


def test_task_metadata_is_allowlisted_and_numeric_fields_are_bounded(tmp_path):
    module = context_module()
    with QueryTelemetry('safe-metadata', tmp_path):
        with module.model_call_scope('private-question', candidate_count='private', image_count=True, retry_count=10**100):
            with module.model_call_diagnostics('vlm'):
                pass
    record = json.loads((tmp_path / 'safe-metadata.calls.jsonl').read_text())
    assert record['task'] == 'other'
    assert record['candidate_count'] == record['image_count'] == 0
    assert record['retry_count'] == 1_000_000


def test_direct_diagnostics_reject_arbitrary_valid_code_labels(tmp_path):
    with QueryTelemetry('defensive-boundary', tmp_path) as metrics:
        metrics.record_model_call(dict(task='private-question', service='vlm', elapsed_ms=1,
                                      candidate_count=1, image_count=0, retry_count=0,
                                      error_code=None, http_status=200))
    assert not (tmp_path / 'defensive-boundary.calls.jsonl').exists()


def test_diagnostics_are_bounded_and_best_effort(tmp_path):
    module = context_module()
    with QueryTelemetry('bounded-calls', tmp_path):
        for _ in range(1000):
            with module.model_call_diagnostics('vlm'):
                pass
    path = tmp_path / 'bounded-calls.calls.jsonl'
    assert 0 < len(path.read_text().splitlines()) <= 512
    assert path.stat().st_size <= 256 * 1024
    blocked = tmp_path / 'blocked'
    blocked.write_text('not a directory')
    with QueryTelemetry('unwritable', blocked):
        with ModelClient(configured(), transport=httpx.MockTransport(lambda _: response())) as client:
            assert client.chat([]) == 'answer'


def test_nested_scopes_cannot_clear_parent_cancellation():
    module = context_module()
    cancellation = Event()
    with module.model_request_scope(cancellation=cancellation, timeout_seconds=0.2):
        with module.model_request_scope(cancellation=Event(), timeout_seconds=10):
            cancellation.set()
            with ModelClient(configured(), transport=httpx.MockTransport(lambda _: pytest.fail('request started'))) as client:
                with pytest.raises(ProviderError, match='cancelled'):
                    client.chat([])
    assert module.CURRENT_MODEL_REQUEST.get() is None


@pytest.mark.parametrize('options', [dict(deadline=datetime.now()), dict(timeout_seconds=0),
                                   dict(timeout_seconds=float('nan')), dict(timeout_seconds=True)])
def test_invalid_request_scopes_fail_closed(options):
    module = context_module()
    with pytest.raises(ValueError):
        with module.model_request_scope(**options):
            pytest.fail('invalid scope accepted')
    assert module.CURRENT_MODEL_REQUEST.get() is None


def test_structured_json_failure_annotates_validation_without_changing_network_outcome(tmp_path):
    from xihevideo_causal_qa.app.query_providers import structured
    from xihevideo_causal_qa.runtime.errors import ContractError

    with QueryTelemetry('structured-invalid', tmp_path), ModelClient(configured(),
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={
                'choices': [{'message': {'content': 'private invalid JSON'}}]}))) as client:
        with pytest.raises(ContractError):
            structured(client, {'task': 'localize', 'evidence': []}, 'private instructions')
    record = json.loads((tmp_path / 'structured-invalid.calls.jsonl').read_text())
    assert record['http_status'] == 200 and record['error_code'] is None
    assert record.get('validation_error_code') == 'observation_invalid'
    assert record.get('validation_error_count') == 1
    assert 'private' not in json.dumps(record)


def test_batch_validation_is_attributed_to_exact_worker_call_and_keeps_sibling(tmp_path):
    from tests.app.test_query_verification_batches import setup, runner, response as candidate_response
    from xihevideo_causal_qa.runtime.errors import ContractError

    ready = Barrier(2)
    def handler(request):
        payload = json.loads(json.loads(request.content)['messages'][-1]['content'][0]['text'])
        ready.wait(timeout=3)
        entries = [candidate_response(item) for item in payload['candidates']]
        if entries[0]['candidate_id'] == 'c0':
            entries[0]['evidence_refs'] = ['private wrong source']
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({'results': entries})}}]})

    provider, context, request, _ = setup(count=2, batch_runner=runner(max_candidates=1))
    with QueryTelemetry('batch-validation', tmp_path), ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        provider.models = client
        result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert result['c1']['event_status'] == 'confirmed'
    records = [json.loads(line) for line in (tmp_path / 'batch-validation.calls.jsonl').read_text().splitlines()]
    assert len(records) == 2
    invalid = [record for record in records if record.get('validation_error_code')]
    assert len(invalid) == 1
    assert invalid[0]['validation_error_code'] == 'observation_invalid'
    assert invalid[0]['validation_error_count'] == 1
    assert all(record['http_status'] == 200 and record['error_code'] is None for record in records)
    assert 'private' not in json.dumps(records)


@pytest.mark.parametrize('failure', ['missing', 'duplicate', 'top_level'])
def test_batch_identity_and_top_level_failures_annotate_single_network_attempt(tmp_path, failure):
    from tests.app.test_query_verification_batches import setup, response as candidate_response

    def handler(request):
        payload = json.loads(json.loads(request.content)['messages'][-1]['content'][0]['text'])
        entries = [candidate_response(item) for item in payload['candidates']]
        content = {'results': entries[:1] if failure == 'missing' else [entries[0], entries[0], entries[1]]}
        if failure == 'top_level':
            content = {'bad': []}
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(content)}}]})

    provider, context, request, _ = setup(count=2)
    with QueryTelemetry('batch-identities', tmp_path), ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        provider.models = client
        provider.verify_many(request, context)
    records = [json.loads(line) for line in (tmp_path / 'batch-identities.calls.jsonl').read_text().splitlines()]
    assert len(records) == 1
    assert records[0].get('validation_error_code') == 'observation_invalid'
    assert records[0].get('validation_error_count') == 1


def test_localization_schema_failure_is_annotated_after_valid_json_parse(tmp_path):
    from xihevideo_causal_qa.app.query_localization import iter_localization_batches
    from xihevideo_causal_qa.app.query_providers import QueryCancellation, structured

    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={'choices': [{'message': {
        'content': json.dumps({'matches': [{'evidence_id': 'wrong', 'score': .9, 'subject': 'person'}]})}}]}))
    with QueryTelemetry('localize-schema', tmp_path), ModelClient(configured(), transport=transport) as client:
        batches = list(iter_localization_batches([dict(id='source', start_ms=0, end_ms=100)],
            models=client, question='question', structured=structured, cancellation=QueryCancellation(Event())))
    assert batches[0].gap == 'observation_invalid'
    record = json.loads((tmp_path / 'localize-schema.calls.jsonl').read_text())
    assert record.get('validation_error_code') == 'observation_invalid'
    assert record.get('validation_error_count') == 1


def test_response_diagnostic_reference_never_serializes_or_outlives_finished_metrics(tmp_path):
    from xihevideo_causal_qa.app.model_request_context import annotate_model_validation, carry_model_diagnostics

    with QueryTelemetry('safe-reference', tmp_path), ModelClient(configured(), transport=httpx.MockTransport(lambda _: response())) as client:
        content = client.chat([])
        assert isinstance(content, str) and json.dumps(content) == '"answer"'
        payload = carry_model_diagnostics({'result': 'ordinary'}, content)
        assert isinstance(payload, dict) and json.dumps(payload) == '{"result": "ordinary"}'
    path = tmp_path / 'safe-reference.calls.jsonl'
    before = path.read_bytes()
    annotate_model_validation(content)
    assert path.read_bytes() == before
