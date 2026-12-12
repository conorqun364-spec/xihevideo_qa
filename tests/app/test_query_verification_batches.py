"""Batched inspection preserves source ownership while bounding network work."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib
import importlib.util
import json
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.app.query_providers import QueryCancellation, QueryEvidenceProviders, StoredEvidence
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def runner(**options):
    name = 'xihevideo_causal_qa.app.query_verification_batches'
    assert importlib.util.find_spec(name) is not None, 'bounded verification batch runner is required'
    return importlib.import_module(name).VerificationBatchRunner(**options)


def response(candidate, **changes):
    return dict(candidate_id=candidate['candidate_id'], event_status='confirmed', matches_question=True,
                action_type='present', subject_refs=['square'], object_refs=[], description='Square visible.',
                evidence_refs=[row['id'] for row in candidate['evidence']], conflicts=[], **changes)


class OwnerEvidence(StoredEvidence):
    def in_span(self, span):
        assert get_ident() == self.owner, 'evidence resolution escaped its owner thread'
        return super().in_span(span)

    def neighbors(self, span, **kwargs):
        assert get_ident() == self.owner, 'neighbor resolution escaped its owner thread'
        return super().neighbors(span, **kwargs)


class OwnerIntervals(dict):
    def __init__(self):
        self.owner = get_ident()
        super().__init__()

    def __setitem__(self, key, value):
        assert get_ident() == self.owner, 'verification state escaped its owner thread'
        super().__setitem__(key, value)


def setup(*, count=4, starts=None, batch_runner=None, chat=None, cancel=None, question='Describe the square.'):
    evidence = OwnerEvidence.__new__(OwnerEvidence)
    evidence.owner = get_ident()
    starts = starts or [index * 100 for index in range(count)]
    evidence.rows = {f'e{index}': dict(id=f'e{index}', start_ms=start, end_ms=start + 100,
        description='Square visible.', modality='vlm') for index, start in enumerate(starts)}
    evidence.images = {key: f'data:image/png;base64,{key}' for key in evidence.rows}
    evidence.verified_transcripts = set()
    seen = []

    def model(messages, **options):
        content = messages[-1]['content']
        payload = json.loads(content[0]['text'] if isinstance(content, list) else content)
        seen.append((payload, messages))
        if chat:
            return chat(payload, messages)
        return json.dumps({'results': [response(item) for item in payload['candidates']]})

    provider = QueryEvidenceProviders(evidence, SimpleNamespace(chat=model), None,
        QueryCancellation(cancel or Event()), verification_batches=batch_runner or runner())
    provider.verified_intervals = OwnerIntervals()
    context = SimpleNamespace(scope='scope', snapshot=SimpleNamespace(original_user_query_text=question))
    for index, start in enumerate(starts):
        provider.candidate_sink(SimpleNamespace(candidate_id=f'c{index}', scope=context.scope,
            span=GlobalTimeSpan(start, start + 100)), context)
    request = SimpleNamespace(request_id='verify-request', candidate_ids=tuple(provider.candidates))
    return provider, context, request, seen


def test_runner_defaults_and_configuration_bounds():
    policy = runner()
    assert (policy.max_candidates, policy.max_images, policy.concurrency) == (4, 8, 2)
    for options in ({'max_candidates': 0}, {'max_images': 0}, {'concurrency': 0},
                    {'max_candidates': True}, {'max_images': 1.5}):
        with pytest.raises(ValueError):
            runner(**options)


def test_batch_uses_original_schema_and_deduplicates_images():
    provider, context, request, seen = setup()
    results = provider.verify_many(request, context)
    assert list(results) == list(request.candidate_ids)
    assert all(result['event_status'] == 'confirmed' for result in results.values())
    assert len(seen) == 1
    payload, messages = seen[0]
    assert payload['task'] == 'verify_batch'
    assert payload['request_id'] == request.request_id
    assert len(payload['candidates']) == 4
    assert [item['allowed_evidence_ids'] for item in payload['candidates']] == [[f'e{i}'] for i in range(4)]
    assert all(item['verification_mode'] == 'visible_state' for item in payload['candidates'])
    assert 'Static scenes count as confirmed observations' in messages[0]['content']
    images = [item for item in messages[-1]['content'] if item['type'] == 'image_url']
    assert len(images) == 4


def test_out_of_order_results_commit_in_candidate_order():
    def chat(payload, messages):
        return json.dumps({'results': [response(item) for item in reversed(payload['candidates'])]})
    provider, context, request, _ = setup(chat=chat)
    result = provider.verify_many(request, context)
    assert list(result) == list(request.candidate_ids)
    assert list(provider.verified_intervals) == [(i * 100, i * 100 + 100) for i in range(4)]
    assert [item['evidence_refs'] for item in result.values()] == [(f'e{i}',) for i in range(4)]


def test_forged_sibling_refs_reject_only_that_candidate():
    def chat(payload, messages):
        items = [response(item) for item in payload['candidates']]
        items[0]['evidence_refs'] = ['e1']
        return json.dumps({'results': items})
    provider, context, request, _ = setup(chat=chat)
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert result['c0'].code == ErrorCode.OBSERVATION_INVALID
    assert all(result[key]['event_status'] == 'confirmed' for key in ('c1', 'c2', 'c3'))
    assert (0, 100) not in provider.verified_intervals


def test_duplicate_missing_and_unknown_response_ids_do_not_corrupt_valid_siblings():
    def chat(payload, messages):
        items = [response(item) for item in payload['candidates']]
        unknown = {**items[0], 'candidate_id': 'forged'}
        return json.dumps({'results': [items[0], items[0], items[2], unknown]})
    provider, context, request, _ = setup(chat=chat)
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert isinstance(result['c1'], ContractError)
    assert result['c2']['event_status'] == 'confirmed'
    assert isinstance(result['c3'], ContractError)
    assert 'forged' not in result


def test_good_later_batch_survives_transport_failure():
    def chat(payload, messages):
        if payload['candidates'][0]['candidate_id'] == 'c0':
            raise ConnectionError('private transport failure')
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, seen = setup(batch_runner=runner(max_candidates=1), chat=chat)
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert result['c0'].code == ErrorCode.PROVIDER_UNAVAILABLE
    assert all(result[key]['event_status'] == 'confirmed' for key in ('c1', 'c2', 'c3'))
    assert len(seen) == 4


def test_batch_packing_respects_candidate_image_and_neighbor_bounds():
    provider, context, request, seen = setup(count=9, starts=[i * 100 for i in range(8)] + [30000],
        batch_runner=runner(max_candidates=2, max_images=5))
    result = provider.verify_many(request, context)
    assert all(item['event_status'] == 'confirmed' for item in result.values())
    assert all(len(payload['candidates']) <= 2 for payload, _ in seen)
    assert all(sum(part['type'] == 'image_url' for part in messages[-1]['content']) <= 5
               for _, messages in seen)
    assert next(payload for payload, _ in seen if payload['candidates'][0]['candidate_id'] == 'c8')['candidates'][0]['candidate_id'] == 'c8'
    assert all(len(payload['candidates']) == 1 for payload, _ in seen
               if any(item['candidate_id'] == 'c8' for item in payload['candidates']))


@pytest.mark.parametrize('wide', ['too_many', 'sampling_gap'])
def test_uncheckable_candidate_is_partial_without_model_work(wide):
    provider, context, request, seen = setup(count=9 if wide == 'too_many' else 1)
    provider.candidates['c0'].span = GlobalTimeSpan(0, 900 if wide == 'too_many' else 20000)
    request.candidate_ids = ('c0',)
    result = provider.verify_many(request, context)['c0']
    assert result['status'] == 'partial'
    assert result['event_status'] == 'unresolved'
    assert result['coverage_complete'] is False
    assert result['evidence_refs'] == ()
    expected = 'verification_evidence_truncated' if wide == 'too_many' else 'verification_sampling_gap'
    assert expected in result['conflicts']
    assert seen == []


def test_owner_thread_prepares_parses_and_commits_while_network_calls_overlap(monkeypatch):
    barrier = Barrier(2, timeout=3)
    owner = get_ident()
    workers = set()
    def chat(payload, messages):
        workers.add(get_ident())
        barrier.wait()
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, _ = setup(count=2, batch_runner=runner(max_candidates=1), chat=chat)
    original = provider._parse_verification
    def parse(*args, **kwargs):
        assert get_ident() == owner
        return original(*args, **kwargs)
    monkeypatch.setattr(provider, '_parse_verification', parse)
    results = provider.verify_many(request, context)
    assert all(result['event_status'] == 'confirmed' for result in results.values())
    assert owner not in workers
    assert len(workers) == 2


def test_shared_runner_caps_two_simultaneous_queries():
    shared = runner(max_candidates=1, concurrency=2)
    lock = Lock()
    barrier = Barrier(2, timeout=3)
    state = {'active': 0, 'peak': 0, 'calls': 0}
    def chat(payload, messages):
        with lock:
            state['active'] += 1
            state['peak'] = max(state['peak'], state['active'])
            state['calls'] += 1
            call = state['calls']
        try:
            if call <= 2:
                barrier.wait()
            return json.dumps({'results': [response(item) for item in payload['candidates']]})
        finally:
            with lock:
                state['active'] -= 1
    def query():
        provider, context, request, _ = setup(count=4, batch_runner=shared, chat=chat)
        return provider.verify_many(request, context)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(query) for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]
    assert state == {'active': 0, 'peak': 2, 'calls': 8}
    assert all(value['event_status'] == 'confirmed' for result in results for value in result.values())


def test_cancellation_stops_future_dispatch_and_preserves_owner_state():
    cancel = Event()
    def chat(payload, messages):
        cancel.set()
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, seen = setup(count=5, batch_runner=runner(max_candidates=1, concurrency=1),
        chat=chat, cancel=cancel)
    with pytest.raises(ContractError) as caught:
        provider.verify_many(request, context)
    assert caught.value.code == ErrorCode.CANCELLED
    assert len(seen) == 1
    assert provider.verified_intervals == {}


@pytest.mark.parametrize('kind', ['cancel', 'deadline'])
def test_expired_work_never_dispatches(kind):
    provider, context, request, seen = setup()
    if kind == 'cancel':
        provider.cancellation.event.set()
    else:
        provider.cancellation.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(ContractError) as caught:
        provider.verify_many(request, context)
    assert caught.value.code == (ErrorCode.CANCELLED if kind == 'cancel' else ErrorCode.DEADLINE_EXCEEDED)
    assert seen == []


def test_batch_candidate_scope_is_revalidated_before_model_work():
    provider, context, request, seen = setup(count=1)
    provider.candidates['c0'].scope = 'another-source'
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert result['c0'].code == ErrorCode.REVISION_MISMATCH
    assert seen == []


def test_existing_single_verify_keeps_wire_contract():
    from tests.app.test_query_verification_quality import setup_provider
    provider, candidate, context, seen = setup_provider('Describe the square.')
    assert provider.verify(candidate, context)['event_status'] == 'confirmed'
    assert seen[0][1]['task'] == 'verify'
    assert 'allowed_evidence_ids' not in seen[0][1]


def test_worker_receives_already_prepared_payload(monkeypatch):
    module = importlib.import_module('xihevideo_causal_qa.app.query_verification_batches')
    owner = get_ident()
    def decode(value):
        assert get_ident() == owner, 'network worker must not prepare candidate payloads'
        return json.loads(value)
    monkeypatch.setattr(module, 'json', SimpleNamespace(loads=decode))
    provider, context, request, _ = setup()
    result = provider.verify_many(request, context)
    assert all(not isinstance(item, ContractError) for item in result.values())


def test_model_workers_inherit_query_contextvars():
    query_marker = ContextVar('query_batch_test_marker')
    token = query_marker.set('query-owner')
    def chat(payload, messages):
        assert query_marker.get(None) == 'query-owner'
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    try:
        provider, context, request, _ = setup(chat=chat)
        result = provider.verify_many(request, context)
    finally:
        query_marker.reset(token)
    assert all(not isinstance(item, ContractError) for item in result.values())


@pytest.mark.parametrize('failure', ['json', 'schema', 'timeout'])
def test_bad_batch_does_not_discard_good_later_batch(failure):
    def chat(payload, messages):
        if payload['candidates'][0]['candidate_id'] == 'c0':
            if failure == 'json':
                return 'not JSON'
            if failure == 'schema':
                return json.dumps({'results': None})
            raise TimeoutError('one request expired')
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, _ = setup(count=2, chat=chat, batch_runner=runner(max_candidates=1))
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    expected = ErrorCode.PROVIDER_UNAVAILABLE if failure == 'timeout' else ErrorCode.OBSERVATION_INVALID
    assert result['c0'].code == expected
    assert result['c1']['event_status'] == 'confirmed'


@pytest.mark.parametrize('field,value', [('event_status', []), ('subject_refs', None),
    ('matches_question', 1), ('description', {}), ('evidence_refs', ['unknown'])])
def test_invalid_item_types_preserve_valid_sibling(field, value):
    def chat(payload, messages):
        items = [response(item) for item in payload['candidates']]
        items[0][field] = value
        return json.dumps({'results': items})
    provider, context, request, _ = setup(count=2, chat=chat)
    result = provider.verify_many(request, context)
    assert isinstance(result['c0'], ContractError)
    assert result['c0'].code == ErrorCode.OBSERVATION_INVALID
    assert result['c1']['event_status'] == 'confirmed'


def test_duplicate_interval_is_not_promoted_twice():
    provider, context, request, _ = setup(count=2)
    provider.candidates['c1'].span = provider.candidates['c0'].span
    result = provider.verify_many(request, context)
    assert result['c0']['event_status'] == 'confirmed'
    assert result['c1']['status'] == 'partial'
    assert result['c1']['conflicts'] == ('duplicate_verified_interval',)
    assert len(provider.verified_intervals) == 1


def test_complete_first_occurrence_context_cannot_be_truncated_to_fit():
    provider, context, request, seen = setup(count=10, question='When does the first square appear?')
    provider.refinement = SimpleNamespace(temporal_complete=True, temporal_ids=tuple(provider.evidence.rows),
        temporal_window=(0, 1000), temporal_prior_frame_ms=lambda _: 800)
    request.candidate_ids = ('c9',)
    result = provider.verify_many(request, context)['c9']
    assert result['status'] == 'partial'
    assert 'verification_context_truncated' in result['conflicts']
    assert seen == []


def test_batch_audio_confirmation_retains_reported_speech_rules():
    provider, context, request, seen = setup(count=2, question='What did the narrator say?')
    provider.evidence.images = {}
    for row in provider.evidence.rows.values():
        row['modality'] = 'asr'
        row['description'] = 'Hello.'
    provider.evidence.verified_transcripts = set(provider.evidence.rows)
    result = provider.verify_many(request, context)
    assert all(item['event_fields']['action_type'] == 'reported_speech' for item in result.values())
    assert all(item['event_fields']['description'] == 'Transcript: "Hello."' for item in result.values())
    assert isinstance(seen[0][1][-1]['content'], str)


def test_cancellation_while_waiting_for_service_slot_never_calls_model():
    shared = runner(concurrency=1)
    holding, release, second_prepared, cancelled = Event(), Event(), Event(), Event()
    calls = []
    def chat(payload, messages):
        calls.append(payload['request_id'])
        holding.set()
        assert release.wait(3)
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    def query(name):
        provider, context, request, _ = setup(count=1, chat=chat, batch_runner=shared,
            cancel=cancelled if name == 'waiting' else Event())
        request.request_id = name
        if name == 'waiting':
            original = provider.evidence.in_span
            def span(interval):
                second_prepared.set()
                return original(interval)
            provider.evidence.in_span = span
        return provider.verify_many(request, context)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(query, 'holding')
        assert holding.wait(3)
        second = pool.submit(query, 'waiting')
        try:
            assert second_prepared.wait(3)
            cancelled.set()
            with pytest.raises(ContractError) as caught:
                second.result(timeout=3)
            assert caught.value.code == ErrorCode.CANCELLED
        finally:
            release.set()
        assert first.result(timeout=3)['c0']['event_status'] == 'confirmed'
    assert calls == ['holding']


def test_inflight_call_finishes_before_cancelled_query_returns():
    entered, release, cancel, returned = Event(), Event(), Event(), Event()
    def chat(payload, messages):
        entered.set()
        assert release.wait(3)
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    def query():
        provider, context, request, _ = setup(count=3, chat=chat, cancel=cancel,
            batch_runner=runner(max_candidates=1, concurrency=1))
        try:
            return provider.verify_many(request, context)
        finally:
            returned.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(query)
        try:
            assert entered.wait(3)
            cancel.set()
            assert not returned.wait(.1)
        finally:
            release.set()
        with pytest.raises(ContractError) as caught:
            future.result(timeout=3)
    assert caught.value.code == ErrorCode.CANCELLED


def test_structured_batch_sets_content_free_model_metadata():
    from xihevideo_causal_qa.app.model_request_context import CURRENT_MODEL_CALL
    metadata = []
    def chat(payload, messages):
        metadata.append(CURRENT_MODEL_CALL.get())
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, _ = setup(chat=chat)
    provider.verify_many(request, context)
    assert metadata == [dict(task='verify_batch', candidate_count=4, image_count=4, retry_count=0)]
    assert CURRENT_MODEL_CALL.get() is None


def test_expired_deadline_during_network_call_stops_remaining_batches():
    holder = {}
    def chat(payload, messages):
        holder['provider'].cancellation.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, seen = setup(count=3, chat=chat,
        batch_runner=runner(max_candidates=1, concurrency=1))
    holder['provider'] = provider
    with pytest.raises(ContractError) as caught:
        provider.verify_many(request, context)
    assert caught.value.code == ErrorCode.DEADLINE_EXCEEDED
    assert len(seen) == 1
    assert provider.verified_intervals == {}


def test_unknown_candidate_and_duplicate_request_ids_do_not_dispatch():
    provider, context, request, seen = setup(count=1)
    request.candidate_ids = ('missing',)
    result = provider.verify_many(request, context)
    assert result['missing'].code == ErrorCode.OBSERVATION_INVALID
    request.candidate_ids = ('c0', 'c0')
    with pytest.raises(ContractError) as caught:
        provider.verify_many(request, context)
    assert caught.value.code == ErrorCode.OBSERVATION_INVALID
    assert seen == []


def test_optional_runner_none_keeps_sequential_legacy_wire():
    from tests.app.test_query_verification_quality import setup_provider
    provider, candidate, context, seen = setup_provider('Describe the square.')
    request = SimpleNamespace(request_id='legacy-many', candidate_ids=(candidate.candidate_id,))
    result = provider.verify_many(request, context)
    assert result[candidate.candidate_id]['event_status'] == 'confirmed'
    assert seen[0][1]['task'] == 'verify'


def test_network_completion_order_does_not_change_committed_order():
    completed = Event()
    completion_order = []
    def chat(payload, messages):
        candidate_id = payload['candidates'][0]['candidate_id']
        if candidate_id == 'c0':
            assert completed.wait(3)
        completion_order.append(candidate_id)
        if candidate_id == 'c1':
            completed.set()
        return json.dumps({'results': [response(item) for item in payload['candidates']]})
    provider, context, request, _ = setup(count=2, chat=chat, batch_runner=runner(max_candidates=1))
    result = provider.verify_many(request, context)
    assert completion_order == ['c1', 'c0']
    assert list(result) == ['c0', 'c1']
    assert list(provider.verified_intervals) == [(0, 100), (100, 200)]


def test_real_batch_facade_keeps_confirmed_and_uninspected_results_separate():
    from tests.causal.test_batch_verification_contract import context as trusted_context
    from xihevideo_causal_qa.tools.causal.contracts import CandidateVerificationBatchRequest
    from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade
    provider, _, _, seen = setup(count=2)
    trusted = trusted_context()
    for candidate in provider.candidates.values():
        candidate.scope = trusted.scope
    provider.candidates['c1'].span = GlobalTimeSpan(100, 1000)
    facade = VerificationFacade(verification_providers=(provider.verify,),
        boundary_provider=provider.boundary, batch_provider=provider.verify_many)
    result = facade.verify_video_candidates(CandidateVerificationBatchRequest('bound-batch', ('c0', 'c1')), trusted)
    first, second = result['results']
    assert first['verification_aggregate']['event_status'] == 'confirmed'
    assert first['source_refs'] == ('e0',)
    assert second['status'] == 'partial'
    assert second['verification_aggregate']['event_status'] == 'unresolved'
    assert second['source_refs'] == (f'query-snapshot:{trusted.snapshot.query_snapshot_id}',)
    assert result['coverage']['complete'] is False
    assert len(seen) == 1


def test_identical_candidate_instructions_are_grouped_once_with_batch_identity_field():
    provider, context, request, _ = setup()
    prepared = tuple(provider._prepare_verification(key, context, max_images=8) for key in request.candidate_ids)
    batch, = provider.verification_batches.pack(request.request_id, prepared)
    original = prepared[0].instructions
    assert all(item.instructions == original for item in prepared)
    batch_schema = original.replace('Schema: {"event_status":',
                                    'Schema: {"candidate_id": string, "event_status":', 1)
    assert batch.instructions.count(batch_schema) == 1
    assert {item['instruction_group'] for item in batch.payload['candidates']} == {'schema-1'}
    assert dict(batch.payload['instruction_groups']) == {'schema-1': request.candidate_ids}
    assert 'description to at most one concise sentence' in batch.instructions
    assert 'allowed_evidence_ids' in batch.instructions
    assert [item['allowed_evidence_ids'] for item in batch.payload['candidates']] == [(f'e{i}',) for i in range(4)]


def test_distinct_candidate_instruction_schemas_keep_exact_group_mapping():
    provider, context, request, _ = setup()
    prepared = [provider._prepare_verification(key, context, max_images=8) for key in request.candidate_ids]
    alternative = 'An exact independent alternate schema; do not alter this text.'
    prepared[1] = replace(prepared[1], instructions=alternative)
    prepared[3] = replace(prepared[3], instructions=alternative)
    batch, = provider.verification_batches.pack(request.request_id, prepared)
    batch_schema = prepared[0].instructions.replace('Schema: {"event_status":',
                                                  'Schema: {"candidate_id": string, "event_status":', 1)
    assert batch.instructions.count(batch_schema) == 1
    assert batch.instructions.count(alternative) == 1
    assert dict(batch.payload['instruction_groups']) == {'schema-1': ('c0', 'c2'), 'schema-2': ('c1', 'c3')}
    assert [item['instruction_group'] for item in batch.payload['candidates']] == ['schema-1', 'schema-2', 'schema-1', 'schema-2']
    assert batch == provider.verification_batches.pack(request.request_id, prepared)[0]


@pytest.mark.parametrize('mutation,expected', [
    ('extra_field', 'verification_fields_invalid'),
    ('missing_field', 'verification_fields_invalid'),
    ('event_status', 'verification_event_status_invalid'),
    ('subject_refs', 'verification_reference_type_invalid'),
    ('matches_question', 'verification_matches_question_invalid'),
    ('description', 'verification_description_type_invalid'),
    ('action_type', 'verification_action_type_invalid'),
    ('context_ref', 'verification_target_refs_invalid'),
])
def test_verification_diagnostics_classify_failure_without_response_content(mutation, expected):
    private = 'private-model-value-never-log'
    def chat(payload, messages):
        value = response(payload['candidates'][0])
        if mutation == 'extra_field':
            value[private] = private
        elif mutation == 'missing_field':
            value.pop('description')
        elif mutation == 'event_status':
            value['event_status'] = private
        elif mutation == 'subject_refs':
            value['subject_refs'] = [None]
        elif mutation == 'matches_question':
            value['matches_question'] = private
        elif mutation == 'description':
            value['description'] = {private: private}
        elif mutation == 'action_type':
            value['action_type'] = [private]
        else:
            value['evidence_refs'] = ['e1', private]
        return json.dumps({'results': [value]})
    provider, context, request, _ = setup(count=2, chat=chat)
    request.candidate_ids = ('c0',)
    result = provider.verify_many(request, context)['c0']
    assert isinstance(result, ContractError)
    assert result.code == ErrorCode.OBSERVATION_INVALID
    assert result.details == {'reason_code': expected}
    assert private not in str(result.details) and private not in str(result)


@pytest.mark.parametrize('mutation,expected', [('missing', 'verification_candidate_missing'),
    ('duplicate', 'verification_candidate_duplicate'), ('outer', 'verification_batch_fields_invalid')])
def test_batch_id_and_shape_failures_have_content_free_reason_codes(mutation, expected):
    def chat(payload, messages):
        values = [response(item) for item in payload['candidates']]
        if mutation == 'outer':
            return json.dumps({'private-field': values})
        if mutation == 'missing':
            values[0]['candidate_id'] = 'private-unknown-id'
        else:
            values.insert(0, values[0])
        return json.dumps({'results': values})
    provider, context, request, _ = setup(count=2, chat=chat)
    result = provider.verify_many(request, context)['c0']
    assert result.code == ErrorCode.OBSERVATION_INVALID
    assert result.details == {'reason_code': expected}
    assert 'private-' not in str(result.details)


def test_each_batch_instruction_schema_explicitly_requires_candidate_id():
    provider, context, request, _ = setup(count=2)
    prepared = [provider._prepare_verification(key, context, max_images=8) for key in request.candidate_ids]
    prepared[1] = replace(prepared[1], instructions=prepared[1].instructions.replace(
        '"conflicts": [string]', '"conflicts": [string], "prior_target_absent": boolean'))
    batch, = provider.verification_batches.pack(request.request_id, prepared)
    schemas = [part.split('}. ', 1)[0] for part in batch.instructions.split('Schema: ')[1:]]
    assert len(schemas) == 2
    assert all(schema.startswith('{"candidate_id": string, "event_status":') for schema in schemas)
    assert '"prior_target_absent": boolean' in schemas[1]
    assert batch.instructions.endswith(
        'Every results item must include candidate_id copied exactly from its input candidate, even for a single candidate.')


def test_singleton_response_without_candidate_id_is_never_repaired_or_accepted():
    def chat(payload, messages):
        value = response(payload['candidates'][0])
        value.pop('candidate_id')
        return json.dumps({'results': [value]})
    provider, context, request, _ = setup(count=1, chat=chat)
    result = provider.verify_many(request, context)['c0']
    assert isinstance(result, ContractError)
    assert result.details == {'reason_code': 'verification_candidate_missing'}
    assert provider.verified_intervals == {}


def test_batch_prompt_requires_all_fields_for_excluded_and_unresolved_statuses():
    provider, context, request, _ = setup(count=1)
    prepared = (provider._prepare_verification('c0', context, max_images=8),)
    batch, = provider.verification_batches.pack(request.request_id, prepared)
    assert 'All schema fields are required for confirmed, excluded and unresolved results.' in batch.instructions
    assert 'Use [] for empty reference/conflict lists; never omit fields or return only candidate_id.' in batch.instructions


def test_id_only_result_remains_invalid_without_synthetic_fields():
    def chat(payload, messages):
        return json.dumps({'results': [{'candidate_id': payload['candidates'][0]['candidate_id']}]})
    provider, context, request, _ = setup(count=1, chat=chat)
    result = provider.verify_many(request, context)['c0']
    assert isinstance(result, ContractError)
    assert result.details == {'reason_code': 'verification_fields_invalid'}
    assert provider.verified_intervals == {}
