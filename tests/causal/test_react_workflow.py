from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole, CausalTransitionController
from xihevideo_causal_qa.runtime.query_engine import QueryEngine
from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from xihevideo_causal_qa.tools.causal.contracts import TrustedQueryContext
from xihevideo_causal_qa.tools.causal.invocation_contracts import FacadeInvocationOutcome
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade
from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
from xihevideo_causal_qa.query.causal.observation_validator import coerce_causal_observation
from tests.causal.test_localization_facade import observation
from tests.runtime.test_ledger_lifecycle import make_repository, make_snapshot, NOW
from tests.runtime.test_replay_projection import MemoryArtifactStore
from tests.runtime.test_agent_definition import definitions_module, make_definition


def api():
    assert hasattr(QueryEngine, 'run_query'), 'existing runtime has no complete query workflow'
    from xihevideo_causal_qa.query.workflow import run_query, QueryPorts
    from xihevideo_causal_qa.query.query_snapshot import QueryConfig
    return run_query, QueryPorts, QueryConfig


class FixtureInvoker:
    def __init__(self, context, *, rejected=(), failure=None, count=1, gaps=False):
        self.context, self.calls = context, []
        self.rejected, self.failure, self.count, self.gaps = rejected, failure, count, gaps
        self.localization = LocalizationFacade((ActionLocalizationAdapter('fixture:action', self.locate),))
        self.verification = VerificationFacade(verification_providers=(self.verify,), boundary_provider=self.boundary)
        self.evidence = None

    def locate(self, request, context):
        rows = []
        for i in range(self.count):
            row = observation('action', 10000 + i * 5000, score=.9 - i * .03)
            row.update(index_generation=context.snapshot.index_generations[0], source_checksum=context.scope.source_checksum)
            rows.append(row)
        return rows

    def verify(self, request, context):
        return dict(status='succeeded', event_status='excluded' if len([x for x in self.calls if x == 'verify_video_candidate']) in self.rejected else 'confirmed',
            event_fields={'action_type': 'vehicle_stop', 'subject_refs': ('vehicle-1',)},
            conflicts=(), evidence_refs=('evidence:stop',), coverage_complete=True, provenance=('fixture:verify',))

    def boundary(self, request, context):
        return dict(status='succeeded', start_ms=10020, end_ms=10980, precision='refined',
            evidence_refs=('evidence:boundary',), provenance=('fixture:boundary',))

    def invoke(self, request):
        self.calls.append(request.canonical_tool_name)
        if request.canonical_tool_name == self.failure:
            raise ConnectionError('provider is down')
        from xihevideo_causal_qa.tools.causal.facade_executor import _build_input
        typed = _build_input(request.canonical_tool_name, request.input_payload)
        handler = {
            'locate_video_candidates': self.localization.locate_video_candidates,
            'verify_video_candidate': self.verification.verify_video_candidate,
            'refine_span_boundary': self.verification.refine_span_boundary,
        }.get(request.canonical_tool_name)
        if handler is None and request.canonical_tool_name in ('search_video_embeddings', 'expand_similar_occurrences'):
            handler = getattr(self.embedding, request.canonical_tool_name)
        if handler is None:
            handler = getattr(self.evidence, request.canonical_tool_name)
        payload = coerce_causal_observation(handler(typed, self.context))
        from xihevideo_causal_qa.runtime.errors import ErrorCode
        status = ExecutionStatus(payload['status'])
        return FacadeInvocationOutcome.create(invocation_id=request.invocation_id, attempt_id=request.attempt_id,
            status=status, observation=payload, error_code=None if status is ExecutionStatus.SUCCEEDED else ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE,
            started_at=NOW, completed_at=NOW, provenance=('fixture:invoker',))


def setup(*, text='Why did the vehicle stop?', definition_overrides=None, parent_kind=None, **options):
    repo = make_repository()
    identity = repo.reserve_run_identity('phase2-request')
    snapshot = make_snapshot(identity.run_id)
    # Construct a new content-addressed snapshot when changing the question.
    from xihevideo_causal_qa.query.causal.contracts import QueryRequest, PolicySnapshot, build_query_snapshot
    request = QueryRequest(**{name: getattr(snapshot, name) for name in QueryRequest.__dataclass_fields__ if name != 'original_user_query_text'}, original_user_query_text=text)
    policy = PolicySnapshot(**{name: getattr(snapshot, name) for name in PolicySnapshot.__dataclass_fields__ if name != 'budget'}, budget={'tool_calls': 40, 'provider_cost': 40., 'tokens': 4096})
    snapshot = build_query_snapshot(request, policy)
    tools = ('locate_video_candidates', 'verify_video_candidate', 'refine_span_boundary', 'search_video_embeddings', 'expand_similar_occurrences', 'search_temporal_evidence', 'retrieve_causal_evidence')
    definition = make_definition(definitions_module(), **(definition_overrides or {}), tools=tools, allowed_phases=tuple(CausalPhase),
        allowed_roles=tuple(role for role in CausalRole if role is not CausalRole.SUFFICIENCY),
        resource_budget={**dict(make_definition(definitions_module()).resource_budget), 'tool_calls': 40, 'provider_cost': 40.})
    relationships = {}
    if parent_kind is not None:
        parent_identity = repo.reserve_run_identity('phase2-parent')
        parent = repo.create_run(make_snapshot(parent_identity.run_id), definition, parent_identity)
        relationships['parent_run_id'] = parent.run_id
        if parent_kind == 'reexecute':
            relationships['reexecutes_run_id'] = parent.run_id
    run = repo.create_run(snapshot, definition, identity, trace_id='trace-phase2', **relationships)
    root = create_phase0_authority_root(root_id='phase2-root', provenance=('fixture:root',))
    obs = root.create_localization_observation_authority(snapshot, authority_id='obs', provenance=('fixture:obs',))
    seeds = root.create_localization_seed_authority(snapshot, observation_authority=obs, authority_id='seeds', provenance=('fixture:seeds',))
    context = TrustedQueryContext(snapshot, root, obs, seeds, frozenset(tools), frozenset({'action'}),
        {name: f'{name}-v1' for name in tools}, NOW)
    invoker = FixtureInvoker(context, **options)
    controller = CausalTransitionController(snapshot, controller_id='phase2-controller', trace_id=run.trace_id, provenance=('fixture:controller',))
    engine = QueryEngine(repo, invoker, artifact_store=MemoryArtifactStore(), controller=controller, definition=definition, max_retries=0)
    return SimpleNamespace(repo=repo, run=run, engine=engine, context=context, invoker=invoker, request=request)


def execute(fixture, *, port_overrides=None, evidence_overrides=None, **config):
    run_query, Ports, Config = api()
    from xihevideo_causal_qa.tools.causal.evidence_facade import EvidenceFacade
    directions = []
    def directional(step, request, context):
        directions.append(step.direction)
        return dict(status='succeeded', rows=({'evidence_ref': 'evidence:stop', 'start_ms': step.span.start_ms,
            'end_ms': step.span.end_ms, 'relation': 'mechanism', 'description': 'The visible brake engages.',
            'causal_level': 'observed_mechanism', 'subject_refs': ('vehicle-1',)},), coverage_complete=not fixture.invoker.gaps,
            gaps=('not_indexed',) if fixture.invoker.gaps else (), evidence_refs=('evidence:stop',), provenance=('fixture:evidence',))
    evidence = EvidenceFacade(**{'causal_provider': lambda *_: {}, 'temporal_provider': lambda *_: {},
        'directional_provider': directional, **(evidence_overrides or {})})
    fixture.invoker.evidence = evidence
    fixture.directions = directions
    ports = Ports(evidence_facade=evidence, **(port_overrides or {}))
    fixture.ports = ports
    return fixture.engine.run_query(fixture.request, fixture.context, config=Config(**{
        'progressive_causal_qa_enabled': True, 'phase3c_ready': True, 'phase3d_ready': True,
        'embedding_enabled': False, **config}), ports=ports)


def test_full_query_reuses_existing_runtime_and_persists_answer_for_read_only_replay():
    f = setup()
    answer = execute(f)
    assert answer.answer_status.value == 'answered_with_limitations'  # coarse timing
    assert answer.causal_level == 'observed_mechanism'
    assert f.directions == ['before', 'target', 'after']
    assert f.invoker.calls[0] == 'locate_video_candidates'
    assert f.invoker.calls.count('verify_video_candidate') == 1
    assert answer.occurrences and answer.citations
    from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
    before = list(f.invoker.calls)
    replay = RuntimeSupervisor(f.repo, artifact_store=f.engine.tool_executor.artifact_store).replay_run(f.run.run_id)
    assert replay.complete
    assert replay.answer_envelope['answer_envelope_id'] == answer.answer_envelope_id
    assert f.invoker.calls == before
    assert len(f.repo.list_attempts(run_id=f.run.run_id)) == len(before)


def test_first_candidate_failure_does_not_prevent_second_confirmation():
    f = setup(rejected=(1,), count=2)
    answer = execute(f)
    assert len(answer.occurrences) == 1
    assert f.invoker.calls.count('verify_video_candidate') == 2


@pytest.mark.parametrize('tool', ['locate_video_candidates', 'verify_video_candidate', 'search_temporal_evidence'])
def test_provider_failures_never_become_absence(tool):
    f = setup(failure=tool)
    answer = execute(f)
    assert answer.answer_status.value == 'unresolved'
    assert answer.gaps
    assert not answer.occurrences


def test_coverage_gaps_are_disclosed_and_never_full_success():
    f = setup(gaps=True)
    answer = execute(f)
    assert answer.answer_status.value in ('unresolved', 'answered_with_limitations')
    assert 'not_indexed' in answer.gaps


def test_model_final_denied_before_any_external_call():
    f = setup()
    run_query, Ports, Config = api()
    answer = run_query(f.engine, f.request, f.context, config=Config(progressive_causal_qa_enabled=True,
        phase3c_ready=True, phase3d_ready=True), ports=Ports(model=lambda observation: {'action': 'final_answer', 'answer': 'made up'}))
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls == []
    assert any(entry.entry_kind == 'rejection' for entry in f.repo.list_transcript_entries(run_id=f.run.run_id))


def test_boundary_refinement_is_executed_and_failure_keeps_coarse_anchor():
    f = setup()
    answer = execute(f, boundary_refinement_enabled=True)
    assert 'refine_span_boundary' in f.invoker.calls
    assert answer.occurrences[0].span.start_ms == 10020
    broken = setup(failure='refine_span_boundary')
    answer = execute(broken, boundary_refinement_enabled=True)
    assert answer.occurrences[0].boundary_precision.value == 'coarse'
    assert 'boundary_refinement_failed' in answer.gaps


def test_temporal_localization_returns_all_confirmed_occurrences():
    f = setup(text='When did the vehicle stop?', count=2)
    answer = execute(f)
    assert len(answer.occurrences) == 2
    assert answer.question_kind == 'temporal_localization'
    assert f.directions == []


def test_causal_anchor_ambiguity_is_honest_unresolved():
    f = setup(count=2)
    answer = execute(f)
    assert answer.answer_status.value == 'unresolved'
    assert 'anchor_ambiguous' in answer.gaps


def test_verification_limit_does_not_grow_on_fallback():
    f = setup(count=3, rejected=(1, 2, 3))
    answer = execute(f, verification_limit=1)
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls.count('verify_video_candidate') == 1


def test_cancelled_query_never_calls_provider_and_has_cancelled_runtime_status():
    f = setup()
    from xihevideo_causal_qa.runtime.cancellation import CancellationToken
    token = CancellationToken(run_id=f.run.run_id, deadline=f.context.snapshot.deadline, budget={'tool_calls': 40}, created_at=NOW)
    token.request_cancel('user_requested', now=NOW)
    answer = execute(f, port_overrides={'cancellation_token': token})
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls == []
    assert f.repo.get_run(f.run.run_id).status is ExecutionStatus.CANCELLED


def test_failed_replay_does_not_reconstitute_fact_authority():
    f = setup()
    execute(f)
    f.engine.tool_executor.artifact_store.payloads.clear()
    replay = f.engine.replay_query_trace(f.run.trace_id)
    assert not replay.complete
    assert replay.answer_envelope == {}


def test_reexecution_reserves_new_identity_without_provider_calls():
    f = setup()
    execute(f)
    from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
    calls = list(f.invoker.calls)
    new = RuntimeSupervisor(f.repo, artifact_store=f.engine.tool_executor.artifact_store, clock=lambda: NOW).reexecute_run(f.run.run_id)
    assert new.run_id != f.run.run_id
    assert new.trace_id != f.run.trace_id
    assert f.invoker.calls == calls


def test_model_cannot_inject_fields_or_rewrite_query_in_embedding_decision():
    f = setup()
    def model(observation):
        action = observation['allowed_actions'][0]
        return {'action': action, **({'query': 'rewrite'} if action == 'embedding_decision' else {})}
    answer = execute(f, port_overrides={'model': model})
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls == ['locate_video_candidates']


def test_rollout_flags_frozen_scope_and_request_id_checked():
    f = setup()
    _, Ports, Config = api()
    from xihevideo_causal_qa.rollout.flags import RolloutContext, FeatureFlags
    from xihevideo_causal_qa.runtime.errors import ContractError
    rollout = RolloutContext('wrong-request', f.context.scope, f.context.snapshot.base_index_revision,
        f.context.snapshot.index_generations, 'rollout-v1', FeatureFlags(), False, 0, 'off')
    with pytest.raises(ContractError):
        f.engine.run_query(None, f.context, rollout_context=rollout)
    sentinel = object()
    rollout = replace(rollout, request_id=f.run.request_id)
    answer = f.engine.run_query(None, f.context, rollout_context=rollout, ports=Ports(legacy_handler=lambda *_: sentinel))
    assert answer is sentinel
def test_feature_off_preserves_legacy_protocol_without_causal_calls():
    f = setup()
    run_query, Ports, Config = api()
    sentinel = object()
    result = run_query(f.engine, f.request, f.context, config=Config(), ports=Ports(legacy_handler=lambda request, context: sentinel))
    assert result is sentinel
    assert f.invoker.calls == []
    assert f.repo.get_run(f.run.run_id).status is ExecutionStatus.SUCCEEDED


def test_legacy_exception_finishes_failed_run_without_changing_exception():
    f = setup(text='Describe the video.')
    _, Ports, Config = api()
    failure = RuntimeError('legacy error')
    def legacy(*_):
        raise failure
    with pytest.raises(RuntimeError) as error:
        f.engine.run_query(None, f.context, config=Config(), ports=Ports(legacy_handler=legacy))
    assert error.value is failure
    assert f.repo.get_run(f.run.run_id).status is ExecutionStatus.FAILED_TERMINAL


def cached_anchor(f):
    authority = f.context.authority_root.create_occurrence_verification_authority(f.context.snapshot,
        trace_id=f.run.trace_id, authority_id='cache', provenance=('fixture:cache',))
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
    return authority.issue_confirmed_occurrence(occurrence_revision=1, canonical_event_id=None,
        span=GlobalTimeSpan(10000, 11000), action_type='vehicle_stop', subject_refs=('vehicle-1',), object_refs=(),
        member_observation_ids=('cached-candidate',), supporting_evidence_ids=('evidence:stop',),
        contradicting_evidence_ids=(), verification_aggregate_id='cached-verification',
        boundary_refinement_result_id=None, boundary_precision='coarse', created_at=NOW)


def test_fresh_cached_anchor_skips_locator_but_is_always_reverified():
    f = setup(text='When did the vehicle stop?')
    old = cached_anchor(f)
    answer = execute(f, port_overrides={'cached_anchors': (old,)})
    assert f.invoker.calls == ['verify_video_candidate']
    assert answer.occurrences[0] is not old
    assert answer.occurrences[0].verification_authority_id != old.verification_authority_id


def test_forged_cached_anchor_cannot_skip_localization():
    f = setup(text='When did the vehicle stop?')
    old = replace(cached_anchor(f), action_type='forged_action')
    answer = execute(f, port_overrides={'cached_anchors': (old,)})
    assert f.invoker.calls[0] == 'locate_video_candidates'
    assert answer.occurrences[0].action_type == 'vehicle_stop'


def test_model_provider_failure_returns_unresolved_and_finishes_run():
    f = setup()
    def model(_):
        raise TimeoutError('model timeout')
    answer = execute(f, port_overrides={'model': model})
    assert answer.answer_status.value == 'unresolved'
    assert f.repo.get_run(f.run.run_id).is_terminal


def test_media_enrichment_is_bounded_once_and_reruns_sufficiency():
    f = setup()
    calls = []
    def no_mechanism(step, request, context):
        return dict(status='succeeded', rows=({'evidence_ref': 'evidence:stop', 'start_ms': step.span.start_ms,
            'end_ms': step.span.end_ms},), coverage_complete=True, gaps=(), evidence_refs=('evidence:stop',), provenance=('fixture:direction',))
    def media(stage, span, request, context):
        calls.append((stage, span))
        return dict(status='succeeded', before=({'evidence_ref': 'evidence:stop', 'start_ms': span.start_ms,
            'end_ms': span.end_ms, 'relation': 'mechanism', 'description': 'The visible brake engages.',
            'causal_level': 'observed_mechanism', 'subject_refs': ('vehicle-1',)},) if stage == 'analyze' else (),
            target=(), after=(), coverage_complete=True, gaps=(), evidence_refs=('evidence:stop',), provenance=('fixture:media',))
    answer = execute(f, media_enrichment_enabled=True,
        evidence_overrides={'directional_provider': no_mechanism, 'media_provider': media})
    assert answer.answer_status.value == 'answered_with_limitations'
    assert [stage for stage, _ in calls] == ['context', 'analyze']
    assert all(span.end_ms-span.start_ms <= 5000 for _, span in calls)
    actions = [entry.payload.get('action') for entry in f.repo.list_transcript_entries(run_id=f.run.run_id)]
    assert actions.count('sufficiency_decision_once') == 1


def test_hidden_intent_never_injects_media_even_when_enabled():
    f = setup(text='What was his hidden intention?')
    calls = []
    answer = execute(f, media_enrichment_enabled=True,
        evidence_overrides={'media_provider': lambda *args: calls.append(args)})
    assert calls == []
    assert answer.answer_status.value == 'unresolved'


def test_existing_production_facade_executor_runs_complete_loop():
    f = setup()
    from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
    from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
    from xihevideo_causal_qa.tools.registry import assemble_causal_tool_pool
    from tests.causal.test_production_registry import healthy_context, health_report
    original_execute = f.engine.run_query
    def run(*args, **kwargs):
        composition = CausalToolComposition.create(localization_facade=f.invoker.localization,
            verification_facade=f.invoker.verification, evidence_facade=kwargs['ports'].evidence_facade)
        tool_context = healthy_context(allowed_tool_names=f.context.allowed_tool_names)
        pool = assemble_causal_tool_pool(tool_context, health_report=health_report(tool_context, observed_at=NOW, now=NOW),
            composition=composition, now=NOW)
        f.engine.tool_executor.facade_invoker = CausalFacadeExecutor(pool=pool, trusted_context=f.context, clock=lambda: NOW)
        return original_execute(*args, **kwargs)
    f.engine.run_query = run
    answer = execute(f)
    assert answer.answer_status.value == 'answered_with_limitations'
    assert f.directions == ['before', 'target', 'after']


def test_query_overlay_persists_qualified_unscheduled_candidates():
    f = setup(count=3)
    execute(f, verification_limit=1)
    from xihevideo_causal_qa.storage.query_repository import QueryRepository
    overlays = QueryRepository(f.repo.connection).list_records(f.run.run_id, 'overlay')
    assert len(overlays) == 3
    assert sum(item['scheduled'] for item in overlays) == 1


def test_unsearched_time_outside_temporal_window_is_disclosed():
    f = setup()
    answer = execute(f)
    assert any('21000-60000' in gap for gap in answer.gaps)


def test_trusted_frozen_candidate_selection_resolves_multiple_anchors():
    from xihevideo_causal_qa.contracts import sha256_digest
    candidate_id = 'locator-source-' + sha256_digest(('fixture:action', 'action', 'action-10000')).split(':')[1]
    f = setup(count=2)
    answer = execute(f, selected_anchor_candidate_id=candidate_id)
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].member_observation_ids == (candidate_id,)
    assert f.invoker.calls.count('verify_video_candidate') == 2


def test_unconfirmed_candidate_selection_cannot_become_anchor():
    f = setup(count=2)
    answer = execute(f, selected_anchor_candidate_id='not-a-candidate')
    assert answer.answer_status.value == 'unresolved'


def test_directional_evidence_refs_are_claim_lineage_separate_from_anchor_refs():
    f = setup()
    refs = {'before': 'evidence:before', 'target': 'evidence:target', 'after': 'evidence:after'}

    def directional(step, request, context):
        evidence_ref = refs[step.direction]
        row = {
            'evidence_ref': evidence_ref,
            'scope': context.scope,
            'timeline_version': context.scope.timeline_version,
            'source_checksum': context.scope.source_checksum,
            'start_ms': step.span.start_ms,
            'end_ms': step.span.end_ms,
            'relation': 'mechanism',
            'description': f'{step.direction} mechanism evidence',
            'causal_level': 'observed_mechanism',
            'subject_refs': ('vehicle-1',),
        }
        return {
            'status': 'succeeded', 'rows': (row,), 'coverage_complete': True,
            'gaps': (), 'evidence_refs': (evidence_ref,),
            'provenance': ('fixture:directional-lineage',),
        }

    answer = execute(f, evidence_overrides={'directional_provider': directional})

    assert answer.answer_status.value == 'answered_with_limitations'
    claim_citations = {
        citation['evidence_ref']
        for citation in answer.citations
        if 'evidence_ref' in citation
    }
    assert claim_citations == {'evidence:before'}
    assert 'evidence:stop' in answer.citations[0]['evidence_refs']
    claim = next(citation for citation in answer.citations if 'evidence_ref' in citation)
    assert (claim['start_ms'], claim['end_ms']) == (0, 10000)
    assert claim['timeline_version'] == f.context.scope.timeline_version
    assert claim['claim'] == 'before mechanism evidence'
    assert (answer.citations[0]['start_ms'], answer.citations[0]['end_ms']) == (10000, 11000)
    assert set(answer.sufficiency_receipt.evidence_refs) == {'evidence:stop', *refs.values()}
    assert f.engine.controller.is_issued_answer(answer)
    replay = f.engine.replay_query_trace(f.run.trace_id)
    assert replay.complete
    assert replay.answer_envelope['citations'][-1]['evidence_ref'] == 'evidence:before'


def test_directional_claim_ref_must_belong_to_packet_lineage():
    f = setup()

    def forged_directional(step, request, context):
        return {
            'status': 'succeeded',
            'rows': ({
                'evidence_ref': 'evidence:forged',
                'start_ms': step.span.start_ms,
                'end_ms': step.span.end_ms,
                'relation': 'mechanism',
                'description': 'forged mechanism evidence',
                'causal_level': 'observed_mechanism',
                'subject_refs': ('vehicle-1',),
            },),
            'coverage_complete': True,
            'gaps': (),
            'evidence_refs': ('evidence:before', 'evidence:target', 'evidence:after'),
            'provenance': ('fixture:forged-lineage',),
        }

    answer = execute(f, evidence_overrides={'directional_provider': forged_directional})

    assert answer.answer_status.value == 'unresolved'
    assert 'observation_invalid' in answer.gaps or 'sufficiency_failed' in answer.gaps
