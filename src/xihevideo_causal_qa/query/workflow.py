"""One query loop, driven by the existing runtime QueryEngine and ToolExecutor.

Ports supply proposals and provider composition; they never issue answers.
Every external operation is persisted by the engine's existing executor.
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    BoundaryPrecision, CausalPhase, EventOccurrence, QueryRequest,
)
from xihevideo_causal_qa.query.causal.phase_controller import CausalPhaseController
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet, rank_localization, merge_candidates, cached_candidates
from xihevideo_causal_qa.query.causal.candidate_verifier import VerificationBudget
from xihevideo_causal_qa.query.causal.localization import plan_locator_roles
from xihevideo_causal_qa.query.causal.embedding_decision import decide_embedding
from xihevideo_causal_qa.query.causal.temporal_plan import build_temporal_plan
from xihevideo_causal_qa.query.causal.answer_renderer import (
    check_sufficiency, before_final_answer, render_answer, answer_gaps, verified_packet_claims,
)
from xihevideo_causal_qa.query.causal.boundary_refiner import refine_boundary
from xihevideo_causal_qa.query.causal.evidence_packet import packet_audit
from xihevideo_causal_qa.query.causal.observation_validator import validate_causal_observation
from xihevideo_causal_qa.query.intent_router import QuestionKind, classify_question_kind, asks_first_occurrence
from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.definitions import AgentDefinition
from xihevideo_causal_qa.runtime.transcript import TranscriptStore
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, GlobalTimeSpan
from xihevideo_causal_qa.storage.query_repository import QueryRepository
from xihevideo_causal_qa.tools.causal.contracts import CausalEvidencePacket
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_INDEX


@dataclass(frozen=True, slots=True)
class QueryPorts:
    embedding_facade: object = None
    evidence_facade: object = None
    model: object = None
    legacy_handler: object = None
    cached_anchors: tuple = ()
    candidate_sink: object = None
    cancellation_token: object = None
    evidence_gaps: tuple[str, ...] = ()
    deterministic_actions: bool = False
    progress: object = None
    refine_candidates: object = None
    answer_generator: object = None
    plan_candidates: object = None

    def __post_init__(self):
        if (not isinstance(self.evidence_gaps, (tuple, list)) or len(self.evidence_gaps) > 128 or
                any(not isinstance(gap, str) or not gap.strip() or len(gap) > 256 for gap in self.evidence_gaps)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, 'evidence gaps must be bounded nonempty strings')
        object.__setattr__(self, 'evidence_gaps', tuple(dict.fromkeys(self.evidence_gaps)))
        if (not isinstance(self.deterministic_actions, bool) or
                any(value is not None and not callable(value)
                    for value in (self.progress, self.refine_candidates, self.answer_generator, self.plan_candidates))):
            raise ContractError(ErrorCode.CONTRACT_INVALID, 'invalid query execution ports')


def frozen_config(config, rollout_context, snapshot, run):
    config = config or QueryConfig()
    if not isinstance(config, QueryConfig):
        raise ContractError(ErrorCode.CONTRACT_INVALID, 'query config must be frozen and typed')
    if rollout_context is None:
        return config
    from xihevideo_causal_qa.rollout.flags import RolloutContext, FeatureFlags
    if not isinstance(rollout_context, RolloutContext) or not isinstance(rollout_context.flags, FeatureFlags):
        raise ContractError(ErrorCode.CONTRACT_INVALID, 'rollout context must be typed')
    if (rollout_context.request_id != run.request_id or rollout_context.scope != snapshot.scope or
        rollout_context.base_index_revision != snapshot.base_index_revision or
        tuple(rollout_context.index_generations) != snapshot.index_generations):
        raise ContractError(ErrorCode.REVISION_MISMATCH, 'rollout context does not match frozen query identity')
    flags = rollout_context.flags
    return replace(config,
        progressive_causal_qa_enabled=rollout_context.selected and flags.progressive_causal_qa_enabled,
        embedding_enabled=rollout_context.selected and flags.hybrid_video_retrieval_enabled,
        media_enrichment_enabled=rollout_context.selected and flags.causal_media_enrichment_enabled,
        rollout_context_digest=rollout_context.digest())


def run_query(engine, request=None, context=None, *, config=None, rollout_context=None, ports=None):
    ports = ports or QueryPorts()
    snapshot = engine.snapshot
    if context is None:
        raise ContractError(ErrorCode.CONTRACT_INVALID, 'trusted query context is required')
    run = engine._load_and_validate_run(snapshot.run_id, None, context.scope)
    row = engine.repository.connection.execute(
        'SELECT definition_json FROM agent_definitions WHERE definition_hash=?',
        (run.definition_hash,)).fetchone()
    if row is None:
        raise ContractError(ErrorCode.DEFINITION_INVALID, 'persisted query grant is missing')
    persisted = AgentDefinition.from_mapping(json.loads(row[0]))
    if (persisted.definition_hash != run.definition_hash or persisted.is_child or engine.definition.is_child
            or (run.parent_run_id is not None and run.parent_run_id != run.reexecutes_run_id)):
        raise ContractError(ErrorCode.DEFINITION_INVALID, 'child work cannot enter the authoritative query loop')
    request = request or _request_from_snapshot(snapshot)
    if not isinstance(request, QueryRequest) or any(getattr(request, field) != getattr(snapshot, field) for field in QueryRequest.__dataclass_fields__):
        raise ContractError(ErrorCode.REVISION_MISMATCH, 'request differs from frozen query snapshot')
    if context.snapshot is not snapshot:
        raise ContractError(ErrorCode.REVISION_MISMATCH, 'trusted context must use the exact frozen snapshot')
    effective = frozen_config(config, rollout_context, snapshot, run)
    kind = classify_question_kind(snapshot)
    records = QueryRepository(engine.repository.connection)
    records.freeze(snapshot, effective)
    if not effective.progressive_causal_qa_enabled:
        if hasattr(engine, '_legacy_query_answer'):
            return engine._legacy_query_answer
        if run.is_terminal:
            raise ContractError(ErrorCode.REPLAY_INCOMPLETE, 'legacy replay requires the recorded output adapter')
        if ports.legacy_handler is None:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, 'legacy non-causal handler is not configured')
        if run.status is ExecutionStatus.PENDING:
            engine.repository.start_run(run.run_id)
        try:
            answer = ports.legacy_handler(request, context)
            try:
                digest = sha256_digest(answer)
            except (TypeError, ValueError):
                # Opaque legacy results retain their protocol; audit the adapter
                # boundary without manufacturing evidence or serializing repr().
                digest = sha256_digest({'legacy_output_type': type(answer).__qualname__, 'run_id': run.run_id})
            TranscriptStore(engine.repository, run_id=run.run_id, trace_id=run.trace_id).append_decision(run.trace_id, {
                'entry_kind': 'legacy_result', 'content_digest': digest,
                'payload': {'question_kind': kind.value, 'output_digest': digest, 'config_digest': effective.digest()},
                'provenance': ('query:legacy-adapter:v1',), 'coverage_gaps': (), 'created_at': engine.clock(),
            })
            if not engine.repository.get_run(run.run_id).is_terminal:
                engine.repository.finish_run(run.run_id, ExecutionStatus.SUCCEEDED, output_digest=digest)
        except Exception:
            if not engine.repository.get_run(run.run_id).is_terminal:
                engine.repository.finish_run(run.run_id, ExecutionStatus.FAILED_TERMINAL, reason_code='legacy_query_failed')
            raise
        engine._legacy_query_answer = answer
        return answer
    if getattr(engine, '_query_answer', None) is not None:
        return engine._query_answer
    if run.is_terminal or engine.repository.list_attempts(run_id=run.run_id):
        raise ContractError(ErrorCode.REPLAY_INCOMPLETE, 'use read-only replay or a new run for an interrupted query')
    if getattr(engine, '_query_running', False):
        raise ContractError(ErrorCode.CAS_CONFLICT, 'query is already running')
    engine._query_running = True
    try:
        return _run(engine, context, effective, ports, kind, records, run)
    finally:
        engine._query_running = False


def _run(engine, context, config, ports, kind, records, run):
    snapshot = context.snapshot
    authority = context.authority_root.create_occurrence_verification_authority(snapshot,
        trace_id=run.trace_id, authority_id=f'query-verifier:{run.run_id}', provenance=('query:verification:v1',))
    controller = CausalPhaseController(snapshot, controller_id=f'query-controller:{run.run_id}',
        trace_id=run.trace_id, occurrence_authority=authority, provenance=('query:controller:v1',))
    engine.controller = controller
    state = controller.initial_state()
    engine._last_state = state
    transcript = TranscriptStore(engine.repository, run_id=run.run_id, trace_id=run.trace_id)
    gaps, occurrences = list(ports.evidence_gaps), []
    verified_descriptions = {}
    attempted_candidates = {}
    descriptive = kind in (QuestionKind.GENERAL, QuestionKind.TEMPORAL_LOCALIZATION)
    first_occurrence = asks_first_occurrence(snapshot)
    budget = VerificationBudget(config.verification_limit)
    if ports.embedding_facade is not None:
        budget.limit = min(budget.limit, ports.embedding_facade.policy.verification_candidate_cap)
    model_turns = 0
    call_no = 0
    last_observation = {}
    terminal_status = ExecutionStatus.SUCCEEDED
    audit = None
    packet = None

    def trace(action, payload, entry_kind='decision'):
        transcript.append_decision(run.trace_id, dict(entry_kind=entry_kind, phase=state.current_phase,
            phase_id=state.state_id, decision_id=state.state_id, content_digest=sha256_digest(payload),
            payload={'action': action, **payload}, provenance=('query:workflow:v1',),
            coverage_gaps=tuple(dict.fromkeys(gaps)), created_at=engine.clock()))

    def advance(action):
        nonlocal state
        state = controller.advance(state, action)
        engine._last_state = state
        trace(action, {})
        if ports.progress is not None:
            ports.progress(action)

    def guard_model_work():
        current = engine.repository.get_run(run.run_id)
        now = engine.clock()
        if current.cancel_requested_at is not None or current.status is ExecutionStatus.CANCELLED:
            raise ContractError(ErrorCode.CANCELLED, 'query cancellation forbids new model work')
        if now >= snapshot.deadline or (current.deadline_at is not None and now >= current.deadline_at):
            raise ContractError(ErrorCode.DEADLINE_EXCEEDED, 'query deadline forbids new model work')
        if current.is_terminal:
            raise ContractError(ErrorCode.CANCELLED, 'terminal query cannot start model work')
        if ports.cancellation_token is not None:
            if ports.cancellation_token.run_id != run.run_id:
                raise ContractError(ErrorCode.CONTRACT_INVALID, 'cancellation token belongs to another run')
            ports.cancellation_token.guard_new_work(now=now)

    def propose(action, choices=()):
        nonlocal model_turns
        guard_model_work()
        if ports.model is None:
            return {}
        if ports.deterministic_actions and action != 'embedding_decision' and len(choices) <= 1:
            proposal = {'action': action}
            if choices:
                proposal['candidate_id'] = choices[0]
            trace('deterministic_action', proposal)
            return proposal
        if model_turns >= min(config.max_model_turns, engine.definition.max_turns):
            raise ContractError(ErrorCode.BUDGET_EXHAUSTED, 'model turn budget exhausted')
        model_turns += 1
        try:
            proposal = ports.model({'phase': state.current_phase.value, 'allowed_actions': (action,),
                'candidate_ids': tuple(choices), 'observation': last_observation})
        except ContractError:
            raise
        except Exception as exc:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'structured model provider unavailable') from exc
        if not isinstance(proposal, Mapping) or set(proposal) - {'action', 'requested_policy', 'candidate_id'} or proposal.get('action') != action:
            trace('phase_transition_rejected', {'reason': 'model_action_not_allowed'}, 'rejection')
            raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'model action cannot bypass code gates')
        if proposal.get('candidate_id') is not None and proposal['candidate_id'] not in choices:
            raise ContractError(ErrorCode.CANDIDATE_UNVERIFIED, 'model selected an unqualified candidate')
        records.put(run.run_id, 'model', str(model_turns), dict(proposal))
        trace('model_choice', dict(proposal))
        return proposal

    def generate_answer(*, reason=None):
        nonlocal model_turns
        if ports.answer_generator is None:
            return None
        guard_model_work()
        if model_turns >= min(config.max_model_turns, engine.definition.max_turns):
            raise ContractError(ErrorCode.BUDGET_EXHAUSTED, 'answer model turn budget exhausted')
        model_turns += 1
        answerable = reason is None and audit is not None and audit.passed
        context_claims = verified_packet_claims(packet, occurrences, authority)
        refs = tuple(dict.fromkeys((*(row['evidence_ref'] for row in context_claims),
            *(row['evidence_ref'] for row in (audit.claims if audit is not None else ())),
            *(ref for occurrence in occurrences for ref in occurrence.supporting_evidence_ids))))
        payload = dict(question=snapshot.original_user_query_text, question_kind=kind.value,
            search_span=snapshot.search_span, answerable=answerable,
            reason=reason or audit.reason, causal_level=audit.causal_level if answerable else None,
            claims=audit.claims if audit is not None else (),
            context_claims=context_claims,
            verified_evidence_refs=refs,
            observations=[dict(start_ms=item.span.start_ms, end_ms=item.span.end_ms,
                boundary_precision=item.boundary_precision.value, action_type=item.action_type,
                subject_refs=item.subject_refs, evidence_refs=item.supporting_evidence_ids,
                **verified_descriptions.get(item.verification_aggregate_id, {})) for item in occurrences],
            gaps=tuple(dict.fromkeys((*gaps, *(answer_gaps(audit, occurrences) if audit is not None else ())))))
        # Give adapters a detached JSON value, never the live authority objects.
        payload = json.loads(canonical_json(payload))
        records.put(run.run_id, 'model', 'answer-request', payload)
        if ports.progress is not None:
            ports.progress('answering')
        try:
            generated = ports.answer_generator(payload)
        except ContractError:
            raise
        except Exception as exc:
            guard_model_work()
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'answer generation provider unavailable') from exc
        guard_model_work()
        if (not isinstance(generated, Mapping) or set(generated) != {'answer_text', 'evidence_refs'} or
                not isinstance(generated['answer_text'], str) or not generated['answer_text'].strip() or
                len(generated['answer_text']) > 32000 or
                not isinstance(generated['evidence_refs'], (list, tuple)) or
                any(not isinstance(ref, str) or ref not in refs for ref in generated['evidence_refs']) or
                (answerable and not generated['evidence_refs'])):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'generated answer text or references are invalid')
        records.put(run.run_id, 'model', 'answer-generation', dict(generated))
        trace('model_answer', {'answer_digest': sha256_digest(generated), 'answerable': answerable})
        return generated

    def external(name, payload, *, physical_phase=None):
        nonlocal call_no, last_observation
        phase = physical_phase or state.current_phase
        spec = CAUSAL_TOOL_INDEX[name]
        if name not in engine.definition.tools or name in engine.definition.disallowed_tools or phase not in engine.definition.allowed_phases or phase not in spec.allowed_phases:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, 'tool or phase is outside persisted grant')
        if name not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, 'tool outside trusted allowlist')
        call_no += 1
        request_id = payload.get('request_id', f'{run.run_id}:{call_no}')
        payload = {'request_id': request_id, **payload}
        result = engine.tool_executor.execute(run_id=run.run_id, phase=phase, phase_id=state.state_id,
            tool_name=name, input_payload=payload, trace_id=run.trace_id, idempotency_key=f'query:{request_id}',
            cancellation_token=ports.cancellation_token)
        # Code reads the complete digest-checked artifact, never a truncated model projection.
        raw = engine.tool_executor.artifact_store.read(result.artifact_ref)
        if 'sha256:' + hashlib.sha256(raw).hexdigest() != result.artifact_ref.content_digest:
            raise ContractError(ErrorCode.REPLAY_INCOMPLETE, 'observation artifact digest mismatch')
        value = json.loads(raw)['payload']
        if isinstance(value.get('scope'), dict):
            value['scope'] = ScopeContext(**value['scope'])
        if isinstance(value.get('span'), dict):
            value['span'] = GlobalTimeSpan(**value['span'])
        for candidate in value.get('candidates', ()):
            if isinstance(candidate.get('scope'), dict):
                candidate['scope'] = ScopeContext(**candidate['scope'])
        for child in value.get('results', ()):
            if isinstance(child.get('scope'), dict):
                child['scope'] = ScopeContext(**child['scope'])
        usable_partial = value.get('status') == 'partial' and result.attempt.error_code is ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE
        if result.attempt.status is not ExecutionStatus.SUCCEEDED and not usable_partial:
            gaps.extend(value.get('coverage', {}).get('gaps', ()))
            raise ContractError(result.attempt.error_code or ErrorCode.PROVIDER_UNAVAILABLE, 'tool failed')
        validation = validate_causal_observation(spec, value, context)
        if not validation.valid:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'tool observation failed phase validation')
        last_observation = result.model_observation.payload
        gaps.extend(value.get('coverage', {}).get('gaps', ()))
        transcript.append_decision(run.trace_id, dict(entry_kind='observation_ref', phase=state.current_phase,
            phase_id=state.state_id, tool_call_id=result.tool_call.tool_call_id, attempt_id=result.attempt.attempt_id,
            artifact_id=result.artifact_ref.artifact_id, content_digest=result.artifact_ref.content_digest,
            projection_version=result.model_observation.projection_version,
            payload={'tool_name': name, 'status': result.attempt.status.value},
            provenance=('query:external:v1',), coverage_gaps=tuple(value.get('coverage', {}).get('gaps', ())), created_at=engine.clock()))
        return value

    def verify(candidates, *, reserve_refinement=False):
        if config.verification_batches_enabled and not first_occurrence:
            return verify_batches(candidates, reserve_refinement=reserve_refinement)
        if first_occurrence:
            candidates = sorted(candidates, key=lambda candidate: (candidate.span.start_ms, -candidate.retrieval_score))
        for candidate in candidates:
            if first_occurrence and occurrences:
                break
            attempted_candidates[candidate.candidate_id] = candidate
            if reserve_refinement and not occurrences and budget.used >= budget.limit - min(2, budget.limit // 2):
                continue
            scheduled = budget.schedule(candidate.candidate_id)
            if candidate.candidate_id not in seen_candidates:
                records.put(run.run_id, 'overlay', candidate.candidate_id, {'candidate': candidate, 'scheduled': scheduled})
                seen_candidates.add(candidate.candidate_id)
            if not scheduled:
                if budget.used >= budget.limit:
                    gaps.append('verification_budget_exhausted')
                continue
            if candidate.scope != snapshot.scope or candidate.base_index_revision != snapshot.base_index_revision or candidate.index_generations != snapshot.index_generations:
                raise ContractError(ErrorCode.REVISION_MISMATCH, 'candidate scope mismatch')
            if ports.candidate_sink:
                ports.candidate_sink(candidate, context)
            propose('verify_video_candidate', (candidate.candidate_id,))
            try:
                value = external('verify_video_candidate', {'candidate_id': candidate.candidate_id})
            except ContractError as exc:
                if exc.code in (ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.OBSERVATION_INVALID,
                                ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                    gaps.append(exc.code.value)
                    continue
                raise
            record_verified(candidate, value)

    def record_verified(candidate, value):
        aggregate = value['verification_aggregate']
        if aggregate.get('candidate_id') != candidate.candidate_id:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'orphan verification result')
        fields = aggregate.get('event_fields', {})
        if (aggregate.get('event_status') != 'confirmed' or aggregate.get('conflicts') or
            not value['coverage']['complete'] or value['coverage'].get('gaps')):
            return
        if not isinstance(fields.get('action_type'), str) or not fields['action_type']:
            gaps.append('verification_fields_incomplete')
            return
        occurrence = authority.issue_confirmed_occurrence(occurrence_revision=1, canonical_event_id=None,
            span=candidate.span, action_type=fields['action_type'], subject_refs=tuple(fields.get('subject_refs', ())),
            object_refs=tuple(fields.get('object_refs', ())), member_observation_ids=(candidate.candidate_id,),
            supporting_evidence_ids=tuple(value['source_refs']), contradicting_evidence_ids=(),
            verification_aggregate_id=sha256_digest(aggregate), boundary_refinement_result_id=None,
            boundary_precision=BoundaryPrecision.COARSE, created_at=engine.clock())
        occurrences.append(occurrence)
        # Only independently verified event fields may enter a descriptive
        # answer. Retrieval captions and model proposals never write claims.
        description = fields.get('description', fields['action_type'])
        if isinstance(description, str) and description.strip():
            verified_descriptions[occurrence.verification_aggregate_id] = {
                'description': description, 'verification_aggregate_id': occurrence.verification_aggregate_id,
            }
        if kind is QuestionKind.TEMPORAL_LOCALIZATION:
            timestamp = fields.get('observation_time_ms')
            if type(timestamp) is int and candidate.span.start_ms == timestamp:
                verified_descriptions[occurrence.verification_aggregate_id] = {
                    'observation_time_ms': timestamp,
                    'description': fields.get('description', fields['action_type']),
                    'verification_aggregate_id': occurrence.verification_aggregate_id,
                    **({
                        'first_visible_ms': fields['first_visible_ms'],
                        'prior_frame_ms': fields['prior_frame_ms'],
                    } if type(fields.get('first_visible_ms')) is int and
                        type(fields.get('prior_frame_ms')) is int and
                        fields['prior_frame_ms'] < timestamp and
                        fields['first_visible_ms'] == timestamp else {}),
                }
        records.put(run.run_id, 'anchor', occurrence.occurrence_revision_id, occurrence)
    def verify_batches(candidates, *, reserve_refinement=False):
        candidates = tuple(candidates)
        # Keep deferred candidates available when refinement releases its reserve.
        for candidate in candidates:
            attempted_candidates[candidate.candidate_id] = candidate
        offset = 0
        while offset < len(candidates):
            scheduled = []
            wave_limit = min(8, budget.limit - budget.used)
            if reserve_refinement and not occurrences:
                wave_limit = max(0, wave_limit - min(2, budget.limit // 2))
            if not wave_limit:
                if budget.used >= budget.limit and any(
                        candidate.candidate_id not in budget.candidate_ids for candidate in candidates[offset:]):
                    gaps.append('verification_budget_exhausted')
                break
            while offset < len(candidates) and len(scheduled) < wave_limit:
                candidate = candidates[offset]
                offset += 1
                attempted_candidates[candidate.candidate_id] = candidate
                if (candidate.scope != snapshot.scope or candidate.base_index_revision != snapshot.base_index_revision
                        or candidate.index_generations != snapshot.index_generations):
                    raise ContractError(ErrorCode.REVISION_MISMATCH, 'candidate scope mismatch')
                accepted = budget.schedule(candidate.candidate_id)
                if candidate.candidate_id not in seen_candidates:
                    records.put(run.run_id, 'overlay', candidate.candidate_id,
                                {'candidate': candidate, 'scheduled': accepted})
                    seen_candidates.add(candidate.candidate_id)
                if accepted:
                    if ports.candidate_sink:
                        ports.candidate_sink(candidate, context)
                    scheduled.append(candidate)
            if not scheduled:
                continue
            guard_model_work()
            try:
                value = external('verify_video_candidates',
                                 {'candidate_ids': tuple(c.candidate_id for c in scheduled)})
            except ContractError as exc:
                if exc.code not in (ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.OBSERVATION_INVALID,
                                    ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                    raise
                gaps.append(exc.code.value)
                continue
            children = value.get('results', ())
            by_id = {row['verification_aggregate']['candidate_id']: row for row in children}
            if set(by_id) != {c.candidate_id for c in scheduled} or len(by_id) != len(children):
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'batch result identities changed')
            for candidate in scheduled:
                row = by_id[candidate.candidate_id]
                gaps.extend(row.get('coverage', {}).get('gaps', ()))
                if row.get('status') == 'succeeded':
                    record_verified(candidate, row)
                elif row.get('technical_error'):
                    gaps.append(row['technical_error']['error_code'])

    def fallback():
        nonlocal state
        if not budget.use_fallback():
            return ()
        decision = controller.apply_query_only_fallback(state)
        if not decision.allowed:
            raise ContractError(decision.error_code, decision.reason)
        state = decision.next_state
        engine._last_state = state
        trace('query_only_fallback', {'verification_used': budget.used})
        if not config.embedding_enabled or ports.embedding_facade is None:
            gaps.append('query_only_fallback_unavailable')
            return ()
        request_id = f'{run.run_id}:fallback'
        try:
            external('search_video_embeddings', {'request_id': request_id}, physical_phase=CausalPhase.EMBEDDING_DECISION)
        except ContractError as exc:
            if ports.refine_candidates is None or exc.code not in (
                    ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.OBSERVATION_INVALID,
                    ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                raise
            gaps.append(exc.code.value)
            return ()
        result = ports.embedding_facade.result_for(request_id)
        records.put(run.run_id, 'embedding', request_id, result)
        return result.candidates

    seen_candidates = set()
    try:
        if run.status is ExecutionStatus.PENDING:
            engine.repository.start_run(run.run_id)
        trace('intent_ready', {'question_kind': kind.value, 'config_digest': config.digest(), 'snapshot_digest': snapshot.digest()})
        if not config.phase3c_ready or (config.embedding_enabled and not config.phase3d_ready):
            raise ContractError(ErrorCode.INDEX_NOT_READY, 'required evidence/index generation is not ready')
        advance('localization_planning')
        retrieval_first_used = config.retrieval_first_enabled and config.embedding_enabled and ports.embedding_facade is not None
        initial_candidates = ()
        if retrieval_first_used:
            advance('retrieval_first')
            request_id = f'{run.run_id}:initial-retrieval'
            try:
                external('search_video_embeddings', {'request_id': request_id})
                initial = ports.embedding_facade.result_for(request_id)
                records.put(run.run_id, 'embedding', request_id, initial)
                initial_candidates = initial.candidates
                if ports.plan_candidates is not None:
                    planned = ports.plan_candidates(initial_candidates, context)
                    initial_candidates = planned.candidates
                    gaps.extend(planned.gaps)
                    records.put(run.run_id, 'ranking', 'initial-retrieval', planned)
            except ContractError as exc:
                if exc.code not in (ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.OBSERVATION_INVALID,
                                    ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                    raise
                gaps.append(exc.code.value)
            if initial_candidates:
                advance('anchor_confirm')
                # A weak retrieval must leave room for newly localized evidence,
                # including general queries that have no refinement hook.
                verify(initial_candidates, reserve_refinement=True)
            if not occurrences:
                advance('localization_fallback')
        else:
            advance('anchor_localize')
        if not occurrences:
            candidates = cached_candidates(ports.cached_anchors, context, run.trace_id)
            if not candidates.candidates:
                propose('locate_video_candidates')
                try:
                    value = external('locate_video_candidates', {'locator_roles': plan_locator_roles(snapshot, context.allowed_locator_roles)})
                except ContractError as exc:
                    if exc.code not in (ErrorCode.LOCALIZATION_UNAVAILABLE, ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                        raise
                    gaps.append('localization_unavailable')
                    value = {'localization_observations': (), 'coverage': {'gaps': tuple(gaps)}}
                candidates = rank_localization(value, context)
            else:
                trace('fresh_cached_anchor', {'requires_verification': True})
            advance('anchor_rank')
            records.put(run.run_id, 'ranking', state.state_id, candidates)
            trace('anchor_rank', {'qualified_count': candidates.qualified_count, 'gap_ranges': candidates.gaps})
            selected = candidates.candidates
            if ports.plan_candidates is not None:
                planned = ports.plan_candidates(selected, context)
                selected = planned.candidates
                gaps.extend(planned.gaps)
            if not selected:
                selected = () if retrieval_first_used else fallback()
                if retrieval_first_used:
                    # Empty localization still needs the legal rank -> decision -> confirm path.
                    advance('embedding_decision')
            else:
                advance('embedding_decision')
                proposal = {'requested_policy': 'skip_embedding'} if retrieval_first_used else propose('embedding_decision')
                decision = decide_embedding(snapshot, candidates, proposal.get('requested_policy'), enabled=config.embedding_enabled,
                    available=ports.embedding_facade is not None, forced=config.force_embedding)
                records.put(run.run_id, 'embedding', state.state_id, decision)
                if decision.effective_policy.value in ('use_embedding', 'embedding_required'):
                    ports.embedding_facade.register_seeds(candidates.seeds, context)
                    advance('expand_similar_occurrences')
                    request_id = f'{run.run_id}:expand'
                    try:
                        external('expand_similar_occurrences', {'request_id': request_id, 'retrieval_seed_ids': decision.retrieval_seed_ids})
                        expansion = ports.embedding_facade.result_for(request_id)
                        records.put(run.run_id, 'embedding', request_id, expansion)
                        selected = merge_candidates(selected, expansion.candidates)
                    except ContractError as exc:
                        gaps.append(exc.code.value)
            advance('anchor_confirm')
            # Retrieval already held capacity for this newly localized evidence.
            # Do not reserve it again and let the deferred retrieval tail win.
            verify(selected, reserve_refinement=ports.refine_candidates is not None and not retrieval_first_used)
            if not occurrences and not budget.fallback_used and not retrieval_first_used:
                selected = fallback()
                advance('anchor_confirm')
                verify(selected, reserve_refinement=ports.refine_candidates is not None)
        if not occurrences and ports.refine_candidates is not None:
            if ports.progress is not None:
                ports.progress('refining_evidence')
            try:
                refined = ports.refine_candidates(tuple(attempted_candidates.values()), context)
            except ContractError as exc:
                if exc.code not in (ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.OBSERVATION_INVALID,
                                    ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
                    raise
                refined = QualifiedCandidateSet((), (), 0, (exc.code.value,))
            if not isinstance(refined, QualifiedCandidateSet):
                raise ContractError(ErrorCode.CONTRACT_INVALID, 'refinement must return ranked source candidates')
            gaps.extend(refined.gaps)
            records.put(run.run_id, 'ranking', 'query-refinement', refined)
            trace('query_evidence_refinement', {'candidate_count': len(refined.candidates)})
            verify(refined.candidates)
            if not occurrences:
                verify(tuple(attempted_candidates.values()))
        elif not occurrences and retrieval_first_used:
            # Empty localization must not strand the reserved original tail.
            # VerificationBudget prevents a second charge/call for used IDs.
            verify(tuple(attempted_candidates.values()))
        if not occurrences:
            if 'provider_unavailable' in gaps:
                raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'verification service could not complete')
            if 'deadline_exceeded' in gaps:
                raise ContractError(ErrorCode.DEADLINE_EXCEEDED, 'verification deadline exceeded')
            if 'observation_invalid' in gaps:
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'verification responses were invalid')
            if 'contract_invalid' in gaps:
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'localization responses were invalid')
            if 'timeout' in gaps:
                raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'localization service timed out')
            raise ContractError(ErrorCode.CANDIDATE_UNVERIFIED, 'no candidate was confirmed')
        gaps[:] = [gap for gap in gaps if gap != 'occurrence_verification_pending']
        first_row = verified_descriptions.get(occurrences[0].verification_aggregate_id, {}) if occurrences else {}
        if first_occurrence and 'first_visible_ms' not in first_row:
            gaps.append('first_occurrence_unverified')
        if config.selected_anchor_candidate_id is not None:
            occurrences[:] = [item for item in occurrences if config.selected_anchor_candidate_id in item.member_observation_ids]
            if not occurrences:
                gaps.append('selected_anchor_unconfirmed')
                raise ContractError(ErrorCode.CANDIDATE_UNVERIFIED, 'trusted selection was not confirmed')
        if not descriptive and len(occurrences) > 1:
            gaps.append('anchor_ambiguous')
            raise ContractError(ErrorCode.CANDIDATE_UNVERIFIED, 'multiple confirmed anchors require disambiguation')
        advance('selected_anchor')
        if config.boundary_refinement_enabled:
            advance('boundary_refine')
            refined = []
            try:
                for occurrence in occurrences:
                    propose('refine_span_boundary')
                    value = external('refine_span_boundary', {'candidate_id': occurrence.member_observation_ids[0]})
                    refined.append(refine_boundary(occurrence, value, authority, engine.clock()))
                occurrences[:] = refined
            except ContractError as exc:
                if exc.code in (ErrorCode.CANCELLED, ErrorCode.BUDGET_EXHAUSTED, ErrorCode.DEADLINE_EXCEEDED):
                    raise
                gaps.append('boundary_refinement_failed')
        anchor = occurrences[0]
        advance('temporal_expand')
        if not descriptive:
            if ports.evidence_facade is None:
                raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'directional evidence facade is required')
            plan = build_temporal_plan(kind, anchor, snapshot.search_span, config.temporal_window_ms)
            for step in plan.steps:
                if step.span is not None and step.direction == 'before' and step.span.start_ms > snapshot.search_span.start_ms:
                    gaps.append(f'before:{snapshot.search_span.start_ms}-{step.span.start_ms}:not_searched')
                if step.span is not None and step.direction == 'after' and step.span.end_ms < snapshot.search_span.end_ms:
                    gaps.append(f'after:{step.span.end_ms}-{snapshot.search_span.end_ms}:not_searched')
            ports.evidence_facade.bind_plan(plan, anchor, context)
            for index, step in enumerate(plan.steps):
                request_id = f'{run.run_id}:direction:{index}'
                ports.evidence_facade.bind_step(request_id, anchor.occurrence_id, step, context)
                propose('search_temporal_evidence')
                value = external('search_temporal_evidence', {'request_id': request_id, 'anchor_occurrence_id': anchor.occurrence_id})
                records.put(run.run_id, 'temporal', request_id, {'step': step, 'coverage': value['coverage'], 'stop_reason': 'bounded_interval_complete' if value['coverage']['complete'] else 'coverage_gap'})
        advance('evidence_assemble')
        if not descriptive:
            value = external('retrieve_causal_evidence', {'target_occurrence_id': anchor.occurrence_id})
            packet = CausalEvidencePacket(anchor.occurrence_id, snapshot.query_snapshot_id, snapshot.scope,
                ExecutionStatus(value['status']), tuple(value['before']), tuple(value['target']), tuple(value['after']),
                value['coverage']['complete'], tuple(value['coverage']['gaps']), tuple(value['source_refs']), tuple(value['provenance']))
            records.put(run.run_id, 'packet', anchor.occurrence_id, packet_audit(packet, anchor, plan, gaps))
        audit = check_sufficiency(kind, tuple(occurrences), packet, authority,
            gaps=tuple(dict.fromkeys(gaps)), verified_descriptions=verified_descriptions)
        records.put(run.run_id, 'sufficiency', state.state_id, audit)
        transition, receipt = controller.record_sufficiency(state, passed=audit.passed, reason_code=audit.reason,
            evidence_refs=audit.evidence_refs, claim_audit_digest=audit.digest(), final_gate_digest=audit.digest(), decided_at=engine.clock())
        state = transition.next_state
        trace('sufficiency_decision', {'passed': audit.passed, 'reason': audit.reason})
        if (not audit.passed and config.media_enrichment_enabled and kind is not QuestionKind.HIDDEN_INTENT and
            packet is not None and ports.evidence_facade is not None):
            direction = 'before' if kind is QuestionKind.CAUSE else 'after' if kind is QuestionKind.RESULT else 'target'
            planned = next((step.span for step in plan.steps if step.direction == direction), None)
            if planned is not None:
                span = GlobalTimeSpan(planned.start_ms, min(planned.end_ms, planned.start_ms + config.max_media_span_ms))
                for stage in ('context', 'analyze'):
                    advance(f'media_{stage}')
                    request_id = f'{run.run_id}:media:{stage}'
                    ports.evidence_facade.bind_media(request_id, stage, span, anchor, context,
                        question_kind=kind, max_span_ms=config.max_media_span_ms)
                    propose(f'media_{stage}')
                    value = external('retrieve_causal_evidence', {'request_id': request_id,
                        'target_occurrence_id': anchor.occurrence_id}, physical_phase=CausalPhase.EVIDENCE_ASSEMBLE)
                packet = CausalEvidencePacket(anchor.occurrence_id, snapshot.query_snapshot_id, snapshot.scope,
                    ExecutionStatus(value['status']), tuple(value['before']), tuple(value['target']), tuple(value['after']),
                    value['coverage']['complete'], tuple(value['coverage']['gaps']), tuple(value['source_refs']), tuple(value['provenance']))
                records.put(run.run_id, 'packet', f'{anchor.occurrence_id}:media', packet_audit(packet, anchor, plan, gaps))
                audit = check_sufficiency(kind, tuple(occurrences), packet, authority, gaps=tuple(dict.fromkeys(gaps)))
                records.put(run.run_id, 'sufficiency', state.state_id, audit)
                transition, receipt = controller.record_sufficiency(state, passed=audit.passed, reason_code=audit.reason,
                    evidence_refs=audit.evidence_refs, claim_audit_digest=audit.digest(), final_gate_digest=audit.digest(), decided_at=engine.clock())
                state = transition.next_state
                trace('sufficiency_decision_once', {'passed': audit.passed, 'reason': audit.reason})
        if not before_final_answer(audit, tuple(occurrences), authority):
            gaps.extend(audit.gaps)
            raise ContractError(ErrorCode.SUFFICIENCY_FAILED, audit.reason)
        transition = controller.compose_answer(state, receipt)
        if not transition.allowed:
            raise ContractError(transition.error_code, transition.reason)
        state = transition.next_state
        generated = generate_answer()
        answer = render_answer(controller, state, receipt, audit, tuple(occurrences), kind,
            answer_text=generated['answer_text'] if generated is not None else None,
            cited_evidence_refs=generated['evidence_refs'] if generated is not None else None,
            context_claims=verified_packet_claims(packet, occurrences, authority),
            verified_descriptions=verified_descriptions)
    except ContractError as exc:
        gaps.append(exc.code.value)
        answer_text = None
        if exc.code in (ErrorCode.CANDIDATE_UNVERIFIED, ErrorCode.SUFFICIENCY_FAILED,
                        ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE):
            try:
                generated = generate_answer(reason=exc.code.value)
                answer_text = generated['answer_text'] if generated is not None else None
            except ContractError as generation_error:
                exc = generation_error
                gaps.append(exc.code.value)
        terminal_status = {
            ErrorCode.CANCELLED: ExecutionStatus.CANCELLED,
            ErrorCode.DEADLINE_EXCEEDED: ExecutionStatus.DEADLINE_EXCEEDED,
            ErrorCode.BUDGET_EXHAUSTED: ExecutionStatus.BUDGET_EXHAUSTED,
            ErrorCode.PROVIDER_UNAVAILABLE: ExecutionStatus.PROVIDER_UNAVAILABLE,
        }.get(exc.code, ExecutionStatus.FAILED_TERMINAL)
        answer = controller.unresolved(state, reason=exc.code.value, gaps=tuple(dict.fromkeys(gaps)),
                                       now=engine.clock(), answer_text=answer_text)
    engine._last_state = controller._states[answer.transition_state_id]
    state = engine._last_state
    records.put(run.run_id, 'answer', answer.answer_envelope_id, answer)
    # The supervisor already replays answer_envelope from transcript metadata.
    public_answer = json.loads(canonical_json(answer))
    # Runtime replay interprets evidence_refs as artifact IDs. Preserve source
    # evidence IDs under a distinct name and explicitly bind the actual artifacts.
    def replay_projection(value):
        if isinstance(value, dict):
            return {('source_evidence_ids' if key == 'evidence_refs' else key): replay_projection(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replay_projection(item) for item in value]
        return value
    public_answer = replay_projection(public_answer)
    public_answer['artifact_ids'] = tuple(row['artifact_id'] for row in engine.repository.list_observation_artifact_refs(run_id=run.run_id))
    trace('answer', {'answer_envelope': public_answer}, 'answer')
    engine.repository.finish_run(run.run_id,
        terminal_status,
        output_digest=sha256_digest(answer), budget_after=engine.tool_executor._remaining_budget(engine.repository.get_run(run.run_id)),
        reason_code=answer.sufficiency_receipt.reason_code if answer.answer_status.value == 'unresolved' else None)
    engine._query_answer = answer
    return answer


def _request_from_snapshot(snapshot):
    values = {name: getattr(snapshot, name) for name in QueryRequest.__dataclass_fields__}
    return QueryRequest(**values)
