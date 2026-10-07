from dataclasses import replace

import pytest

from tests.causal.test_react_workflow import setup, execute
from xihevideo_causal_qa.runtime.errors import ContractError


def evidence_provider(change):
    def provider(step, request, context):
        row = {'evidence_ref': 'evidence:stop', 'start_ms': step.span.start_ms, 'end_ms': step.span.end_ms,
            'relation': 'mechanism', 'description': 'The visible brake engages.', 'causal_level': 'observed_mechanism',
            'subject_refs': ('vehicle-1',)}
        return dict(status='succeeded', rows=(change(row, step),), coverage_complete=True, gaps=(),
            evidence_refs=('evidence:stop',), provenance=('fixture:direction',))
    return provider


@pytest.mark.parametrize('change', [
    lambda row, step: dict(row, start_ms=50000, end_ms=51000),
    lambda row, step: dict(row, evidence_ref='invented-source'),
    lambda row, step: dict(row, subject_refs=('different-person',)),
    lambda row, step: dict(row, relation='outcome') if step.direction == 'before' else row,
    lambda row, step: dict(row, conflicts=('subject',)),
])
def test_causal_claim_requires_matching_source_subject_direction_and_relation(change):
    f = setup()
    answer = execute(f, evidence_overrides={'directional_provider': evidence_provider(change)})
    assert answer.answer_status.value == 'unresolved'
    assert answer.occurrences == ()


def test_gap_cannot_be_discarded_after_media_or_successful_later_direction():
    f = setup(gaps=True)
    answer = execute(f)
    assert 'not_indexed' in answer.gaps
    assert answer.answer_status.value != 'answered'


def test_final_model_action_after_verification_cannot_skip_evidence():
    f = setup()
    def model(observation):
        action = observation['allowed_actions'][0]
        return {'action': 'final_answer' if action == 'search_temporal_evidence' else action}
    answer = execute(f, port_overrides={'model': model})
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls == ['locate_video_candidates', 'verify_video_candidate']


def test_query_store_rejects_changed_flags_and_corrupted_records():
    f = setup()
    answer = execute(f)
    from xihevideo_causal_qa.storage.query_repository import QueryRepository
    from xihevideo_causal_qa.query.query_snapshot import QueryConfig
    records = QueryRepository(f.repo.connection)
    with pytest.raises(ContractError):
        records.freeze(f.context.snapshot, QueryConfig())
    assert records.get(f.run.run_id, 'answer', answer.answer_envelope_id)['answer_status'] == answer.answer_status.value
    f.repo.connection.execute("UPDATE causal_query_records SET payload_json='{}' WHERE record_kind='answer'")
    with pytest.raises(ContractError):
        records.get(f.run.run_id, 'answer', answer.answer_envelope_id)


def test_expansion_contract_error_never_allows_later_model_expansion():
    f = setup()
    def model(observation):
        action = observation['allowed_actions'][0]
        return {'action': 'expand_similar_occurrences' if action == 'verify_video_candidate' else action}
    answer = execute(f, port_overrides={'model': model})
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls == ['locate_video_candidates']


def test_media_provider_cannot_return_evidence_outside_bounded_clip():
    f = setup()
    provider = evidence_provider(lambda row, step: {key: value for key, value in row.items() if key != 'causal_level'})
    def media(stage, span, request, context):
        return dict(status='succeeded', before=({'evidence_ref': 'evidence:stop', 'start_ms': 50000, 'end_ms': 51000},),
            target=(), after=(), coverage_complete=True, gaps=(), evidence_refs=('evidence:stop',), provenance=('fixture:media',))
    answer = execute(f, media_enrichment_enabled=True, evidence_overrides={'directional_provider': provider, 'media_provider': media})
    assert answer.answer_status.value == 'unresolved'


def test_runtime_budget_exhaustion_finishes_honestly():
    f = setup()
    answer = execute(f, port_overrides={'model': lambda obs: {'action': obs['allowed_actions'][0]}}, max_model_turns=1)
    assert answer.answer_status.value == 'unresolved'
    assert f.repo.get_run(f.run.run_id).status.value == 'budget_exhausted'


def test_invalid_structured_embedding_policy_finishes_unresolved():
    f = setup()
    def model(obs):
        action = obs['allowed_actions'][0]
        return {'action': action, **({'requested_policy': 'force_all_video_scan'} if action == 'embedding_decision' else {})}
    answer = execute(f, port_overrides={'model': model})
    assert answer.answer_status.value == 'unresolved'
    assert f.repo.get_run(f.run.run_id).is_terminal


def test_final_trace_phase_matches_unresolved_envelope():
    f = setup(failure='verify_video_candidate')
    answer = execute(f)
    assert answer.answer_status.value == 'unresolved'
    entries = f.repo.list_transcript_entries(run_id=f.run.run_id)
    assert entries[-1].phase.value == 'unresolved'


def test_root_issued_answer_cannot_claim_full_coverage_with_gaps():
    from tests.causal.test_answer_authority import _advance_to_answer_compose, _issue_occurrence
    from xihevideo_causal_qa.query.causal.contracts import CausalTransitionController
    f = setup()
    snapshot = f.context.snapshot
    authority = f.context.authority_root.create_occurrence_verification_authority(snapshot,
        trace_id='trace-1', authority_id='answer-authority', provenance=('fixture',))
    controller = CausalTransitionController(snapshot, controller_id='controller', trace_id='trace-1',
        occurrence_authority=authority, provenance=('fixture',))
    state, receipt = _advance_to_answer_compose(controller)
    with pytest.raises(ContractError):
        controller.issue_answer_envelope(state, receipt, answer_status='answered', occurrences=(_issue_occurrence(authority),),
            gaps=('not_indexed',), provenance=('fixture',))


def test_completed_coverage_and_refined_boundary_allow_answered():
    f = setup()
    answer = execute(f, boundary_refinement_enabled=True, temporal_window_ms=60000)
    assert answer.answer_status.value == 'answered'
    assert not answer.gaps


def test_coarse_boundary_does_not_render_millisecond_precision():
    f = setup(text='When did the vehicle stop?')
    original = f.invoker.locate
    def locate(request, context):
        return [dict(row, start_ms=10123, end_ms=10987) for row in original(request, context)]
    from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
    from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
    f.invoker.localization = LocalizationFacade((ActionLocalizationAdapter('fixture:action', locate),))
    answer = execute(f)
    assert '10.123' not in answer.answer_text
    assert '10.987' not in answer.answer_text
    assert 'Approximately' in answer.answer_text


@pytest.mark.parametrize('query,order', [
    ('What was the purpose of stopping?', ['target', 'after', 'before']),
    ('What happened as a result?', ['after', 'target', 'before']),
    ('Who stopped the vehicle?', ['target', 'after', 'before']),
    ('What if it had not stopped?', ['target', 'before', 'after']),
    ('What was his hidden intention?', ['target', 'before', 'after']),
])
def test_question_kind_orders_are_enforced_in_actual_runtime(query, order):
    f = setup(text=query)
    execute(f)
    assert f.directions == order


def test_causal_packet_audit_preserves_edges_mechanisms_alternatives_and_missing():
    f = setup()
    execute(f)
    from xihevideo_causal_qa.storage.query_repository import QueryRepository
    packets = QueryRepository(f.repo.connection).list_records(f.run.run_id, 'packet')
    assert {'target_occurrence', 'candidate_causes', 'temporal_edges', 'mechanism_evidence',
            'audio_visual_alignment', 'alternatives', 'missing_evidence'}.issubset(packets[0])


@pytest.mark.parametrize('field,value', [
    ('evidence_ref', 'evidence:stop'),  # Verified anchor ref is not packet lineage.
    ('source_checksum', 'sha256:other-video'),
    ('timeline_version', 'other-timeline'),
    ('scope', {'tenant_id': 'other-tenant'}),
    ('start_ms', 20000),
])
def test_claim_audit_rejects_packet_row_lineage_or_scope_mismatch(field, value):
    from tests.causal.test_react_workflow import cached_anchor
    from xihevideo_causal_qa.query.causal.answer_renderer import check_sufficiency
    from xihevideo_causal_qa.tools.causal.contracts import CausalEvidencePacket
    f = setup()
    anchor = cached_anchor(f)
    authority = next(authority for authority in f.context.authority_root._authorities['occurrence_verification'].values()
                     if authority.is_issued_occurrence(anchor))
    row = dict(evidence_ref='evidence:before', start_ms=0, end_ms=10000,
               relation='mechanism', description='The brake engages.',
               causal_level='observed_mechanism', subject_refs=('vehicle-1',))
    row[field] = value
    packet = CausalEvidencePacket(anchor.occurrence_id, f.context.snapshot.query_snapshot_id, f.context.scope,
        'succeeded', (row,), ({'evidence_ref': 'evidence:target', 'start_ms': 10000, 'end_ms': 11000},),
        ({'evidence_ref': 'evidence:after', 'start_ms': 11000, 'end_ms': 21000},), True, (),
        ('evidence:before', 'evidence:target', 'evidence:after'), ('fixture:packet',))
    audit = check_sufficiency('cause', (anchor,), packet, authority)
    assert not audit.passed
    assert audit.claims == ()
