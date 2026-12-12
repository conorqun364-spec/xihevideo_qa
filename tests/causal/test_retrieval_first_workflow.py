from dataclasses import replace

import pytest

from tests.causal.test_react_workflow import execute, setup
from tests.causal.test_production_registry import NOW, assemble, healthy_context
from tests.retrieval.test_query_seed_expansion import embedding
from tests.runtime.test_agent_definition import make_definition
from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet
from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade


@pytest.mark.parametrize('retrieval_fails', [False, True])
def test_empty_localization_after_initial_retrieval_reaches_refinement(retrieval_fails):
    fixture = setup(text='When did the vehicle stop?', count=0)
    facade, port = embedding(fixture)
    if retrieval_fails:
        def search_query(*args):
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'offline')
        port.search_query = search_query
    else:
        port.search_query = lambda *args: ()
    refined = []
    def refine(candidates, context):
        refined.append(candidates)
        return QualifiedCandidateSet((), (), 0, ())
    answer = execute(fixture, retrieval_first_enabled=True, embedding_enabled=True,
        port_overrides={'embedding_facade': facade, 'refine_candidates': refine})
    assert len(refined) == 1
    assert answer.answer_status.value == 'unresolved'
    assert 'invalid_phase_transition' not in answer.gaps
    assert fixture.invoker.calls == ['search_video_embeddings', 'locate_video_candidates']


def test_disabled_embedding_blocks_retrieval_first_even_with_bound_facade():
    fixture = setup(text='When did the vehicle stop?')
    facade, port = embedding(fixture)
    answer = execute(fixture, retrieval_first_enabled=True, embedding_enabled=False,
        port_overrides={'embedding_facade': facade})
    assert answer.occurrences
    assert fixture.invoker.calls[0] == 'locate_video_candidates'
    assert 'search_video_embeddings' not in fixture.invoker.calls
    assert port.query_calls == 0


@pytest.mark.parametrize('batch_size', [5, 9, 999])
def test_frozen_query_config_rejects_oversized_provider_batch(batch_size):
    with pytest.raises(ContractError):
        QueryConfig(verification_batch_size=batch_size)


def batch_fixture(monkeypatch, *, count, confirmed_id, text='When did the vehicle stop?'):
    # Extend this legacy fixture's explicit runtime grant, leaving production ACL checks active.
    def grant_batch(module, **values):
        if 'tools' in values:
            values['tools'] = (*values['tools'], 'verify_video_candidates')
        return make_definition(module, **values)
    monkeypatch.setattr('tests.causal.test_react_workflow.make_definition', grant_batch)
    fixture = setup(text=text, count=0)
    fixture.context = replace(fixture.context,
        allowed_tool_names=fixture.context.allowed_tool_names | {'verify_video_candidates'},
        provider_versions={**fixture.context.provider_versions, 'verify_video_candidates': 'verify_video_candidates-v1'})
    facade, port = embedding(fixture)
    original = port.search_query
    def search_query(snapshot, policy):
        source = original(snapshot, policy)[0]
        return tuple(replace(source, candidate_id=f'candidate-{index + 1}',
            span=GlobalTimeSpan(index * 2000 + 100, index * 2000 + 1100), rank=index + 1)
            for index in range(count))
    port.search_query = search_query
    facade._policy = replace(facade.policy, branch_candidate_cap=16, verification_candidate_cap=8)
    batches = []
    def verify_many(request, context):
        batches.append(request.candidate_ids)
        return {key: dict(status='succeeded', event_status='confirmed' if key == confirmed_id else 'excluded',
            event_fields={'action_type': 'vehicle_stop', 'subject_refs': ('vehicle-1',)}, conflicts=(),
            evidence_refs=(f'evidence:{key}',), coverage_complete=True, provenance=('test:verification',))
            for key in request.candidate_ids}
    verification = VerificationFacade(verification_providers=(fixture.invoker.verify,),
        boundary_provider=fixture.invoker.boundary, batch_provider=verify_many)
    composition = CausalToolComposition.create(localization_facade=fixture.invoker.localization,
        embedding_facade=facade, verification_facade=verification)
    pool = assemble(healthy_context(allowed_tool_names=fixture.context.allowed_tool_names), composition=composition)
    fixture.engine.tool_executor.facade_invoker = CausalFacadeExecutor(pool=pool,
        trusted_context=fixture.context, clock=lambda: NOW)
    return fixture, facade, batches


def test_reserved_candidates_remain_available_after_empty_refinement(monkeypatch):
    fixture, facade, batches = batch_fixture(monkeypatch, count=8, confirmed_id='candidate-7')
    refined_candidates = []
    def refine(candidates, context):
        refined_candidates.extend(candidate.candidate_id for candidate in candidates)
        return QualifiedCandidateSet((), (), 0, ())
    answer = execute(fixture, retrieval_first_enabled=True, verification_batches_enabled=True,
        embedding_enabled=True, port_overrides={'embedding_facade': facade, 'refine_candidates': refine})
    assert refined_candidates == [f'candidate-{index}' for index in range(1, 9)]
    assert batches == [tuple(f'candidate-{index}' for index in range(1, 7)), ('candidate-7', 'candidate-8')]
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].member_observation_ids == ('candidate-7',)


def test_batch_cap_records_unverified_tail_as_coverage_gap(monkeypatch):
    fixture, facade, batches = batch_fixture(monkeypatch, count=9, confirmed_id='candidate-1')
    answer = execute(fixture, retrieval_first_enabled=True, verification_batches_enabled=True,
        embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert answer.occurrences
    # Confirmation releases the reserve so overview coverage still reaches the cap.
    assert [key for batch in batches for key in batch] == [f'candidate-{index}' for index in range(1, 9)]
    assert 'verification_budget_exhausted' in answer.gaps


def test_general_query_reserves_capacity_for_new_localization_candidate(monkeypatch):
    localized_id = 'locator-source-' + sha256_digest(
        ('fixture:action', 'action', 'action-10000')).split(':', 1)[1]
    fixture, facade, batches = batch_fixture(monkeypatch, count=8, confirmed_id=localized_id,
                                            text='Describe the vehicle activity.')
    fixture.invoker.count = 1
    answer = execute(fixture, retrieval_first_enabled=True, verification_batches_enabled=True,
        embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert batches[0] == tuple(f'candidate-{index}' for index in range(1, 7))
    assert batches[1] == (localized_id,)
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].member_observation_ids == (localized_id,)
    ids = [key for batch in batches for key in batch]
    assert len(ids) == len(set(ids)) <= 8


def test_general_query_releases_reserve_after_empty_localization_without_refinement(monkeypatch):
    fixture, facade, batches = batch_fixture(monkeypatch, count=8, confirmed_id='candidate-7',
                                            text='Describe the vehicle activity.')
    answer = execute(fixture, retrieval_first_enabled=True, verification_batches_enabled=True,
        embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert batches == [tuple(f'candidate-{index}' for index in range(1, 7)), ('candidate-7', 'candidate-8')]
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].member_observation_ids == ('candidate-7',)


def test_localization_can_use_initial_reserve_when_refinement_hook_exists(monkeypatch):
    localized_id = 'locator-source-' + sha256_digest(
        ('fixture:action', 'action', 'action-10000')).split(':', 1)[1]
    fixture, facade, batches = batch_fixture(monkeypatch, count=8, confirmed_id=localized_id)
    fixture.invoker.count = 1
    refinements = []
    def refine(candidates, context):
        refinements.append(tuple(candidate.candidate_id for candidate in candidates))
        return QualifiedCandidateSet((), (), 0, ())
    answer = execute(fixture, retrieval_first_enabled=True, verification_batches_enabled=True,
        embedding_enabled=True, port_overrides={'embedding_facade': facade, 'refine_candidates': refine})
    assert batches == [tuple(f'candidate-{index}' for index in range(1, 7)), (localized_id,)]
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].member_observation_ids == (localized_id,)
    assert not refinements
