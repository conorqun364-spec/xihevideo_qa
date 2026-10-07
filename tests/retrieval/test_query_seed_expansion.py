from dataclasses import replace

import pytest

from tests.causal.test_react_workflow import setup, execute
from tests.retrieval.test_query_seed_contract import RecordingPort, make_query_contract, make_policy
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService
from xihevideo_causal_qa.tools.causal.embedding_facade import EmbeddingFacade
from xihevideo_causal_qa.tools.causal.contracts import ExpansionRequest
from xihevideo_causal_qa.query.causal.embedding_decision import decide_embedding
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet


def embedding(f, *, fail_seed=False):
    class Port(RecordingPort):
        def search_query(self, snapshot, policy):
            self.original_text = snapshot.original_user_query_text
            return super().search_query(snapshot, policy)
        def search_seed(self, snapshot, seed, policy):
            hits = super().search_seed(snapshot, seed, policy)
            return tuple(replace(hit, index_generation=snapshot.index_generations[0]) for hit in hits)
    port = Port(fail_seed=fail_seed)
    snapshot = f.context.snapshot
    authority, contract = make_query_contract(snapshot)
    service = EmbeddingRetrievalService(port, query_contracts=(contract,), manifest_authority=authority,
        seed_authority=f.context.localization_seed_authority)
    facade = EmbeddingFacade(service, make_policy())
    f.invoker.embedding = facade
    original = f.invoker.locate
    def locate(request, context):
        return [dict(row, channel='frame_visual', model_id='clip', similarity_contract_id='clip-v1') for row in original(request, context)]
    from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
    from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
    f.invoker.localization = LocalizationFacade((ActionLocalizationAdapter('fixture:action', locate),))
    return facade, port


def test_unified_query_expands_original_query_and_seed_then_verifies_every_fact():
    f = setup(text='When did the vehicle stop?')
    facade, port = embedding(f)
    answer = execute(f, embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert f.invoker.calls[:3] == ['locate_video_candidates', 'expand_similar_occurrences', 'verify_video_candidate']
    assert port.query_calls == port.seed_calls == 1
    assert port.original_text == f.context.snapshot.original_user_query_text
    assert len(answer.occurrences) == 3
    assert f.invoker.calls.count('verify_video_candidate') == 3
    result = facade.result_for(f'{f.run.run_id}:expand')
    assert all(item.branch_dynamic_thresholds for item in result.candidates)
    assert all(item.seed_rank_vote <= make_policy().seed_total_weight_cap for item in result.candidates)


def test_no_localization_candidates_never_calls_expansion_and_uses_fallback_once():
    f = setup(text='When did the vehicle stop?', count=0)
    facade, port = embedding(f)
    answer = execute(f, embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert answer.occurrences
    assert 'expand_similar_occurrences' not in f.invoker.calls
    assert f.invoker.calls.count('search_video_embeddings') == 1
    assert port.seed_calls == 0


def test_all_verification_failures_share_the_same_fallback_budget():
    f = setup(text='When did the vehicle stop?', rejected=tuple(range(1, 10)))
    facade, port = embedding(f)
    answer = execute(f, embedding_enabled=True, verification_limit=2, port_overrides={'embedding_facade': facade})
    assert answer.answer_status.value == 'unresolved'
    assert f.invoker.calls.count('search_video_embeddings') == 1
    assert f.invoker.calls.count('verify_video_candidate') == 2


def test_seed_timeout_retains_query_branch_and_honest_gaps():
    f = setup(text='When did the vehicle stop?')
    facade, port = embedding(f, fail_seed=True)
    answer = execute(f, embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert len(answer.occurrences) == 2
    assert any('seed_branch' in gap for gap in answer.gaps)
    assert answer.answer_status.value == 'answered_with_limitations'


@pytest.mark.parametrize('enabled,forced,proposal,expected', [
    (True, False, 'skip_embedding', 'skip_embedding'),
    (True, False, 'use_embedding', 'use_embedding'),
    (True, True, 'skip_embedding', 'embedding_required'),
    (False, True, 'use_embedding', 'unavailable'),
])
def test_embedding_code_owns_four_effective_policies(enabled, forced, proposal, expected):
    from types import SimpleNamespace
    f = setup()
    candidates = QualifiedCandidateSet((), (SimpleNamespace(retrieval_seed_id='seed'),), 1, ())
    decision = decide_embedding(f.context.snapshot, candidates, proposal, enabled=enabled, forced=forced)
    assert decision.effective_policy.value == expected


def test_no_qualified_seed_does_not_dispatch_to_embedding_service():
    f = setup()
    facade, port = embedding(f)
    calls = []
    facade.service.expand_similar_occurrences = lambda *args: calls.append(args)
    result = facade.expand_similar_occurrences(ExpansionRequest('empty', ()), f.context)
    assert result.decision.effective_policy.value == 'unavailable'
    assert result.gap_reasons == ('localization_seed_unavailable',)
    assert calls == []


def test_vector_index_runtime_service_runs_inside_the_existing_query_loop():
    from tests.indexing.vector_support import setup_index, build
    index = setup_index(allow_seed_encoding=True)
    assert build(index, generation='generation-7', base='base-7').status == 'ready'
    f = setup(text='When did the vehicle stop?')
    snapshot = f.context.snapshot
    root = index.root
    observation_authority = root.create_localization_observation_authority(snapshot, authority_id='query-obs', provenance=('fixture:obs',))
    seed_authority = root.create_localization_seed_authority(snapshot, observation_authority=observation_authority,
        authority_id='query-seeds', provenance=('fixture:seeds',))
    f.context = replace(f.context, authority_root=root, localization_observation_authority=observation_authority,
        localization_seed_authority=seed_authority)
    f.invoker.context = f.context
    original = f.invoker.locate
    def locate(request, context):
        return [dict(row, channel='frame_visual', model_id='clip', similarity_contract_id='clip-v1', dimension=3) for row in original(request, context)]
    from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
    from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
    f.invoker.localization = LocalizationFacade((ActionLocalizationAdapter('fixture:action', locate),))
    service = index.runtime.for_snapshot(snapshot, seed_authority=seed_authority)
    facade = EmbeddingFacade(service, make_policy())
    f.invoker.embedding = facade
    answer = execute(f, embedding_enabled=True, port_overrides={'embedding_facade': facade})
    assert len(answer.occurrences) == 2
    assert index.encoder.calls[-2][0] == 'query'
    assert index.encoder.calls[-1][0] == 'seed'
    assert f.engine.replay_query_trace(f.run.trace_id).complete
