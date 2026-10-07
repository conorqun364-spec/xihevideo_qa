from dataclasses import replace
from datetime import datetime, timezone

import pytest

from tests.indexing.vector_support import setup_index, build
from tests.retrieval.test_vector_search import seed_authority
from xihevideo_causal_qa.tools.causal.embedding_facade import EmbeddingFacade
from xihevideo_causal_qa.tools.causal.contracts import TrustedQueryContext, ExpansionRequest


def test_real_composition_hands_authority_contracts_to_existing_facade():
    f = setup_index()
    build(f)
    authority, issue = seed_authority(f)
    seed = issue()
    service = f.runtime.for_snapshot(f.snapshot, seed_authority=authority)
    assert service.query_contracts
    assert all(service._manifest_authority.is_active_query_embedding_contract(c) for c in service.query_contracts)
    assert service.is_bound_to(f.snapshot, f.root, authority)
    context = TrustedQueryContext(snapshot=f.snapshot, authority_root=f.root,
        localization_observation_authority=authority._observation_authority,
        localization_seed_authority=authority,
        allowed_tool_names=frozenset({'expand_similar_occurrences'}),
        allowed_locator_roles=frozenset(), provider_versions={'milvus':'sdk'},
        created_at=datetime.now(timezone.utc))
    facade = EmbeddingFacade(service, f.policy, known_seeds=(seed,))
    result = facade.expand_similar_occurrences(ExpansionRequest('expansion', (seed.retrieval_seed_id,)), context)
    assert result.candidates
    assert result.decision.query_embedding_contract_ids == tuple(c.query_embedding_contract_id for c in service.query_contracts)
    assert facade.audit_records[-1].query_snapshot_id == f.snapshot.query_snapshot_id


def test_seed_encoder_is_independent_for_each_seed_when_reuse_is_impossible():
    f = setup_index(allow_seed_encoding=True)
    build(f)
    authority, issue = seed_authority(f)
    seeds = (issue(3000,4000,'seed1'), issue(5000,6000,'seed2'))
    before = len(f.encoder.calls)
    result = f.runtime.for_snapshot(f.snapshot,seed_authority=authority).expand_similar_occurrences(f.snapshot,seeds,f.policy)
    assert result.candidates
    calls = f.encoder.calls[before:]
    assert [role for role, _, _ in calls] == ['query','seed','seed']
    assert calls[1][1] is seeds[0] and calls[2][1] is seeds[1]
    assert len(result.candidates[0].seed_ranks) == 2
    assert result.candidates[0].seed_rank_vote == pytest.approx(1/61)


def test_unpublished_or_missing_generations_are_unavailable_not_binding_exceptions():
    f = setup_index()
    service = f.runtime.for_snapshot(f.snapshot)
    result = service.search_video_embeddings(f.snapshot, f.policy)
    assert not result.candidates
    assert result.gap_reasons
    assert result.decision.effective_policy.value == 'unavailable'
    assert not any(name == 'search' for name, _ in f.client.calls)


def test_failed_channel_preserves_other_query_channel():
    f = setup_index()
    assert f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-1',base_index_revision='base-1').status == 'ready'
    contract2 = replace(f.contract,channel='text', similarity_contract_id='text-v1')
    f.encoders.register(contract2, f.encoder)
    assert f.runtime.index_evidence_revision(f.scope, ('evidence-0',), contract2,
        generation='text-1',base_index_revision='base-1').status == 'ready'
    assert f.runtime.publish_base_index_revision(('generation-1','text-1'),None).published
    # Build a valid frozen snapshot identity for the complete channel generation set.
    from xihevideo_causal_qa.query.causal.contracts import QueryRequest, PolicySnapshot, build_query_snapshot
    from tests.retrieval.test_query_seed_contract import make_snapshot
    old = f.snapshot
    request = QueryRequest(run_id=old.run_id, original_user_query_text=old.original_user_query_text,
        optional_query_rewrites=(), scope=old.scope, search_span=old.search_span,
        media_fingerprint=old.media_fingerprint, base_index_revision=old.base_index_revision,
        index_generations=('generation-1','text-1'), created_at=old.created_at)
    policy = PolicySnapshot(old.policy_version,old.retrieval_profile_version,old.adaptive_candidate_policy_id,
        old.adaptive_candidate_policy_version,old.sufficiency_policy_version,old.main_model_id,
        old.main_model_version,old.allowed_tools_digest,old.deadline,old.budget)
    snapshot = build_query_snapshot(request,policy)
    service = f.runtime.for_snapshot(snapshot)
    f.encoders._providers.pop(contract2.digest())
    result = service.search_video_embeddings(snapshot,f.policy)
    assert result.candidates
    assert result.query_branch_status == 'partial'
    assert result.gap_reasons
