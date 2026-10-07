from __future__ import annotations

from dataclasses import replace

import pytest

from tests.indexing.vector_support import setup_index, build
from xihevideo_causal_qa.retrieval.contracts import EffectiveEmbeddingPolicy
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def ready(count=1):
    f = setup_index(count=count)
    assert build(f).status == 'ready'
    assert hasattr(f.runtime, 'for_snapshot'), 'public facade composition is missing'
    return f


def seed_authority(f):
    observation = f.root.create_localization_observation_authority(f.snapshot,
        authority_id='test-locator', provenance=('test',))
    authority = f.root.create_localization_seed_authority(f.snapshot,
        observation_authority=observation, authority_id='test-seed', provenance=('test',))
    def issue(start=1000, end=2000, id='seed-observation-1'):
        receipt = observation.issue_receipt(source_observation_id=id,
            span=GlobalTimeSpan(start, end), channel=f.contract.channel,
            model_id=f.contract.model_id, model_version=f.contract.model_version,
            dimension=f.contract.dimension, normalization=f.contract.normalization,
            metric=f.contract.metric, similarity_contract_id=f.contract.similarity_contract_id,
            index_generation='generation-1', quality_score=0.9,
            coverage_complete=True, provenance=('fixture:locator',))
        return authority.issue_seed(receipt)
    return authority, issue


def test_public_composition_uses_original_query_and_independent_reused_seed():
    f = ready(2)
    authority, issue = seed_authority(f)
    service = f.runtime.for_snapshot(f.snapshot, seed_authority=authority)
    before = len(f.encoder.calls)
    result = service.expand_similar_occurrences(f.snapshot, (issue(),), f.policy)
    assert result.query_branch_status == result.seed_branch_status == 'succeeded'
    assert f.encoder.calls[before][0:2] == ('query', f.snapshot.original_user_query_text)
    assert len(f.encoder.calls) == before + 1  # seed reads the current generation vector
    assert len(result.branch_traces) == 2
    assert {t.branch_id.split(':')[0] for t in result.branch_traces} == {'query', 'seed'}
    assert result.candidates[0].query_raw_scores
    assert result.candidates[0].seed_raw_scores
    assert all(not c.coverage_complete for c in result.candidates)
    assert all(not hasattr(c, 'confirmed') for c in result.candidates)


def test_all_scope_and_mapping_filters_are_sent_before_ann():
    f = ready()
    f.client.calls.clear()
    result = f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot, f.policy)
    assert result.candidates
    searches = [kwargs for name, kwargs in f.client.calls if name == 'search']
    for search in searches:
        for field in ('tenant_id', 'organization_id', 'video_id', 'original_video_revision_id',
            'timeline_version', 'channel', 'model_id', 'model_version', 'similarity_contract_id',
            'index_generation', 'status', 'source_checksum', 'base_index_revision', 'normalization',
            'metric', 'dimension', 'milvus_primary_key', 'global_start_ms', 'global_end_ms'):
            assert field in search['filter']
        assert search['partition_names']


@pytest.mark.parametrize('field,value', [
    ('tenant_id', 'foreign'), ('organization_id', 'foreign'), ('index_generation', 'other'),
    ('evidence_id', 'orphan'), ('milvus_primary_key', 'orphan'), ('root_evidence_family_id', 'forged'),
])
def test_cross_scope_or_forged_hit_is_failure_not_absence(field, value):
    f = ready()
    service = f.runtime.for_snapshot(f.snapshot)
    f.client.inject_hit = dict(f.client.rows[0], **{field: value})
    result = service.search_video_embeddings(f.snapshot, f.policy)
    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.candidates == ()
    assert result.gap_reasons


def test_dynamic_probe_grows_until_threshold_crossing_and_reports_hard_max():
    f = ready(10)
    f.policy = replace(f.policy, branch_candidate_cap=3, verification_candidate_cap=2)
    f.client.calls.clear()
    result = f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot, f.policy)
    trace = result.branch_traces[0]
    assert trace.probe_limits == (2, 4, 8)
    assert trace.qualified_range_incomplete
    assert len(trace.qualified_but_not_scheduled) == 5
    assert len(result.candidates) == 2
    assert len(result.qualified_but_not_scheduled) == 1
    assert all(c.truncation_status == 'qualified_range_incomplete' for c in result.candidates)


def test_score_floor_produces_empty_eligible_branch_without_claiming_absence():
    f = ready(4)
    f.client.scores = {e.evidence_id: -0.5 for e in f.evidence}
    result = f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot, f.policy)
    assert result.candidates == ()
    assert result.query_branch_status == 'succeeded'
    assert result.branch_traces[0].probe_limits == (2,)
    assert not result.coverage_complete


def test_seed_incompatible_retains_original_query_candidates():
    f = ready()
    authority, issue = seed_authority(f)
    result = f.runtime.for_snapshot(f.snapshot, seed_authority=authority).expand_similar_occurrences(
        f.snapshot, (issue(3000, 4000),), f.policy)
    assert result.candidates
    assert result.query_branch_status == 'succeeded'
    assert result.seed_branch_status == 'partial'
    assert any('seed_branch_incompatible' in gap for gap in result.gap_reasons)


def test_unissued_seed_never_calls_query_or_seed_provider():
    f = ready()
    authority, issue = seed_authority(f)
    service = f.runtime.for_snapshot(f.snapshot, seed_authority=authority)
    before = len(f.client.calls), len(f.encoder.calls)
    result = service.expand_similar_occurrences(f.snapshot, (replace(issue()),), f.policy)
    assert result.candidates == ()
    assert (len(f.client.calls), len(f.encoder.calls)) == before


def test_pinned_history_survives_new_publication_and_restore():
    f = ready()
    old_service = f.runtime.for_snapshot(f.snapshot)
    build(f, 'generation-2', 'base-2', 'base-1')
    assert old_service.search_video_embeddings(f.snapshot, f.policy).candidates
    assert f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot, f.policy).candidates
    assert f.runtime.restore_base_index_revision('base-1', 'base-2').published
    assert old_service.search_video_embeddings(f.snapshot, f.policy).candidates


def test_service_rejects_snapshot_or_policy_override():
    f = ready()
    service = f.runtime.for_snapshot(f.snapshot)
    with pytest.raises(ValueError):
        service.search_video_embeddings(replace(f.snapshot), f.policy)
    with pytest.raises(ValueError):
        service.search_video_embeddings(f.snapshot, replace(f.policy, policy_id='model-policy'))


def test_failure_after_service_creation_fails_closed():
    f = ready()
    service = f.runtime.for_snapshot(f.snapshot)
    f.client.fail = 'search'
    result = service.search_video_embeddings(f.snapshot, f.policy)
    assert not result.candidates
    assert result.query_branch_status == 'failed'
    assert result.gap_reasons
