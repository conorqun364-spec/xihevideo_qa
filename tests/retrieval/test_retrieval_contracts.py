from __future__ import annotations

from dataclasses import fields

import pytest

from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    CandidateSpan,
    EmbeddingDecision,
    EmbeddingRecord,
    EmbeddingRecordStatus,
    ProviderRetrievalHit,
    RetrievalContractMismatch,
    RetrievalHit,
    RetrievalSeedSpan,
    ensure_retrieval_compatibility,
    select_eligible_hits,
)
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.media.test_revision_scope_contract import make_scope


def make_record(**overrides: object) -> EmbeddingRecord:
    values: dict[str, object] = {
        "embedding_record_id": "embedding-1",
        "evidence_id": "evidence-1",
        "source_ref": "frame:1",
        "source_digest": "sha256:evidence-1",
        "channel": "frame_visual",
        "input_modality": "image",
        "encoder_role": "evidence",
        "model_id": "clip",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "similarity_contract_id": "clip-v1",
        "metric": "cosine",
        "scope": make_scope(),
        "index_generation": "generation-1",
        "base_index_revision": "base-1",
        "vector_primary_key": "vector-1",
        "status": EmbeddingRecordStatus.READY,
        "provenance": ("projector:1",),
    }
    values.update(overrides)
    return EmbeddingRecord(**values)


def make_seed(**overrides: object) -> RetrievalSeedSpan:
    values: dict[str, object] = {
        "retrieval_seed_id": "seed-1",
        "query_snapshot_id": "snapshot-1",
        "source_observation_id": "observation-1",
        "scope": make_scope(),
        "span": GlobalTimeSpan(1000, 2000),
        "channel": "frame_visual",
        "model_id": "clip",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "metric": "cosine",
        "similarity_contract_id": "clip-v1",
        "index_generation": "generation-1",
        "base_index_revision": "base-1",
        "quality_score": 0.9,
        "coverage_complete": True,
        "provenance": ("locator:action",),
    }
    values.update(overrides)
    return RetrievalSeedSpan(**values)


def make_hit(**overrides: object) -> RetrievalHit:
    values: dict[str, object] = {
        "candidate_id": "candidate-a",
        "branch_id": "query:original:frame_visual",
        "scope": make_scope(),
        "span": GlobalTimeSpan(1_000, 2_000),
        "channel": "frame_visual",
        "model_id": "clip",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "metric": "cosine",
        "similarity_contract_id": "clip-v1",
        "index_generation": "generation-1",
        "base_index_revision": "base-1",
        "raw_score": 0.8,
        "calibrated_score": 0.9,
        "rank": 1,
        "provenance": ("milvus-query:1",),
    }
    values.update(overrides)
    return RetrievalHit(**values)


def test_embedding_record_has_no_float_vector_payload_field() -> None:
    names = {field.name for field in fields(EmbeddingRecord)}

    assert not names.intersection({"vector", "embedding", "vector_json", "vector_bytes"})
    with pytest.raises(ValueError) as exc_info:
        EmbeddingRecord.from_mapping({**make_record().to_dict(), "vector": [0.1, 0.2]})
    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize(
    ("record_overrides", "seed_overrides"),
    [
        ({"model_version": "2"}, {}),
        ({"dimension": 512}, {}),
        ({"metric": "inner_product"}, {}),
        ({"index_generation": "generation-2"}, {}),
        ({"base_index_revision": "base-2"}, {}),
        ({}, {"scope": make_scope(revision_id="revision-2")}),
    ],
)
def test_query_seed_candidate_contract_mismatch_fails_closed(
    record_overrides: dict[str, object],
    seed_overrides: dict[str, object],
) -> None:
    with pytest.raises(RetrievalContractMismatch) as exc_info:
        ensure_retrieval_compatibility(make_record(**record_overrides), make_seed(**seed_overrides))

    assert exc_info.value.code is ErrorCode.RETRIEVAL_CONTRACT_MISMATCH


def test_dynamic_threshold_uses_absolute_floor_and_relative_best_score() -> None:
    policy = AdaptiveCandidatePolicy(
        policy_id="adaptive-v1",
        absolute_score_floor=0.6,
        relative_score_ratio=0.9,
        probe_initial=2,
        probe_max=8,
        probe_growth_factor=2,
        branch_candidate_cap=8,
        verification_candidate_cap=2,
        seed_total_weight_cap=0.25,
    )
    hits = (
        make_hit(candidate_id="candidate-a", raw_score=0.8, calibrated_score=0.90, rank=1),
        make_hit(candidate_id="candidate-b", raw_score=0.7, calibrated_score=0.81, rank=2),
        make_hit(candidate_id="candidate-c", raw_score=0.6, calibrated_score=0.79, rank=3),
    )

    selection = select_eligible_hits(hits, policy)

    assert selection.best_score == 0.90
    assert selection.dynamic_threshold == pytest.approx(0.81)
    assert [hit.candidate_id for hit in selection.eligible] == ["candidate-a", "candidate-b"]
    assert not selection.probe_truncated


def test_best_score_below_absolute_floor_returns_no_qualified_hits() -> None:
    policy = AdaptiveCandidatePolicy(
        policy_id="adaptive-v1",
        absolute_score_floor=0.7,
        relative_score_ratio=0.9,
        probe_initial=2,
        probe_max=2,
        probe_growth_factor=2,
        branch_candidate_cap=2,
        verification_candidate_cap=1,
        seed_total_weight_cap=0.25,
    )

    selection = select_eligible_hits(
        (
            make_hit(
                branch_id="query:original:text",
                channel="text",
                raw_score=0.2,
                calibrated_score=0.69,
            ),
        ),
        policy,
    )

    assert selection.eligible == ()
    assert selection.dynamic_threshold is None


def test_provider_hits_have_trusted_metadata_but_no_provider_branch_identity() -> None:
    names = {field.name for field in fields(ProviderRetrievalHit)}

    assert "branch_id" not in names
    assert {
        "scope",
        "span",
        "channel",
        "model_id",
        "model_version",
        "dimension",
        "normalization",
        "metric",
        "similarity_contract_id",
        "index_generation",
        "base_index_revision",
        "provenance",
    }.issubset(names)


def test_candidate_and_embedding_decision_freeze_scope_and_index_bindings() -> None:
    required = {
        "scope",
        "span",
        "base_index_revision",
        "index_generations",
        "provenance",
    }

    assert required.issubset({field.name for field in fields(CandidateSpan)})
    assert required.issubset({field.name for field in fields(EmbeddingDecision)})
