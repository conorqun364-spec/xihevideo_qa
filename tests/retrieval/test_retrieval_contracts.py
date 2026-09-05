from __future__ import annotations

from dataclasses import fields

import pytest

from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    EmbeddingRecord,
    EmbeddingRecordStatus,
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
        "quality_score": 0.9,
        "coverage_complete": True,
        "provenance": ("locator:action",),
    }
    values.update(overrides)
    return RetrievalSeedSpan(**values)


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
        RetrievalHit("candidate-a", "query:frame_visual", 0.8, 0.90, 1),
        RetrievalHit("candidate-b", "query:frame_visual", 0.7, 0.81, 2),
        RetrievalHit("candidate-c", "query:frame_visual", 0.6, 0.79, 3),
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
        (RetrievalHit("candidate-a", "query:text", 0.2, 0.69, 1),),
        policy,
    )

    assert selection.eligible == ()
    assert selection.dynamic_threshold is None
