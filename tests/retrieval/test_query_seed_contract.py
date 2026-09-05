from __future__ import annotations

from datetime import datetime, timezone

from xihevideo_causal_qa.query.causal.contracts import (
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
)
from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    EffectiveEmbeddingPolicy,
    RetrievalHit,
)
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService

from tests.media.test_revision_scope_contract import make_scope
from tests.retrieval.test_retrieval_contracts import make_seed


class RecordingPort:
    def __init__(self, *, fail_seed: bool = False) -> None:
        self.query_calls = 0
        self.seed_calls = 0
        self.fail_seed = fail_seed

    def search_query(self, snapshot: object, policy: object) -> tuple[RetrievalHit, ...]:
        self.query_calls += 1
        return (RetrievalHit("candidate-query", "query:frame_visual", 0.8, 0.9, 1),)

    def search_seed(self, snapshot: object, seed: object, policy: object) -> tuple[RetrievalHit, ...]:
        self.seed_calls += 1
        if self.fail_seed:
            raise TimeoutError("seed provider timed out")
        return (RetrievalHit("candidate-seed", "seed-1:frame_visual", 0.7, 0.85, 1),)


def make_snapshot() -> object:
    return build_query_snapshot(
        QueryRequest(
            run_id="run-1",
            original_user_query_text="Why did the vehicle stop?",
            optional_query_rewrites=("rewritten query",),
            scope=make_scope(),
            media_fingerprint="sha256:media-a",
            base_index_revision="base-1",
            index_generations=("generation-1",),
            created_at=datetime(2026, 9, 5, 11, 0, tzinfo=timezone.utc),
        ),
        PolicySnapshot(
            policy_version="policy-v1",
            retrieval_profile_version="retrieval-v1",
            adaptive_candidate_policy_id="adaptive-v1",
            adaptive_candidate_policy_version="1",
            sufficiency_policy_version="sufficiency-v1",
            main_model_id="model-main",
            main_model_version="1",
            allowed_tools_digest="sha256:tools",
            deadline=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc),
            budget={"tool_calls": 12},
        ),
    )


def make_policy() -> AdaptiveCandidatePolicy:
    return AdaptiveCandidatePolicy(
        policy_id="adaptive-v1",
        absolute_score_floor=0.6,
        relative_score_ratio=0.9,
        probe_initial=2,
        probe_max=8,
        probe_growth_factor=2,
        branch_candidate_cap=8,
        verification_candidate_cap=4,
        seed_total_weight_cap=0.25,
    )


def test_no_qualified_seed_returns_unavailable_without_calling_handler() -> None:
    port = RecordingPort()
    service = EmbeddingRetrievalService(port)

    result = service.expand_similar_occurrences(make_snapshot(), (), make_policy())

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.candidates == ()
    assert port.query_calls == 0
    assert port.seed_calls == 0


def test_selected_anchor_cannot_be_passed_as_retrieval_seed() -> None:
    port = RecordingPort()
    service = EmbeddingRetrievalService(port)
    selected_anchor = {
        "selected_anchor_id": "anchor-1",
        "query_snapshot_id": "snapshot-1",
        "start_ms": 1000,
        "end_ms": 2000,
    }

    result = service.expand_similar_occurrences(
        make_snapshot(),
        (selected_anchor,),
        make_policy(),
    )

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert port.query_calls == 0
    assert port.seed_calls == 0


def test_seed_branch_failure_preserves_original_query_branch_candidates() -> None:
    port = RecordingPort(fail_seed=True)
    service = EmbeddingRetrievalService(port)
    snapshot = make_snapshot()
    seed = make_seed(query_snapshot_id=snapshot.query_snapshot_id)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert [candidate.candidate_id for candidate in result.candidates] == ["candidate-query"]
    assert result.query_branch_status == "succeeded"
    assert result.seed_branch_status == "partial"
    assert port.query_calls == 1
    assert port.seed_calls == 1
