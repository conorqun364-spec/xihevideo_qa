from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from xihevideo_causal_qa.retrieval.contracts import CandidateSpan, EffectiveEmbeddingPolicy
from xihevideo_causal_qa.tools.causal.contracts import (
    EmbeddingSearchRequest,
    ExpansionRequest,
    TrustedQueryContext,
)
from xihevideo_causal_qa.tools.causal.embedding_facade import EmbeddingFacade

from tests.media.test_revision_scope_contract import make_scope
from tests.retrieval.test_query_seed_contract import (
    RecordingPort,
    issue_seed,
    make_policy,
    make_service,
    make_snapshot,
)


class UnavailablePort(RecordingPort):
    def search_query(self, snapshot, policy):
        self.query_calls += 1
        raise ConnectionError("Milvus unavailable")


class AllBranchesUnavailablePort(RecordingPort):
    def search_query(self, snapshot, policy):
        self.query_calls += 1
        raise ConnectionError("query branch unavailable")

    def search_seed(self, snapshot, seed, policy):
        self.seed_calls += 1
        raise TimeoutError("seed branch unavailable")


def make_facade(port: RecordingPort, *, with_seed: bool = True):
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)
    context = TrustedQueryContext(
        snapshot=snapshot,
        authority_root=observation_authority._authority_root,
        localization_observation_authority=observation_authority,
        localization_seed_authority=seed_authority,
        allowed_tool_names=frozenset(
            {"search_video_embeddings", "expand_similar_occurrences"}
        ),
        allowed_locator_roles=frozenset(),
        provider_versions={"milvus": "2.5"},
        created_at=datetime(2026, 9, 6, 8, 0, tzinfo=UTC),
    )
    facade = EmbeddingFacade(
        service,
        make_policy(),
        known_seeds=(seed,) if with_seed else (),
    )
    return facade, context, seed


def test_search_video_embeddings_uses_frozen_original_query_and_audits_scope() -> None:
    port = RecordingPort()
    facade, context, _seed = make_facade(port)

    result = facade.search_video_embeddings(
        EmbeddingSearchRequest(request_id="query-search-1"),
        context,
    )

    assert port.query_calls == 1
    assert port.seed_calls == 0
    assert result.decision.original_query_digest == context.snapshot.original_user_query_digest
    assert result.decision.query_snapshot_id == context.snapshot.query_snapshot_id
    assert result.decision.index_generations == context.snapshot.index_generations
    assert facade.audit_records[-1].original_query_digest == context.snapshot.original_user_query_digest


def test_expand_without_registered_qualified_seed_never_calls_provider() -> None:
    port = RecordingPort()
    facade, context, _seed = make_facade(port, with_seed=False)

    result = facade.expand_similar_occurrences(
        ExpansionRequest(request_id="expand-1", retrieval_seed_ids=("seed-unknown",)),
        context,
    )

    assert port.query_calls == 0
    assert port.seed_calls == 0
    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.candidates == ()


def test_cross_scope_or_generation_seed_cannot_be_smuggled_by_id() -> None:
    port = RecordingPort()
    facade, context, seed = make_facade(port, with_seed=False)
    wrong_scope = replace(
        make_scope(),
        tenant_id="tenant-other",
        provenance=("fixture:other-tenant",),
    )
    facade = EmbeddingFacade(
        facade.service,
        make_policy(),
        known_seeds=(
            replace(seed, scope=wrong_scope),
            replace(seed, retrieval_seed_id="wrong-generation", index_generation="generation-other"),
        ),
    )

    result = facade.expand_similar_occurrences(
        ExpansionRequest(
            request_id="expand-scope",
            retrieval_seed_ids=(seed.retrieval_seed_id, "wrong-generation"),
        ),
        context,
    )

    assert result.candidates == ()
    assert port.query_calls == 0
    assert port.seed_calls == 0


def test_seed_branch_failure_preserves_query_candidates_and_gap() -> None:
    port = RecordingPort(fail_seed=True)
    facade, context, seed = make_facade(port)

    result = facade.expand_similar_occurrences(
        ExpansionRequest(
            request_id="expand-partial",
            retrieval_seed_ids=(seed.retrieval_seed_id,),
        ),
        context,
    )

    assert port.query_calls == 1
    assert port.seed_calls == 1
    assert {candidate.candidate_id for candidate in result.candidates} == {"candidate-query"}
    assert result.query_branch_status == "succeeded"
    assert result.seed_branch_status == "partial"
    assert result.gap_reasons


def test_embedding_output_is_candidate_only_and_unavailable_is_a_gap() -> None:
    port = UnavailablePort()
    facade, context, _seed = make_facade(port)

    result = facade.search_video_embeddings(
        EmbeddingSearchRequest(request_id="query-unavailable"),
        context,
    )

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.gap_reasons == ("query_branch:ConnectionError",)
    assert not ({"confirmed", "causal_edge", "event_status", "answer"} & set(CandidateSpan.__dataclass_fields__))


def test_embedding_policy_is_unavailable_when_query_and_all_seed_branches_fail() -> None:
    port = AllBranchesUnavailablePort()
    facade, context, seed = make_facade(port)

    result = facade.expand_similar_occurrences(
        ExpansionRequest(
            request_id="expand-all-failed",
            retrieval_seed_ids=(seed.retrieval_seed_id,),
        ),
        context,
    )

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.decision.reason_code == "all_embedding_branches_failed"
    assert result.query_branch_status == "failed"
    assert result.seed_branch_status == "failed"
    assert result.gap_reasons == (
        "query_branch:ConnectionError",
        f"seed_branch:{seed.retrieval_seed_id}:TimeoutError",
    )
