from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.query.causal.contracts import (
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
)
from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    EffectiveEmbeddingPolicy,
    LocalizationObservationAuthority,
    LocalizationSeedAuthority,
    ProviderRetrievalHit,
)
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService
from xihevideo_causal_qa.services.index_manifest_contracts import IndexManifestAuthority
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.indexing.test_manifest_authority import make_base_revision, validate_publication
from tests.media.test_revision_scope_contract import make_scope


class RecordingPort:
    def __init__(
        self,
        *,
        fail_seed: bool = False,
        seed_generation: str = "generation-1",
    ) -> None:
        self.query_calls = 0
        self.seed_calls = 0
        self.fail_seed = fail_seed
        self.seed_generation = seed_generation

    def search_query(
        self,
        snapshot: object,
        policy: object,
    ) -> tuple[ProviderRetrievalHit, ...]:
        self.query_calls += 1
        return (
            ProviderRetrievalHit(
                candidate_id="candidate-query",
                scope=snapshot.scope,
                span=GlobalTimeSpan(1_000, 2_000),
                channel="frame_visual",
                model_id="clip",
                model_version="1",
                dimension=768,
                normalization="l2",
                metric="cosine",
                similarity_contract_id="clip-v1",
                index_generation=snapshot.index_generations[0],
                base_index_revision=snapshot.base_index_revision,
                raw_score=0.8,
                calibrated_score=0.9,
                rank=1,
                provenance=("provider:query",),
            ),
        )

    def search_seed(
        self,
        snapshot: object,
        seed: object,
        policy: object,
    ) -> tuple[ProviderRetrievalHit, ...]:
        self.seed_calls += 1
        if self.fail_seed:
            raise TimeoutError("seed provider timed out")
        return (
            ProviderRetrievalHit(
                candidate_id="candidate-seed",
                scope=seed.scope,
                span=GlobalTimeSpan(3_000, 4_000),
                channel=seed.channel,
                model_id=seed.model_id,
                model_version=seed.model_version,
                dimension=seed.dimension,
                normalization=seed.normalization,
                metric=seed.metric,
                similarity_contract_id=seed.similarity_contract_id,
                index_generation=self.seed_generation,
                base_index_revision=seed.base_index_revision,
                raw_score=0.7,
                calibrated_score=0.85,
                rank=1,
                provenance=("provider:seed",),
            ),
        )


class MixedQueryContractPort(RecordingPort):
    def search_query(
        self,
        snapshot: object,
        policy: object,
    ) -> tuple[ProviderRetrievalHit, ...]:
        first = super().search_query(snapshot, policy)[0]
        return (
            first,
            replace(
                first,
                candidate_id="candidate-query-incompatible",
                model_version="2",
                rank=2,
            ),
        )


class WrongQueryContractPort(RecordingPort):
    def search_query(
        self,
        snapshot: object,
        policy: object,
    ) -> tuple[ProviderRetrievalHit, ...]:
        first = super().search_query(snapshot, policy)[0]
        return (replace(first, model_version="provider-defined", rank=1),)


def make_snapshot() -> object:
    return build_query_snapshot(
        QueryRequest(
            run_id="run-1",
            original_user_query_text="Why did the vehicle stop?",
            optional_query_rewrites=("rewritten query",),
            scope=make_scope(),
            search_span=GlobalTimeSpan(0, 60_000),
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


def make_query_contract(
    snapshot: object,
    *,
    base_index_revision: str | None = None,
) -> tuple[IndexManifestAuthority, object]:
    revision = base_index_revision or snapshot.base_index_revision
    manifest_id = f"manifest-query-{revision}"
    generation = snapshot.index_generations[0]
    authority = IndexManifestAuthority(f"query-contract-authority-{revision}")
    manifest, milvus_snapshot, receipt = validate_publication(
        authority,
        revision=revision,
        manifest_id=manifest_id,
        generation=generation,
    )
    published = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision(
            revision,
            manifest_id,
            generation,
            predecessor=None,
        ),
        (receipt,),
        manifests={manifest_id: manifest},
        snapshots={manifest_id: milvus_snapshot},
    )
    assert published.published
    return authority, authority.issue_query_embedding_contract(manifest_id)


def make_seed_authority(
    snapshot: object,
) -> tuple[LocalizationObservationAuthority, LocalizationSeedAuthority]:
    root = create_phase0_authority_root(
        root_id="phase0-retrieval-root-1",
        provenance=("composition-root:v1",),
    )
    observation_authority = root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observation-authority-1",
        provenance=("localization-controller:v1",),
    )
    return observation_authority, root.create_localization_seed_authority(
        snapshot,
        observation_authority=observation_authority,
        authority_id="localization-seed-authority-1",
        provenance=("retrieval-controller:v1",),
    )


def issue_seed(
    observation_authority: LocalizationObservationAuthority,
    seed_authority: LocalizationSeedAuthority,
) -> object:
    receipt = observation_authority.issue_receipt(
        source_observation_id="observation-1",
        span=GlobalTimeSpan(1_000, 2_000),
        channel="frame_visual",
        model_id="clip",
        model_version="1",
        dimension=768,
        normalization="l2",
        metric="cosine",
        similarity_contract_id="clip-v1",
        index_generation="generation-1",
        quality_score=0.9,
        coverage_complete=True,
        provenance=("locator:action",),
    )
    return seed_authority.issue_seed(receipt)


def make_service(
    port: RecordingPort,
    snapshot: object,
    *,
    query_contract: tuple[IndexManifestAuthority, object] | None = None,
) -> tuple[
    EmbeddingRetrievalService,
    LocalizationObservationAuthority,
    LocalizationSeedAuthority,
]:
    query_authority, contract = query_contract or make_query_contract(snapshot)
    observation_authority, seed_authority = make_seed_authority(snapshot)
    return EmbeddingRetrievalService(
        port,
        query_contracts=(contract,),
        manifest_authority=query_authority,
        seed_authority=seed_authority,
    ), observation_authority, seed_authority


def test_no_qualified_seed_returns_unavailable_without_calling_handler() -> None:
    port = RecordingPort()
    snapshot = make_snapshot()
    service, _, _ = make_service(port, snapshot)

    result = service.expand_similar_occurrences(snapshot, (), make_policy())

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert result.candidates == ()
    assert port.query_calls == 0
    assert port.seed_calls == 0


def test_selected_anchor_cannot_be_passed_as_retrieval_seed() -> None:
    port = RecordingPort()
    snapshot = make_snapshot()
    service, _, _ = make_service(port, snapshot)
    selected_anchor = {
        "selected_anchor_id": "anchor-1",
        "query_snapshot_id": "snapshot-1",
        "start_ms": 1000,
        "end_ms": 2000,
    }

    result = service.expand_similar_occurrences(
        snapshot,
        (selected_anchor,),
        make_policy(),
    )

    assert result.decision.effective_policy is EffectiveEmbeddingPolicy.UNAVAILABLE
    assert port.query_calls == 0
    assert port.seed_calls == 0


def test_seed_branch_failure_preserves_original_query_branch_candidates() -> None:
    port = RecordingPort(fail_seed=True)
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert [candidate.candidate_id for candidate in result.candidates] == ["candidate-query"]
    assert result.query_branch_status == "succeeded"
    assert result.seed_branch_status == "partial"
    assert port.query_calls == 1
    assert port.seed_calls == 1


def test_service_assigns_query_and_seed_branch_identity() -> None:
    port = RecordingPort()
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())
    query_candidate, seed_candidate = result.candidates

    assert tuple(query_candidate.query_ranks) == ("query:original:frame_visual",)
    assert tuple(seed_candidate.seed_ranks) == (
        f"seed:{seed.retrieval_seed_id}:frame_visual",
    )
    assert query_candidate.scope == snapshot.scope
    assert query_candidate.base_index_revision == snapshot.base_index_revision
    assert query_candidate.index_generations == snapshot.index_generations
    assert result.decision.scope == snapshot.scope
    assert result.decision.span == snapshot.search_span


def test_wrong_generation_provider_hit_fails_only_that_branch_closed() -> None:
    port = RecordingPort(seed_generation="generation-2")
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert [candidate.candidate_id for candidate in result.candidates] == [
        "candidate-query"
    ]
    assert result.query_branch_status == "succeeded"
    assert result.seed_branch_status == "partial"
    assert any("retrieval_contract_mismatch" in reason for reason in result.gap_reasons)


def test_query_channel_with_mixed_embedding_contracts_fails_closed() -> None:
    port = MixedQueryContractPort()
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert [candidate.candidate_id for candidate in result.candidates] == [
        "candidate-seed"
    ]
    assert result.query_branch_status == "failed"
    assert result.seed_branch_status == "succeeded"
    assert any("retrieval_contract_mismatch" in reason for reason in result.gap_reasons)


def test_query_branch_requires_a_controller_owned_embedding_contract() -> None:
    port = RecordingPort()
    snapshot = make_snapshot()
    observation_authority, seed_authority = make_seed_authority(snapshot)
    service = EmbeddingRetrievalService(port, seed_authority=seed_authority)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert result.query_branch_status == "failed"
    assert [candidate.candidate_id for candidate in result.candidates] == [
        "candidate-seed"
    ]
    assert any("retrieval_contract_mismatch" in reason for reason in result.gap_reasons)


def test_first_provider_hit_cannot_define_the_query_embedding_contract() -> None:
    port = WrongQueryContractPort()
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(port, snapshot)
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert result.query_branch_status == "failed"
    assert [candidate.candidate_id for candidate in result.candidates] == [
        "candidate-seed"
    ]
    assert any("retrieval_contract_mismatch" in reason for reason in result.gap_reasons)


def test_query_embedding_contract_must_match_the_frozen_query_snapshot() -> None:
    port = RecordingPort()
    snapshot = make_snapshot()
    service, observation_authority, seed_authority = make_service(
        port,
        snapshot,
        query_contract=make_query_contract(
            snapshot,
            base_index_revision="base-other",
        ),
    )
    seed = issue_seed(observation_authority, seed_authority)

    result = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert result.query_branch_status == "failed"
    assert any("retrieval_contract_mismatch" in reason for reason in result.gap_reasons)
