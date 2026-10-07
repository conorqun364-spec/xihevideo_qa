from __future__ import annotations

from collections import defaultdict
from typing import Protocol, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import QuerySnapshot
from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    CandidateSearchResult,
    CandidateSpan,
    EffectiveEmbeddingPolicy,
    EmbeddingDecision,
    LocalizationSeedAuthority,
    ProviderRetrievalHit,
    QueryEmbeddingContract,
    RequestedEmbeddingPolicy,
    RetrievalContractMismatch,
    RetrievalHit,
    RetrievalSeedSpan,
    select_eligible_hits,
)
from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
from xihevideo_causal_qa.services.index_manifest_contracts import IndexManifestAuthority
from xihevideo_causal_qa.services.revision_contracts import (
    RevisionMismatchError,
    validate_revision_scope,
)


class EmbeddingSearchPort(Protocol):
    def search_query(
        self,
        snapshot: QuerySnapshot,
        policy: AdaptiveCandidatePolicy,
    ) -> Sequence[ProviderRetrievalHit]: ...

    def search_seed(
        self,
        snapshot: QuerySnapshot,
        seed: RetrievalSeedSpan,
        policy: AdaptiveCandidatePolicy,
    ) -> Sequence[ProviderRetrievalHit]: ...


class EmbeddingRetrievalService:
    def __init__(
        self,
        port: EmbeddingSearchPort,
        *,
        query_contracts: Sequence[QueryEmbeddingContract] = (),
        manifest_authority: object | None = None,
        seed_authority: object | None = None,
    ) -> None:
        if manifest_authority is not None and type(
            manifest_authority
        ) is not IndexManifestAuthority:
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "manifest authority must be the exact Phase 0 index authority type",
            )
        if seed_authority is not None and type(
            seed_authority
        ) is not LocalizationSeedAuthority or (
            seed_authority is not None
            and not seed_authority.is_root_issued_authority()
        ):
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "seed authority must be the exact Phase 0 localization seed authority type",
            )
        self._port = port
        self._manifest_authority = manifest_authority
        self._seed_authority = seed_authority
        contracts = tuple(query_contracts)
        if any(not isinstance(contract, QueryEmbeddingContract) for contract in contracts):
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "query contracts must be controller-owned QueryEmbeddingContract objects",
            )
        contract_keys = [
            (
                contract.scope.digest(),
                contract.base_index_revision,
                contract.index_generation,
                contract.channel,
            )
            for contract in contracts
        ]
        if len(contract_keys) != len(set(contract_keys)):
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "one frozen query snapshot cannot have duplicate channel contracts",
            )
        self._query_contracts = contracts

    @property
    def query_contracts(self) -> tuple[QueryEmbeddingContract, ...]:
        """Exact authority-issued objects for trusted facade composition."""
        return self._query_contracts

    def search_video_embeddings(
        self,
        snapshot: QuerySnapshot,
        policy: AdaptiveCandidatePolicy,
    ) -> CandidateSearchResult:
        gap_reasons: list[str] = []
        branch_hits: dict[str, list[RetrievalHit]] = defaultdict(list)
        try:
            query_hits = self._bind_query_hits(
                snapshot,
                tuple(self._port.search_query(snapshot, policy)),
            )
            self._append_hits(branch_hits, query_hits)
            query_status = "succeeded"
            effective_policy = EffectiveEmbeddingPolicy.USE_EMBEDDING
            reason_code = "original_query_search"
        except Exception as exc:
            query_status = "failed"
            effective_policy = EffectiveEmbeddingPolicy.UNAVAILABLE
            reason_code = "query_embedding_unavailable"
            gap_reasons.append(self._failure_reason("query_branch", exc))
        return CandidateSearchResult(
            decision=self._decision(
                snapshot,
                (),
                policy,
                effective_policy,
                reason_code,
            ),
            candidates=self._fuse_candidates(snapshot, branch_hits, policy),
            query_branch_status=query_status,
            seed_branch_status="not_requested",
            gap_reasons=tuple(gap_reasons),
        )

    def expand_similar_occurrences(
        self,
        snapshot: QuerySnapshot,
        seeds: Sequence[object],
        policy: AdaptiveCandidatePolicy,
    ) -> CandidateSearchResult:
        qualified = tuple(
            seed
            for seed in seeds
            if isinstance(seed, RetrievalSeedSpan)
            and seed.qualified
            and self._seed_authority is not None
            and self._seed_authority.is_issued_seed(seed)
            and self._belongs_to_snapshot(snapshot, seed)
        )
        if not qualified:
            return CandidateSearchResult(
                decision=self._decision(
                    snapshot,
                    (),
                    policy,
                    EffectiveEmbeddingPolicy.UNAVAILABLE,
                    "no_qualified_retrieval_seed",
                ),
                candidates=(),
                query_branch_status="not_started",
                seed_branch_status="not_started",
                gap_reasons=("localization_seed_unavailable",),
            )

        gap_reasons: list[str] = []
        branch_hits: dict[str, list[RetrievalHit]] = defaultdict(list)
        try:
            query_hits = self._bind_query_hits(
                snapshot,
                tuple(self._port.search_query(snapshot, policy)),
            )
            self._append_hits(branch_hits, query_hits)
            query_status = "succeeded"
        except Exception as exc:
            query_status = "failed"
            gap_reasons.append(self._failure_reason("query_branch", exc))

        seed_failures = 0
        for seed in qualified:
            try:
                seed_hits = self._bind_seed_hits(
                    snapshot,
                    seed,
                    tuple(self._port.search_seed(snapshot, seed, policy)),
                )
                self._append_hits(branch_hits, seed_hits)
            except Exception as exc:
                seed_failures += 1
                gap_reasons.append(
                    self._failure_reason(
                        f"seed_branch:{seed.retrieval_seed_id}",
                        exc,
                    )
                )
        if seed_failures == 0:
            seed_status = "succeeded"
        elif seed_failures == len(qualified):
            seed_status = "partial" if query_status == "succeeded" else "failed"
        else:
            seed_status = "partial"

        candidates = self._fuse_candidates(snapshot, branch_hits, policy)
        all_branches_failed = (
            query_status == "failed" and seed_failures == len(qualified)
        )
        return CandidateSearchResult(
            decision=self._decision(
                snapshot,
                qualified,
                policy,
                (
                    EffectiveEmbeddingPolicy.UNAVAILABLE
                    if all_branches_failed
                    else EffectiveEmbeddingPolicy.USE_EMBEDDING
                ),
                (
                    "all_embedding_branches_failed"
                    if all_branches_failed
                    else "qualified_retrieval_seed"
                ),
            ),
            candidates=candidates,
            query_branch_status=query_status,
            seed_branch_status=seed_status,
            gap_reasons=tuple(gap_reasons),
        )

    @staticmethod
    def _belongs_to_snapshot(snapshot: QuerySnapshot, seed: RetrievalSeedSpan) -> bool:
        if seed.query_snapshot_id != snapshot.query_snapshot_id:
            return False
        if seed.index_generation not in snapshot.index_generations:
            return False
        if seed.base_index_revision != snapshot.base_index_revision:
            return False
        if not EmbeddingRetrievalService._span_within(
            snapshot.search_span,
            seed.span,
        ):
            return False
        try:
            validate_revision_scope(snapshot.scope, seed.scope)
        except RevisionMismatchError:
            return False
        return True

    def _decision(
        self,
        snapshot: QuerySnapshot,
        seeds: Sequence[RetrievalSeedSpan],
        policy: AdaptiveCandidatePolicy,
        effective_policy: EffectiveEmbeddingPolicy,
        reason_code: str,
    ) -> EmbeddingDecision:
        return EmbeddingDecision(
            requested_policy=RequestedEmbeddingPolicy.USE_EMBEDDING,
            effective_policy=effective_policy,
            reason_code=reason_code,
            query_snapshot_id=snapshot.query_snapshot_id,
            original_query_digest=snapshot.original_user_query_digest,
            scope=snapshot.scope,
            span=snapshot.search_span,
            base_index_revision=snapshot.base_index_revision,
            index_generations=snapshot.index_generations,
            query_embedding_contract_ids=tuple(
                sorted(
                    contract.query_embedding_contract_id
                    for contract in self._query_contracts_for_snapshot(snapshot).values()
                )
            ),
            retrieval_seed_ids=tuple(seed.retrieval_seed_id for seed in seeds),
            adaptive_candidate_policy_id=policy.policy_id,
            provenance=(
                "embedding_retrieval_service:v1",
                f"query_snapshot:{snapshot.query_snapshot_id}",
            ),
        )

    @staticmethod
    def _span_within(container: object, candidate: object) -> bool:
        return (
            type(container) is type(candidate)
            and candidate.start_ms >= container.start_ms
            and candidate.end_ms <= container.end_ms
        )

    @staticmethod
    def _failure_reason(prefix: str, exc: Exception) -> str:
        if isinstance(exc, CausalQAError):
            return f"{prefix}:{exc.code.value}"
        return f"{prefix}:{type(exc).__name__}"

    @staticmethod
    def _append_hits(
        branches: dict[str, list[RetrievalHit]],
        hits: Sequence[RetrievalHit],
    ) -> None:
        for hit in hits:
            branches[hit.branch_id].append(hit)

    def _query_contracts_for_snapshot(
        self,
        snapshot: QuerySnapshot,
    ) -> dict[str, QueryEmbeddingContract]:
        matching: dict[str, QueryEmbeddingContract] = {}
        for contract in self._query_contracts:
            if self._manifest_authority is None or not self._manifest_authority.is_active_query_embedding_contract(
                contract
            ):
                continue
            if contract.base_index_revision != snapshot.base_index_revision:
                continue
            if contract.index_generation not in snapshot.index_generations:
                continue
            try:
                validate_revision_scope(snapshot.scope, contract.scope)
            except RevisionMismatchError:
                continue
            matching[contract.channel] = contract
        return matching

    def _bind_query_hits(
        self,
        snapshot: QuerySnapshot,
        provider_hits: Sequence[object],
    ) -> tuple[RetrievalHit, ...]:
        query_contracts = self._query_contracts_for_snapshot(snapshot)
        if not query_contracts:
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "query branch has no controller-owned embedding contract",
            )
        bound: list[RetrievalHit] = []
        for provider_hit in provider_hits:
            if not isinstance(provider_hit, ProviderRetrievalHit):
                raise RetrievalContractMismatch(
                    ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                    "embedding providers must return ProviderRetrievalHit objects",
                    details={"actual_type": type(provider_hit).__name__},
                )
            query_contract = query_contracts.get(provider_hit.channel)
            if query_contract is None:
                raise RetrievalContractMismatch(
                    ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                    "provider returned a query channel without a controller contract",
                    details={"channel": provider_hit.channel},
                )
            hit = self._validate_provider_hit(
                snapshot,
                provider_hit,
                query_contract=query_contract,
            )
            bound.append(hit.assign_branch(f"query:original:{hit.channel}"))
        return tuple(bound)

    @staticmethod
    def _hit_contract_signature(hit: ProviderRetrievalHit) -> tuple[object, ...]:
        return (
            hit.model_id,
            hit.model_version,
            hit.dimension,
            hit.normalization,
            hit.metric,
            hit.similarity_contract_id,
            hit.index_generation,
            hit.base_index_revision,
        )

    @classmethod
    def _bind_seed_hits(
        cls,
        snapshot: QuerySnapshot,
        seed: RetrievalSeedSpan,
        provider_hits: Sequence[object],
    ) -> tuple[RetrievalHit, ...]:
        bound: list[RetrievalHit] = []
        for provider_hit in provider_hits:
            hit = cls._validate_provider_hit(snapshot, provider_hit, seed=seed)
            bound.append(
                hit.assign_branch(f"seed:{seed.retrieval_seed_id}:{hit.channel}")
            )
        return tuple(bound)

    @staticmethod
    def _validate_provider_hit(
        snapshot: QuerySnapshot,
        provider_hit: object,
        *,
        seed: RetrievalSeedSpan | None = None,
        query_contract: QueryEmbeddingContract | None = None,
    ) -> ProviderRetrievalHit:
        if not isinstance(provider_hit, ProviderRetrievalHit):
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "embedding providers must return ProviderRetrievalHit objects",
                details={"actual_type": type(provider_hit).__name__},
            )
        mismatches: list[str] = []
        try:
            validate_revision_scope(snapshot.scope, provider_hit.scope)
        except RevisionMismatchError as exc:
            mismatches.extend(exc.details.get("mismatched_fields", ("scope",)))
        if not EmbeddingRetrievalService._span_within(
            snapshot.search_span,
            provider_hit.span,
        ):
            mismatches.append("span")
        if provider_hit.index_generation not in snapshot.index_generations:
            mismatches.append("index_generation")
        if provider_hit.base_index_revision != snapshot.base_index_revision:
            mismatches.append("base_index_revision")
        if seed is not None:
            for field in (
                "channel",
                "model_id",
                "model_version",
                "dimension",
                "normalization",
                "metric",
                "similarity_contract_id",
                "index_generation",
                "base_index_revision",
            ):
                if getattr(provider_hit, field) != getattr(seed, field):
                    mismatches.append(field)
        if query_contract is not None:
            for field in (
                "channel",
                "model_id",
                "model_version",
                "dimension",
                "normalization",
                "metric",
                "similarity_contract_id",
                "index_generation",
                "base_index_revision",
            ):
                if getattr(provider_hit, field) != getattr(query_contract, field):
                    mismatches.append(field)
        if mismatches:
            raise RetrievalContractMismatch(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "provider hit is incompatible with the frozen query branch",
                details={"mismatched_fields": tuple(sorted(set(mismatches)))},
            )
        return provider_hit

    @staticmethod
    def _fuse_candidates(
        snapshot: QuerySnapshot,
        branches: dict[str, list[RetrievalHit]],
        policy: AdaptiveCandidatePolicy,
    ) -> tuple[CandidateSpan, ...]:
        selected_by_candidate: dict[str, list[RetrievalHit]] = defaultdict(list)
        best_scores: dict[str, float] = {}
        thresholds: dict[str, float] = {}
        truncated = False
        for branch_name, hits in branches.items():
            selection = select_eligible_hits(hits, policy)
            if selection.best_score is not None:
                best_scores[branch_name] = selection.best_score
            if selection.dynamic_threshold is not None:
                thresholds[branch_name] = selection.dynamic_threshold
            truncated = truncated or selection.probe_truncated or bool(
                selection.qualified_but_not_scheduled
            )
            for hit in selection.eligible:
                selected_by_candidate[hit.candidate_id].append(hit)

        candidates: list[CandidateSpan] = []
        for candidate_id, hits in selected_by_candidate.items():
            candidate_span = hits[0].span
            if any(hit.span != candidate_span for hit in hits[1:]):
                raise RetrievalContractMismatch(
                    ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                    "one candidate_id cannot identify multiple global PTS spans",
                    details={"candidate_id": candidate_id},
                )
            query_hits = [hit for hit in hits if hit.branch_id.startswith("query:")]
            seed_hits = [hit for hit in hits if not hit.branch_id.startswith("query:")]
            query_fusion = sum(1.0 / (60 + hit.rank) for hit in query_hits)
            seed_vote = min(
                policy.seed_total_weight_cap,
                max((1.0 / (60 + hit.rank) for hit in seed_hits), default=0.0),
            )
            candidates.append(
                CandidateSpan(
                    candidate_id=candidate_id,
                    scope=snapshot.scope,
                    span=candidate_span,
                    base_index_revision=snapshot.base_index_revision,
                    index_generations=snapshot.index_generations,
                    branch_contract_digests={
                        hit.branch_id: sha256_digest(
                            {
                                "channel": hit.channel,
                                "model_id": hit.model_id,
                                "model_version": hit.model_version,
                                "dimension": hit.dimension,
                                "normalization": hit.normalization,
                                "metric": hit.metric,
                                "similarity_contract_id": hit.similarity_contract_id,
                                "index_generation": hit.index_generation,
                                "base_index_revision": hit.base_index_revision,
                            }
                        )
                        for hit in hits
                    },
                    query_raw_scores={hit.branch_id: hit.raw_score for hit in query_hits},
                    query_calibrated_scores={
                        hit.branch_id: hit.calibrated_score for hit in query_hits
                    },
                    query_ranks={hit.branch_id: hit.rank for hit in query_hits},
                    seed_raw_scores={hit.branch_id: hit.raw_score for hit in seed_hits},
                    seed_calibrated_scores={
                        hit.branch_id: hit.calibrated_score for hit in seed_hits
                    },
                    seed_ranks={hit.branch_id: hit.rank for hit in seed_hits},
                    branch_best_scores=best_scores,
                    branch_dynamic_thresholds=thresholds,
                    eligibility_refs=tuple(sorted(hit.branch_id for hit in hits)),
                    query_fusion_score=query_fusion,
                    seed_rank_vote=seed_vote,
                    retrieval_score=query_fusion + seed_vote,
                    adaptive_candidate_policy_id=policy.policy_id,
                    qualified_count=len(hits),
                    truncation_status="qualified_range_incomplete" if truncated else "complete",
                    coverage_complete=not truncated,
                    provenance=tuple(
                        sorted(
                            {
                                "embedding_retrieval_service:v1",
                                *(ref for hit in hits for ref in hit.provenance),
                            }
                        )
                    ),
                )
            )
        return tuple(
            sorted(candidates, key=lambda item: (-item.retrieval_score, item.candidate_id))
        )


__all__ = ["EmbeddingRetrievalService", "EmbeddingSearchPort"]
