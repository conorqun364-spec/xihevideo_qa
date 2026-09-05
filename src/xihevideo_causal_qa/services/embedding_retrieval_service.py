from __future__ import annotations

from collections import defaultdict
from typing import Protocol, Sequence

from xihevideo_causal_qa.query.causal.contracts import QuerySnapshot
from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    CandidateSearchResult,
    CandidateSpan,
    EffectiveEmbeddingPolicy,
    EmbeddingDecision,
    RequestedEmbeddingPolicy,
    RetrievalHit,
    RetrievalSeedSpan,
    select_eligible_hits,
)
from xihevideo_causal_qa.services.revision_contracts import RevisionMismatchError, validate_revision_scope


class EmbeddingSearchPort(Protocol):
    def search_query(
        self,
        snapshot: QuerySnapshot,
        policy: AdaptiveCandidatePolicy,
    ) -> Sequence[RetrievalHit]: ...

    def search_seed(
        self,
        snapshot: QuerySnapshot,
        seed: RetrievalSeedSpan,
        policy: AdaptiveCandidatePolicy,
    ) -> Sequence[RetrievalHit]: ...


class EmbeddingRetrievalService:
    def __init__(self, port: EmbeddingSearchPort) -> None:
        self._port = port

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
        branch_hits: dict[str, tuple[RetrievalHit, ...]] = {}
        try:
            query_hits = tuple(self._port.search_query(snapshot, policy))
            branch_hits["query"] = query_hits
            query_status = "succeeded"
        except Exception as exc:
            query_status = "failed"
            gap_reasons.append(f"query_branch:{type(exc).__name__}")

        seed_failures = 0
        for seed in qualified:
            try:
                branch_hits[f"seed:{seed.retrieval_seed_id}"] = tuple(
                    self._port.search_seed(snapshot, seed, policy)
                )
            except Exception as exc:
                seed_failures += 1
                gap_reasons.append(
                    f"seed_branch:{seed.retrieval_seed_id}:{type(exc).__name__}"
                )
        if seed_failures == 0:
            seed_status = "succeeded"
        elif seed_failures == len(qualified):
            seed_status = "partial" if query_status == "succeeded" else "failed"
        else:
            seed_status = "partial"

        candidates = self._fuse_candidates(branch_hits, policy)
        return CandidateSearchResult(
            decision=self._decision(
                snapshot,
                qualified,
                policy,
                EffectiveEmbeddingPolicy.USE_EMBEDDING,
                "qualified_retrieval_seed",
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
        try:
            validate_revision_scope(snapshot.scope, seed.scope)
        except RevisionMismatchError:
            return False
        return True

    @staticmethod
    def _decision(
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
            retrieval_seed_ids=tuple(seed.retrieval_seed_id for seed in seeds),
            adaptive_candidate_policy_id=policy.policy_id,
        )

    @staticmethod
    def _fuse_candidates(
        branches: dict[str, tuple[RetrievalHit, ...]],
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
                    provenance=("embedding_retrieval_service:v1",),
                )
            )
        return tuple(
            sorted(candidates, key=lambda item: (-item.retrieval_score, item.candidate_id))
        )


__all__ = ["EmbeddingRetrievalService", "EmbeddingSearchPort"]
