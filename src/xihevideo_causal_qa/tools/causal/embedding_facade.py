from __future__ import annotations

from typing import Sequence

from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    CandidateSearchResult,
    RetrievalSeedSpan,
    EmbeddingDecision,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService
from xihevideo_causal_qa.tools.causal.contracts import (
    EmbeddingInvocationAudit,
    EmbeddingSearchRequest,
    ExpansionRequest,
    TrustedQueryContext,
)


class EmbeddingFacade:
    def __init__(
        self,
        service: EmbeddingRetrievalService,
        policy: AdaptiveCandidatePolicy,
        *,
        known_seeds: Sequence[RetrievalSeedSpan] = (),
    ) -> None:
        if not isinstance(service, EmbeddingRetrievalService) or not isinstance(
            policy,
            AdaptiveCandidatePolicy,
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "embedding facade requires the frozen retrieval service and policy",
            )
        seeds = tuple(known_seeds)
        seed_ids = tuple(seed.retrieval_seed_id for seed in seeds)
        if len(seed_ids) != len(set(seed_ids)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "known retrieval seed ids must be unique")
        self._service = service
        self._policy = policy
        self._known_seeds = {seed.retrieval_seed_id: seed for seed in seeds}
        self._audit_records: list[EmbeddingInvocationAudit] = []
        self._results: dict[str, CandidateSearchResult] = {}

    @property
    def service(self) -> EmbeddingRetrievalService:
        return self._service

    @property
    def audit_records(self) -> tuple[EmbeddingInvocationAudit, ...]:
        return tuple(self._audit_records)

    def register_seeds(self, seeds, context):
        for seed in seeds:
            if not context.localization_seed_authority.is_issued_seed(seed) or not seed.qualified:
                raise ContractError(ErrorCode.RETRIEVAL_CONTRACT_MISMATCH, 'only fresh root-issued seeds can expand')
            self._known_seeds[seed.retrieval_seed_id] = seed

    def result_for(self, request_id):
        try:
            return self._results[request_id]
        except KeyError as exc:
            raise ContractError(ErrorCode.REPLAY_INCOMPLETE, 'embedding facade did not execute this request') from exc

    @property
    def policy(self):
        return self._policy

    def search_video_embeddings(
        self,
        request: EmbeddingSearchRequest,
        context: TrustedQueryContext,
    ) -> CandidateSearchResult:
        self._require_allowed("search_video_embeddings", context)
        result = self._service.search_video_embeddings(context.snapshot, self._policy)
        self._record(
            request.request_id,
            "search_video_embeddings",
            (),
            result,
            context,
        )
        return result

    def expand_similar_occurrences(
        self,
        request: ExpansionRequest,
        context: TrustedQueryContext,
    ) -> CandidateSearchResult:
        self._require_allowed("expand_similar_occurrences", context)
        selected = tuple(
            seed
            for seed_id in request.retrieval_seed_ids
            if (seed := self._known_seeds.get(seed_id)) is not None
            and context.localization_seed_authority.is_issued_seed(seed)
            and seed.qualified
        )
        if not selected:
            snapshot = context.snapshot
            decision = EmbeddingDecision('use_embedding', 'unavailable', 'no_qualified_retrieval_seed',
                snapshot.query_snapshot_id, snapshot.original_user_query_digest, snapshot.scope, snapshot.search_span,
                snapshot.base_index_revision, snapshot.index_generations, (), (), self._policy.policy_id,
                ('embedding_facade:no-qualified-seed',))
            result = CandidateSearchResult(decision, (), 'not_started', 'not_started', ('localization_seed_unavailable',))
        else:
            result = self._service.expand_similar_occurrences(
                context.snapshot,
                selected,
                self._policy,
            )
        self._record(
            request.request_id,
            "expand_similar_occurrences",
            tuple(seed.retrieval_seed_id for seed in selected),
            result,
            context,
        )
        return result

    @staticmethod
    def _require_allowed(name: str, context: TrustedQueryContext) -> None:
        if name not in context.allowed_tool_names:
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "embedding facade is outside the trusted tool allowlist",
                details={"canonical_tool_name": name},
            )

    def _record(
        self,
        request_id: str,
        canonical_tool_name: str,
        seed_ids: tuple[str, ...],
        result: CandidateSearchResult,
        context: TrustedQueryContext,
    ) -> None:
        self._audit_records.append(
            EmbeddingInvocationAudit(
                request_id=request_id,
                canonical_tool_name=canonical_tool_name,
                query_snapshot_id=context.snapshot.query_snapshot_id,
                original_query_digest=context.snapshot.original_user_query_digest,
                index_generations=context.snapshot.index_generations,
                retrieval_seed_ids=seed_ids,
                gap_reasons=result.gap_reasons,
            )
        )
        self._results[request_id] = result


def search_video_embeddings(
    request: EmbeddingSearchRequest,
    context: TrustedQueryContext,
    *,
    facade: EmbeddingFacade,
) -> CandidateSearchResult:
    return facade.search_video_embeddings(request, context)


def expand_similar_occurrences(
    request: ExpansionRequest,
    context: TrustedQueryContext,
    *,
    facade: EmbeddingFacade,
) -> CandidateSearchResult:
    return facade.expand_similar_occurrences(request, context)


__all__ = [
    "EmbeddingFacade",
    "expand_similar_occurrences",
    "search_video_embeddings",
]
