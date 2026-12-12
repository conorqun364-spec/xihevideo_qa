from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from typing import Iterable

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter
from xihevideo_causal_qa.tools.causal.contracts import (
    LocalizationObservation,
    LocalizationRequest,
    LocalizationResult,
    ProviderGap,
    ProviderLocalizationObservation,
    TrustedQueryContext,
)


LOCATOR_ROLE_ORDER = ("action", "task", "object", "ocr", "asr", "sound")


def _overlap_ratio(first: ProviderLocalizationObservation, second: ProviderLocalizationObservation) -> float:
    intersection = max(
        0,
        min(first.span.end_ms, second.span.end_ms)
        - max(first.span.start_ms, second.span.start_ms),
    )
    shortest = min(
        first.span.end_ms - first.span.start_ms,
        second.span.end_ms - second.span.start_ms,
    )
    return intersection / shortest if shortest else 0.0


class LocalizationFacade:
    def __init__(self, adapters: Iterable[MappingLocalizationAdapter]) -> None:
        frozen = tuple(adapters)
        roles = tuple(adapter.locator_role for adapter in frozen)
        if len(roles) != len(set(roles)):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "only one production adapter may own each localization role",
            )
        self._adapters = frozen

    def locate_video_candidates(
        self,
        request: LocalizationRequest,
        context: TrustedQueryContext,
    ) -> LocalizationResult:
        if "locate_video_candidates" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "localization tool is not allowed")
        requested = frozenset(request.locator_roles or context.allowed_locator_roles)
        if not requested.issubset(context.allowed_locator_roles):
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "locator role is outside the trusted allowlist")
        selected = tuple(
            adapter for adapter in self._adapters if adapter.locator_role in requested
        )
        observations: list[ProviderLocalizationObservation] = []
        gaps: list[ProviderGap] = []
        adapters_by_role = {
            adapter.locator_role: adapter for adapter in self._adapters
        }
        for role in requested:
            if role not in adapters_by_role:
                gaps.append(
                    ProviderGap(
                        provider_id="localization-registry",
                        locator_role=role,
                        reason_code="provider_not_configured",
                        retryable=False,
                    )
                )
        completed_batches: dict[str, tuple[ProviderLocalizationObservation, ...]] = {}
        if selected:
            with ThreadPoolExecutor(max_workers=len(selected)) as executor:
                futures = {
                    executor.submit(copy_context().run, adapter.locate, request, context): adapter
                    for adapter in selected
                }
                for future in as_completed(futures):
                    adapter = futures[future]
                    try:
                        batch = tuple(future.result())
                        completed_batches[adapter.locator_role] = batch
                        if not batch:
                            gaps.append(
                                ProviderGap(
                                    provider_id=adapter.provider_id,
                                    locator_role=adapter.locator_role,
                                    reason_code="no_observations",
                                    retryable=False,
                                )
                            )
                        elif any(
                            not observation.coverage_complete
                            for observation in batch
                        ):
                            gaps.append(
                                ProviderGap(
                                    provider_id=adapter.provider_id,
                                    locator_role=adapter.locator_role,
                                    reason_code="coverage_incomplete",
                                    retryable=False,
                                )
                            )
                        observations.extend(batch)
                    except TimeoutError:
                        gaps.append(
                            ProviderGap(
                                provider_id=adapter.provider_id,
                                locator_role=adapter.locator_role,
                                reason_code="timeout",
                                retryable=True,
                            )
                        )
                    except ContractError:
                        gaps.append(
                            ProviderGap(
                                provider_id=adapter.provider_id,
                                locator_role=adapter.locator_role,
                                reason_code="contract_invalid",
                                retryable=False,
                            )
                        )
                    except Exception:
                        gaps.append(
                            ProviderGap(
                                provider_id=adapter.provider_id,
                                locator_role=adapter.locator_role,
                                reason_code="provider_unavailable",
                                retryable=True,
                            )
                        )
        ranked = self._rank_and_suppress(observations)
        ranked_roles = {
            observation.locator_role for observation, _score in ranked
        }
        gapped_roles = {gap.locator_role for gap in gaps}
        for role, batch in completed_batches.items():
            if batch and role not in ranked_roles and role not in gapped_roles:
                gaps.append(
                    ProviderGap(
                        provider_id=adapters_by_role[role].provider_id,
                        locator_role=role,
                        reason_code="no_valid_seed",
                        retryable=False,
                    )
                )
        final_observations: list[LocalizationObservation] = []
        seeds = []
        for provider_observation, normalized_score in ranked:
            source_id = "locator-source-" + sha256_digest((
                provider_observation.provider_id,
                provider_observation.locator_role,
                provider_observation.source_observation_id,
            )).split(":", 1)[1]
            source_provenance = (*provider_observation.provenance,
                                 f"provider:{provider_observation.provider_id}",
                                 f"provider-source:{provider_observation.source_observation_id}")
            receipt = context.localization_observation_authority.issue_receipt(
                source_observation_id=source_id,
                span=provider_observation.span,
                channel=provider_observation.channel,
                model_id=provider_observation.model_id,
                model_version=provider_observation.model_version,
                dimension=provider_observation.dimension,
                normalization=provider_observation.normalization,
                metric=provider_observation.metric,
                similarity_contract_id=provider_observation.similarity_contract_id,
                index_generation=provider_observation.index_generation,
                quality_score=normalized_score,
                coverage_complete=provider_observation.coverage_complete,
                provenance=source_provenance,
            )
            seed = context.localization_seed_authority.issue_seed(receipt)
            final_observations.append(
                LocalizationObservation(
                    source_observation_id=source_id,
                    locator_role=provider_observation.locator_role,
                    scope=context.scope,
                    span=provider_observation.span,
                    subject=provider_observation.subject,
                    object_ref=provider_observation.object_ref,
                    raw_score=provider_observation.raw_score,
                    normalized_score=normalized_score,
                    coverage_complete=provider_observation.coverage_complete,
                    source_checksum=provider_observation.source_checksum,
                    receipt_id=receipt.receipt_id,
                    provenance=source_provenance,
                )
            )
            seeds.append(seed)

        order = {role: index for index, role in enumerate(LOCATOR_ROLE_ORDER)}
        paired = sorted(
            zip(final_observations, seeds),
            key=lambda pair: (
                order.get(pair[0].locator_role, len(order)),
                pair[0].span.start_ms,
                pair[0].source_observation_id,
            )
        )
        final_observations = [pair[0] for pair in paired]
        sorted_seeds = tuple(pair[1] for pair in paired)
        if (len({seed.retrieval_seed_id for seed in sorted_seeds}) != len(sorted_seeds)
                or len({item.source_observation_id for item in final_observations}) != len(final_observations)):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, "duplicate localization seed identity")
        gaps.sort(key=lambda gap: (order.get(gap.locator_role, len(order)), gap.provider_id))
        if final_observations:
            status = ExecutionStatus.PARTIAL if gaps else ExecutionStatus.SUCCEEDED
            error_code = None
        else:
            status = ExecutionStatus.PROVIDER_UNAVAILABLE
            error_code = ErrorCode.LOCALIZATION_UNAVAILABLE
        return LocalizationResult(
            status=status,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            localization_observations=tuple(final_observations),
            retrieval_seeds=sorted_seeds,
            gaps=tuple(gaps),
            error_code=error_code,
            provenance=(
                "localization_facade:v1",
                f"query_snapshot:{context.snapshot.query_snapshot_id}",
            ),
        )

    @staticmethod
    def _rank_and_suppress(
        observations: Iterable[ProviderLocalizationObservation],
    ) -> tuple[tuple[ProviderLocalizationObservation, float], ...]:
        by_role: dict[str, list[ProviderLocalizationObservation]] = defaultdict(list)
        for observation in observations:
            by_role[observation.locator_role].append(observation)
        selected: list[tuple[ProviderLocalizationObservation, float]] = []
        for role, role_observations in by_role.items():
            ordered = sorted(
                role_observations,
                key=lambda item: (-item.raw_score, item.span.start_ms, item.source_observation_id),
            )
            kept: list[ProviderLocalizationObservation] = []
            for rank, observation in enumerate(ordered, start=1):
                if any(
                    existing.subject == observation.subject
                    and existing.object_ref == observation.object_ref
                    and _overlap_ratio(existing, observation) >= 0.8
                    for existing in kept
                ):
                    continue
                kept.append(observation)
                normalized = (
                    min(1.0, observation.raw_score + 1.0 / (60 + rank))
                    if observation.raw_score > 0.0
                    else 0.0
                )
                if observation.coverage_complete and normalized > 0.0:
                    selected.append((observation, normalized))
        return tuple(selected)


def locate_video_candidates(
    request: LocalizationRequest,
    context: TrustedQueryContext,
    *,
    facade: LocalizationFacade,
) -> LocalizationResult:
    return facade.locate_video_candidates(request, context)


__all__ = ["LOCATOR_ROLE_ORDER", "LocalizationFacade", "locate_video_candidates"]
