from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    LocalizationRequest,
    ProviderLocalizationObservation,
    TrustedQueryContext,
)


FORBIDDEN_PROVIDER_FIELDS = frozenset(
    {
        "tenant_id",
        "organization_id",
        "video_id",
        "revision_id",
        "timeline_version",
        "confirmed",
        "event_status",
        "causal_edge",
        "answer",
        "final_answer",
    }
)


class MappingLocalizationAdapter:
    locator_role = ""

    def __init__(
        self,
        provider_id: str,
        provider: Callable[[LocalizationRequest, TrustedQueryContext], Sequence[Mapping[str, Any]]],
    ) -> None:
        if not provider_id or not callable(provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "localization provider is invalid")
        self.provider_id = provider_id
        self._provider = provider

    def locate(
        self,
        request: LocalizationRequest,
        context: TrustedQueryContext,
    ) -> tuple[ProviderLocalizationObservation, ...]:
        raw_items = tuple(self._provider(request, context))
        observations: list[ProviderLocalizationObservation] = []
        for raw in raw_items:
            if not isinstance(raw, Mapping):
                raise ContractError(ErrorCode.CONTRACT_INVALID, "provider observations must be mappings")
            forbidden = FORBIDDEN_PROVIDER_FIELDS.intersection(raw)
            if forbidden:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "localization providers cannot write trusted or promoted fields",
                    details={"forbidden_fields": tuple(sorted(forbidden))},
                )
            required = {
                "source_observation_id",
                "start_ms",
                "end_ms",
                "subject",
                "raw_score",
                "channel",
                "model_id",
                "model_version",
                "dimension",
                "normalization",
                "metric",
                "similarity_contract_id",
                "index_generation",
                "coverage_complete",
                "source_checksum",
                "provenance",
            }
            missing = tuple(sorted(required.difference(raw)))
            if missing:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "localization provider observation is incomplete",
                    details={"missing_fields": missing},
                )
            if raw["source_checksum"] != context.scope.source_checksum:
                raise ContractError(ErrorCode.REVISION_MISMATCH, "provider checksum does not match query scope")
            observation = ProviderLocalizationObservation(
                provider_id=self.provider_id,
                locator_role=self.locator_role,
                source_observation_id=raw["source_observation_id"],
                span=GlobalTimeSpan(raw["start_ms"], raw["end_ms"]),
                subject=raw["subject"],
                object_ref=raw.get("object_ref"),
                raw_score=raw["raw_score"],
                channel=raw["channel"],
                model_id=raw["model_id"],
                model_version=raw["model_version"],
                dimension=raw["dimension"],
                normalization=raw["normalization"],
                metric=raw["metric"],
                similarity_contract_id=raw["similarity_contract_id"],
                index_generation=raw["index_generation"],
                coverage_complete=raw["coverage_complete"],
                source_checksum=raw["source_checksum"],
                provenance=tuple(raw["provenance"]),
            )
            if observation.index_generation not in context.snapshot.index_generations:
                raise ContractError(ErrorCode.RETRIEVAL_CONTRACT_MISMATCH, "provider generation is not active")
            if not (
                context.snapshot.search_span.start_ms <= observation.span.start_ms
                and observation.span.end_ms <= context.snapshot.search_span.end_ms
            ):
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, "provider span is outside the query timeline")
            observations.append(observation)
        return tuple(observations)


__all__ = ["FORBIDDEN_PROVIDER_FIELDS", "MappingLocalizationAdapter"]
