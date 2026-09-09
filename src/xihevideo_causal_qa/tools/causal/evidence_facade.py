from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope
from xihevideo_causal_qa.tools.causal.contracts import (
    CausalEvidencePacket,
    CausalEvidenceRequest,
    SufficiencyDecision,
    TemporalEvidenceRequest,
    TemporalEvidenceResult,
    TrustedQueryContext,
    require_facade_status,
)


_CAUSAL_FIELDS = frozenset(
    {
        "status",
        "before",
        "target",
        "after",
        "coverage_complete",
        "gaps",
        "evidence_refs",
        "provenance",
    }
)
_TEMPORAL_FIELDS = frozenset(
    {
        "status",
        "before",
        "after",
        "coverage_complete",
        "gaps",
        "evidence_refs",
        "provenance",
    }
)


def _validate_payload(payload: Mapping[str, Any], fields: frozenset[str]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "evidence result must be a mapping")
    actual = set(payload)
    if actual != fields:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "evidence result violates its field ownership whitelist",
            details={
                "missing_fields": tuple(sorted(fields - actual)),
                "forbidden_fields": tuple(sorted(actual - fields)),
            },
        )
    return dict(payload)


def _require_coverage_complete(payload: Mapping[str, Any]) -> bool:
    value = payload["coverage_complete"]
    if type(value) is not bool:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "evidence coverage_complete must be boolean",
        )
    return value


class EvidenceFacade:
    def __init__(
        self,
        *,
        causal_provider: Callable[[CausalEvidenceRequest, TrustedQueryContext], Mapping[str, Any]],
        temporal_provider: Callable[[TemporalEvidenceRequest, TrustedQueryContext], Mapping[str, Any]],
    ) -> None:
        if not callable(causal_provider) or not callable(temporal_provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "evidence providers must be callable")
        self._causal_provider = causal_provider
        self._temporal_provider = temporal_provider

    def retrieve_causal_evidence(
        self,
        request: CausalEvidenceRequest,
        context: TrustedQueryContext,
    ) -> CausalEvidencePacket:
        if "retrieve_causal_evidence" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "causal evidence is not allowed")
        payload = _validate_payload(self._causal_provider(request, context), _CAUSAL_FIELDS)
        provider_coverage_complete = _require_coverage_complete(payload)
        before = tuple(payload["before"])
        target = tuple(payload["target"])
        after = tuple(payload["after"])
        gaps = list(payload["gaps"])
        if not before and "before_missing" not in gaps:
            gaps.append("before_missing")
        if not target and "target_missing" not in gaps:
            gaps.append("target_missing")
        if not after and "after_missing" not in gaps:
            gaps.append("after_missing")
        status = require_facade_status(payload["status"])
        if status is not ExecutionStatus.SUCCEEDED and not gaps:
            gaps.append(f"provider_status:{status.value}")
        gaps = list(dict.fromkeys(gaps))
        complete = (
            status is ExecutionStatus.SUCCEEDED
            and provider_coverage_complete
            and bool(before and target and after)
            and not gaps
        )
        if not complete and status is ExecutionStatus.SUCCEEDED:
            status = ExecutionStatus.PARTIAL
        return CausalEvidencePacket(
            target_occurrence_id=request.target_occurrence_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=status,
            before=before,
            target=target,
            after=after,
            coverage_complete=complete,
            gaps=tuple(gaps),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("evidence_facade:v1", *tuple(payload["provenance"])))),
        )

    def search_temporal_evidence(
        self,
        request: TemporalEvidenceRequest,
        context: TrustedQueryContext,
    ) -> TemporalEvidenceResult:
        if "search_temporal_evidence" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "temporal evidence is not allowed")
        payload = _validate_payload(self._temporal_provider(request, context), _TEMPORAL_FIELDS)
        provider_coverage_complete = _require_coverage_complete(payload)
        status = require_facade_status(payload["status"])
        gaps = list(payload["gaps"])
        if status is not ExecutionStatus.SUCCEEDED and not gaps:
            gaps.append(f"provider_status:{status.value}")
        if not provider_coverage_complete and not gaps:
            gaps.append("coverage_incomplete")
        gaps = list(dict.fromkeys(gaps))
        coverage_complete = (
            status is ExecutionStatus.SUCCEEDED
            and provider_coverage_complete
            and not gaps
        )
        if not coverage_complete and status is ExecutionStatus.SUCCEEDED:
            status = ExecutionStatus.PARTIAL
        return TemporalEvidenceResult(
            anchor_occurrence_id=request.anchor_occurrence_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=status,
            before=tuple(payload["before"]),
            after=tuple(payload["after"]),
            coverage_complete=coverage_complete,
            gaps=tuple(gaps),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("evidence_facade:v1", *tuple(payload["provenance"])))),
        )

    @staticmethod
    def check_causal_sufficiency(
        packet: CausalEvidencePacket,
        context: TrustedQueryContext,
    ) -> SufficiencyDecision:
        if "check_causal_sufficiency" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "sufficiency check is not allowed")
        validate_revision_scope(context.scope, packet.scope)
        if packet.query_snapshot_id != context.snapshot.query_snapshot_id:
            raise ContractError(ErrorCode.REVISION_MISMATCH, "causal packet belongs to another query snapshot")
        missing: list[str] = []
        if packet.status is not ExecutionStatus.SUCCEEDED:
            missing.append("status_not_succeeded")
        if packet.coverage_complete is not True:
            missing.append("coverage_incomplete")
        missing.extend(
            name
            for name, rows in (
                ("before", packet.before),
                ("target", packet.target),
                ("after", packet.after),
            )
            if not rows
        )
        missing.extend(packet.gaps)
        missing_requirements = tuple(dict.fromkeys(missing))
        sufficient = not missing_requirements
        return SufficiencyDecision(
            query_snapshot_id=packet.query_snapshot_id,
            scope=packet.scope,
            sufficient=sufficient,
            reason_code=(
                "causal_evidence_sufficient"
                if sufficient
                else ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value
            ),
            evidence_refs=packet.evidence_refs,
            missing_requirements=missing_requirements,
            provenance=("sufficiency_policy:v1", f"query_snapshot:{packet.query_snapshot_id}"),
        )


def retrieve_causal_evidence(request, context, *, facade: EvidenceFacade):
    return facade.retrieve_causal_evidence(request, context)


def search_temporal_evidence(request, context, *, facade: EvidenceFacade):
    return facade.search_temporal_evidence(request, context)


def check_causal_sufficiency(packet, context, *, facade: EvidenceFacade):
    return facade.check_causal_sufficiency(packet, context)


__all__ = [
    "EvidenceFacade",
    "check_causal_sufficiency",
    "retrieve_causal_evidence",
    "search_temporal_evidence",
]
