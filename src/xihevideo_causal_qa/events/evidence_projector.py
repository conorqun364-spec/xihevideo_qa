from __future__ import annotations

from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.events.observation import (
    EvidenceArtifact,
    EvidenceModality,
    EvidenceSpan,
)
from xihevideo_causal_qa.events.provider_projection import ProjectionContext
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


def _items(payload: Mapping[str, Any], provider_name: str) -> tuple[Mapping[str, Any], ...]:
    if "evidence" in payload:
        key = "evidence"
    elif "actions" in payload:
        key = "actions"
    elif "candidate_segments" in payload:
        key = "candidate_segments"
    elif "detections" in payload:
        key = "detections"
    elif "segments" in payload:
        key = "segments"
    else:
        return ()
    raw = payload.get(key, ())
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            f"{key} must be an array",
            details={"reason_code": "projection_invalid", "field": key},
        )
    resolved = tuple(raw)
    if any(not isinstance(item, Mapping) for item in resolved):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            f"{key} must contain objects",
            details={"reason_code": "projection_invalid", "field": key},
        )
    return resolved


def _default_modality(provider_name: str) -> EvidenceModality:
    try:
        return EvidenceModality(provider_name)
    except ValueError:
        return EvidenceModality.VLM


def project_evidence(
    provider_name: str,
    payload: Mapping[str, Any],
    context: ProjectionContext,
) -> tuple[EvidenceSpan, ...]:
    if not isinstance(payload, Mapping) or not isinstance(context, ProjectionContext):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "evidence projection requires typed payload and context",
        )
    if provider_name != context.provider_name:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "provider name differs from the frozen projection context",
            details={"reason_code": "provider_context_mismatch"},
        )
    default_modality = _default_modality(provider_name)
    source_schema_version = str(
        payload.get("schema_version", context.source_schema_version)
    )
    spans: list[EvidenceSpan] = []
    for index, item in enumerate(_items(payload, provider_name)):
        local_start = item.get("local_start_ms", item.get("start_ms"))
        local_end = item.get("local_end_ms", item.get("end_ms"))
        try:
            modality = EvidenceModality(item.get("modality", default_modality.value))
        except ValueError as exc:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "evidence modality is unsupported",
                details={
                    "reason_code": "projection_invalid",
                    "modality": item.get("modality"),
                },
            ) from exc
        root_seed = item.get("root_family_seed") or item.get("source_ref") or (
            f"{context.raw_artifact_ref.artifact_id}:{modality.value}:{index}"
        )
        evidence_artifact = EvidenceArtifact(
            artifact=context.raw_artifact_ref,
            modality=modality,
            local_start_ms=local_start,
            local_end_ms=local_end,
            source_model=context.source_model,
            model_version=context.model_version,
            source_schema_version=source_schema_version,
            root_family_seed=str(root_seed),
            provenance=tuple(
                dict.fromkeys(
                    (
                        *context.provenance,
                        f"provider-item:{index}",
                        f"modality:{modality.value}",
                    )
                )
            ),
        )
        spans.append(EvidenceSpan.from_artifact(evidence_artifact, context.mapping))
    return tuple(spans)


__all__ = ["project_evidence"]
