from __future__ import annotations

from typing import Any, Mapping

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


_OBSERVATION_FORBIDDEN_FIELDS = frozenset(
    {
        "answer",
        "causal_edge",
        "causal_probability",
        "confirmed",
        "event_confidence",
        "excluded",
        "verification_status",
    }
)

_VERIFIER_FIELDS = frozenset(
    {
        "action_type",
        "conflict_summary",
        "contradicting_evidence_ids",
        "coverage",
        "object_refs",
        "observation_ids",
        "provenance",
        "required_fields_coverage",
        "status",
        "subject_refs",
        "supporting_evidence_ids",
        "verification_aggregate_id",
        "verification_status",
        "verifier_model_version",
    }
)

_BOUNDARY_REFINER_FIELDS = frozenset(
    {
        "boundary_precision",
        "boundary_refinement_result_id",
        "original_end_ms",
        "original_start_ms",
        "provenance",
        "reason_code",
        "refined_end_ms",
        "refined_start_ms",
        "refiner_model_version",
        "status",
        "temporal_evidence_refs",
    }
)

_MERGE_PROFILE_FIELDS = frozenset(
    {
        "action_category",
        "ambiguity_margin",
        "boundary_refinement_profile",
        "clustering_algorithm",
        "hard_cut_policy",
        "maximum_merged_duration_ms",
        "max_gap_ms",
        "minimum_containment",
        "minimum_medoid_consistency",
        "minimum_tiou",
        "object_continuity_policy",
        "profile_id",
        "replay_policy",
        "required_verifier",
        "state_transition_policy",
        "subject_continuity_required",
        "trajectory_continuity_threshold",
        "version",
    }
)


def _require_mapping(payload: object, owner: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            f"{owner} payload must be a mapping",
            details={"owner": owner},
        )
    return payload


def _reject_fields(owner: str, fields: set[str]) -> None:
    if not fields:
        return
    raise ContractError(
        ErrorCode.OBSERVATION_INVALID,
        f"{owner} attempted to write fields outside its authority",
        details={
            "owner": owner,
            "forbidden_fields": tuple(sorted(fields)),
            "reason_code": "field_ownership_violation",
        },
    )


def validate_observation_payload(payload: Mapping[str, Any]) -> None:
    resolved = _require_mapping(payload, "provider_observation")
    _reject_fields(
        "provider_observation",
        set(resolved).intersection(_OBSERVATION_FORBIDDEN_FIELDS),
    )


def validate_verifier_payload(payload: Mapping[str, Any]) -> None:
    resolved = _require_mapping(payload, "verifier")
    _reject_fields("verifier", set(resolved).difference(_VERIFIER_FIELDS))


def validate_boundary_refiner_payload(payload: Mapping[str, Any]) -> None:
    resolved = _require_mapping(payload, "boundary_refiner")
    _reject_fields(
        "boundary_refiner",
        set(resolved).difference(_BOUNDARY_REFINER_FIELDS),
    )


def validate_merge_profile_payload(payload: Mapping[str, Any]) -> None:
    resolved = _require_mapping(payload, "action_merge_profile")
    _reject_fields(
        "action_merge_profile",
        set(resolved).difference(_MERGE_PROFILE_FIELDS),
    )
    missing = _MERGE_PROFILE_FIELDS.difference(resolved)
    if missing:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "action merge profile is missing required immutable fields",
            details={
                "owner": "action_merge_profile",
                "missing_fields": tuple(sorted(missing)),
                "reason_code": "merge_profile_incomplete",
            },
        )


__all__ = [
    "validate_boundary_refiner_payload",
    "validate_merge_profile_payload",
    "validate_observation_payload",
    "validate_verifier_payload",
]
