"""Issue Phase 3C occurrences into the Phase 2 query authority boundary.

The storage and query layers intentionally use different ``EventOccurrence``
types.  This module is the only supported conversion path: it validates the
stored revision, checks the frozen query scope, and asks a root-issued Phase 2
authority to create the query-layer object.
"""

from __future__ import annotations

from collections.abc import Sequence

from xihevideo_causal_qa.events.canonical_event import (
    EventOccurrence as StorageEventOccurrence,
    OccurrenceStaleStatus as StorageStaleStatus,
)
from xihevideo_causal_qa.events.observation import VerificationStatus
from xihevideo_causal_qa.query.causal.contracts import (
    EventOccurrence as QueryEventOccurrence,
    OccurrenceVerificationAuthority,
    QuerySnapshot,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


def _authority_context(authority: object) -> tuple[OccurrenceVerificationAuthority, QuerySnapshot]:
    if (
        type(authority) is not OccurrenceVerificationAuthority
        or not authority.is_root_issued_authority()
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "query occurrence issuance requires a root-issued occurrence authority",
        )
    snapshot = getattr(authority, "snapshot", None)
    if not isinstance(snapshot, QuerySnapshot):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence authority is missing its frozen query snapshot",
        )
    return authority, snapshot


def _validate_storage_occurrence(
    occurrence: StorageEventOccurrence,
    snapshot: QuerySnapshot,
) -> None:
    if not isinstance(occurrence, StorageEventOccurrence):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "storage-to-query issuance requires a Phase 3C occurrence",
        )
    if occurrence.verification_status is not VerificationStatus.CONFIRMED:
        raise ContractError(
            ErrorCode.CANDIDATE_UNVERIFIED,
            "only confirmed storage occurrences may enter the query authority",
            details={"occurrence_id": occurrence.occurrence_id},
        )
    if occurrence.stale_status is not StorageStaleStatus.FRESH:
        raise ContractError(
            ErrorCode.CANDIDATE_UNVERIFIED,
            "stale or invalid storage occurrences cannot enter the query authority",
            details={
                "occurrence_id": occurrence.occurrence_id,
                "stale_status": occurrence.stale_status.value,
            },
        )

    expected = snapshot.scope
    mismatched_fields = tuple(
        field
        for field, actual, expected_value in (
            ("video_id", occurrence.video_id, expected.video_id),
            (
                "revision_id",
                occurrence.original_video_revision_id,
                expected.revision_id,
            ),
            ("source_checksum", occurrence.source_checksum, expected.source_checksum),
            ("timeline_version", occurrence.timeline_version, expected.timeline_version),
        )
        if actual != expected_value
    )
    if mismatched_fields:
        raise ContractError(
            ErrorCode.REVISION_MISMATCH,
            "storage occurrence does not match the frozen query scope",
            details={
                "occurrence_id": occurrence.occurrence_id,
                "mismatched_fields": mismatched_fields,
                "expected_scope_digest": expected.digest(),
            },
        )


def issue_query_occurrence(
    occurrence: StorageEventOccurrence,
    authority: OccurrenceVerificationAuthority,
) -> QueryEventOccurrence:
    """Issue one fresh, confirmed storage occurrence for a frozen query."""

    resolved_authority, snapshot = _authority_context(authority)
    _validate_storage_occurrence(occurrence, snapshot)
    lineage = tuple(
        dict.fromkeys(
            (
                *occurrence.provenance,
                f"phase3c_occurrence:{occurrence.occurrence_id}",
                f"phase3c_occurrence_revision:{occurrence.occurrence_revision_id}",
                f"phase3c_digest:{occurrence.digest()}",
                f"phase3c_merge_profile:{occurrence.merge_profile_id}:{occurrence.merge_profile_version}",
                f"phase3c_clustering:{occurrence.clustering_version}",
            )
        )
    )
    return resolved_authority.issue_confirmed_occurrence(
        occurrence_revision=occurrence.occurrence_revision,
        canonical_event_id=occurrence.canonical_event_id,
        span=occurrence.global_span,
        action_type=occurrence.normalized_action_type,
        subject_refs=occurrence.subject_refs,
        object_refs=occurrence.object_refs,
        member_observation_ids=occurrence.member_observation_ids,
        supporting_evidence_ids=occurrence.supporting_evidence_ids,
        contradicting_evidence_ids=occurrence.contradicting_evidence_ids,
        verification_aggregate_id=occurrence.verification_aggregate_id,
        boundary_refinement_result_id=occurrence.boundary_refinement_result_id,
        boundary_precision=occurrence.boundary_precision.value,
        created_at=occurrence.created_at,
        additional_provenance=lineage,
    )


def issue_query_occurrences(
    occurrences: Sequence[StorageEventOccurrence],
    authority: OccurrenceVerificationAuthority,
) -> tuple[QueryEventOccurrence, ...]:
    """Issue an ordered, duplicate-free batch from the storage repository."""

    resolved: list[QueryEventOccurrence] = []
    seen: dict[str, StorageEventOccurrence] = {}
    for occurrence in occurrences:
        if not isinstance(occurrence, StorageEventOccurrence):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query occurrence batches require Phase 3C occurrences",
            )
        previous = seen.get(occurrence.occurrence_revision_id)
        if previous is not None:
            if previous.digest() != occurrence.digest():
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "one storage occurrence revision refers to different payloads",
                    details={
                        "occurrence_revision_id": occurrence.occurrence_revision_id,
                    },
                )
            continue
        seen[occurrence.occurrence_revision_id] = occurrence
        resolved.append(issue_query_occurrence(occurrence, authority))
    return tuple(resolved)


__all__ = ["issue_query_occurrence", "issue_query_occurrences"]
