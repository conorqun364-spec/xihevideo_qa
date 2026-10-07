from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.canonical_event import EventOccurrence, OccurrenceStaleStatus
from xihevideo_causal_qa.events.coverage import covers_span
from xihevideo_causal_qa.events.merge_profile import ActionMergeProfile
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    Coverage,
    CoverageStatus,
    VerificationStatus,
)
from xihevideo_causal_qa.events.occurrence_aggregator import (
    AggregationResult,
    aggregate_occurrences,
)
from xihevideo_causal_qa.events.provider_projection import ProviderStatus
from xihevideo_causal_qa.query.causal.contracts import AnswerStatus
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


OCCURRENCE_MATRIX_SCHEMA_VERSION = "1.1.0"
MATRIX_CLUSTERING_VERSION = "occurrence-matrix-v1"
MATRIX_CASE_IDS = tuple(str(index) for index in range(1, 19))


@dataclass(frozen=True, slots=True)
class OccurrenceMatrixCaseSpec:
    case_id: str
    name: str
    prohibited_behaviors: tuple[str, ...]


_MATRIX_CASES = {
    "1": OccurrenceMatrixCaseSpec(
        "1", "cross_two_shards", ("shard_boundary_as_event_boundary",)
    ),
    "2": OccurrenceMatrixCaseSpec(
        "2", "cross_three_or_more_shards", ("one_occurrence_per_shard",)
    ),
    "3": OccurrenceMatrixCaseSpec(
        "3", "repeated_non_contiguous_action", ("long_gap_bridge",)
    ),
    "4": OccurrenceMatrixCaseSpec(
        "4", "different_subjects", ("subject_loss",)
    ),
    "5": OccurrenceMatrixCaseSpec(
        "5", "overlapping_window_duplicates", ("raw_observation_deletion",)
    ),
    "6": OccurrenceMatrixCaseSpec(
        "6", "boundary_crossing_short_action", ("processing_cut_boundary",)
    ),
    "7": OccurrenceMatrixCaseSpec(
        "7", "long_action", ("shard_duration_as_event_duration",)
    ),
    "8": OccurrenceMatrixCaseSpec(
        "8", "hard_cut_same_label", ("label_only_merge",)
    ),
    "9": OccurrenceMatrixCaseSpec(
        "9", "replay_or_flashback", ("replay_deduplication",)
    ),
    "10": OccurrenceMatrixCaseSpec(
        "10", "stream_copy_pts_offset", ("requested_start_plus_local",)
    ),
    "11": OccurrenceMatrixCaseSpec(
        "11", "boundary_refinement_failure", ("coarse_to_exact_fabrication",)
    ),
    "12": OccurrenceMatrixCaseSpec(
        "12", "subject_association_gap", ("forced_cross_subject_merge",)
    ),
    "13": OccurrenceMatrixCaseSpec(
        "13", "checksum_or_timeline_mismatch", ("cross_revision_merge",)
    ),
    "14": OccurrenceMatrixCaseSpec(
        "14", "model_semantic_conflict", ("confidence_winner_as_fact",)
    ),
    "15": OccurrenceMatrixCaseSpec(
        "15", "technical_failure", ("technical_empty_means_absent",)
    ),
    "16": OccurrenceMatrixCaseSpec(
        "16", "global_time_only", ("local_time_leakage",)
    ),
    "17": OccurrenceMatrixCaseSpec(
        "17", "one_continuous_occurrence", ("modality_or_shard_duplication",)
    ),
    "18": OccurrenceMatrixCaseSpec(
        "18", "multiple_independent_occurrences", ("highest_score_only",)
    ),
}
OCCURRENCE_MATRIX_CASES: Mapping[str, OccurrenceMatrixCaseSpec] = MappingProxyType(
    _MATRIX_CASES
)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


def _freeze_refs(name: str, values: Sequence[str]) -> tuple[str, ...]:
    resolved = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain non-empty references",
            details={"field": name},
        )
    return tuple(dict.fromkeys(resolved))


@dataclass(frozen=True, slots=True)
class MatrixResult:
    case_id: str
    profile_revision_id: str
    clustering_version: str
    input_observation_ids: tuple[str, ...]
    mapping_digest: str
    cluster_decision_digest: str
    cluster_member_observation_ids: tuple[tuple[str, ...], ...]
    cluster_spans: tuple[tuple[int, int], ...]
    occurrence_revision_ids: tuple[str, ...]
    verification_statuses: tuple[str, ...]
    boundary_precisions: tuple[str, ...]
    replay_occurrence_ids: tuple[str, ...]
    canonical_event_links: tuple[tuple[str, str], ...]
    coverage_ranges: tuple[tuple[int, int], ...]
    coverage_gaps: tuple[tuple[int, int], ...]
    unresolved_observation_ids: tuple[str, ...]
    excluded_observation_ids: tuple[str, ...]
    prohibited_behavior_assertions: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("case_id", self.case_id)
        _require_text("profile_revision_id", self.profile_revision_id)
        _require_text("clustering_version", self.clustering_version)
        if self.case_id not in MATRIX_CASE_IDS:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence matrix case id is unavailable",
                details={"field": "case_id", "case_id": self.case_id},
            )
        for name in ("mapping_digest", "cluster_decision_digest"):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "input_observation_ids",
            _freeze_refs("input_observation_ids", self.input_observation_ids),
        )
        object.__setattr__(
            self,
            "cluster_member_observation_ids",
            tuple(
                _freeze_refs("cluster_member_observation_ids", members)
                for members in self.cluster_member_observation_ids
            ),
        )
        object.__setattr__(self, "occurrence_revision_ids", _freeze_refs("occurrence_revision_ids", self.occurrence_revision_ids))
        object.__setattr__(self, "verification_statuses", tuple(self.verification_statuses))
        object.__setattr__(self, "boundary_precisions", tuple(self.boundary_precisions))
        object.__setattr__(self, "replay_occurrence_ids", _freeze_refs("replay_occurrence_ids", self.replay_occurrence_ids))
        object.__setattr__(self, "prohibited_behavior_assertions", _freeze_refs("prohibited_behavior_assertions", self.prohibited_behavior_assertions))
        object.__setattr__(
            self,
            "canonical_event_links",
            tuple(
                (str(occurrence_id), str(canonical_id))
                for occurrence_id, canonical_id in self.canonical_event_links
            ),
        )
        if len(self.cluster_member_observation_ids) != len(self.cluster_spans):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "matrix clusters and spans must have equal cardinality",
            )
        if len(self.occurrence_revision_ids) > len(self.cluster_member_observation_ids):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "matrix cannot publish more occurrences than clusters",
            )
        if not (len(self.occurrence_revision_ids) == len(self.verification_statuses) == len(self.boundary_precisions)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "matrix occurrence metadata must align with revisions")

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class AnswerEligibility:
    status: AnswerStatus
    provider_status: ProviderStatus
    coverage_status: CoverageStatus
    eligible_occurrence_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    event_absent_eligible: bool
    coverage_digest: str

    # These aliases keep the result ergonomic for callers that use the type as
    # the Phase 3C answer-status vocabulary.
    ANSWERED = AnswerStatus.ANSWERED
    ANSWERED_WITH_LIMITATIONS = AnswerStatus.ANSWERED_WITH_LIMITATIONS
    UNRESOLVED = AnswerStatus.UNRESOLVED
    EVENT_ABSENT = AnswerStatus.EVENT_ABSENT

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", AnswerStatus(self.status))
        object.__setattr__(self, "provider_status", ProviderStatus(self.provider_status))
        object.__setattr__(self, "coverage_status", CoverageStatus(self.coverage_status))
        object.__setattr__(
            self,
            "eligible_occurrence_ids",
            _freeze_refs("eligible_occurrence_ids", self.eligible_occurrence_ids),
        )
        object.__setattr__(self, "reason_codes", _freeze_refs("reason_codes", self.reason_codes))
        _require_text("coverage_digest", self.coverage_digest)
        if not isinstance(self.event_absent_eligible, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event_absent_eligible must be boolean",
            )
        if self.event_absent_eligible != (self.status is AnswerStatus.EVENT_ABSENT):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event_absent_eligible must match the answer status",
            )

    def digest(self) -> str:
        return sha256_digest(self)


def _mapping_digest(observations: Sequence[ActionObservation]) -> str:
    return sha256_digest(
        tuple(
            {
                "observation_id": item.observation_id,
                "video_id": item.video_id,
                "revision_id": item.original_video_revision_id,
                "source_checksum": item.source_checksum,
                "timeline_version": item.timeline_version,
                "timestamp_mapping_version": item.timestamp_mapping_version,
                "local_range": item.local_span,
                "global_range": item.global_span,
                "requested_range": (item.requested_start_ms, item.requested_end_ms),
                "actual_pts": (item.actual_first_pts_ms, item.actual_last_pts_ms),
            }
            for item in sorted(observations, key=lambda value: value.observation_id)
        )
    )


def _matrix_result(
    case_id: str,
    profile: ActionMergeProfile,
    result: AggregationResult,
    observations: Sequence[ActionObservation],
    occurrences: Sequence[EventOccurrence],
    coverage: Coverage | None,
) -> MatrixResult:
    spec = OCCURRENCE_MATRIX_CASES[case_id]
    clusters = tuple(result.clusters)
    return MatrixResult(
        case_id=case_id,
        profile_revision_id=profile.profile_revision_id,
        clustering_version=result.clustering_version,
        input_observation_ids=tuple(
            item.observation_id
            for item in sorted(observations, key=lambda value: value.observation_id)
        ),
        mapping_digest=_mapping_digest(observations),
        cluster_decision_digest=sha256_digest(
            tuple(item.digest() for item in result.cluster_decisions)
        ),
        cluster_member_observation_ids=tuple(
            cluster.member_observation_ids for cluster in clusters
        ),
        cluster_spans=tuple((cluster.start_ms, cluster.end_ms) for cluster in clusters),
        occurrence_revision_ids=tuple(item.occurrence_revision_id for item in occurrences),
        verification_statuses=tuple(item.verification_status.value for item in occurrences),
        boundary_precisions=tuple(item.boundary_precision.value for item in occurrences),
        replay_occurrence_ids=tuple(item.occurrence_id for item in occurrences if item.is_replay),
        canonical_event_links=tuple(
            (item.occurrence_id, item.canonical_event_id)
            for item in occurrences if item.canonical_event_id is not None
        ),
        coverage_ranges=() if coverage is None else tuple((span.start_ms, span.end_ms) for span in coverage.ranges),
        coverage_gaps=() if coverage is None else tuple((span.start_ms, span.end_ms) for span in coverage.gap_ranges),
        unresolved_observation_ids=result.unresolved_observation_ids,
        excluded_observation_ids=result.excluded_observation_ids,
        prohibited_behavior_assertions=spec.prohibited_behaviors,
    )


def run_occurrence_matrix_case(
    case_id: str,
    observations: Sequence[ActionObservation],
    profile: ActionMergeProfile,
    *,
    occurrences: Sequence[EventOccurrence] = (),
    coverage: Coverage | None = None,
) -> MatrixResult:
    """Audit clustering with optional published revisions and declared coverage.

    Clustering alone cannot manufacture verification, publication or search coverage.
    """
    resolved_case_id = _require_text("case_id", case_id)
    if resolved_case_id not in OCCURRENCE_MATRIX_CASES:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence matrix case_id is unavailable",
            details={"field": "case_id", "case_id": resolved_case_id},
        )
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence matrix requires a versioned merge profile",
        )
    resolved_observations = tuple(observations)
    if any(
        not isinstance(item, ActionObservation) for item in resolved_observations
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence matrix requires typed observations",
        )
    aggregation = aggregate_occurrences(
        resolved_observations,
        profile,
        MATRIX_CLUSTERING_VERSION,
        coverage=coverage,
    )
    if coverage is not None and not isinstance(coverage, Coverage):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "matrix coverage must be typed")
    resolved_occurrences = tuple(occurrences)
    if any(not isinstance(item, EventOccurrence) for item in resolved_occurrences):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "matrix occurrences must be typed")
    seen: set[str] = set()
    for occurrence in resolved_occurrences:
        cluster = next((c for c in aggregation.clusters if c.member_observation_ids == occurrence.member_observation_ids), None)
        if (
            cluster is None
            or occurrence.occurrence_id in seen
            or not _candidate_is_fresh_confirmed(occurrence)
            or occurrence.merge_profile_id != profile.profile_id
            or occurrence.merge_profile_version != profile.version
            or occurrence.clustering_version != aggregation.clustering_version
            or (occurrence.video_id, occurrence.original_video_revision_id, occurrence.source_checksum, occurrence.timeline_version)
            != (cluster.observations[0].video_id, cluster.observations[0].original_video_revision_id,
                cluster.observations[0].source_checksum, cluster.observations[0].timeline_version)
        ):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "matrix occurrence does not match an eligible cluster")
        seen.add(occurrence.occurrence_id)
    resolved_occurrences = tuple(sorted(resolved_occurrences, key=lambda o: (o.start_ms, o.end_ms, o.occurrence_id)))
    return _matrix_result(
        resolved_case_id, profile, aggregation, resolved_observations,
        resolved_occurrences, coverage,
    )


def _candidate_is_fresh_confirmed(candidate: EventOccurrence) -> bool:
    return (
        candidate.verification_status is VerificationStatus.CONFIRMED
        and candidate.stale_status is OccurrenceStaleStatus.FRESH
    )


def derive_coverage_aware_status(
    coverage: Coverage,
    provider_status: ProviderStatus,
    candidates: Sequence[EventOccurrence],
    *,
    verifier_completed: bool = False,
    verifier_exclusion_confirmed: bool = False,
    question_scope_bounded: bool = False,
) -> AnswerEligibility:
    if not isinstance(coverage, Coverage):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "coverage-aware status requires typed coverage",
        )
    try:
        resolved_provider_status = ProviderStatus(provider_status)
    except ValueError as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "coverage-aware status requires a known provider status",
            details={"field": "provider_status"},
        ) from exc
    resolved_candidates = tuple(candidates)
    if any(not isinstance(item, EventOccurrence) for item in resolved_candidates):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "coverage-aware status requires typed occurrence candidates",
        )
    if not isinstance(verifier_completed, bool) or not isinstance(
        verifier_exclusion_confirmed, bool
    ) or not isinstance(question_scope_bounded, bool):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "coverage-aware verifier gates must be boolean",
        )

    # A stale successor invalidates earlier fresh revisions of that same occurrence.
    latest: dict[str, EventOccurrence] = {}
    for item in resolved_candidates:
        previous = latest.get(item.occurrence_id)
        if previous is None or item.occurrence_revision > previous.occurrence_revision:
            latest[item.occurrence_id] = item
        elif item.occurrence_revision == previous.occurrence_revision and item.digest() != previous.digest():
            raise ContractError(ErrorCode.CAS_CONFLICT, "conflicting occurrence revision payloads")
    resolved_candidates = tuple(latest.values())

    eligible = tuple(
        item.occurrence_id
        for item in resolved_candidates
        if _candidate_is_fresh_confirmed(item) and covers_span(coverage, item.global_span)
    )
    obsolete_or_unverified = tuple(
        item
        for item in resolved_candidates
        if item.stale_status is not OccurrenceStaleStatus.FRESH
        or item.verification_status is VerificationStatus.UNRESOLVED
        or not covers_span(coverage, item.global_span)
    )
    reasons: list[str] = []
    if coverage.status is not CoverageStatus.SEARCHED_COMPLETE or coverage.gap_ranges:
        reasons.append("coverage_incomplete")
    if resolved_provider_status is not ProviderStatus.SUCCEEDED:
        reasons.append(f"provider_{resolved_provider_status.value}")
    if resolved_candidates and not eligible:
        reasons.append("no_fresh_confirmed_occurrence")
    if obsolete_or_unverified:
        if any(not covers_span(coverage, item.global_span) for item in obsolete_or_unverified):
            reasons.append("candidate_outside_coverage")
        if any(item.stale_status is not OccurrenceStaleStatus.FRESH for item in obsolete_or_unverified):
            reasons.append("candidate_stale_or_invalid")
        if any(item.verification_status is VerificationStatus.UNRESOLVED for item in obsolete_or_unverified):
            reasons.append("candidate_unresolved")

    complete_normal = (
        coverage.complete_search
        and resolved_provider_status is ProviderStatus.SUCCEEDED
    )
    can_prove_absence = (
        not eligible
        and not obsolete_or_unverified
        and complete_normal
        and verifier_completed
        and verifier_exclusion_confirmed
        and question_scope_bounded
    )
    if can_prove_absence:
        status = AnswerStatus.EVENT_ABSENT
        reasons = ["complete_coverage_verified_exclusion"]
    elif eligible:
        status = (
            AnswerStatus.ANSWERED
            if complete_normal and not obsolete_or_unverified
            else AnswerStatus.ANSWERED_WITH_LIMITATIONS
        )
    else:
        status = AnswerStatus.UNRESOLVED
        if not verifier_completed:
            reasons.append("verifier_incomplete")
        if complete_normal and not verifier_exclusion_confirmed:
            reasons.append("verifier_exclusion_unconfirmed")
        if complete_normal and not question_scope_bounded:
            reasons.append("question_scope_unbounded")

    return AnswerEligibility(
        status=status,
        provider_status=resolved_provider_status,
        coverage_status=coverage.status,
        eligible_occurrence_ids=eligible,
        reason_codes=tuple(dict.fromkeys(reasons)),
        event_absent_eligible=status is AnswerStatus.EVENT_ABSENT,
        coverage_digest=coverage.digest(),
    )


OCCURRENCE_MATRIX_SCHEMA_DIGEST = sha256_digest(
    {
        "version": OCCURRENCE_MATRIX_SCHEMA_VERSION,
        "case_ids": MATRIX_CASE_IDS,
        "objects": {
            "OccurrenceMatrixCaseSpec": tuple(OccurrenceMatrixCaseSpec.__dataclass_fields__),
            "MatrixResult": tuple(MatrixResult.__dataclass_fields__),
            "AnswerEligibility": tuple(AnswerEligibility.__dataclass_fields__),
        },
    }
)


__all__ = [
    "AnswerEligibility",
    "MATRIX_CASE_IDS",
    "MATRIX_CLUSTERING_VERSION",
    "OCCURRENCE_MATRIX_CASES",
    "OCCURRENCE_MATRIX_SCHEMA_DIGEST",
    "OCCURRENCE_MATRIX_SCHEMA_VERSION",
    "MatrixResult",
    "OccurrenceMatrixCaseSpec",
    "derive_coverage_aware_status",
    "run_occurrence_matrix_case",
]
