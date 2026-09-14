from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    EvidenceSpan,
    ObservationStatus,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


DEDUPE_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


def _freeze_refs(
    name: str,
    values: object,
    *,
    required: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a sequence of references",
            details={"field": name},
        )
    resolved = tuple(values)
    if required and not resolved:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
            details={"field": name},
        )
    if any(not isinstance(item, str) or not item.strip() for item in resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain non-empty references",
            details={"field": name},
        )
    return tuple(dict.fromkeys(resolved))


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    evidence_id: str
    root_family_seed: str
    source_digest: str
    source_checksum: str
    original_video_revision_id: str
    timeline_version: str

    @classmethod
    def from_span(cls, span: EvidenceSpan) -> "EvidenceRef":
        if not isinstance(span, EvidenceSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "root family derivation requires a typed evidence span",
            )
        return cls(
            evidence_id=span.evidence_id,
            root_family_seed=span.root_family_seed,
            source_digest=span.source_digest,
            source_checksum=span.source_checksum,
            original_video_revision_id=span.original_video_revision_id,
            timeline_version=span.timeline_version,
        )

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _require_text(name, getattr(self, name))


def derive_root_evidence_family(evidence_refs: Sequence[EvidenceRef]) -> str:
    refs = tuple(evidence_refs)
    if not refs or any(not isinstance(item, EvidenceRef) for item in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "root evidence family requires typed evidence references",
            details={"field": "evidence_refs"},
        )
    source_identities = {
        (
            item.original_video_revision_id,
            item.source_checksum,
            item.timeline_version,
        )
        for item in refs
    }
    if len(source_identities) != 1:
        raise ContractError(
            ErrorCode.REVISION_MISMATCH,
            "root evidence family cannot cross source revisions",
            details={"reason_code": "root_family_cross_revision"},
        )
    identity = {
        "source_identity": next(iter(source_identities)),
        "root_family_seeds": tuple(sorted({item.root_family_seed for item in refs})),
    }
    return "evidence-family-" + sha256_digest(identity).split(":", 1)[1][:24]


@dataclass(frozen=True, slots=True)
class DedupeProfile:
    profile_id: str
    version: str
    minimum_tiou: float
    minimum_containment: float
    subject_identity_required: bool
    profile_checksum: str

    @classmethod
    def default(cls) -> "DedupeProfile":
        values = {
            "profile_id": "root-evidence-dedupe",
            "version": "1.0.0",
            "minimum_tiou": 0.7,
            "minimum_containment": 0.8,
            "subject_identity_required": True,
        }
        return cls(
            **values,
            profile_checksum=sha256_digest(values),
        )

    def __post_init__(self) -> None:
        _require_text("profile_id", self.profile_id)
        _require_text("version", self.version)
        _require_text("profile_checksum", self.profile_checksum)
        for name in ("minimum_tiou", "minimum_containment"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must be between zero and one",
                    details={"field": name},
                )
            object.__setattr__(self, name, float(value))
        if not isinstance(self.subject_identity_required, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "subject_identity_required must be a boolean",
            )
        payload = {
            "profile_id": self.profile_id,
            "version": self.version,
            "minimum_tiou": self.minimum_tiou,
            "minimum_containment": self.minimum_containment,
            "subject_identity_required": self.subject_identity_required,
        }
        if self.profile_checksum != sha256_digest(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "dedupe profile checksum does not match its immutable settings",
                details={"field": "profile_checksum"},
            )


class DedupeDisposition(str, Enum):
    FOLD = "fold"
    DISTINCT = "distinct"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class DedupeDecision:
    left_observation_id: str
    right_observation_id: str
    disposition: DedupeDisposition
    reason_code: str
    temporal_iou: float
    containment: float

    def __post_init__(self) -> None:
        for name in (
            "left_observation_id",
            "right_observation_id",
            "reason_code",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "disposition", DedupeDisposition(self.disposition))


@dataclass(frozen=True, slots=True)
class DuplicateGroup:
    canonical_observation_id: str
    member_observation_ids: tuple[str, ...]
    root_evidence_family_ids: tuple[str, ...]
    fold_reason: str

    def __post_init__(self) -> None:
        _require_text("canonical_observation_id", self.canonical_observation_id)
        _require_text("fold_reason", self.fold_reason)
        object.__setattr__(
            self,
            "member_observation_ids",
            _freeze_refs(
                "member_observation_ids",
                self.member_observation_ids,
                required=True,
            ),
        )
        object.__setattr__(
            self,
            "root_evidence_family_ids",
            _freeze_refs(
                "root_evidence_family_ids",
                self.root_evidence_family_ids,
                required=True,
            ),
        )
        if self.canonical_observation_id not in self.member_observation_ids:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "duplicate group canonical member must remain in lineage",
            )


@dataclass(frozen=True, slots=True)
class DedupeResult:
    dedupe_result_id: str
    profile_id: str
    profile_version: str
    profile_checksum: str
    canonical_observation_ids: tuple[str, ...]
    duplicate_groups: tuple[DuplicateGroup, ...]
    unresolved_observation_ids: tuple[str, ...]
    preserved_observation_ids: tuple[str, ...]
    decisions: tuple[DedupeDecision, ...]

    def __post_init__(self) -> None:
        for name in (
            "dedupe_result_id",
            "profile_id",
            "profile_version",
            "profile_checksum",
        ):
            _require_text(name, getattr(self, name))
        for name, required in (
            ("canonical_observation_ids", True),
            ("unresolved_observation_ids", False),
            ("preserved_observation_ids", True),
        ):
            object.__setattr__(
                self,
                name,
                _freeze_refs(name, getattr(self, name), required=required),
            )
        object.__setattr__(self, "duplicate_groups", tuple(self.duplicate_groups))
        object.__setattr__(self, "decisions", tuple(self.decisions))

    def digest(self) -> str:
        return sha256_digest(self)


def _temporal_features(
    left: ActionObservation,
    right: ActionObservation,
) -> tuple[float, float]:
    intersection = max(
        0,
        min(left.global_end_ms, right.global_end_ms)
        - max(left.global_start_ms, right.global_start_ms),
    )
    left_duration = left.global_end_ms - left.global_start_ms
    right_duration = right.global_end_ms - right.global_start_ms
    union = left_duration + right_duration - intersection
    temporal_iou = 0.0 if union <= 0 else intersection / union
    containment = intersection / min(left_duration, right_duration)
    return temporal_iou, containment


def _decision(
    left: ActionObservation,
    right: ActionObservation,
    profile: DedupeProfile,
) -> DedupeDecision:
    temporal_iou, containment = _temporal_features(left, right)

    def resolved(disposition: DedupeDisposition, reason_code: str) -> DedupeDecision:
        return DedupeDecision(
            left_observation_id=left.observation_id,
            right_observation_id=right.observation_id,
            disposition=disposition,
            reason_code=reason_code,
            temporal_iou=temporal_iou,
            containment=containment,
        )

    if (
        left.video_id,
        left.original_video_revision_id,
        left.source_checksum,
        left.timeline_version,
    ) != (
        right.video_id,
        right.original_video_revision_id,
        right.source_checksum,
        right.timeline_version,
    ):
        return resolved(DedupeDisposition.DISTINCT, "different_revision_or_checksum")
    if left.status in {ObservationStatus.STALE, ObservationStatus.INVALID} or right.status in {
        ObservationStatus.STALE,
        ObservationStatus.INVALID,
    }:
        return resolved(DedupeDisposition.DISTINCT, "stale_or_invalid_observation")
    if not set(left.root_evidence_family_ids).intersection(
        right.root_evidence_family_ids
    ):
        return resolved(DedupeDisposition.DISTINCT, "different_root_evidence_family")
    if (
        left.normalized_action_type != right.normalized_action_type
        or left.action_phase != right.action_phase
    ):
        return resolved(DedupeDisposition.DISTINCT, "different_action_or_phase")

    left_subjects = set(left.subject_refs)
    right_subjects = set(right.subject_refs)
    if left_subjects and right_subjects and left_subjects.isdisjoint(right_subjects):
        return resolved(DedupeDisposition.DISTINCT, "different_explicit_subject")
    if profile.subject_identity_required and bool(left_subjects) != bool(right_subjects):
        return resolved(DedupeDisposition.UNRESOLVED, "dedupe_identity_unresolved")

    left_objects = set(left.object_refs)
    right_objects = set(right.object_refs)
    if left_objects and right_objects and left_objects.isdisjoint(right_objects):
        return resolved(DedupeDisposition.DISTINCT, "different_explicit_object")
    left_tracks = set(left.track_refs)
    right_tracks = set(right.track_refs)
    if left_tracks and right_tracks and left_tracks.isdisjoint(right_tracks):
        return resolved(DedupeDisposition.DISTINCT, "different_explicit_track")

    if (
        temporal_iou >= profile.minimum_tiou
        or containment >= profile.minimum_containment
    ):
        return resolved(DedupeDisposition.FOLD, "same_root_overlapping_window")
    return resolved(DedupeDisposition.DISTINCT, "insufficient_temporal_overlap")


def fold_duplicate_observations(
    observations: Sequence[ActionObservation],
    profile: DedupeProfile,
) -> DedupeResult:
    resolved = tuple(observations)
    if not resolved or any(not isinstance(item, ActionObservation) for item in resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "dedupe requires at least one typed action observation",
            details={"field": "observations"},
        )
    if not isinstance(profile, DedupeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "dedupe requires a versioned profile",
            details={"field": "profile"},
        )
    ordered = tuple(
        sorted(
            resolved,
            key=lambda item: (
                item.global_start_ms,
                item.global_end_ms,
                item.observation_id,
            ),
        )
    )
    ids = tuple(item.observation_id for item in ordered)
    if len(ids) != len(set(ids)):
        raise ContractError(
            ErrorCode.CAS_CONFLICT,
            "dedupe input repeats an observation identity",
            details={"reason_code": "duplicate_observation_id"},
        )

    groups: list[list[ActionObservation]] = []
    decisions: list[DedupeDecision] = []
    unresolved: list[str] = []
    for observation in ordered:
        joined = False
        saw_unresolved = False
        for group in groups:
            candidate_decisions = tuple(
                _decision(member, observation, profile) for member in group
            )
            decisions.extend(candidate_decisions)
            if all(
                item.disposition is DedupeDisposition.FOLD
                for item in candidate_decisions
            ):
                group.append(observation)
                joined = True
                break
            if any(
                item.disposition is DedupeDisposition.UNRESOLVED
                for item in candidate_decisions
            ):
                saw_unresolved = True
        if not joined:
            groups.append([observation])
            if saw_unresolved:
                unresolved.append(observation.observation_id)

    duplicate_groups = tuple(
        DuplicateGroup(
            canonical_observation_id=group[0].observation_id,
            member_observation_ids=tuple(item.observation_id for item in group),
            root_evidence_family_ids=tuple(
                dict.fromkeys(
                    family
                    for item in group
                    for family in item.root_evidence_family_ids
                )
            ),
            fold_reason="same_root_overlapping_window",
        )
        for group in groups
        if len(group) > 1
    )
    canonical_ids = tuple(group[0].observation_id for group in groups)
    identity = {
        "profile_id": profile.profile_id,
        "profile_version": profile.version,
        "profile_checksum": profile.profile_checksum,
        "observation_digests": tuple(item.digest() for item in ordered),
        "canonical_observation_ids": canonical_ids,
        "duplicate_groups": duplicate_groups,
        "unresolved_observation_ids": tuple(unresolved),
        "decisions": tuple(decisions),
    }
    return DedupeResult(
        dedupe_result_id=(
            "dedupe-result-" + sha256_digest(identity).split(":", 1)[1][:24]
        ),
        profile_id=profile.profile_id,
        profile_version=profile.version,
        profile_checksum=profile.profile_checksum,
        canonical_observation_ids=canonical_ids,
        duplicate_groups=duplicate_groups,
        unresolved_observation_ids=tuple(unresolved),
        preserved_observation_ids=ids,
        decisions=tuple(decisions),
    )


DEDUPE_SCHEMA_DIGEST = sha256_digest(
    {
        "version": DEDUPE_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (
                EvidenceRef,
                DedupeProfile,
                DedupeDecision,
                DuplicateGroup,
                DedupeResult,
            )
        },
        "dispositions": tuple(item.value for item in DedupeDisposition),
    }
)


__all__ = [
    "DEDUPE_SCHEMA_DIGEST",
    "DEDUPE_SCHEMA_VERSION",
    "DedupeDecision",
    "DedupeDisposition",
    "DedupeProfile",
    "DedupeResult",
    "DuplicateGroup",
    "EvidenceRef",
    "derive_root_evidence_family",
    "fold_duplicate_observations",
]
