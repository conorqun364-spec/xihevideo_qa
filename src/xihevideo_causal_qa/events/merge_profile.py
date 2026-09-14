from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    ActionPhase,
    ObservationStatus,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.schema import validate_merge_profile_payload


MERGE_PROFILE_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-negative integer",
            details={"field": name},
        )
    return value


def _require_probability(name: str, value: object) -> float:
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
    return float(value)


class ObjectContinuityPolicy(str, Enum):
    REQUIRED = "required"
    WHEN_PRESENT = "when_present"
    IGNORE = "ignore"


class HardCutPolicy(str, Enum):
    REJECT = "reject"
    REQUIRE_CONTINUITY = "require_continuity"
    ALLOW = "allow"


class StateTransitionPolicy(str, Enum):
    STRICT_TERMINAL = "strict_terminal"
    CONTINUOUS_LIFECYCLE = "continuous_lifecycle"
    STATE_TRANSITION = "state_transition"


class ReplayPolicy(str, Enum):
    SEPARATE_MEDIA_OCCURRENCES = "separate_media_occurrences"
    ALLOW_SAME_MEDIA_OCCURRENCE = "allow_same_media_occurrence"


class ClusteringAlgorithm(str, Enum):
    COMPLETE_LINK = "complete_link"
    MEDOID_COMPLETE_LINK = "medoid_complete_link"


class PairwiseDisposition(str, Enum):
    MERGE = "merge"
    REJECT = "reject"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class ActionMergeProfile:
    profile_id: str
    version: str
    action_category: str
    max_gap_ms: int
    minimum_tiou: float
    minimum_containment: float
    maximum_merged_duration_ms: int
    subject_continuity_required: bool
    object_continuity_policy: ObjectContinuityPolicy
    trajectory_continuity_threshold: float
    minimum_medoid_consistency: float
    ambiguity_margin: float
    hard_cut_policy: HardCutPolicy
    state_transition_policy: StateTransitionPolicy
    replay_policy: ReplayPolicy
    required_verifier: str
    boundary_refinement_profile: str
    clustering_algorithm: ClusteringAlgorithm
    profile_checksum: str

    @classmethod
    def build(
        cls,
        *,
        profile_id: str,
        version: str,
        action_category: str,
        max_gap_ms: int,
        minimum_tiou: float,
        minimum_containment: float,
        maximum_merged_duration_ms: int,
        subject_continuity_required: bool,
        object_continuity_policy: ObjectContinuityPolicy | str,
        trajectory_continuity_threshold: float,
        minimum_medoid_consistency: float,
        ambiguity_margin: float,
        hard_cut_policy: HardCutPolicy | str,
        state_transition_policy: StateTransitionPolicy | str,
        replay_policy: ReplayPolicy | str,
        required_verifier: str,
        boundary_refinement_profile: str,
        clustering_algorithm: ClusteringAlgorithm | str,
    ) -> "ActionMergeProfile":
        payload = {
            "profile_id": profile_id,
            "version": version,
            "action_category": action_category,
            "max_gap_ms": max_gap_ms,
            "minimum_tiou": minimum_tiou,
            "minimum_containment": minimum_containment,
            "maximum_merged_duration_ms": maximum_merged_duration_ms,
            "subject_continuity_required": subject_continuity_required,
            "object_continuity_policy": ObjectContinuityPolicy(
                object_continuity_policy
            ),
            "trajectory_continuity_threshold": trajectory_continuity_threshold,
            "minimum_medoid_consistency": minimum_medoid_consistency,
            "ambiguity_margin": ambiguity_margin,
            "hard_cut_policy": HardCutPolicy(hard_cut_policy),
            "state_transition_policy": StateTransitionPolicy(
                state_transition_policy
            ),
            "replay_policy": ReplayPolicy(replay_policy),
            "required_verifier": required_verifier,
            "boundary_refinement_profile": boundary_refinement_profile,
            "clustering_algorithm": ClusteringAlgorithm(clustering_algorithm),
        }
        return cls(**payload, profile_checksum=sha256_digest(payload))

    def __post_init__(self) -> None:
        for name in (
            "profile_id",
            "version",
            "action_category",
            "required_verifier",
            "boundary_refinement_profile",
            "profile_checksum",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "object_continuity_policy",
            ObjectContinuityPolicy(self.object_continuity_policy),
        )
        object.__setattr__(self, "hard_cut_policy", HardCutPolicy(self.hard_cut_policy))
        object.__setattr__(
            self,
            "state_transition_policy",
            StateTransitionPolicy(self.state_transition_policy),
        )
        object.__setattr__(self, "replay_policy", ReplayPolicy(self.replay_policy))
        object.__setattr__(
            self,
            "clustering_algorithm",
            ClusteringAlgorithm(self.clustering_algorithm),
        )
        object.__setattr__(
            self,
            "max_gap_ms",
            _require_non_negative_int("max_gap_ms", self.max_gap_ms),
        )
        maximum_duration = _require_non_negative_int(
            "maximum_merged_duration_ms",
            self.maximum_merged_duration_ms,
        )
        if maximum_duration == 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "maximum_merged_duration_ms must be positive",
                details={"field": "maximum_merged_duration_ms"},
            )
        object.__setattr__(self, "maximum_merged_duration_ms", maximum_duration)
        for name in (
            "minimum_tiou",
            "minimum_containment",
            "trajectory_continuity_threshold",
            "minimum_medoid_consistency",
            "ambiguity_margin",
        ):
            object.__setattr__(self, name, _require_probability(name, getattr(self, name)))
        if not isinstance(self.subject_continuity_required, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "subject_continuity_required must be a boolean",
                details={"field": "subject_continuity_required"},
            )
        validate_merge_profile_payload(self.checksum_payload())
        if self.profile_checksum != sha256_digest(self.checksum_payload()):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "merge profile checksum does not match its immutable settings",
                details={"field": "profile_checksum"},
            )

    def checksum_payload(self) -> Mapping[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "profile_checksum"
        }

    @property
    def profile_revision_id(self) -> str:
        identity = {
            "profile_id": self.profile_id,
            "version": self.version,
            "profile_checksum": self.profile_checksum,
        }
        return "merge-profile-revision-" + sha256_digest(identity).split(":", 1)[1][
            :24
        ]

    def digest(self) -> str:
        return sha256_digest(self)


def _profile_values() -> dict[str, dict[str, object]]:
    common: dict[str, object] = {
        "version": "1.0.0",
        "minimum_containment": 0.75,
        "subject_continuity_required": True,
        "object_continuity_policy": ObjectContinuityPolicy.WHEN_PRESENT,
        "minimum_medoid_consistency": 0.45,
        "ambiguity_margin": 0.05,
        "replay_policy": ReplayPolicy.SEPARATE_MEDIA_OCCURRENCES,
        "required_verifier": "action-subject-verifier-v1",
        "clustering_algorithm": ClusteringAlgorithm.MEDOID_COMPLETE_LINK,
    }
    return {
        "short": {
            **common,
            "profile_id": "short-action",
            "action_category": "short_action",
            "max_gap_ms": 500,
            "minimum_tiou": 0.30,
            "maximum_merged_duration_ms": 10_000,
            "trajectory_continuity_threshold": 0.0,
            "hard_cut_policy": HardCutPolicy.REJECT,
            "state_transition_policy": StateTransitionPolicy.STRICT_TERMINAL,
            "boundary_refinement_profile": "short-action-boundary-v1",
        },
        "continuous": {
            **common,
            "profile_id": "continuous-action",
            "action_category": "continuous_action",
            "max_gap_ms": 1_500,
            "minimum_tiou": 0.20,
            "maximum_merged_duration_ms": 120_000,
            "trajectory_continuity_threshold": 0.50,
            "hard_cut_policy": HardCutPolicy.REQUIRE_CONTINUITY,
            "state_transition_policy": StateTransitionPolicy.CONTINUOUS_LIFECYCLE,
            "boundary_refinement_profile": "continuous-action-boundary-v1",
        },
        "long": {
            **common,
            "profile_id": "long-state",
            "action_category": "long_state",
            "max_gap_ms": 5_000,
            "minimum_tiou": 0.10,
            "minimum_containment": 0.60,
            "maximum_merged_duration_ms": 1_800_000,
            "trajectory_continuity_threshold": 0.25,
            "minimum_medoid_consistency": 0.40,
            "hard_cut_policy": HardCutPolicy.REQUIRE_CONTINUITY,
            "state_transition_policy": StateTransitionPolicy.STATE_TRANSITION,
            "boundary_refinement_profile": "long-state-boundary-v1",
        },
    }


_CATEGORY_ALIASES = {
    "short": "short",
    "short_action": "short",
    "short-action": "short",
    "continuous": "continuous",
    "continuous_action": "continuous",
    "continuous-action": "continuous",
    "long": "long",
    "long_state": "long",
    "long-state": "long",
}


def load_merge_profile(
    action_category: str,
    profile_version: str,
) -> ActionMergeProfile:
    category = _CATEGORY_ALIASES.get(str(action_category).strip().lower())
    if category is None or profile_version != "1.0.0":
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "requested merge profile is unavailable",
            details={
                "action_category": action_category,
                "profile_version": profile_version,
                "reason_code": "merge_profile_unavailable",
            },
        )
    return ActionMergeProfile.build(**_profile_values()[category])


@dataclass(frozen=True, slots=True)
class PairwiseFeatures:
    temporal_iou: float
    containment: float
    gap_ms: int
    merged_duration_ms: int
    subject_continuity: bool | None
    object_continuity: bool | None
    trajectory_continuity: float | None
    hard_cut_between: bool
    left_is_replay: bool
    right_is_replay: bool

    def __post_init__(self) -> None:
        for name in ("temporal_iou", "containment"):
            object.__setattr__(self, name, _require_probability(name, getattr(self, name)))
        object.__setattr__(self, "gap_ms", _require_non_negative_int("gap_ms", self.gap_ms))
        object.__setattr__(
            self,
            "merged_duration_ms",
            _require_non_negative_int("merged_duration_ms", self.merged_duration_ms),
        )
        if self.trajectory_continuity is not None:
            object.__setattr__(
                self,
                "trajectory_continuity",
                _require_probability(
                    "trajectory_continuity",
                    self.trajectory_continuity,
                ),
            )


@dataclass(frozen=True, slots=True)
class PairwiseDecision:
    decision_id: str
    left_observation_id: str
    right_observation_id: str
    profile_revision_id: str
    profile_id: str
    profile_version: str
    profile_checksum: str
    disposition: PairwiseDisposition
    reason_codes: tuple[str, ...]
    features: PairwiseFeatures

    def __post_init__(self) -> None:
        for name in (
            "decision_id",
            "left_observation_id",
            "right_observation_id",
            "profile_revision_id",
            "profile_id",
            "profile_version",
            "profile_checksum",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "disposition", PairwiseDisposition(self.disposition))
        reasons = tuple(dict.fromkeys(self.reason_codes))
        if not reasons or any(not isinstance(item, str) or not item for item in reasons):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "pairwise decision requires deterministic reason codes",
                details={"field": "reason_codes"},
            )
        object.__setattr__(self, "reason_codes", reasons)
        if not isinstance(self.features, PairwiseFeatures):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "pairwise decision requires typed features",
                details={"field": "features"},
            )

    def digest(self) -> str:
        return sha256_digest(self)


def _ordered_pair(
    a: ActionObservation,
    b: ActionObservation,
) -> tuple[ActionObservation, ActionObservation]:
    if not isinstance(a, ActionObservation) or not isinstance(b, ActionObservation):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "pairwise merge requires typed action observations",
        )
    if a.observation_id == b.observation_id:
        raise ContractError(
            ErrorCode.CAS_CONFLICT,
            "pairwise merge requires two distinct observation identities",
            details={"reason_code": "duplicate_observation_id"},
        )
    return tuple(
        sorted(
            (a, b),
            key=lambda item: (
                item.global_start_ms,
                item.global_end_ms,
                item.observation_id,
            ),
        )
    )  # type: ignore[return-value]


def _provenance_flag(observation: ActionObservation, name: str) -> bool:
    return f"{name}:true" in observation.provenance


def _provenance_value(observation: ActionObservation, name: str) -> str | None:
    prefix = f"{name}:"
    return next(
        (item[len(prefix) :] for item in observation.provenance if item.startswith(prefix)),
        None,
    )


def _identity_continuity(
    left: tuple[str, ...],
    right: tuple[str, ...],
) -> bool | None:
    left_values = set(left)
    right_values = set(right)
    if not left_values or not right_values:
        return None
    return not left_values.isdisjoint(right_values)


def _trajectory_continuity(
    left: ActionObservation,
    right: ActionObservation,
) -> float | None:
    explicit = tuple(
        value
        for value in (
            _provenance_value(left, "trajectory_continuity"),
            _provenance_value(right, "trajectory_continuity"),
        )
        if value is not None
    )
    if explicit:
        try:
            return min(float(value) for value in explicit)
        except ValueError as exc:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "trajectory continuity provenance must be numeric",
                details={"reason_code": "invalid_trajectory_continuity"},
            ) from exc
    continuity = _identity_continuity(left.track_refs, right.track_refs)
    if continuity is None:
        return None
    return 1.0 if continuity else 0.0


def _hard_cut_between(left: ActionObservation, right: ActionObservation) -> bool:
    if (
        _provenance_flag(left, "hard_cut_after")
        or _provenance_flag(right, "hard_cut_before")
        or _provenance_flag(left, "hard_cut")
        or _provenance_flag(right, "hard_cut")
    ):
        return True
    left_scene = _provenance_value(left, "scene")
    right_scene = _provenance_value(right, "scene")
    return left_scene is not None and right_scene is not None and left_scene != right_scene


def _features(
    left: ActionObservation,
    right: ActionObservation,
) -> PairwiseFeatures:
    intersection = max(
        0,
        min(left.global_end_ms, right.global_end_ms)
        - max(left.global_start_ms, right.global_start_ms),
    )
    left_duration = left.global_end_ms - left.global_start_ms
    right_duration = right.global_end_ms - right.global_start_ms
    union = left_duration + right_duration - intersection
    gap = max(
        0,
        max(left.global_start_ms, right.global_start_ms)
        - min(left.global_end_ms, right.global_end_ms),
    )
    return PairwiseFeatures(
        temporal_iou=0.0 if union <= 0 else intersection / union,
        containment=intersection / min(left_duration, right_duration),
        gap_ms=gap,
        merged_duration_ms=(
            max(left.global_end_ms, right.global_end_ms)
            - min(left.global_start_ms, right.global_start_ms)
        ),
        subject_continuity=_identity_continuity(
            left.subject_refs,
            right.subject_refs,
        ),
        object_continuity=_identity_continuity(left.object_refs, right.object_refs),
        trajectory_continuity=_trajectory_continuity(left, right),
        hard_cut_between=_hard_cut_between(left, right),
        left_is_replay=_provenance_flag(left, "replay"),
        right_is_replay=_provenance_flag(right, "replay"),
    )


def hard_negative_reasons(
    a: ActionObservation,
    b: ActionObservation,
    profile: ActionMergeProfile,
) -> tuple[str, ...]:
    left, right = _ordered_pair(a, b)
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "pairwise merge requires a versioned action merge profile",
            details={"reason_code": "merge_profile_unavailable"},
        )
    features = _features(left, right)
    reasons: list[str] = []
    if (
        left.video_id,
        left.original_video_revision_id,
        left.source_checksum,
        left.timeline_version,
        left.timestamp_mapping_version,
    ) != (
        right.video_id,
        right.original_video_revision_id,
        right.source_checksum,
        right.timeline_version,
        right.timestamp_mapping_version,
    ):
        reasons.append("different_source_or_timeline")
    if left.normalized_action_type != right.normalized_action_type:
        reasons.append("different_normalized_action")
    if left.status in {ObservationStatus.STALE, ObservationStatus.INVALID} or right.status in {
        ObservationStatus.STALE,
        ObservationStatus.INVALID,
    }:
        reasons.append("stale_or_invalid_observation")
    if features.subject_continuity is False:
        reasons.append("different_explicit_subject")
    if (
        profile.object_continuity_policy is not ObjectContinuityPolicy.IGNORE
        and features.object_continuity is False
    ):
        reasons.append("different_explicit_object")
    if (
        features.trajectory_continuity is not None
        and features.trajectory_continuity
        < profile.trajectory_continuity_threshold
    ):
        reasons.append("trajectory_continuity_rejected")
    if ActionPhase.OPPOSITE in {left.action_phase, right.action_phase}:
        reasons.append("opposite_state_transition")
    elif left.action_phase is ActionPhase.TERMINAL and right.action_phase in {
        ActionPhase.ONSET,
        ActionPhase.ONGOING,
    }:
        reasons.append("terminal_then_new_onset")
    elif left.action_phase is ActionPhase.OFFSET and right.action_phase is ActionPhase.ONSET:
        reasons.append("offset_then_new_onset")
    elif (
        left.action_phase is ActionPhase.ONSET
        and right.action_phase is ActionPhase.ONSET
        and features.gap_ms > 0
    ):
        reasons.append("new_onset_conflict")
    if features.hard_cut_between:
        if profile.hard_cut_policy is HardCutPolicy.REJECT:
            reasons.append("hard_cut_rejected")
        elif (
            profile.hard_cut_policy is HardCutPolicy.REQUIRE_CONTINUITY
            and not any(
                value is True
                for value in (
                    features.subject_continuity,
                    features.object_continuity,
                )
            )
            and not (
                features.trajectory_continuity is not None
                and features.trajectory_continuity
                >= profile.trajectory_continuity_threshold
            )
        ):
            reasons.append("hard_cut_without_continuity")
    if profile.replay_policy is ReplayPolicy.SEPARATE_MEDIA_OCCURRENCES:
        left_group = _provenance_value(left, "replay_group")
        right_group = _provenance_value(right, "replay_group")
        if features.left_is_replay != features.right_is_replay or (
            features.left_is_replay
            and features.right_is_replay
            and left_group is not None
            and right_group is not None
            and left_group != right_group
        ):
            reasons.append("replay_media_occurrence_separation")
    if features.merged_duration_ms > profile.maximum_merged_duration_ms:
        reasons.append("maximum_merged_duration_exceeded")
    return tuple(reasons)


def _unresolved_reasons(
    left: ActionObservation,
    right: ActionObservation,
    profile: ActionMergeProfile,
    features: PairwiseFeatures,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if profile.subject_continuity_required and features.subject_continuity is None:
        reasons.append("subject_continuity_unresolved")
    if (
        profile.object_continuity_policy is ObjectContinuityPolicy.REQUIRED
        and features.object_continuity is None
    ):
        reasons.append("object_continuity_unresolved")
    if reasons:
        return tuple(reasons)
    if (
        features.gap_ms > 0
        and profile.trajectory_continuity_threshold > 0.0
        and features.trajectory_continuity is None
    ):
        reasons.append("trajectory_continuity_unresolved")
    if (
        features.hard_cut_between
        and profile.hard_cut_policy is HardCutPolicy.REQUIRE_CONTINUITY
        and features.subject_continuity is None
        and features.object_continuity is None
        and features.trajectory_continuity is None
    ):
        reasons.append("hard_cut_continuity_unresolved")
    return tuple(reasons)


def pairwise_merge_decision(
    a: ActionObservation,
    b: ActionObservation,
    profile: ActionMergeProfile,
) -> PairwiseDecision:
    left, right = _ordered_pair(a, b)
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "pairwise merge requires a versioned action merge profile",
            details={"reason_code": "merge_profile_unavailable"},
        )
    features = _features(left, right)
    hard_reasons = hard_negative_reasons(left, right, profile)
    if hard_reasons:
        disposition = PairwiseDisposition.REJECT
        reason_codes = hard_reasons
    else:
        unresolved = _unresolved_reasons(left, right, profile, features)
        if unresolved:
            disposition = PairwiseDisposition.UNRESOLVED
            reason_codes = unresolved
        elif (
            features.temporal_iou >= profile.minimum_tiou
            or features.containment >= profile.minimum_containment
        ):
            disposition = PairwiseDisposition.MERGE
            reason_codes = ("temporal_overlap_pass",)
        elif features.gap_ms <= profile.max_gap_ms:
            disposition = PairwiseDisposition.MERGE
            reason_codes = ("adjacent_continuity_pass",)
        else:
            disposition = PairwiseDisposition.REJECT
            reason_codes = ("insufficient_temporal_continuity",)
    identity = {
        "left_observation_id": left.observation_id,
        "right_observation_id": right.observation_id,
        "left_digest": left.digest(),
        "right_digest": right.digest(),
        "profile_revision_id": profile.profile_revision_id,
        "disposition": disposition,
        "reason_codes": reason_codes,
        "features": features,
    }
    return PairwiseDecision(
        decision_id="pairwise-decision-"
        + sha256_digest(identity).split(":", 1)[1][:24],
        left_observation_id=left.observation_id,
        right_observation_id=right.observation_id,
        profile_revision_id=profile.profile_revision_id,
        profile_id=profile.profile_id,
        profile_version=profile.version,
        profile_checksum=profile.profile_checksum,
        disposition=disposition,
        reason_codes=reason_codes,
        features=features,
    )


MERGE_PROFILE_SCHEMA_DIGEST = sha256_digest(
    {
        "version": MERGE_PROFILE_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (ActionMergeProfile, PairwiseFeatures, PairwiseDecision)
        },
        "enums": {
            cls.__name__: tuple(item.value for item in cls)
            for cls in (
                ObjectContinuityPolicy,
                HardCutPolicy,
                StateTransitionPolicy,
                ReplayPolicy,
                ClusteringAlgorithm,
                PairwiseDisposition,
            )
        },
    }
)


__all__ = [
    "MERGE_PROFILE_SCHEMA_DIGEST",
    "MERGE_PROFILE_SCHEMA_VERSION",
    "ActionMergeProfile",
    "ClusteringAlgorithm",
    "HardCutPolicy",
    "ObjectContinuityPolicy",
    "PairwiseDecision",
    "PairwiseDisposition",
    "PairwiseFeatures",
    "ReplayPolicy",
    "StateTransitionPolicy",
    "hard_negative_reasons",
    "load_merge_profile",
    "pairwise_merge_decision",
]
