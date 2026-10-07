from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.coverage import covers_span
from xihevideo_causal_qa.events.merge_profile import (
    ActionMergeProfile,
    PairwiseDecision,
    PairwiseDisposition,
    pairwise_merge_decision,
)
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    Coverage,
    ObservationStatus,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


OCCURRENCE_AGGREGATOR_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


class JoinDisposition(str, Enum):
    JOIN = "join"
    REJECT = "reject"
    UNRESOLVED = "unresolved"
    NEW_CLUSTER = "new_cluster"


@dataclass(frozen=True, slots=True)
class ProvisionalCluster:
    cluster_id: str
    profile_id: str
    profile_version: str
    profile_revision_id: str
    clustering_version: str
    observations: tuple[ActionObservation, ...]
    medoid_observation_id: str
    status: str = "provisional"

    @classmethod
    def create(
        cls,
        observations: Sequence[ActionObservation],
        profile: ActionMergeProfile,
        clustering_version: str,
        *,
        status: str = "provisional",
    ) -> "ProvisionalCluster":
        resolved = tuple(
            sorted(
                observations,
                key=lambda item: (
                    item.global_start_ms,
                    item.global_end_ms,
                    item.observation_id,
                ),
            )
        )
        if not resolved or any(not isinstance(item, ActionObservation) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "provisional cluster requires typed observations",
                details={"field": "observations"},
            )
        _require_text("clustering_version", clustering_version)
        medoid = choose_medoid(resolved, profile)
        canonical_id = resolved[0].observation_id
        identity = {
            "canonical_observation_id": canonical_id,
            "profile_revision_id": profile.profile_revision_id,
            "clustering_version": clustering_version,
        }
        cluster_id = "cluster-" + sha256_digest(identity).split(":", 1)[1][:24]
        return cls(
            cluster_id=cluster_id,
            profile_id=profile.profile_id,
            profile_version=profile.version,
            profile_revision_id=profile.profile_revision_id,
            clustering_version=clustering_version,
            observations=resolved,
            medoid_observation_id=medoid.observation_id,
            status=status,
        )

    @property
    def member_observation_ids(self) -> tuple[str, ...]:
        return tuple(item.observation_id for item in self.observations)

    @property
    def canonical_observation_id(self) -> str:
        return self.member_observation_ids[0]

    @property
    def start_ms(self) -> int:
        return min(item.global_start_ms for item in self.observations)

    @property
    def end_ms(self) -> int:
        return max(item.global_end_ms for item in self.observations)

    @property
    def span(self) -> GlobalTimeSpan:
        return GlobalTimeSpan(self.start_ms, self.end_ms)

    @property
    def medoid_observation(self) -> ActionObservation:
        for item in self.observations:
            if item.observation_id == self.medoid_observation_id:
                return item
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "cluster medoid is not one of its immutable members",
            details={"cluster_id": self.cluster_id},
        )

    def with_observation(
        self,
        observation: ActionObservation,
        profile: ActionMergeProfile,
    ) -> "ProvisionalCluster":
        if observation.observation_id in self.member_observation_ids:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "cluster cannot add a duplicate observation member",
                details={"observation_id": observation.observation_id},
            )
        return ProvisionalCluster.create(
            (*self.observations, observation),
            profile,
            self.clustering_version,
            status=(
                "unresolved"
                if self.status == "unresolved"
                or observation.status is ObservationStatus.UNRESOLVED
                else self.status
            ),
        )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class JoinDecision:
    decision_id: str
    cluster_id: str
    observation_id: str
    profile_revision_id: str
    disposition: JoinDisposition
    reason_codes: tuple[str, ...]
    pairwise_decisions: tuple[PairwiseDecision, ...]
    medoid_observation_id: str | None
    medoid_distance: float | None

    def __post_init__(self) -> None:
        for name in (
            "decision_id",
            "cluster_id",
            "observation_id",
            "profile_revision_id",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "disposition", JoinDisposition(self.disposition))
        reasons = tuple(dict.fromkeys(self.reason_codes))
        if not reasons:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "join decision requires at least one reason code",
                details={"field": "reason_codes"},
            )
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "pairwise_decisions", tuple(self.pairwise_decisions))
        if self.medoid_distance is not None and self.medoid_distance < 0.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "medoid distance cannot be negative",
                details={"field": "medoid_distance"},
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class OccurrenceClusterDecision:
    decision_id: str
    clustering_version: str
    profile_revision_id: str
    observation_id: str
    candidate_cluster_ids: tuple[str, ...]
    selected_cluster_id: str | None
    disposition: JoinDisposition
    reason_codes: tuple[str, ...]
    join_decision_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "decision_id",
            "clustering_version",
            "profile_revision_id",
            "observation_id",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "disposition", JoinDisposition(self.disposition))
        object.__setattr__(
            self,
            "candidate_cluster_ids",
            tuple(dict.fromkeys(self.candidate_cluster_ids)),
        )
        object.__setattr__(
            self,
            "join_decision_ids",
            tuple(dict.fromkeys(self.join_decision_ids)),
        )
        reasons = tuple(dict.fromkeys(self.reason_codes))
        if not reasons:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cluster decision requires at least one reason code",
                details={"field": "reason_codes"},
            )
        object.__setattr__(self, "reason_codes", reasons)

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class AggregationResult:
    aggregation_id: str
    profile_revision_id: str
    clustering_version: str
    clusters: tuple[ProvisionalCluster, ...]
    join_decisions: tuple[JoinDecision, ...]
    cluster_decisions: tuple[OccurrenceClusterDecision, ...]
    unresolved_observation_ids: tuple[str, ...]
    excluded_observation_ids: tuple[str, ...]

    @property
    def decisions(self) -> tuple[OccurrenceClusterDecision, ...]:
        return self.cluster_decisions

    def __post_init__(self) -> None:
        for name in (
            "aggregation_id",
            "profile_revision_id",
            "clustering_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "clusters", tuple(self.clusters))
        object.__setattr__(self, "join_decisions", tuple(self.join_decisions))
        object.__setattr__(self, "cluster_decisions", tuple(self.cluster_decisions))
        for name in ("unresolved_observation_ids", "excluded_observation_ids"):
            object.__setattr__(
                self,
                name,
                tuple(dict.fromkeys(getattr(self, name))),
            )

    def digest(self) -> str:
        return sha256_digest(self)


def _similarity(decision: PairwiseDecision) -> float:
    values = [decision.features.temporal_iou, decision.features.containment]
    if decision.features.subject_continuity is True:
        values.append(1.0)
    if decision.features.object_continuity is True:
        values.append(1.0)
    if decision.features.trajectory_continuity is not None:
        values.append(decision.features.trajectory_continuity)
    return max(values)


def _distance(decision: PairwiseDecision) -> float:
    return 1.0 - _similarity(decision)


def choose_medoid(
    cluster: Sequence[ActionObservation],
    profile: ActionMergeProfile,
) -> ActionObservation:
    members = tuple(
        sorted(
            cluster,
            key=lambda item: (
                item.global_start_ms,
                item.global_end_ms,
                item.observation_id,
            ),
        )
    )
    if not members or any(not isinstance(item, ActionObservation) for item in members):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "medoid selection requires typed observations",
            details={"field": "cluster"},
        )
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "medoid selection requires a versioned merge profile",
        )
    if len(members) == 1:
        return members[0]
    scored: list[tuple[float, ActionObservation]] = []
    for candidate in members:
        total = 0.0
        for other in members:
            if candidate is other:
                continue
            decision = pairwise_merge_decision(candidate, other, profile)
            total += _distance(decision)
        scored.append((total, candidate))
    return min(
        scored,
        key=lambda item: (
            item[0],
            item[1].global_start_ms,
            item[1].global_end_ms,
            item[1].observation_id,
        ),
    )[1]


def _cluster_duration(cluster: ProvisionalCluster, observation: ActionObservation) -> int:
    return max(cluster.end_ms, observation.global_end_ms) - min(
        cluster.start_ms,
        observation.global_start_ms,
    )


def can_join(
    cluster: ProvisionalCluster,
    observation: ActionObservation,
    profile: ActionMergeProfile,
    *,
    coverage: Coverage | None = None,
) -> JoinDecision:
    if not isinstance(cluster, ProvisionalCluster):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "can_join requires a typed cluster")
    if not isinstance(observation, ActionObservation):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "can_join requires a typed action observation",
        )
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "can_join requires a versioned merge profile",
        )
    if observation.observation_id in cluster.member_observation_ids:
        raise ContractError(
            ErrorCode.CAS_CONFLICT,
            "can_join cannot evaluate an existing cluster member",
            details={"reason_code": "duplicate_observation_id"},
        )
    pairwise = tuple(
        pairwise_merge_decision(member, observation, profile)
        for member in cluster.observations
    )
    reasons: list[str] = []
    disposition = JoinDisposition.JOIN
    if observation.status in {ObservationStatus.STALE, ObservationStatus.INVALID}:
        disposition = JoinDisposition.REJECT
        reasons.append("stale_or_invalid_observation")
    elif _cluster_duration(cluster, observation) > profile.maximum_merged_duration_ms:
        disposition = JoinDisposition.REJECT
        reasons.append("maximum_merged_duration_exceeded")
    elif any(item.disposition is PairwiseDisposition.REJECT for item in pairwise):
        disposition = JoinDisposition.REJECT
        reasons.append("complete_link_pair_rejected")
        reasons.extend(
            reason
            for item in pairwise
            for reason in item.reason_codes
            if reason not in reasons
        )
    elif any(item.disposition is PairwiseDisposition.UNRESOLVED for item in pairwise):
        disposition = JoinDisposition.UNRESOLVED
        reasons.append("complete_link_pair_unresolved")
        reasons.extend(
            reason
            for item in pairwise
            for reason in item.reason_codes
            if reason not in reasons
        )
    elif coverage is not None and not covers_span(
        coverage,
        GlobalTimeSpan(min(cluster.start_ms, observation.global_start_ms), max(cluster.end_ms, observation.global_end_ms)),
    ):
        disposition = JoinDisposition.UNRESOLVED
        reasons.append("coverage_incomplete_between_members")
    else:
        medoid = cluster.medoid_observation
        medoid_decision = pairwise_merge_decision(medoid, observation, profile)
        medoid_similarity = _similarity(medoid_decision)
        if medoid_similarity < profile.minimum_medoid_consistency:
            disposition = JoinDisposition.REJECT
            reasons.append("medoid_consistency_rejected")
        else:
            reasons.append("complete_link_all_pairs_passed")
    medoid_id = cluster.medoid_observation_id
    medoid_distance = None
    for item in pairwise:
        if item.left_observation_id == medoid_id or item.right_observation_id == medoid_id:
            medoid_distance = _distance(item)
            break
    identity = {
        "cluster_id": cluster.cluster_id,
        "observation_id": observation.observation_id,
        "profile_revision_id": profile.profile_revision_id,
        "disposition": disposition,
        "reason_codes": tuple(reasons),
        "pairwise_decision_ids": tuple(item.decision_id for item in pairwise),
        "medoid_observation_id": medoid_id,
    }
    return JoinDecision(
        decision_id="join-decision-"
        + sha256_digest(identity).split(":", 1)[1][:24],
        cluster_id=cluster.cluster_id,
        observation_id=observation.observation_id,
        profile_revision_id=profile.profile_revision_id,
        disposition=disposition,
        reason_codes=tuple(reasons),
        pairwise_decisions=pairwise,
        medoid_observation_id=medoid_id,
        medoid_distance=medoid_distance,
    )


def write_cluster_decision(decision: OccurrenceClusterDecision) -> None:
    if not isinstance(decision, OccurrenceClusterDecision):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "cluster decision persistence requires a typed decision",
        )


def _new_cluster(
    observation: ActionObservation,
    profile: ActionMergeProfile,
    clustering_version: str,
    *,
    unresolved: bool = False,
) -> ProvisionalCluster:
    return ProvisionalCluster.create(
        (observation,),
        profile,
        clustering_version,
        status="unresolved" if unresolved else "provisional",
    )


def _cluster_score(
    decision: JoinDecision,
) -> float:
    return decision.medoid_distance if decision.medoid_distance is not None else 1.0


def _cluster_decision(
    observation: ActionObservation,
    profile: ActionMergeProfile,
    clustering_version: str,
    candidate_decisions: Sequence[JoinDecision],
    selected: JoinDecision | None,
    disposition: JoinDisposition,
    reason_codes: Sequence[str],
) -> OccurrenceClusterDecision:
    candidate_ids = tuple(item.cluster_id for item in candidate_decisions)
    identity = {
        "observation_id": observation.observation_id,
        "profile_revision_id": profile.profile_revision_id,
        "clustering_version": clustering_version,
        "candidate_decision_ids": tuple(item.decision_id for item in candidate_decisions),
        "selected_cluster_id": None if selected is None else selected.cluster_id,
        "disposition": disposition,
        "reason_codes": tuple(reason_codes),
    }
    return OccurrenceClusterDecision(
        decision_id="cluster-decision-"
        + sha256_digest(identity).split(":", 1)[1][:24],
        clustering_version=clustering_version,
        profile_revision_id=profile.profile_revision_id,
        observation_id=observation.observation_id,
        candidate_cluster_ids=candidate_ids,
        selected_cluster_id=None if selected is None else selected.cluster_id,
        disposition=disposition,
        reason_codes=tuple(reason_codes),
        join_decision_ids=tuple(item.decision_id for item in candidate_decisions),
    )


def aggregate_occurrences(
    observations: Sequence[ActionObservation],
    profile: ActionMergeProfile,
    clustering_version: str,
    *,
    coverage: Coverage | None = None,
) -> AggregationResult:
    resolved = tuple(observations)
    if any(not isinstance(item, ActionObservation) for item in resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence aggregation requires typed observations",
            details={"field": "observations"},
        )
    if not isinstance(profile, ActionMergeProfile):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "occurrence aggregation requires a versioned merge profile",
        )
    _require_text("clustering_version", clustering_version)
    if coverage is not None and not isinstance(coverage, Coverage):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "aggregation coverage must be typed")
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
            "aggregation input repeats an observation identity",
            details={"reason_code": "duplicate_observation_id"},
        )
    clusters: list[ProvisionalCluster] = []
    join_decisions: list[JoinDecision] = []
    cluster_decisions: list[OccurrenceClusterDecision] = []
    unresolved_ids: list[str] = []
    excluded_ids: list[str] = []
    fresh_reference = next(
        (
            item
            for item in ordered
            if item.status not in {ObservationStatus.STALE, ObservationStatus.INVALID}
        ),
        ordered[0] if ordered else None,
    )
    source_identity = None if fresh_reference is None else (
        fresh_reference.video_id,
        fresh_reference.original_video_revision_id,
        fresh_reference.source_checksum,
        fresh_reference.timeline_version,
        fresh_reference.timestamp_mapping_version,
    )
    for observation in ordered:
        observation_identity = (
            observation.video_id,
            observation.original_video_revision_id,
            observation.source_checksum,
            observation.timeline_version,
            observation.timestamp_mapping_version,
        )
        if observation_identity != source_identity:
            excluded_ids.append(observation.observation_id)
            cluster_decisions.append(
                _cluster_decision(
                    observation,
                    profile,
                    clustering_version,
                    (),
                    None,
                    JoinDisposition.REJECT,
                    ("cross_timeline_mapping_rejected",),
                )
            )
            continue
        if observation.status in {ObservationStatus.STALE, ObservationStatus.INVALID}:
            excluded_ids.append(observation.observation_id)
            decision = _cluster_decision(
                observation,
                profile,
                clustering_version,
                (),
                None,
                JoinDisposition.REJECT,
                ("stale_or_invalid_observation",),
            )
            cluster_decisions.append(decision)
            continue
        candidates: list[JoinDecision] = []
        evaluated: list[JoinDecision] = []
        for cluster in clusters:
            decision = can_join(cluster, observation, profile, coverage=coverage)
            evaluated.append(decision)
            join_decisions.append(decision)
            if decision.disposition is JoinDisposition.JOIN:
                candidates.append(decision)
        if not candidates:
            unresolved_pairwise = tuple(
                item
                for item in join_decisions
                if item.observation_id == observation.observation_id
                and item.disposition is JoinDisposition.UNRESOLVED
            )
            unresolved = observation.status is ObservationStatus.UNRESOLVED or bool(
                unresolved_pairwise
            )
            if unresolved:
                unresolved_ids.append(observation.observation_id)
            cluster = _new_cluster(
                observation,
                profile,
                clustering_version,
                unresolved=unresolved,
            )
            clusters.append(cluster)
            cluster_decisions.append(
                _cluster_decision(
                    observation,
                    profile,
                    clustering_version,
                    evaluated,
                    None,
                    JoinDisposition.UNRESOLVED if unresolved else JoinDisposition.NEW_CLUSTER,
                    (
                        "observation_unresolved"
                        if unresolved
                        else "no_compatible_cluster"
                    ,),
                )
            )
            continue
        candidates.sort(
            key=lambda item: (
                _cluster_score(item),
                next(
                    cluster.start_ms
                    for cluster in clusters
                    if cluster.cluster_id == item.cluster_id
                ),
                item.cluster_id,
            )
        )
        selected = candidates[0]
        if len(candidates) > 1:
            score_delta = _cluster_score(candidates[1]) - _cluster_score(selected)
            if score_delta <= profile.ambiguity_margin:
                unresolved_ids.append(observation.observation_id)
                cluster_decisions.append(
                    _cluster_decision(
                        observation,
                        profile,
                        clustering_version,
                        evaluated,
                        None,
                        JoinDisposition.UNRESOLVED,
                        ("ambiguous_cluster_assignment",),
                    )
                )
                clusters.append(
                    _new_cluster(
                        observation,
                        profile,
                        clustering_version,
                        unresolved=True,
                    )
                )
                continue
        selected_cluster_index = next(
            index
            for index, cluster in enumerate(clusters)
            if cluster.cluster_id == selected.cluster_id
        )
        clusters[selected_cluster_index] = clusters[selected_cluster_index].with_observation(
            observation,
            profile,
        )
        cluster_decisions.append(
            _cluster_decision(
                observation,
                profile,
                clustering_version,
                evaluated,
                selected,
                JoinDisposition.JOIN,
                ("selected_best_cluster",),
            )
        )
    clusters = sorted(
        clusters,
        key=lambda item: (
            item.start_ms,
            item.end_ms,
            item.canonical_observation_id,
        ),
    )
    join_decisions = sorted(
        join_decisions,
        key=lambda item: (
            item.observation_id,
            item.cluster_id,
            item.decision_id,
        ),
    )
    cluster_decisions = sorted(
        cluster_decisions,
        key=lambda item: (item.observation_id, item.decision_id),
    )
    unresolved_ids = tuple(sorted(set(unresolved_ids)))
    excluded_ids = tuple(sorted(set(excluded_ids)))
    identity = {
        "profile_revision_id": profile.profile_revision_id,
        "clustering_version": clustering_version,
        "observation_digests": tuple(item.digest() for item in ordered),
        "clusters": tuple(item.digest() for item in clusters),
        "join_decisions": tuple(item.digest() for item in join_decisions),
        "cluster_decisions": tuple(item.digest() for item in cluster_decisions),
        "unresolved_observation_ids": unresolved_ids,
        "excluded_observation_ids": excluded_ids,
    }
    return AggregationResult(
        aggregation_id="aggregation-" + sha256_digest(identity).split(":", 1)[1][:24],
        profile_revision_id=profile.profile_revision_id,
        clustering_version=clustering_version,
        clusters=tuple(clusters),
        join_decisions=tuple(join_decisions),
        cluster_decisions=tuple(cluster_decisions),
        unresolved_observation_ids=unresolved_ids,
        excluded_observation_ids=excluded_ids,
    )


OCCURRENCE_AGGREGATOR_SCHEMA_DIGEST = sha256_digest(
    {
        "version": OCCURRENCE_AGGREGATOR_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (
                ProvisionalCluster,
                JoinDecision,
                OccurrenceClusterDecision,
                AggregationResult,
            )
        },
        "dispositions": tuple(item.value for item in JoinDisposition),
    }
)


__all__ = [
    "AggregationResult",
    "JoinDecision",
    "JoinDisposition",
    "OCCURRENCE_AGGREGATOR_SCHEMA_DIGEST",
    "OCCURRENCE_AGGREGATOR_SCHEMA_VERSION",
    "OccurrenceClusterDecision",
    "ProvisionalCluster",
    "aggregate_occurrences",
    "can_join",
    "choose_medoid",
    "write_cluster_decision",
]
