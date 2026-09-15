from __future__ import annotations

import sqlite3
from dataclasses import replace

from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.occurrence_aggregator import (
    ProvisionalCluster,
    aggregate_occurrences,
)
from xihevideo_causal_qa.events.observation import (
    BoundaryRefinementResult,
    Coverage,
    VerificationAggregate,
)
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.events.occurrence_support import occurrence_observation


def make_cluster(
    observation_ids: tuple[str, ...] = ("observation-a",),
    *,
    start_ms: int = 10_000,
    end_ms: int = 11_000,
    provenance: tuple[str, ...] = (),
) -> ProvisionalCluster:
    observations = tuple(
        occurrence_observation(
            observation_id,
            start_ms=start_ms + index * 100,
            end_ms=end_ms + index * 100,
            provenance=provenance,
        )
        for index, observation_id in enumerate(observation_ids)
    )
    profile = load_merge_profile("continuous", "1.0.0")
    return aggregate_occurrences(observations, profile, "cluster-v1").clusters[0]


def make_verification(cluster: ProvisionalCluster) -> VerificationAggregate:
    first = cluster.observations[0]
    return VerificationAggregate.confirm(
        cluster.member_observation_ids,
        tuple(dict.fromkeys(ref for item in cluster.observations for ref in item.evidence_refs)),
        Coverage.complete((GlobalTimeSpan(cluster.start_ms, cluster.end_ms),)),
        action_type=first.normalized_action_type,
        subject_refs=first.subject_refs,
        object_refs=first.object_refs,
        verifier_model_version="verifier-v1",
    )


def make_boundary(cluster: ProvisionalCluster) -> BoundaryRefinementResult:
    return BoundaryRefinementResult.coarse(
        cluster.span,
        reason_code="refiner_unavailable",
    )


def make_repository() -> tuple[sqlite3.Connection, object]:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)
    from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository

    return connection, OccurrenceRepository(connection)


def make_mixed_revision_cluster() -> ProvisionalCluster:
    first = occurrence_observation("observation-a")
    second = replace(
        occurrence_observation("observation-b", start_ms=10_500, end_ms=11_500),
        original_video_revision_id="revision-2",
        timeline_version="timeline-v2",
        source_checksum="sha256:" + "b" * 64,
    )
    profile = load_merge_profile("continuous", "1.0.0")
    return ProvisionalCluster.create(
        (first, second),
        profile,
        "cluster-v1",
    )
