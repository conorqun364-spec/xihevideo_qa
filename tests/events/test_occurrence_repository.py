from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import sqlite3

import pytest

from xihevideo_causal_qa.events.canonical_event import EventOccurrence, EventTimePrecision
from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.observation import BoundaryRefinementResult, ObservationStatus
from xihevideo_causal_qa.events.occurrence_aggregator import ProvisionalCluster
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.migrations import MigrationRunner

from tests.events.repository_support import (
    make_boundary,
    make_cluster,
    make_mixed_revision_cluster,
    make_repository,
    make_verification,
)
from tests.events.occurrence_support import occurrence_observation


def test_publish_requires_verification_aggregate() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)

    with pytest.raises(ContractError) as exc_info:
        repository.publish_occurrence(cluster, None)

    assert exc_info.value.code is ErrorCode.CANDIDATE_UNVERIFIED


def test_occurrence_member_relation_preserves_all_observations() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster(("observation-a", "observation-b"))
    repository.append_observations(cluster.observations)
    occurrence = repository.publish_occurrence(cluster, make_verification(cluster))

    assert repository.list_occurrence_members(occurrence.occurrence_revision_id) == (
        "observation-a",
        "observation-b",
    )
    assert repository.observation_count == 2
    assert repository.occurrence_revision_count == 1


def test_stale_revision_is_excluded_from_fresh_listing() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    occurrence = repository.publish_occurrence(cluster, make_verification(cluster))

    repository.mark_occurrence_revision_stale(
        occurrence.occurrence_revision_id,
        "merge_profile_changed",
    )

    assert repository.list_fresh_occurrences(
        occurrence.video_id,
        occurrence.original_video_revision_id,
        occurrence.timeline_version,
    ) == ()
    assert repository.occurrence_revision_count == 2


def test_boundary_failure_keeps_confirmed_coarse_occurrence() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    occurrence = repository.publish_occurrence(
        cluster,
        make_verification(cluster),
        make_boundary(cluster),
    )

    assert occurrence.verification_status.value == "confirmed"
    assert occurrence.boundary_precision.value == "coarse"
    assert occurrence.start_ms == cluster.start_ms
    assert occurrence.end_ms == cluster.end_ms


def test_revision_mismatch_cannot_publish_occurrence() -> None:
    _connection, repository = make_repository()
    cluster = make_mixed_revision_cluster()
    repository.append_observations(cluster.observations)

    with pytest.raises(ContractError) as exc_info:
        repository.publish_occurrence(cluster, make_verification(cluster))

    assert exc_info.value.code is ErrorCode.REVISION_MISMATCH


def test_mapping_revision_mismatch_cannot_publish_occurrence() -> None:
    _connection, repository = make_repository()
    first = occurrence_observation("observation-a")
    second = replace(
        occurrence_observation("observation-b", start_ms=10_500, end_ms=11_500),
        timestamp_mapping_version="mapping-v2",
    )
    profile = load_merge_profile("continuous", "1.0.0")
    cluster = ProvisionalCluster.create((first, second), profile, "cluster-v1")
    repository.append_observations(cluster.observations)

    with pytest.raises(ContractError) as exc_info:
        repository.publish_occurrence(cluster, make_verification(cluster))

    assert exc_info.value.code is ErrorCode.MAPPING_INVALID


@pytest.mark.parametrize("status", [ObservationStatus.STALE, ObservationStatus.INVALID])
def test_publication_rejects_stale_or_invalid_members(status: ObservationStatus) -> None:
    _connection, repository = make_repository()
    original = make_cluster()
    cluster = replace(
        original,
        observations=(replace(original.observations[0], status=status),),
    )
    repository.append_observations(cluster.observations)

    with pytest.raises(ContractError) as exc_info:
        repository.publish_occurrence(cluster, make_verification(cluster))

    assert exc_info.value.code is ErrorCode.CANDIDATE_UNVERIFIED
    assert exc_info.value.details["reason_code"] == "stale_or_invalid_observation"


def test_verification_semantics_must_match_occurrence_cluster() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    mismatched = replace(make_verification(cluster), action_type="different_action")

    with pytest.raises(ContractError) as exc_info:
        repository.publish_occurrence(cluster, mismatched)

    assert exc_info.value.code is ErrorCode.CANDIDATE_UNVERIFIED
    assert exc_info.value.details["reason_code"] == "verification_action_mismatch"


def test_publish_retry_is_idempotent() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    verification = make_verification(cluster)
    repository.append_observations(cluster.observations)

    first = repository.publish_occurrence(cluster, verification)
    second = repository.publish_occurrence(cluster, verification)

    assert first == second
    assert repository.occurrence_revision_count == 1


def test_canonical_event_keeps_unknown_event_time_unknown() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    occurrence = repository.publish_occurrence(cluster, make_verification(cluster))
    canonical = repository.create_canonical_event(
        repository.build_canonical_event(
            normalized_event_type="vehicle_stop",
            event_time_precision=EventTimePrecision.UNKNOWN,
            time_source="unresolved",
            review_status="unresolved",
        )
    )

    linked = repository.link_canonical_event(occurrence.occurrence_id, canonical)

    assert linked.canonical_event_id == canonical.canonical_event_id
    assert canonical.event_time_start is None
    assert canonical.event_time_end is None
    assert canonical.event_time_precision is EventTimePrecision.UNKNOWN


def test_canonical_event_retry_ignores_creation_timestamp() -> None:
    _connection, repository = make_repository()
    first = repository.build_canonical_event(
        normalized_event_type="vehicle_stop",
        time_source="verified_source",
        review_status="reviewed",
        provenance=("canonical:test",),
    )
    second = replace(first, created_at=first.created_at + timedelta(seconds=1))

    assert repository.create_canonical_event(first) == first
    assert repository.create_canonical_event(second) == first
    assert _connection.execute("SELECT COUNT(*) FROM canonical_events").fetchone()[0] == 1


def test_occurrence_repository_enables_foreign_keys_on_default_connection() -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    assert connection.execute("PRAGMA foreign_keys").fetchone() == (0,)

    from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository

    OccurrenceRepository(connection)

    assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)
