from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest

from xihevideo_causal_qa.events.evidence_families import (
    DedupeProfile,
    fold_duplicate_observations,
)
from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.observation import EvidenceModality, EvidenceSpan
from xihevideo_causal_qa.events.occurrence_aggregator import aggregate_occurrences
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

from tests.events.repository_support import (
    make_cluster,
    make_repository,
    make_verification,
)
from tests.events.test_root_evidence_dedupe import observation, root_family


def make_evidence_span(evidence_id: str = "evidence-1") -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=evidence_id,
        artifact_id=f"artifact-{evidence_id}",
        storage_key=f"evidence/{evidence_id}.json",
        source_digest="sha256:" + "c" * 64,
        modality=EvidenceModality.FRAME,
        video_id="video-1",
        original_video_revision_id="revision-1",
        global_start_ms=10_000,
        global_end_ms=11_000,
        source_model="frame-model",
        model_version="1.0.0",
        source_schema_version="frame-v1",
        root_family_seed="frame-seed-1",
        root_evidence_family_id="evidence-family-1",
        timestamp_mapping_version="mapping-v1",
        timeline_version="timeline-v1",
        source_checksum="sha256:" + "a" * 64,
        provenance=("provider:frame",),
    )


def test_persist_aggregation_populates_decision_lineage_columns() -> None:
    connection, repository = make_repository()
    profile = load_merge_profile("continuous", "1.0.0")
    cluster = make_cluster(("observation-a", "observation-b"))
    repository.append_observations(cluster.observations)
    result = aggregate_occurrences(cluster.observations, profile, "cluster-v1")

    repository.persist_aggregation(result, profile)

    decision = next(
        item for item in result.cluster_decisions if item.selected_cluster_id is not None
    )
    row = connection.execute(
        """
        SELECT observation_id, candidate_cluster_id, selected_cluster_id,
               medoid_observation_id, member_observation_ids_json,
               candidate_cluster_ids, pairwise_decisions_json, join_decision_ids,
               merge_profile_id, merge_profile_version, profile_revision_id,
               clustering_version, decision_status, reason_codes_json
        FROM occurrence_cluster_decisions
        WHERE cluster_decision_id = ?
        """,
        (decision.decision_id,),
    ).fetchone()

    assert row is not None
    assert row[0] == decision.observation_id
    assert row[1] == decision.candidate_cluster_ids[0]
    assert row[2] == decision.selected_cluster_id
    assert row[3] == cluster.medoid_observation_id
    assert json.loads(row[4]) == list(cluster.member_observation_ids)
    assert json.loads(row[5]) == list(decision.candidate_cluster_ids)
    assert json.loads(row[6])
    assert json.loads(row[7]) == list(decision.join_decision_ids)
    assert row[8] == profile.profile_id
    assert row[9] == profile.version
    assert row[10] == decision.profile_revision_id
    assert row[11] == result.clustering_version
    assert row[12] == decision.disposition.value
    assert json.loads(row[13]) == list(decision.reason_codes)


def test_persist_aggregation_infers_profile_version_without_explicit_profile() -> None:
    connection, repository = make_repository()
    profile = load_merge_profile("continuous", "1.0.0")
    cluster = make_cluster(("observation-a", "observation-b"))
    repository.append_observations(cluster.observations)
    result = aggregate_occurrences(cluster.observations, profile, "cluster-v1")

    repository.persist_aggregation(result)
    repository.persist_aggregation(result)

    rows = connection.execute(
        "SELECT merge_profile_id, merge_profile_version, profile_revision_id "
        "FROM occurrence_cluster_decisions"
    ).fetchall()
    assert rows == [(profile.profile_id, profile.version, profile.profile_revision_id)] * 2
    connection.close()


def test_evidence_span_persistence_uses_evidence_id_as_schema_span_id() -> None:
    _connection, repository = make_repository()
    span = make_evidence_span()

    assert span.evidence_span_id == span.evidence_id
    assert repository.append_evidence_spans((span,)) == (span,)
    assert repository.append_evidence_spans((span,)) == (span,)
    assert repository.get_evidence_span(span.evidence_id) == span
    assert repository.list_evidence_spans(
        span.video_id,
        span.original_video_revision_id,
        span.timeline_version,
    ) == (span,)


def test_evidence_span_identity_conflict_is_rejected() -> None:
    _connection, repository = make_repository()
    span = make_evidence_span()
    repository.append_evidence_spans((span,))

    with pytest.raises(ContractError) as exc_info:
        repository.append_evidence_spans(
            (replace(span, source_digest="sha256:" + "d" * 64),)
        )

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT


def test_persist_aggregation_and_profile_are_idempotent() -> None:
    connection, repository = make_repository()
    profile = load_merge_profile("continuous", "1.0.0")
    cluster = make_cluster(("observation-a", "observation-b"))
    repository.append_observations(cluster.observations)
    result = aggregate_occurrences(cluster.observations, profile, "cluster-v1")

    repository.persist_aggregation(result, profile)
    repository.persist_aggregation(result, profile)

    assert connection.execute(
        "SELECT COUNT(*) FROM occurrence_cluster_decisions"
    ).fetchone()[0] == len(result.cluster_decisions)
    assert connection.execute(
        "SELECT COUNT(*) FROM action_merge_profiles"
    ).fetchone()[0] == 1


def test_duplicate_member_persistence_rejects_same_result_with_changed_payload() -> None:
    connection, repository = make_repository()
    family = root_family()
    observations = (
        observation("observation-a", root=family),
        observation("observation-b", root=family, start_ms=10_110, end_ms=10_290),
    )
    result = fold_duplicate_observations(observations, DedupeProfile.default())
    repository.append_observations(observations)
    repository.persist_duplicate_members(result)
    repository.persist_duplicate_members(result)

    changed_group = replace(result.duplicate_groups[0], fold_reason="changed-reason")
    changed = replace(result, duplicate_groups=(changed_group,))
    with pytest.raises(ContractError) as exc_info:
        repository.persist_duplicate_members(changed)

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT
    assert connection.execute(
        "SELECT COUNT(*) FROM observation_duplicate_members"
    ).fetchone()[0] == 2


def test_staling_an_old_revision_marks_the_latest_revision_without_collision() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    original = repository.publish_occurrence(cluster, make_verification(cluster))
    canonical = repository.create_canonical_event(
        repository.build_canonical_event(normalized_event_type="vehicle_stop")
    )
    linked = repository.link_canonical_event(original.occurrence_id, canonical)

    repository.mark_occurrence_revision_stale(original.occurrence_revision_id, "reprocessed")
    repository.mark_occurrence_revision_stale(original.occurrence_revision_id, "reprocessed")

    assert repository.list_fresh_occurrences(
        original.video_id,
        original.original_video_revision_id,
        original.timeline_version,
    ) == ()
    assert repository.occurrence_revision_count == 3
    latest = repository._latest_occurrence(original.occurrence_id)
    assert latest.occurrence_revision == 3
    assert latest.canonical_event_id == linked.canonical_event_id
    assert latest.stale_status.value == "stale"


def test_republish_after_stale_appends_a_fresh_occurrence_revision() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    verification = make_verification(cluster)
    repository.append_observations(cluster.observations)
    original = repository.publish_occurrence(cluster, verification)
    repository.mark_occurrence_revision_stale(original.occurrence_revision_id, "profile_changed")

    republished = repository.publish_occurrence(cluster, verification)

    assert republished.occurrence_id == original.occurrence_id
    assert republished.occurrence_revision == 3
    assert republished.stale_status.value == "fresh"
    assert repository.occurrence_revision_count == 3
    assert repository.list_fresh_occurrences(
        original.video_id,
        original.original_video_revision_id,
        original.timeline_version,
    ) == (republished,)


def test_republish_with_new_profile_appends_replacement_payload() -> None:
    _connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    original = repository.publish_occurrence(cluster, make_verification(cluster))
    repository.mark_occurrence_revision_stale(original.occurrence_revision_id, "profile_changed")

    profile = load_merge_profile("short", "1.0.0")
    result = aggregate_occurrences(cluster.observations, profile, "cluster-v2")
    replacement_cluster = result.clusters[0]
    replacement = repository.publish_occurrence(
        replacement_cluster,
        make_verification(replacement_cluster),
    )

    assert replacement.occurrence_id == original.occurrence_id
    assert replacement.occurrence_revision == 3
    assert replacement.merge_profile_id == profile.profile_id
    assert replacement.clustering_version == "cluster-v2"
    assert replacement.stale_status.value == "fresh"
    assert repository.occurrence_revision_count == 3


def test_occurrence_tables_reject_direct_updates_and_deletes() -> None:
    connection, repository = make_repository()
    cluster = make_cluster()
    repository.append_observations(cluster.observations)
    occurrence = repository.publish_occurrence(cluster, make_verification(cluster))
    repository.append_evidence_spans((make_evidence_span(),))

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE event_occurrences SET end_ms = end_ms + 1 WHERE occurrence_revision_id = ?",
            (occurrence.occurrence_revision_id,),
        )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "DELETE FROM evidence_spans WHERE evidence_span_id = ?",
            ("evidence-1",),
        )


def test_structured_compatibility_columns_mirror_json_projections() -> None:
    connection, repository = make_repository()
    profile = load_merge_profile("continuous", "1.0.0")
    cluster = make_cluster(("observation-a", "observation-b"))
    verification = make_verification(cluster)
    repository.append_observations(cluster.observations)
    repository.persist_aggregation(
        aggregate_occurrences(cluster.observations, profile, "cluster-v1"),
        profile,
    )
    occurrence = repository.publish_occurrence(cluster, verification)
    canonical = repository.create_canonical_event(
        repository.build_canonical_event(
            normalized_event_type="vehicle_stop",
            event_time_precision="interval",
            event_time_start=10_000,
            event_time_end=11_000,
            order_constraints=("before:vehicle_move",),
            time_source="test",
            review_status="reviewed",
            provenance=("canonical:test",),
        )
    )

    observation_row = connection.execute(
        """
        SELECT subject_refs, subject_refs_json, evidence_refs, evidence_refs_json,
               provenance, provenance_json
        FROM action_observations
        WHERE observation_id = ?
        """,
        ("observation-a",),
    ).fetchone()
    assert observation_row is not None
    assert observation_row[0] == observation_row[1]
    assert observation_row[2] == observation_row[3]
    assert observation_row[4] == observation_row[5]

    occurrence_row = connection.execute(
        """
        SELECT subject_refs, subject_refs_json, member_observation_ids,
               supporting_evidence_ids, contradicting_evidence_ids,
               provenance, provenance_json
        FROM event_occurrences
        WHERE occurrence_revision_id = ?
        """,
        (occurrence.occurrence_revision_id,),
    ).fetchone()
    assert occurrence_row is not None
    assert occurrence_row[0] == occurrence_row[1]
    assert json.loads(occurrence_row[2]) == list(occurrence.member_observation_ids)
    assert json.loads(occurrence_row[3]) == list(occurrence.supporting_evidence_ids)
    assert json.loads(occurrence_row[4]) == list(occurrence.contradicting_evidence_ids)
    assert occurrence_row[5] == occurrence_row[6]

    canonical_row = connection.execute(
        """
        SELECT order_constraints, order_constraints_json, provenance, provenance_json
        FROM canonical_events
        WHERE canonical_event_id = ?
        """,
        (canonical.canonical_event_id,),
    ).fetchone()
    assert canonical_row is not None
    assert canonical_row[0] == canonical_row[1]
    assert canonical_row[2] == canonical_row[3]
