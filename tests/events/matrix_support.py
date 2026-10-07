"""Offline acceptance runner; provider/verifier outputs are frozen JSON inputs.

The text projection is a protocol oracle, not the production QueryEngine renderer.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from xihevideo_causal_qa.contracts import to_canonical_data
from xihevideo_causal_qa.events import (
    ActionMergeProfile, ActionObservation, BoundaryRefinementResult, Coverage,
    DedupeProfile, VerificationAggregate, aggregate_occurrences,
    derive_coverage_aware_status, fold_duplicate_observations, load_merge_profile,
    run_occurrence_matrix_case,
)
from xihevideo_causal_qa.runtime.errors import ContractError
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from tests.events.repository_support import make_repository


FIXTURE_PATH = Path(__file__).parents[1] / "fixtures/events/occurrence_matrix_v1.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
NOW = datetime.fromisoformat("2026-10-07T00:00:00+00:00")


def observations_for(case):
    return tuple(
        ActionObservation(**{**row, "created_at": datetime.fromisoformat(row["created_at"])})
        for row in case["observations"]
    )


def profile_for(case):
    custom = FIXTURE["custom_profiles"].get(case["profile"])
    if custom is None:
        return load_merge_profile(case["profile"], FIXTURE["profile_version"])
    base = load_merge_profile(custom["base"], FIXTURE["profile_version"])
    return ActionMergeProfile.build(**{
        **base.checksum_payload(), **{key: value for key, value in custom.items() if key != "base"},
    })


def coverage_for(case):
    data = case["coverage"]
    return Coverage(
        ranges=tuple(GlobalTimeSpan(*span) for span in data["ranges"]),
        gap_ranges=tuple(GlobalTimeSpan(*span) for span in data["gaps"]),
        status=data["status"], provenance=("acceptance:declared-search-coverage",),
    )


def verification_for(cluster, specification):
    first = cluster.observations[0]
    return VerificationAggregate(
        verification_aggregate_id="acceptance-verification-" + first.observation_id,
        verification_status=specification["status"],
        observation_ids=tuple(specification["members"]),
        action_type=first.normalized_action_type,
        subject_refs=tuple(dict.fromkeys(ref for o in cluster.observations for ref in o.subject_refs)),
        object_refs=tuple(dict.fromkeys(ref for o in cluster.observations for ref in o.object_refs)),
        supporting_evidence_ids=tuple(specification["supporting_evidence_ids"]),
        contradicting_evidence_ids=tuple(specification["contradicting_evidence_ids"]),
        coverage=Coverage.complete(tuple(GlobalTimeSpan(*r) for r in specification["coverage_ranges"])),
        required_fields_coverage=("action_type", "subject_refs"),
        conflict_summary=specification["conflict_summary"],
        verifier_model_version="acceptance-verifier-v1",
        provenance=("acceptance:frozen-verifier-output",), created_at=NOW,
    )


def boundary_for(cluster, specification):
    data = specification["boundary"]
    if data["status"] == "unresolved":
        return BoundaryRefinementResult.coarse(
            cluster.span, reason_code=data["reason_code"], created_at=NOW,
        )
    return BoundaryRefinementResult(
        boundary_refinement_result_id="acceptance-boundary-" + cluster.canonical_observation_id,
        original_start_ms=cluster.start_ms, original_end_ms=cluster.end_ms,
        refined_start_ms=data["global_range"][0], refined_end_ms=data["global_range"][1],
        boundary_precision=data["precision"],
        temporal_evidence_refs=tuple(data["temporal_evidence_refs"]),
        refiner_model_version="acceptance-refiner-v1", status=data["status"],
        reason_code="frame_and_audio_boundary", provenance=("acceptance:boundary",), created_at=NOW,
    )


def _timestamp(milliseconds):
    seconds, fraction = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}" + (f".{fraction:03d}" if fraction else "")


def render_protocol_answer(eligibility, occurrences, disclosure=None, canonical=None):
    eligible_ids = set(eligibility.eligible_occurrence_ids)
    selected = sorted(
        {o.occurrence_id: o for o in occurrences if o.occurrence_id in eligible_ids}.values(),
        key=lambda o: (o.start_ms, o.end_ms, o.occurrence_id),
    )
    sentences = [
        f"{', '.join(o.subject_refs)}: "
        f"{'approximately ' if o.boundary_precision.value == 'coarse' else ''}"
        f"{_timestamp(o.start_ms)}-{_timestamp(o.end_ms)}"
        f"{' (replay)' if o.is_replay else ''}."
        for o in selected
    ]
    if disclosure:
        sentences.append(disclosure)
    return {
        "status": eligibility.status.value,
        "ranges": [[o.start_ms, o.end_ms] for o in selected],
        "text": " ".join(sentences),
        "event_time_text": (
            "Actual event time is unknown."
            if canonical is not None and canonical.event_time_start is None else None
        ),
    }


@dataclass
class MatrixExecution:
    observations: tuple
    profile: object
    aggregation: object
    dedupe: object
    occurrences: tuple
    verification_failures: tuple
    matrix: object
    answer: dict
    artifacts: dict


def execute_case(case, *, reverse=False, connection: sqlite3.Connection | None = None):
    """Execute one case, optionally borrowing an empty migrated workspace.

    The caller retains ownership of a supplied connection, including on failure.
    """
    observations = observations_for(case)
    if reverse:
        observations = tuple(reversed(observations))
    profile = profile_for(case)
    coverage = coverage_for(case)
    owns_connection = connection is None
    if owns_connection:
        connection, repository = make_repository()
    else:
        repository = OccurrenceRepository(connection)
    try:
        repository.append_observations(observations)
        dedupe = fold_duplicate_observations(observations, DedupeProfile.default()) if observations else None
        if dedupe is not None:
            repository.persist_duplicate_members(dedupe)
        aggregation = aggregate_occurrences(observations, profile, FIXTURE["clustering_version"], coverage=coverage)
        repository.persist_aggregation(aggregation, profile)
        # Expectations are checked before looking up verifier fixtures by membership.
        assert [
            {"members": list(c.member_observation_ids), "global_range": [c.start_ms, c.end_ms]}
            for c in aggregation.clusters
        ] == case["expected_clusters"]
        occurrences, failures = [], []
        for cluster in aggregation.clusters:
            specification = next(s for s in case["verifications"] if tuple(s["members"]) == cluster.member_observation_ids)
            verification = verification_for(cluster, specification)
            boundary = boundary_for(cluster, specification)
            try:
                published = repository.publish_occurrence(cluster, verification, boundary)
            except ContractError as error:
                if specification["status"] == "confirmed":
                    raise
                failures.append({"members": list(cluster.member_observation_ids), "code": error.code.value})
            else:
                assert specification["status"] == "confirmed", "Unverified occurrence published"
                assert repository.publish_occurrence(cluster, verification, boundary) == published
                occurrences.append(published)
        canonical = None
        if case.get("canonical"):
            canonical = repository.build_canonical_event(normalized_event_type=case["action"], created_at=NOW)
            occurrences = [repository.link_canonical_event(o.occurrence_id, canonical) for o in occurrences]
        fresh = repository.list_fresh_occurrences("video-1", "revision-1", "timeline-v1")
        assert set(o.occurrence_revision_id for o in fresh) == set(o.occurrence_revision_id for o in occurrences)
        for occurrence in fresh:
            assert repository.list_occurrence_members(occurrence.occurrence_revision_id) == tuple(sorted(occurrence.member_observation_ids))
        assert repository.observation_count == len(observations)
        for observation in observations:
            assert repository.get_observation(observation.observation_id) == observation
        matrix = run_occurrence_matrix_case(
            case["id"], observations, profile, occurrences=fresh, coverage=coverage,
        )
        eligibility = derive_coverage_aware_status(coverage, case["provider_status"], fresh)
        answer = render_protocol_answer(eligibility, fresh, case["disclosure"], canonical)
        # Store actual SQL publication history and decisions, not synthetic IDs.
        artifacts = {
            "raw_observations": sorted(to_canonical_data(observations), key=lambda o: o["observation_id"]),
            "profile": to_canonical_data(profile),
            "dedupe": to_canonical_data(dedupe),
            "aggregation": to_canonical_data(aggregation),
            "verification_inputs": case["verifications"],
            "verification_failures": failures,
            "occurrence_revisions": [json.loads(row[0]) for row in connection.execute(
                "SELECT payload_json FROM event_occurrences ORDER BY occurrence_id, occurrence_revision"
            )],
            "persisted_decisions": [json.loads(row[0]) for row in connection.execute(
                "SELECT payload_json FROM occurrence_cluster_decisions ORDER BY cluster_decision_id"
            )],
            "matrix": to_canonical_data(matrix), "answer": answer,
        }
        return MatrixExecution(observations, profile, aggregation, dedupe, fresh, tuple(failures), matrix, answer, artifacts)
    finally:
        if owns_connection:
            connection.close()


def stable_artifact(value):
    if isinstance(value, dict):
        return {key: stable_artifact(item) for key, item in value.items() if key != "created_at"}
    if isinstance(value, list):
        return [stable_artifact(item) for item in value]
    return value
