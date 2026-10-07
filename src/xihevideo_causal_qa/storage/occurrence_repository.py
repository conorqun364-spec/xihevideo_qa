from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest, to_canonical_data
from xihevideo_causal_qa.events.canonical_event import (
    CanonicalEvent,
    EventOccurrence,
    EventTimePrecision,
    OccurrenceStaleStatus,
)
from xihevideo_causal_qa.events.evidence_families import DedupeResult
from xihevideo_causal_qa.events.merge_profile import ActionMergeProfile
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    ActionPhase,
    BoundaryPrecision,
    BoundaryRefinementResult,
    BoundaryRefinementStatus,
    Coverage,
    CoverageStatus,
    EvidenceModality,
    EvidenceSpan,
    ObservationStatus,
    VerificationAggregate,
    VerificationStatus,
    VisibilityScope,
)
from xihevideo_causal_qa.events.occurrence_aggregator import (
    AggregationResult,
    OccurrenceClusterDecision,
    ProvisionalCluster,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, TimeBasis


class InMemoryOccurrenceRepository:
    """Append-only test repository for observations and dedupe lineage."""

    def __init__(self) -> None:
        self._observations: dict[str, ActionObservation] = {}
        self._observation_id_by_idempotency_key: dict[str, str] = {}
        self._dedupe_result_digests: dict[str, str] = {}
        self._duplicate_relations: set[tuple[str, str, str]] = set()

    def append_observations(
        self,
        observations: Sequence[ActionObservation],
    ) -> tuple[ActionObservation, ...]:
        resolved = tuple(observations)
        if any(not isinstance(item, ActionObservation) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence repository requires typed action observations",
                details={"field": "observations"},
            )
        pending_observations = dict(self._observations)
        pending_keys = dict(self._observation_id_by_idempotency_key)
        for observation in resolved:
            existing = pending_observations.get(observation.observation_id)
            if existing is not None and existing.digest() != observation.digest():
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "observation identity already refers to different immutable data",
                    details={
                        "observation_id": observation.observation_id,
                        "reason_code": "observation_idempotency_conflict",
                    },
                )
            existing_id = pending_keys.get(observation.idempotency_key)
            if existing_id is not None:
                existing_by_key = pending_observations[existing_id]
                if (
                    existing_id != observation.observation_id
                    or existing_by_key.digest() != observation.digest()
                ):
                    raise ContractError(
                        ErrorCode.CAS_CONFLICT,
                        "observation idempotency key already refers to different immutable data",
                        details={
                            "idempotency_key": observation.idempotency_key,
                            "existing_observation_id": existing_id,
                            "reason_code": "observation_idempotency_conflict",
                        },
                    )
            pending_observations.setdefault(observation.observation_id, observation)
            pending_keys.setdefault(
                observation.idempotency_key,
                observation.observation_id,
            )
        self._observations = pending_observations
        self._observation_id_by_idempotency_key = pending_keys
        return resolved

    def get_observation(self, observation_id: str) -> ActionObservation:
        try:
            return self._observations[observation_id]
        except KeyError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "action observation does not exist",
                details={"observation_id": observation_id},
            ) from exc

    def persist_duplicate_members(self, result: DedupeResult) -> None:
        if not isinstance(result, DedupeResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "duplicate member persistence requires a typed dedupe result",
                details={"field": "result"},
            )
        missing = tuple(
            observation_id
            for observation_id in result.preserved_observation_ids
            if observation_id not in self._observations
        )
        if missing:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "dedupe lineage references observations that were not appended",
                details={"missing_observation_ids": missing},
            )
        digest = result.digest()
        existing_digest = self._dedupe_result_digests.get(result.dedupe_result_id)
        if existing_digest is not None and existing_digest != digest:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "dedupe result identity already refers to different immutable data",
                details={"dedupe_result_id": result.dedupe_result_id},
            )
        self._dedupe_result_digests.setdefault(result.dedupe_result_id, digest)
        for group in result.duplicate_groups:
            for member_id in group.member_observation_ids:
                self._duplicate_relations.add(
                    (
                        result.dedupe_result_id,
                        group.canonical_observation_id,
                        member_id,
                    )
                )

    def list_duplicate_members(self, canonical_observation_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    member_id
                    for _, canonical_id, member_id in self._duplicate_relations
                    if canonical_id == canonical_observation_id
                }
            )
        )

    @property
    def observation_count(self) -> int:
        return len(self._observations)

    @property
    def duplicate_relation_count(self) -> int:
        return len(self._duplicate_relations)


def _json_payload(value: object) -> str:
    return canonical_json(value)


def _stable_occurrence_payload(occurrence: EventOccurrence) -> dict[str, Any]:
    """Return the immutable occurrence fields used for retry identity checks."""
    payload = occurrence.to_payload()
    payload.pop("created_at", None)
    return payload


def _stored_occurrence_matches(
    stored_payload_json: object,
    occurrence: EventOccurrence,
) -> bool:
    try:
        stored_payload = json.loads(str(stored_payload_json))
    except (TypeError, ValueError):
        return False
    if not isinstance(stored_payload, dict):
        return False
    stored_payload.pop("created_at", None)
    return stored_payload == _stable_occurrence_payload(occurrence)


def _stored_payload_matches(
    stored_payload_json: object,
    value: object,
) -> bool:
    try:
        stored_payload = json.loads(str(stored_payload_json))
    except (TypeError, ValueError):
        return False
    candidate_payload = to_canonical_data(value)
    if not isinstance(stored_payload, dict) or not isinstance(candidate_payload, dict):
        return False
    stored_payload.pop("created_at", None)
    candidate_payload.pop("created_at", None)
    return stored_payload == candidate_payload


def _decode_datetime(value: object) -> datetime:
    try:
        resolved = datetime.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "persisted occurrence timestamp is invalid",
            details={"value": value},
        ) from exc
    if resolved.tzinfo is None or resolved.utcoffset() is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "persisted occurrence timestamp must be timezone-aware",
            details={"value": value},
        )
    return resolved


def _span_from_payload(payload: Any) -> GlobalTimeSpan:
    if not isinstance(payload, dict):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "persisted coverage range is invalid",
        )
    return GlobalTimeSpan(
        int(payload["start_ms"]),
        int(payload["end_ms"]),
        TimeBasis(str(payload.get("time_basis", TimeBasis.ORIGINAL_GLOBAL_PTS.value))),
    )


def _observation_payload(observation: ActionObservation) -> dict[str, Any]:
    return dict(to_canonical_data(observation))


def _observation_from_payload(payload: dict[str, Any]) -> ActionObservation:
    return ActionObservation(
        observation_id=str(payload["observation_id"]),
        video_id=str(payload["video_id"]),
        original_video_revision_id=str(payload["original_video_revision_id"]),
        processing_shard_id=str(payload["processing_shard_id"]),
        analysis_window_id=str(payload["analysis_window_id"]),
        physical_segment_id=(
            None
            if payload.get("physical_segment_id") is None
            else str(payload["physical_segment_id"])
        ),
        action_type=str(payload["action_type"]),
        normalized_action_type=str(payload["normalized_action_type"]),
        action_phase=ActionPhase(str(payload["action_phase"])),
        subject_refs=tuple(str(item) for item in payload.get("subject_refs", ())),
        object_refs=tuple(str(item) for item in payload.get("object_refs", ())),
        track_refs=tuple(str(item) for item in payload.get("track_refs", ())),
        local_start_ms=int(payload["local_start_ms"]),
        local_end_ms=int(payload["local_end_ms"]),
        global_start_ms=int(payload["global_start_ms"]),
        global_end_ms=int(payload["global_end_ms"]),
        requested_start_ms=int(payload["requested_start_ms"]),
        requested_end_ms=int(payload["requested_end_ms"]),
        actual_first_pts_ms=(
            None
            if payload.get("actual_first_pts_ms") is None
            else int(payload["actual_first_pts_ms"])
        ),
        actual_last_pts_ms=(
            None
            if payload.get("actual_last_pts_ms") is None
            else int(payload["actual_last_pts_ms"])
        ),
        timeline_origin_ms=int(payload["timeline_origin_ms"]),
        source_timebase=str(payload["source_timebase"]),
        timestamp_mapping_version=str(payload["timestamp_mapping_version"]),
        confidence=(
            None if payload.get("confidence") is None else float(payload["confidence"])
        ),
        boundary_precision=BoundaryPrecision(str(payload["boundary_precision"])),
        source_model=str(payload["source_model"]),
        model_version=str(payload["model_version"]),
        source_schema_version=str(payload["source_schema_version"]),
        evidence_refs=tuple(str(item) for item in payload["evidence_refs"]),
        root_evidence_family_ids=tuple(
            str(item) for item in payload["root_evidence_family_ids"]
        ),
        timeline_version=str(payload["timeline_version"]),
        source_checksum=str(payload["source_checksum"]),
        status=ObservationStatus(str(payload["status"])),
        visibility_scope=VisibilityScope(str(payload["visibility_scope"])),
        run_id=None if payload.get("run_id") is None else str(payload["run_id"]),
        idempotency_key=str(payload["idempotency_key"]),
        provenance=tuple(str(item) for item in payload["provenance"]),
        created_at=_decode_datetime(payload["created_at"]),
        input_fingerprint=(
            None
            if payload.get("input_fingerprint") is None
            else str(payload["input_fingerprint"])
        ),
        mapping_error_ms=float(payload.get("mapping_error_ms", 0.0)),
    )


def _evidence_from_payload(payload: dict[str, Any]) -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=str(payload["evidence_id"]),
        artifact_id=str(payload["artifact_id"]),
        storage_key=str(payload["storage_key"]),
        source_digest=str(payload["source_digest"]),
        modality=EvidenceModality(str(payload["modality"])),
        video_id=str(payload["video_id"]),
        original_video_revision_id=str(payload["original_video_revision_id"]),
        global_start_ms=int(payload["global_start_ms"]),
        global_end_ms=int(payload["global_end_ms"]),
        source_model=str(payload["source_model"]),
        model_version=str(payload["model_version"]),
        source_schema_version=str(payload["source_schema_version"]),
        root_family_seed=str(payload["root_family_seed"]),
        root_evidence_family_id=str(payload["root_evidence_family_id"]),
        timestamp_mapping_version=str(payload["timestamp_mapping_version"]),
        timeline_version=str(payload["timeline_version"]),
        source_checksum=str(payload["source_checksum"]),
        provenance=tuple(str(item) for item in payload["provenance"]),
    )


def _evidence_idempotency_key(span: EvidenceSpan) -> str:
    return "evidence-span-" + sha256_digest(span).split(":", 1)[1][:24]


def _coverage_payload(coverage: Coverage) -> dict[str, Any]:
    return dict(to_canonical_data(coverage))


def _coverage_from_payload(payload: dict[str, Any]) -> Coverage:
    return Coverage(
        ranges=tuple(_span_from_payload(item) for item in payload["ranges"]),
        gap_ranges=tuple(_span_from_payload(item) for item in payload.get("gap_ranges", ())),
        status=CoverageStatus(str(payload["status"])),
        provenance=tuple(str(item) for item in payload["provenance"]),
    )


def _verification_payload(verification: VerificationAggregate) -> dict[str, Any]:
    return dict(to_canonical_data(verification))


def _verification_from_payload(payload: dict[str, Any]) -> VerificationAggregate:
    return VerificationAggregate(
        verification_aggregate_id=str(payload["verification_aggregate_id"]),
        verification_status=VerificationStatus(str(payload["verification_status"])),
        observation_ids=tuple(str(item) for item in payload["observation_ids"]),
        action_type=str(payload["action_type"]),
        subject_refs=tuple(str(item) for item in payload.get("subject_refs", ())),
        object_refs=tuple(str(item) for item in payload.get("object_refs", ())),
        supporting_evidence_ids=tuple(
            str(item) for item in payload["supporting_evidence_ids"]
        ),
        contradicting_evidence_ids=tuple(
            str(item) for item in payload.get("contradicting_evidence_ids", ())
        ),
        coverage=_coverage_from_payload(payload["coverage"]),
        required_fields_coverage=tuple(
            str(item) for item in payload["required_fields_coverage"]
        ),
        conflict_summary=(
            None if payload.get("conflict_summary") is None else str(payload["conflict_summary"])
        ),
        verifier_model_version=str(payload["verifier_model_version"]),
        provenance=tuple(str(item) for item in payload["provenance"]),
        created_at=_decode_datetime(payload["created_at"]),
    )


def _boundary_payload(boundary: BoundaryRefinementResult) -> dict[str, Any]:
    return dict(to_canonical_data(boundary))


def _boundary_from_payload(payload: dict[str, Any]) -> BoundaryRefinementResult:
    return BoundaryRefinementResult(
        boundary_refinement_result_id=str(payload["boundary_refinement_result_id"]),
        original_start_ms=int(payload["original_start_ms"]),
        original_end_ms=int(payload["original_end_ms"]),
        refined_start_ms=int(payload["refined_start_ms"]),
        refined_end_ms=int(payload["refined_end_ms"]),
        boundary_precision=BoundaryPrecision(str(payload["boundary_precision"])),
        temporal_evidence_refs=tuple(
            str(item) for item in payload.get("temporal_evidence_refs", ())
        ),
        refiner_model_version=str(payload["refiner_model_version"]),
        status=BoundaryRefinementStatus(str(payload["status"])),
        reason_code=str(payload["reason_code"]),
        provenance=tuple(str(item) for item in payload["provenance"]),
        created_at=_decode_datetime(payload["created_at"]),
    )


def _profile_payload(profile: ActionMergeProfile) -> dict[str, Any]:
    return dict(to_canonical_data(profile))


class OccurrenceRepository:
    """SQLite adapter for append-only observations and occurrence revisions.

    The adapter deliberately stores the complete typed payload alongside indexed
    columns.  Indexed columns support scope/status queries, while the payload
    preserves the exact immutable contract needed for replay and digest checks.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        if not isinstance(connection, sqlite3.Connection):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence repository requires a sqlite connection",
            )
        self._ensure_foreign_keys(connection)
        self._connection = connection
        self._savepoint_counter = 0

    @staticmethod
    def _ensure_foreign_keys(connection: sqlite3.Connection) -> None:
        row = connection.execute("PRAGMA foreign_keys").fetchone()
        foreign_keys = 0 if row is None else int(row[0])
        if foreign_keys != 1 and not connection.in_transaction:
            connection.execute("PRAGMA foreign_keys = ON")
            row = connection.execute("PRAGMA foreign_keys").fetchone()
            foreign_keys = 0 if row is None else int(row[0])
        if foreign_keys != 1:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence repository requires SQLite foreign key enforcement",
                details={
                    "foreign_keys": foreign_keys,
                    "in_transaction": connection.in_transaction,
                },
            )

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        self._savepoint_counter += 1
        savepoint = f"occurrence_repository_{self._savepoint_counter}"
        nested = self._connection.in_transaction
        if nested:
            self._connection.execute(f"SAVEPOINT {savepoint}")
        else:
            self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if nested:
                self._connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                self._connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                self._connection.rollback()
            raise
        else:
            if nested:
                self._connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                self._connection.commit()

    @staticmethod
    def _conflict(message: str, *, details: dict[str, Any]) -> ContractError:
        return ContractError(ErrorCode.CAS_CONFLICT, message, details=details)

    def _load_observation_row(self, row: sqlite3.Row | tuple[Any, ...]) -> ActionObservation:
        payload = json.loads(str(row[0]))
        return _observation_from_payload(payload)

    def _load_evidence_row(self, row: sqlite3.Row | tuple[Any, ...]) -> EvidenceSpan:
        payload = json.loads(str(row[0]))
        return _evidence_from_payload(payload)

    def append_observations(
        self,
        observations: Sequence[ActionObservation],
    ) -> tuple[ActionObservation, ...]:
        resolved = tuple(observations)
        if any(not isinstance(item, ActionObservation) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence repository requires typed action observations",
                details={"field": "observations"},
            )
        returned: list[ActionObservation] = []
        with self._write_transaction():
            for observation in resolved:
                payload_json = _json_payload(observation)
                digest = observation.digest()
                existing = self._connection.execute(
                    "SELECT payload_json, observation_digest FROM action_observations "
                    "WHERE observation_id = ?",
                    (observation.observation_id,),
                ).fetchone()
                if existing is not None:
                    if tuple(existing) != (payload_json, digest):
                        raise self._conflict(
                            "observation identity already refers to different immutable data",
                            details={
                                "observation_id": observation.observation_id,
                                "reason_code": "observation_idempotency_conflict",
                            },
                        )
                    returned.append(_observation_from_payload(json.loads(payload_json)))
                    continue
                existing_key = self._connection.execute(
                    "SELECT payload_json, observation_id FROM action_observations "
                    "WHERE idempotency_key = ?",
                    (observation.idempotency_key,),
                ).fetchone()
                if existing_key is not None:
                    existing_payload, existing_id = existing_key
                    if str(existing_payload) != payload_json:
                        raise self._conflict(
                            "observation idempotency key already refers to different immutable data",
                            details={
                                "idempotency_key": observation.idempotency_key,
                                "existing_observation_id": existing_id,
                                "reason_code": "observation_idempotency_conflict",
                            },
                        )
                    returned.append(_observation_from_payload(json.loads(str(existing_payload))))
                    continue
                self._connection.execute(
                    """
                    INSERT INTO action_observations(
                        observation_id, video_id, original_video_revision_id,
                        processing_shard_id, analysis_window_id, physical_segment_id,
                        action_type, normalized_action_type, action_phase,
                        subject_refs, object_refs, track_refs,
                        subject_refs_json, object_refs_json, track_refs_json,
                        local_start_ms, local_end_ms, global_start_ms, global_end_ms,
                        requested_start_ms, requested_end_ms, actual_first_pts_ms,
                        actual_last_pts_ms, timeline_origin_ms, source_timebase,
                        timestamp_mapping_version, boundary_precision, confidence,
                        source_model, model_version, source_schema_version,
                        evidence_refs, root_evidence_family_ids,
                        evidence_refs_json, root_evidence_family_ids_json,
                        timeline_version, source_checksum, status, visibility_scope,
                        run_id, idempotency_key, input_fingerprint, mapping_error_ms,
                        provenance, provenance_json, observation_digest, payload_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        observation.observation_id,
                        observation.video_id,
                        observation.original_video_revision_id,
                        observation.processing_shard_id,
                        observation.analysis_window_id,
                        observation.physical_segment_id,
                        observation.action_type,
                        observation.normalized_action_type,
                        observation.action_phase.value,
                        _json_payload(observation.subject_refs),
                        _json_payload(observation.object_refs),
                        _json_payload(observation.track_refs),
                        _json_payload(observation.subject_refs),
                        _json_payload(observation.object_refs),
                        _json_payload(observation.track_refs),
                        observation.local_start_ms,
                        observation.local_end_ms,
                        observation.global_start_ms,
                        observation.global_end_ms,
                        observation.requested_start_ms,
                        observation.requested_end_ms,
                        observation.actual_first_pts_ms,
                        observation.actual_last_pts_ms,
                        observation.timeline_origin_ms,
                        observation.source_timebase,
                        observation.timestamp_mapping_version,
                        observation.boundary_precision.value,
                        observation.confidence,
                        observation.source_model,
                        observation.model_version,
                        observation.source_schema_version,
                        _json_payload(observation.evidence_refs),
                        _json_payload(observation.root_evidence_family_ids),
                        _json_payload(observation.evidence_refs),
                        _json_payload(observation.root_evidence_family_ids),
                        observation.timeline_version,
                        observation.source_checksum,
                        observation.status.value,
                        observation.visibility_scope.value,
                        observation.run_id,
                        observation.idempotency_key,
                        observation.input_fingerprint,
                        observation.mapping_error_ms,
                        _json_payload(observation.provenance),
                        _json_payload(observation.provenance),
                        digest,
                        payload_json,
                        observation.created_at.isoformat(),
                    ),
                )
                returned.append(observation)
        return tuple(returned)

    def get_observation(self, observation_id: str) -> ActionObservation:
        row = self._connection.execute(
            "SELECT payload_json FROM action_observations WHERE observation_id = ?",
            (observation_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "action observation does not exist",
                details={"observation_id": observation_id},
            )
        return self._load_observation_row(row)

    def append_evidence_spans(
        self,
        spans: Sequence[EvidenceSpan],
    ) -> tuple[EvidenceSpan, ...]:
        resolved = tuple(spans)
        if any(not isinstance(item, EvidenceSpan) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "evidence span persistence requires typed evidence spans",
                details={"field": "spans"},
            )
        returned: list[EvidenceSpan] = []
        with self._write_transaction():
            for span in resolved:
                payload_json = _json_payload(span)
                idempotency_key = _evidence_idempotency_key(span)
                existing = self._connection.execute(
                    "SELECT payload_json, idempotency_key FROM evidence_spans "
                    "WHERE evidence_span_id = ?",
                    (span.evidence_span_id,),
                ).fetchone()
                if existing is not None:
                    if (
                        str(existing[0]) != payload_json
                        or str(existing[1]) != idempotency_key
                    ):
                        raise self._conflict(
                            "evidence span identity already refers to different immutable data",
                            details={"evidence_span_id": span.evidence_span_id},
                        )
                    returned.append(_evidence_from_payload(json.loads(payload_json)))
                    continue

                existing_key = self._connection.execute(
                    "SELECT evidence_span_id, payload_json FROM evidence_spans "
                    "WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing_key is not None:
                    if (
                        str(existing_key[0]) != span.evidence_span_id
                        or str(existing_key[1]) != payload_json
                    ):
                        raise self._conflict(
                            "evidence span idempotency key already refers to different immutable data",
                            details={"idempotency_key": idempotency_key},
                        )
                    returned.append(
                        _evidence_from_payload(json.loads(str(existing_key[1])))
                    )
                    continue

                existing_source = self._connection.execute(
                    """
                    SELECT evidence_span_id, payload_json
                    FROM evidence_spans
                    WHERE video_id = ?
                      AND original_video_revision_id = ?
                      AND source_collection = ?
                      AND source_id = ?
                      AND modality = ?
                      AND start_ms = ?
                      AND end_ms = ?
                      AND timeline_version = ?
                      AND source_checksum = ?
                    """,
                    (
                        span.video_id,
                        span.original_video_revision_id,
                        "provider_artifacts",
                        span.artifact_id,
                        span.modality.value,
                        span.global_start_ms,
                        span.global_end_ms,
                        span.timeline_version,
                        span.source_checksum,
                    ),
                ).fetchone()
                if existing_source is not None:
                    raise self._conflict(
                        "evidence span source identity already refers to a different immutable data",
                        details={
                            "evidence_span_id": span.evidence_span_id,
                            "existing_evidence_span_id": str(existing_source[0]),
                        },
                    )

                provenance_json = _json_payload(span.provenance)
                family_json = _json_payload((span.root_evidence_family_id,))
                self._connection.execute(
                    """
                    INSERT INTO evidence_spans(
                        evidence_span_id, video_id, original_video_revision_id,
                        occurrence_revision_id, artifact_id, storage_key,
                        source_digest, modality, start_ms, end_ms,
                        source_collection, source_id, source_model, model_version,
                        source_schema_version, root_family_seed,
                        root_evidence_family_id, root_evidence_family_ids,
                        root_evidence_family_ids_json, timestamp_mapping_version,
                        timeline_version, source_checksum, stale_status,
                        provenance, provenance_json, payload_json, idempotency_key,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span.evidence_span_id,
                        span.video_id,
                        span.original_video_revision_id,
                        None,
                        span.artifact_id,
                        span.storage_key,
                        span.source_digest,
                        span.modality.value,
                        span.global_start_ms,
                        span.global_end_ms,
                        "provider_artifacts",
                        span.artifact_id,
                        span.source_model,
                        span.model_version,
                        span.source_schema_version,
                        span.root_family_seed,
                        span.root_evidence_family_id,
                        family_json,
                        family_json,
                        span.timestamp_mapping_version,
                        span.timeline_version,
                        span.source_checksum,
                        "fresh",
                        provenance_json,
                        provenance_json,
                        payload_json,
                        idempotency_key,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                returned.append(span)
        return tuple(returned)

    def get_evidence_span(self, evidence_id: str) -> EvidenceSpan:
        row = self._connection.execute(
            "SELECT payload_json FROM evidence_spans WHERE evidence_span_id = ?",
            (evidence_id,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "evidence span does not exist",
                details={"evidence_span_id": evidence_id},
            )
        return self._load_evidence_row(row)

    def list_evidence_spans(
        self,
        video_id: str,
        revision_id: str,
        timeline_version: str,
    ) -> tuple[EvidenceSpan, ...]:
        rows = self._connection.execute(
            """
            SELECT payload_json
            FROM evidence_spans
            WHERE video_id = ?
              AND original_video_revision_id = ?
              AND timeline_version = ?
            ORDER BY start_ms, end_ms, evidence_span_id
            """,
            (video_id, revision_id, timeline_version),
        ).fetchall()
        return tuple(self._load_evidence_row(row) for row in rows)

    def persist_duplicate_members(self, result: DedupeResult) -> None:
        if not isinstance(result, DedupeResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "duplicate member persistence requires a typed dedupe result",
            )
        with self._write_transaction():
            for observation_id in result.preserved_observation_ids:
                self.get_observation(observation_id)
            for decision in result.decisions:
                payload_json = _json_payload(decision)
                existing = self._connection.execute(
                    """
                    SELECT payload_json
                    FROM observation_dedupe_decisions
                    WHERE dedupe_result_id = ?
                      AND left_observation_id = ?
                      AND right_observation_id = ?
                    """,
                    (
                        result.dedupe_result_id,
                        decision.left_observation_id,
                        decision.right_observation_id,
                    ),
                ).fetchone()
                if existing is not None:
                    if str(existing[0]) != payload_json:
                        raise self._conflict(
                            "dedupe decision identity already refers to different immutable data",
                            details={
                                "dedupe_result_id": result.dedupe_result_id,
                                "left_observation_id": decision.left_observation_id,
                                "right_observation_id": decision.right_observation_id,
                            },
                        )
                    continue
                self._connection.execute(
                    """
                    INSERT INTO observation_dedupe_decisions(
                        dedupe_result_id, left_observation_id, right_observation_id,
                        disposition, reason_code, temporal_iou, containment,
                        payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.dedupe_result_id,
                        decision.left_observation_id,
                        decision.right_observation_id,
                        decision.disposition.value,
                        decision.reason_code,
                        decision.temporal_iou,
                        decision.containment,
                        payload_json,
                    ),
                )
            for group in result.duplicate_groups:
                for member_id in group.member_observation_ids:
                    root_family_ids_json = _json_payload(group.root_evidence_family_ids)
                    existing = self._connection.execute(
                        """
                        SELECT root_evidence_family_ids_json, fold_reason
                        FROM observation_duplicate_members
                        WHERE dedupe_result_id = ?
                          AND canonical_observation_id = ?
                          AND member_observation_id = ?
                        """,
                        (
                            result.dedupe_result_id,
                            group.canonical_observation_id,
                            member_id,
                        ),
                    ).fetchone()
                    if existing is not None:
                        if tuple(existing) != (
                            root_family_ids_json,
                            group.fold_reason,
                        ):
                            raise self._conflict(
                                "duplicate member identity already refers to different immutable data",
                                details={
                                    "dedupe_result_id": result.dedupe_result_id,
                                    "canonical_observation_id": group.canonical_observation_id,
                                    "member_observation_id": member_id,
                                },
                            )
                        continue
                    self._connection.execute(
                        """
                        INSERT INTO observation_duplicate_members(
                            dedupe_result_id, canonical_observation_id,
                            member_observation_id, root_evidence_family_ids_json,
                            fold_reason
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            result.dedupe_result_id,
                            group.canonical_observation_id,
                            member_id,
                            root_family_ids_json,
                            group.fold_reason,
                        ),
                    )

    def list_duplicate_members(self, canonical_observation_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT DISTINCT member_observation_id "
            "FROM observation_duplicate_members "
            "WHERE canonical_observation_id = ? ORDER BY member_observation_id",
            (canonical_observation_id,),
        ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def save_merge_profile(self, profile: ActionMergeProfile) -> ActionMergeProfile:
        if not isinstance(profile, ActionMergeProfile):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "merge profile persistence requires a typed profile",
            )
        payload_json = _json_payload(profile)
        with self._write_transaction():
            existing = self._connection.execute(
                "SELECT payload_json FROM action_merge_profiles "
                "WHERE profile_id = ? AND version = ?",
                (profile.profile_id, profile.version),
            ).fetchone()
            if existing is not None:
                if str(existing[0]) != payload_json:
                    raise self._conflict(
                        "merge profile identity already refers to different immutable data",
                        details={"profile_id": profile.profile_id, "version": profile.version},
                    )
                return profile
            self._connection.execute(
                """
                INSERT INTO action_merge_profiles(
                    profile_id, version, action_category, max_gap_ms,
                    minimum_tiou, minimum_containment, maximum_merged_duration_ms,
                    subject_continuity_required, object_continuity_policy,
                    trajectory_continuity_threshold, minimum_medoid_consistency,
                    ambiguity_margin, hard_cut_policy, state_transition_policy,
                    replay_policy, required_verifier, boundary_refinement_profile,
                    clustering_algorithm, profile_checksum, release_state,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.profile_id,
                    profile.version,
                    profile.action_category,
                    profile.max_gap_ms,
                    profile.minimum_tiou,
                    profile.minimum_containment,
                    profile.maximum_merged_duration_ms,
                    int(profile.subject_continuity_required),
                    profile.object_continuity_policy.value,
                    profile.trajectory_continuity_threshold,
                    profile.minimum_medoid_consistency,
                    profile.ambiguity_margin,
                    profile.hard_cut_policy.value,
                    profile.state_transition_policy.value,
                    profile.replay_policy.value,
                    profile.required_verifier,
                    profile.boundary_refinement_profile,
                    profile.clustering_algorithm.value,
                    profile.profile_checksum,
                    "released",
                    payload_json,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return profile

    def persist_aggregation(
        self,
        result: AggregationResult,
        profile: ActionMergeProfile | None = None,
    ) -> AggregationResult:
        if not isinstance(result, AggregationResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "aggregation persistence requires a typed aggregation result",
            )
        if profile is not None:
            self.save_merge_profile(profile)
        profile_source = profile or (result.clusters[0] if result.clusters else None)
        if profile_source is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "aggregation persistence requires merge profile metadata",
                details={"profile_revision_id": result.profile_revision_id},
            )
        resolved_profile_id = profile_source.profile_id
        resolved_profile_version = (
            profile_source.version
            if profile is not None
            else profile_source.profile_version
        )
        with self._write_transaction():
            for decision in result.cluster_decisions:
                cluster = next(
                    (
                        item
                        for item in result.clusters
                        if item.cluster_id == decision.selected_cluster_id
                    ),
                    None,
                )
                observation = self.get_observation(decision.observation_id)
                member_ids = () if cluster is None else cluster.member_observation_ids
                self._insert_cluster_decision(
                    decision,
                    video_id=observation.video_id,
                    timeline_version=observation.timeline_version,
                    source_checksum=observation.source_checksum,
                    member_observation_ids=member_ids,
                    medoid_observation_id=(
                        None if cluster is None else cluster.medoid_observation_id
                    ),
                    merge_profile_id=(
                        resolved_profile_id
                        if profile is not None or cluster is None
                        else cluster.profile_id
                    ),
                    merge_profile_version=(
                        resolved_profile_version
                        if profile is not None or cluster is None
                        else cluster.profile_version
                    ),
                    pairwise_decisions=tuple(
                        item
                        for join in result.join_decisions
                        if join.observation_id == decision.observation_id
                        for item in join.pairwise_decisions
                    ),
                    provenance=(f"aggregation:{result.aggregation_id}",),
                )
        return result

    def _insert_cluster_decision(
        self,
        decision: OccurrenceClusterDecision,
        *,
        video_id: str,
        timeline_version: str,
        source_checksum: str,
        member_observation_ids: Sequence[str],
        medoid_observation_id: str | None,
        merge_profile_id: str | None = None,
        merge_profile_version: str | None = None,
        pairwise_decisions: Sequence[object] = (),
        provenance: Sequence[str] = (),
    ) -> None:
        if not isinstance(merge_profile_id, str) or not merge_profile_id.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cluster decision requires a merge profile id",
                details={"field": "merge_profile_id"},
            )
        if (
            not isinstance(merge_profile_version, str)
            or not merge_profile_version.strip()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cluster decision requires a merge profile version",
                details={"field": "merge_profile_version"},
            )
        member_ids = tuple(dict.fromkeys(member_observation_ids))
        candidate_ids = tuple(decision.candidate_cluster_ids)
        join_ids = tuple(decision.join_decision_ids)
        pairwise_json = _json_payload(tuple(pairwise_decisions))
        member_ids_json = _json_payload(member_ids)
        candidate_ids_json = _json_payload(candidate_ids)
        join_ids_json = _json_payload(join_ids)
        reason_codes_json = _json_payload(decision.reason_codes)
        provenance_values = tuple(provenance) or ("cluster_decision:published",)
        provenance_json = _json_payload(provenance_values)
        payload = {
            "decision": to_canonical_data(decision),
            "member_observation_ids": member_ids,
            "medoid_observation_id": medoid_observation_id,
            "merge_profile_id": merge_profile_id,
            "merge_profile_version": merge_profile_version,
            "pairwise_decisions": tuple(pairwise_decisions),
            "provenance": provenance_values,
        }
        payload_json = _json_payload(payload)
        existing = self._connection.execute(
            "SELECT payload_json FROM occurrence_cluster_decisions "
            "WHERE cluster_decision_id = ?",
            (decision.decision_id,),
        ).fetchone()
        if existing is not None:
            if str(existing[0]) != payload_json:
                raise self._conflict(
                    "cluster decision identity already refers to different immutable data",
                    details={"cluster_decision_id": decision.decision_id},
                )
            return
        self._connection.execute(
            """
            INSERT INTO occurrence_cluster_decisions(
                cluster_decision_id, video_id, candidate_cluster_id,
                observation_id, selected_cluster_id, medoid_observation_id,
                member_observation_ids, member_observation_ids_json,
                candidate_cluster_ids, pairwise_decisions,
                pairwise_decisions_json, join_decision_ids,
                merge_profile_id, merge_profile_version, profile_revision_id,
                clustering_version, decision_status, reason_codes,
                reason_codes_json, timeline_version, source_checksum,
                provenance, provenance_json, payload_json, idempotency_key,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.decision_id,
                video_id,
                candidate_ids[0] if candidate_ids else None,
                decision.observation_id,
                decision.selected_cluster_id,
                medoid_observation_id,
                member_ids_json,
                member_ids_json,
                candidate_ids_json,
                pairwise_json,
                pairwise_json,
                join_ids_json,
                merge_profile_id,
                merge_profile_version,
                decision.profile_revision_id,
                decision.clustering_version,
                decision.disposition.value,
                reason_codes_json,
                reason_codes_json,
                timeline_version,
                source_checksum,
                provenance_json,
                provenance_json,
                payload_json,
                decision.decision_id,
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def _insert_verification(self, verification: VerificationAggregate) -> None:
        payload_json = _json_payload(verification)
        existing = self._connection.execute(
            "SELECT payload_json FROM verification_aggregates "
            "WHERE verification_aggregate_id = ?",
            (verification.verification_aggregate_id,),
        ).fetchone()
        if existing is not None:
            if not _stored_payload_matches(existing[0], verification):
                raise self._conflict(
                    "verification aggregate identity already refers to different data",
                    details={"verification_aggregate_id": verification.verification_aggregate_id},
                )
            return
        self._connection.execute(
            """
            INSERT INTO verification_aggregates(
                verification_aggregate_id, verification_status, observation_ids_json,
                action_type, subject_refs_json, object_refs_json,
                supporting_evidence_ids_json, contradicting_evidence_ids_json,
                coverage_json, required_fields_coverage_json, conflict_summary,
                verifier_model_version, provenance_json, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                verification.verification_aggregate_id,
                verification.verification_status.value,
                _json_payload(verification.observation_ids),
                verification.action_type,
                _json_payload(verification.subject_refs),
                _json_payload(verification.object_refs),
                _json_payload(verification.supporting_evidence_ids),
                _json_payload(verification.contradicting_evidence_ids),
                _json_payload(verification.coverage),
                _json_payload(verification.required_fields_coverage),
                verification.conflict_summary,
                verification.verifier_model_version,
                _json_payload(verification.provenance),
                payload_json,
                verification.created_at.isoformat(),
            ),
        )

    def _insert_boundary(self, boundary: BoundaryRefinementResult) -> None:
        payload_json = _json_payload(boundary)
        existing = self._connection.execute(
            "SELECT payload_json FROM boundary_refinement_results "
            "WHERE boundary_refinement_result_id = ?",
            (boundary.boundary_refinement_result_id,),
        ).fetchone()
        if existing is not None:
            if not _stored_payload_matches(existing[0], boundary):
                raise self._conflict(
                    "boundary refinement identity already refers to different data",
                    details={"boundary_refinement_result_id": boundary.boundary_refinement_result_id},
                )
            return
        self._connection.execute(
            """
            INSERT INTO boundary_refinement_results(
                boundary_refinement_result_id, original_start_ms, original_end_ms,
                refined_start_ms, refined_end_ms, boundary_precision,
                temporal_evidence_refs_json, refiner_model_version, status,
                reason_code, provenance_json, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                boundary.boundary_refinement_result_id,
                boundary.original_start_ms,
                boundary.original_end_ms,
                boundary.refined_start_ms,
                boundary.refined_end_ms,
                boundary.boundary_precision.value,
                _json_payload(boundary.temporal_evidence_refs),
                boundary.refiner_model_version,
                boundary.status.value,
                boundary.reason_code,
                _json_payload(boundary.provenance),
                payload_json,
                boundary.created_at.isoformat(),
            ),
        )

    def publish_occurrence(
        self,
        cluster: ProvisionalCluster,
        verification: VerificationAggregate,
        boundary: BoundaryRefinementResult | None = None,
    ) -> EventOccurrence:
        if not isinstance(cluster, ProvisionalCluster):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence publication requires a typed provisional cluster",
            )
        if not isinstance(verification, VerificationAggregate):
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "occurrence publication requires a verification aggregate",
            )
        occurrence = EventOccurrence.from_cluster(cluster, verification, boundary)
        with self._write_transaction():
            for member in cluster.observations:
                persisted = self.get_observation(member.observation_id)
                if persisted.digest() != member.digest():
                    raise self._conflict(
                        "occurrence cluster member differs from persisted observation",
                        details={"observation_id": member.observation_id},
                    )
            existing = self._connection.execute(
                "SELECT payload_json FROM event_occurrences WHERE idempotency_key = ?",
                (occurrence.idempotency_key,),
            ).fetchone()
            latest: EventOccurrence | None = None
            if existing is not None:
                persisted = EventOccurrence.from_payload(json.loads(str(existing[0])))
                if _stable_occurrence_payload(persisted) != _stable_occurrence_payload(
                    occurrence
                ):
                    raise self._conflict(
                        "occurrence publish idempotency key already refers to different data",
                        details={"idempotency_key": occurrence.idempotency_key},
                    )
                latest = self._latest_occurrence(persisted.occurrence_id)
                if latest.stale_status is OccurrenceStaleStatus.FRESH:
                    return latest

            if latest is None:
                latest_row = self._connection.execute(
                    "SELECT payload_json, stale_status FROM event_occurrences "
                    "WHERE occurrence_id = ? ORDER BY occurrence_revision DESC LIMIT 1",
                    (occurrence.occurrence_id,),
                ).fetchone()
                if latest_row is not None:
                    latest = self._load_occurrence(latest_row)
                    if latest.stale_status is OccurrenceStaleStatus.FRESH:
                        stale_successor = latest.next_revision(
                            stale_status=OccurrenceStaleStatus.STALE,
                            provenance=("superseded_by_republish",),
                        )
                        self._insert_occurrence_revision(stale_successor)
                        latest = stale_successor

            self._insert_verification(verification)
            resolved_boundary = boundary or BoundaryRefinementResult.coarse(
                cluster.span,
                reason_code="boundary_not_requested",
            )
            self._insert_boundary(resolved_boundary)
            synthetic_decision = OccurrenceClusterDecision(
                decision_id=occurrence.cluster_decision_id,
                clustering_version=cluster.clustering_version,
                profile_revision_id=cluster.profile_revision_id,
                observation_id=cluster.canonical_observation_id,
                candidate_cluster_ids=(cluster.cluster_id,),
                selected_cluster_id=cluster.cluster_id,
                disposition=(
                    "join" if len(cluster.observations) > 1 else "new_cluster"
                ),
                reason_codes=("occurrence_published",),
                join_decision_ids=(),
            )
            self._insert_cluster_decision(
                synthetic_decision,
                video_id=occurrence.video_id,
                timeline_version=occurrence.timeline_version,
                source_checksum=occurrence.source_checksum,
                member_observation_ids=cluster.member_observation_ids,
                medoid_observation_id=cluster.medoid_observation_id,
                merge_profile_id=cluster.profile_id,
                merge_profile_version=cluster.profile_version,
                provenance=occurrence.provenance,
            )
            if latest is None:
                self._insert_occurrence_revision(occurrence)
                return occurrence
            successor = EventOccurrence.replacement_revision(
                latest,
                occurrence,
                stale_status=OccurrenceStaleStatus.FRESH,
                provenance=("republished",),
            )
            self._insert_occurrence_revision(successor)
            return successor

    def _load_occurrence(self, row: sqlite3.Row | tuple[Any, ...]) -> EventOccurrence:
        payload = json.loads(str(row[0]))
        if len(row) > 1 and row[1] is not None:
            payload["stale_status"] = str(row[1])
        return EventOccurrence.from_payload(payload)

    def _latest_occurrence(self, occurrence_id: str) -> EventOccurrence:
        row = self._connection.execute(
            "SELECT payload_json, stale_status FROM event_occurrences "
            "WHERE occurrence_id = ? ORDER BY occurrence_revision DESC LIMIT 1",
            (occurrence_id,),
        ).fetchone()
        if row is None:
            row = self._connection.execute(
                "SELECT payload_json, stale_status FROM event_occurrences "
                "WHERE occurrence_revision_id = ?",
                (occurrence_id,),
            ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event occurrence does not exist",
                details={"occurrence_id": occurrence_id},
            )
        return self._load_occurrence(row)

    def list_occurrence_members(self, occurrence_revision_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT observation_id FROM occurrence_members "
            "WHERE occurrence_revision_id = ? ORDER BY observation_id",
            (occurrence_revision_id,),
        ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def list_fresh_occurrences(
        self,
        video_id: str,
        revision_id: str,
        timeline_version: str,
    ) -> tuple[EventOccurrence, ...]:
        rows = self._connection.execute(
            """
            SELECT occurrence.payload_json, occurrence.stale_status
            FROM event_occurrences AS occurrence
            JOIN (
                SELECT occurrence_id, MAX(occurrence_revision) AS latest_revision
                FROM event_occurrences
                GROUP BY occurrence_id
            ) AS latest
              ON latest.occurrence_id = occurrence.occurrence_id
             AND latest.latest_revision = occurrence.occurrence_revision
            WHERE occurrence.video_id = ?
              AND occurrence.original_video_revision_id = ?
              AND occurrence.timeline_version = ?
              AND occurrence.verification_status = 'confirmed'
              AND occurrence.stale_status = 'fresh'
            ORDER BY occurrence.start_ms, occurrence.end_ms, occurrence.occurrence_id
            """,
            (video_id, revision_id, timeline_version),
        ).fetchall()
        return tuple(self._load_occurrence(row) for row in rows)

    def _insert_occurrence_revision(self, occurrence: EventOccurrence) -> None:
        payload_json = _json_payload(occurrence)
        existing = self._connection.execute(
            "SELECT payload_json FROM event_occurrences "
            "WHERE occurrence_revision_id = ?",
            (occurrence.occurrence_revision_id,),
        ).fetchone()
        if existing is not None:
            if not _stored_occurrence_matches(existing[0], occurrence):
                raise self._conflict(
                    "occurrence revision identity already refers to different data",
                    details={"occurrence_revision_id": occurrence.occurrence_revision_id},
                )
            return
        existing = self._connection.execute(
            "SELECT occurrence_revision_id, payload_json FROM event_occurrences "
            "WHERE idempotency_key = ?",
            (occurrence.idempotency_key,),
        ).fetchone()
        if existing is not None:
            if not _stored_occurrence_matches(existing[1], occurrence):
                raise self._conflict(
                    "occurrence revision idempotency key already refers to different data",
                    details={"idempotency_key": occurrence.idempotency_key},
                )
            return
        existing = self._connection.execute(
            "SELECT occurrence_revision_id, payload_json FROM event_occurrences "
            "WHERE occurrence_id = ? AND occurrence_revision = ?",
            (occurrence.occurrence_id, occurrence.occurrence_revision),
        ).fetchone()
        if existing is not None:
            if not _stored_occurrence_matches(existing[1], occurrence):
                raise self._conflict(
                    "occurrence revision number already refers to different data",
                    details={
                        "occurrence_id": occurrence.occurrence_id,
                        "occurrence_revision": occurrence.occurrence_revision,
                    },
                )
            return
        verification_row = self._connection.execute(
            "SELECT payload_json FROM verification_aggregates "
            "WHERE verification_aggregate_id = ?",
            (occurrence.verification_aggregate_id,),
        ).fetchone()
        boundary_row = (
            self._connection.execute(
                "SELECT payload_json FROM boundary_refinement_results "
                "WHERE boundary_refinement_result_id = ?",
                (occurrence.boundary_refinement_result_id,),
            ).fetchone()
            if occurrence.boundary_refinement_result_id is not None
            else None
        )
        self._connection.execute(
            """
            INSERT INTO event_occurrences(
                occurrence_revision_id, occurrence_id, occurrence_revision,
                canonical_event_id, video_id, original_video_revision_id,
                action_type, normalized_action_type, subject_refs, object_refs,
                subject_refs_json, object_refs_json, start_ms, end_ms,
                member_observation_ids, supporting_evidence_ids,
                contradicting_evidence_ids, event_time_start, event_time_end,
                event_time_precision, order_constraints, order_constraints_json,
                time_source, boundary_source, boundary_precision,
                verification_status, confidence, is_replay,
                verification_aggregate_id, boundary_refinement_result_id,
                merge_profile_id, merge_profile_version, clustering_version,
                cluster_decision_id, timeline_version, source_checksum,
                stale_status, idempotency_key, provenance, provenance_json,
                verification_aggregate_json, boundary_refinement_json,
                payload_json, created_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                occurrence.occurrence_revision_id,
                occurrence.occurrence_id,
                occurrence.occurrence_revision,
                occurrence.canonical_event_id,
                occurrence.video_id,
                occurrence.original_video_revision_id,
                occurrence.action_type,
                occurrence.normalized_action_type,
                _json_payload(occurrence.subject_refs),
                _json_payload(occurrence.object_refs),
                _json_payload(occurrence.subject_refs),
                _json_payload(occurrence.object_refs),
                occurrence.start_ms,
                occurrence.end_ms,
                _json_payload(occurrence.member_observation_ids),
                _json_payload(occurrence.supporting_evidence_ids),
                _json_payload(occurrence.contradicting_evidence_ids),
                occurrence.event_time_start,
                occurrence.event_time_end,
                occurrence.event_time_precision.value,
                _json_payload(occurrence.order_constraints),
                _json_payload(occurrence.order_constraints),
                occurrence.time_source,
                occurrence.boundary_source,
                occurrence.boundary_precision.value,
                occurrence.verification_status.value,
                occurrence.confidence,
                int(occurrence.is_replay),
                occurrence.verification_aggregate_id,
                occurrence.boundary_refinement_result_id,
                occurrence.merge_profile_id,
                occurrence.merge_profile_version,
                occurrence.clustering_version,
                occurrence.cluster_decision_id,
                occurrence.timeline_version,
                occurrence.source_checksum,
                occurrence.stale_status.value,
                occurrence.idempotency_key,
                _json_payload(occurrence.provenance),
                _json_payload(occurrence.provenance),
                str(verification_row[0]) if verification_row is not None else "{}",
                str(boundary_row[0]) if boundary_row is not None else "{}",
                payload_json,
                occurrence.created_at.isoformat(),
            ),
        )
        for index, member_id in enumerate(occurrence.member_observation_ids):
            self._connection.execute(
                """
                INSERT INTO occurrence_members(
                    occurrence_revision_id, observation_id, member_role,
                    membership_score, membership_reason, clustering_version
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    occurrence.occurrence_revision_id,
                    member_id,
                    "canonical" if index == 0 else "member",
                    1.0,
                    "revision_member",
                    occurrence.clustering_version,
                ),
            )

    def mark_occurrence_revision_stale(
        self,
        occurrence_revision_id: str,
        reason_code: str,
    ) -> None:
        if not isinstance(reason_code, str) or not reason_code.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "stale occurrence revisions require a reason code",
            )
        with self._write_transaction():
            current = self._connection.execute(
                "SELECT payload_json, stale_status FROM event_occurrences "
                "WHERE occurrence_revision_id = ?",
                (occurrence_revision_id,),
            ).fetchone()
            if current is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "event occurrence revision does not exist",
                    details={"occurrence_revision_id": occurrence_revision_id},
                )
            target = self._load_occurrence(current)
            latest = self._latest_occurrence(target.occurrence_id)
            if latest.stale_status is not OccurrenceStaleStatus.FRESH:
                return
            successor = latest.next_revision(
                stale_status=OccurrenceStaleStatus.STALE,
                provenance=(f"stale:{reason_code}",),
            )
            self._insert_occurrence_revision(successor)

    def build_canonical_event(self, **kwargs: Any) -> CanonicalEvent:
        return CanonicalEvent.create(**kwargs)

    def create_canonical_event(self, canonical: CanonicalEvent) -> CanonicalEvent:
        if not isinstance(canonical, CanonicalEvent):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical event persistence requires a typed event",
            )
        payload_json = _json_payload(canonical)
        with self._write_transaction():
            existing = self._connection.execute(
                "SELECT payload_json FROM canonical_events WHERE canonical_event_id = ?",
                (canonical.canonical_event_id,),
            ).fetchone()
            if existing is not None:
                if not _stored_payload_matches(existing[0], canonical):
                    raise self._conflict(
                        "canonical event identity already refers to different data",
                        details={"canonical_event_id": canonical.canonical_event_id},
                    )
                return CanonicalEvent.from_payload(json.loads(str(existing[0])))
            self._connection.execute(
                """
                INSERT INTO canonical_events(
                    canonical_event_id, normalized_event_type, event_time_start,
                    event_time_end, event_time_precision, order_constraints,
                    order_constraints_json, time_source, review_status, provenance,
                    provenance_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical.canonical_event_id,
                    canonical.normalized_event_type,
                    canonical.event_time_start,
                    canonical.event_time_end,
                    canonical.event_time_precision.value,
                    _json_payload(canonical.order_constraints),
                    _json_payload(canonical.order_constraints),
                    canonical.time_source,
                    canonical.review_status.value,
                    _json_payload(canonical.provenance),
                    _json_payload(canonical.provenance),
                    payload_json,
                    canonical.created_at.isoformat(),
                ),
            )
        return canonical

    def link_canonical_event(
        self,
        occurrence_id: str,
        canonical: CanonicalEvent,
    ) -> EventOccurrence:
        if not isinstance(canonical, CanonicalEvent):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical event link requires a typed canonical event",
            )
        self.create_canonical_event(canonical)
        with self._write_transaction():
            current = self._latest_occurrence(occurrence_id)
            if current.canonical_event_id == canonical.canonical_event_id:
                return current
            if current.stale_status is not OccurrenceStaleStatus.FRESH:
                raise ContractError(
                    ErrorCode.REVISION_MISMATCH,
                    "stale occurrence revisions cannot receive a canonical link",
                    details={"occurrence_id": current.occurrence_id},
                )
            linked = current.next_revision(
                canonical_event_id=canonical.canonical_event_id,
                provenance=(f"canonical_event:{canonical.canonical_event_id}",),
            )
            self._insert_occurrence_revision(linked)
            return linked

    @property
    def observation_count(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM action_observations"
        ).fetchone()
        return int(row[0])

    @property
    def occurrence_revision_count(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM event_occurrences"
        ).fetchone()
        return int(row[0])


__all__ = ["InMemoryOccurrenceRepository", "OccurrenceRepository"]
