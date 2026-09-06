from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from inspect import signature

import pytest

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.storage.artifact_contracts import (
    ARTIFACT_RETENTION_READER_SIGNATURE,
    ARTIFACT_SCHEMA_DIGEST,
    ARTIFACT_SCHEMA_VERSION,
    ArtifactRetentionReader,
    ArtifactRetentionSnapshot,
)
from xihevideo_causal_qa.tools.causal.invocation_contracts import (
    FACADE_INVOCATION_SCHEMA_DIGEST,
    FACADE_INVOCATION_SCHEMA_VERSION,
    FACADE_INVOKER_SIGNATURE,
    FacadeInvocationOutcome,
    FacadeInvocationRequest,
    FacadeInvoker,
)

from tests.media.test_revision_scope_contract import make_scope


def test_facade_invocation_dtos_freeze_the_phase1_phase4a_boundary() -> None:
    request = FacadeInvocationRequest.create(
        run_id="run-1",
        trace_id="trace-1",
        attempt_id="attempt-1",
        canonical_tool_name="locate_video_candidates",
        phase="anchor_localize",
        query_snapshot_id="snapshot-1",
        scope=make_scope(),
        input_payload={"query": "vehicle"},
        input_schema_version="1",
        output_schema_version="1",
        provenance=("runtime:attempt-1",),
    )
    outcome = FacadeInvocationOutcome.create(
        invocation_id=request.invocation_id,
        attempt_id=request.attempt_id,
        status=ExecutionStatus.SUCCEEDED,
        observation={"status": "succeeded"},
        error_code=None,
        started_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
        completed_at=datetime(2026, 9, 5, 1, 0, 1, tzinfo=timezone.utc),
        provenance=("facade:locate_video_candidates",),
    )

    assert request.invocation_id == outcome.invocation_id
    assert request.attempt_id == outcome.attempt_id
    assert request.scope == make_scope()
    assert hasattr(FacadeInvoker, "invoke")

    with pytest.raises(ValueError) as tampered:
        replace(outcome, observation={"status": "forged"})
    assert getattr(tampered.value, "code", None) is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ValueError) as failed_without_error:
        FacadeInvocationOutcome.create(
            invocation_id=request.invocation_id,
            attempt_id=request.attempt_id,
            status=ExecutionStatus.FAILED_TERMINAL,
            observation={},
            error_code=None,
            started_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
            completed_at=datetime(2026, 9, 5, 1, 0, 1, tzinfo=timezone.utc),
            provenance=("facade:locate_video_candidates",),
        )
    assert getattr(failed_without_error.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_shared_port_signatures_are_exact_and_part_of_the_schema_digests() -> None:
    assert str(signature(FacadeInvoker.invoke)) == (
        "(self, request: 'FacadeInvocationRequest') -> 'FacadeInvocationOutcome'"
    )
    assert FACADE_INVOKER_SIGNATURE == str(signature(FacadeInvoker.invoke))
    assert FACADE_INVOCATION_SCHEMA_DIGEST == sha256_digest(
        {
            "version": FACADE_INVOCATION_SCHEMA_VERSION,
            "request_fields": tuple(FacadeInvocationRequest.__dataclass_fields__),
            "outcome_fields": tuple(FacadeInvocationOutcome.__dataclass_fields__),
            "invoker_signature": FACADE_INVOKER_SIGNATURE,
            "handler_calls_per_invocation": 1,
        }
    )
    assert str(signature(ArtifactRetentionReader.read_retention)) == (
        "(self, artifact_id: 'str', *, observed_at: 'datetime') "
        "-> 'ArtifactRetentionSnapshot'"
    )
    assert ARTIFACT_RETENTION_READER_SIGNATURE == str(
        signature(ArtifactRetentionReader.read_retention)
    )
    assert ARTIFACT_SCHEMA_DIGEST == sha256_digest(
        {
            "version": ARTIFACT_SCHEMA_VERSION,
            "artifact_kinds": (
                "media_source",
                "media_segment",
                "frame",
                "audio",
                "evidence",
                "runtime_observation",
            ),
            "artifact_ref_fields": (
                "artifact_id",
                "kind",
                "scope",
                "storage_key",
                "content_digest",
                "size_bytes",
                "media_type",
                "source_refs",
                "provenance",
                "created_at",
            ),
            "artifact_lease_fields": (
                "lease_id",
                "artifact_id",
                "owner_id",
                "acquired_at",
                "expires_at",
                "released_at",
            ),
            "cleanup_report_fields": (
                "attempted_artifact_ids",
                "deleted_artifact_ids",
                "skipped_artifact_ids",
                "failed_artifacts",
                "completed_at",
            ),
            "artifact_retention_fields": (
                "artifact_id",
                "scope",
                "ref_count",
                "active_lease_ids",
                "answer_reference_ids",
                "audit_freeze_ids",
                "retention_until",
                "observed_at",
                "provenance",
            ),
            "artifact_retention_reader_signature": ARTIFACT_RETENTION_READER_SIGNATURE,
            "store_port_methods": (
                "put",
                "read",
                "delete",
                "acquire_lease",
                "release_lease",
            ),
        }
    )


def test_runtime_reads_retention_state_without_owning_artifact_deletion() -> None:
    snapshot = ArtifactRetentionSnapshot(
        artifact_id="artifact-1",
        scope=make_scope(),
        ref_count=2,
        active_lease_ids=("lease-1",),
        answer_reference_ids=("answer-1",),
        audit_freeze_ids=(),
        retention_until=datetime(2026, 9, 6, 1, 0, tzinfo=timezone.utc),
        observed_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
        provenance=("artifact-retention:v1",),
    )

    assert snapshot.protected
    assert hasattr(ArtifactRetentionReader, "read_retention")
    assert not hasattr(ArtifactRetentionReader, "delete")
