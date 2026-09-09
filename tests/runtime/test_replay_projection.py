from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.artifacts import (
    ModelObservation,
    Observation,
    project_for_model,
    store_observation,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.transcript import TranscriptStore
from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
)

from tests.media.test_revision_scope_contract import make_scope
from tests.runtime.test_ledger_lifecycle import create_persisted_run, make_repository
from tests.runtime.test_tool_attempt_lifecycle import make_tool_call


NOW = datetime(2026, 9, 8, 10, 0, tzinfo=timezone.utc)


class MemoryArtifactStore:
    def __init__(self) -> None:
        self.payloads: dict[str, bytes] = {}
        self.leases: dict[str, ArtifactLease] = {}

    def put(self, payload: bytes, reference: ArtifactRef) -> ArtifactRef:
        self.payloads[reference.artifact_id] = bytes(payload)
        return reference

    def read(self, reference: ArtifactRef) -> bytes:
        if reference.artifact_id not in self.payloads:
            raise FileNotFoundError(reference.artifact_id)
        return self.payloads[reference.artifact_id]

    def delete(self, reference: ArtifactRef) -> None:
        raise AssertionError("runtime must not delete artifact bytes")

    def acquire_lease(self, lease: ArtifactLease) -> ArtifactLease:
        self.leases[lease.lease_id] = lease
        return lease

    def release_lease(self, lease: ArtifactLease) -> ArtifactLease:
        released = lease.release(NOW + timedelta(seconds=1))
        self.leases[lease.lease_id] = released
        return released


def make_observation(
    run_id: str,
    *,
    payload: object,
    tool_call_id: str = "tool-call-1",
    attempt_id: str = "attempt-1",
) -> Observation:
    return Observation.create(
        observation_id="observation-1",
        run_id=run_id,
        trace_id="trace-projection",
        scope=make_scope(),
        phase=CausalPhase.ANCHOR_LOCALIZE,
        phase_id="phase-localize-1",
        tool_call_id=tool_call_id,
        attempt_id=attempt_id,
        payload=payload,
        source_refs=("source:video-1",),
        provenance=("facade:locate_video_candidates",),
        coverage_gaps=("gap:before-anchor",),
        created_at=NOW,
    )


def test_observation_bytes_are_stored_in_artifact_and_transcript_keeps_metadata_only() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "projection-artifact")
    attempt = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-1")
    )
    store = MemoryArtifactStore()
    observation = make_observation(
        run.run_id,
        payload={
            "items": [{"id": "candidate-1", "frames": [b"raw-frame"]}],
            "audio": b"raw-audio",
        },
        tool_call_id=attempt.tool_call_id,
        attempt_id=attempt.attempt_id,
    )

    reference = store_observation(observation, store)
    transcript = TranscriptStore(repository, run_id=run.run_id, trace_id=run.trace_id)
    entry = transcript.append_decision(
        run.trace_id,
        {
            "entry_kind": "observation_ref",
            "phase": observation.phase,
            "phase_id": observation.phase_id,
            "tool_call_id": observation.tool_call_id,
            "attempt_id": observation.attempt_id,
            "artifact_id": reference.artifact_id,
            "content_digest": reference.content_digest,
            "coverage_gaps": observation.coverage_gaps,
            "provenance": observation.provenance,
            "payload": {"summary": "candidate reference only"},
            "created_at": NOW,
        },
    )

    raw = store.payloads[reference.artifact_id]
    assert reference.kind is ArtifactKind.RUNTIME_OBSERVATION
    assert hashlib.sha256(raw).hexdigest() == reference.content_digest.split(":", 1)[1]
    assert b"cmF3LWF1ZGlv" in raw
    assert entry.artifact_id == reference.artifact_id
    assert "audio" not in canonical_json(entry.payload)
    assert "frames" not in canonical_json(entry.payload)
    assert entry.coverage_gaps == observation.coverage_gaps


def test_projection_is_bounded_and_paginates_in_stable_order() -> None:
    store = MemoryArtifactStore()
    observation = make_observation(
        "run-projection-page",
        payload={
            "items": [
                {"id": "3", "text": "third"},
                {"id": "1", "text": "first"},
                {"id": "2", "text": "second"},
            ],
            "api_token": "must be redacted",
        },
    )
    reference = store_observation(observation, store)

    first = project_for_model(
        reference,
        "projection-v1",
        {"max_items": 2, "max_chars": 500},
        artifact_store=store,
    )
    assert isinstance(first, ModelObservation)
    assert first.status is ExecutionStatus.SUCCEEDED
    assert first.payload["items"] == [
        {"id": "1", "text": "first"},
        {"id": "2", "text": "second"},
    ]
    assert first.has_more
    assert first.next_page_token
    assert first.payload["api_token"] == "[REDACTED]"

    second = project_for_model(
        reference,
        "projection-v1",
        {"max_items": 2, "max_chars": 500, "page_token": first.next_page_token},
        artifact_store=store,
    )
    assert second.payload["items"] == [{"id": "3", "text": "third"}]
    assert not second.has_more


def test_projection_rejects_unknown_version_and_redaction_failure() -> None:
    store = MemoryArtifactStore()
    reference = store_observation(
        make_observation("run-projection-errors", payload={"value": "ok"}),
        store,
    )

    with pytest.raises(ContractError) as version_error:
        project_for_model(
            reference,
            "projection-unknown",
            {},
            artifact_store=store,
        )
    assert version_error.value.code is ErrorCode.CONTRACT_INVALID

    bad = make_observation(
        "run-projection-redaction",
        payload={"chain_of_thought": "private model reasoning"},
    )
    bad_ref = store_observation(bad, store)
    with pytest.raises(ContractError) as redaction_error:
        project_for_model(
            bad_ref,
            "projection-v1",
            {},
            artifact_store=store,
        )
    assert redaction_error.value.code is ErrorCode.PRIVATE_REASONING_FORBIDDEN


def test_missing_artifact_is_projection_pending_not_fabricated_success() -> None:
    store = MemoryArtifactStore()
    observation = make_observation("run-projection-missing", payload={"items": []})
    reference = store_observation(observation, store)
    del store.payloads[reference.artifact_id]

    projected = project_for_model(
        reference,
        "projection-v1",
        {},
        artifact_store=store,
    )

    assert projected.status is ExecutionStatus.PROJECTION_PENDING
    assert projected.error_code is ErrorCode.REPLAY_INCOMPLETE
    assert projected.payload == {}
    assert not projected.is_canonical_evidence


def test_transcript_compaction_preserves_unfinished_phase_refs_gaps_and_errors() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "projection-compaction")
    attempt = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-1")
    )
    transcript = TranscriptStore(repository, run_id=run.run_id, trace_id=run.trace_id)
    transcript.append_decision(
        run.trace_id,
        {
            "entry_kind": "decision",
            "phase": CausalPhase.ANCHOR_LOCALIZE,
            "phase_id": "phase-localize-1",
            "tool_call_id": attempt.tool_call_id,
            "attempt_id": attempt.attempt_id,
            "content_digest": "sha256:decision-1",
            "coverage_gaps": ("gap:1",),
            "error_code": ErrorCode.PROVIDER_UNAVAILABLE,
            "provenance": ("controller:phase",),
            "payload": {"selected": "candidate-1"},
            "created_at": NOW,
        },
    )
    compacted = transcript.compact(max_entries=1)

    assert len(compacted) == 1
    assert compacted[0].phase_id == "phase-localize-1"
    assert compacted[0].tool_call_id == "tool-call-1"
    assert compacted[0].coverage_gaps == ("gap:1",)
    assert compacted[0].error_code is ErrorCode.PROVIDER_UNAVAILABLE
    assert compacted[0].compaction_version
    assert "selected" in canonical_json(compacted[0].payload)
