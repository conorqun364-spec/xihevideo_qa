"""Runtime observation lineage must not invalidate its immutable source video."""
from __future__ import annotations

import sqlite3

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.artifacts import Observation, store_observation_with_lease
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore
from tests.media.test_integration_revision_timeline import (
    CREATED_AT,
    checksum,
    create_revision,
    full_mapping,
    make_service,
    scope_for,
)


@pytest.fixture
def revision_artifacts(tmp_path):
    connection = sqlite3.connect(":memory:")
    storage_paths = {}
    service, policy = make_service(connection, storage_paths)
    record = create_revision(service, tmp_path, storage_paths, "source", b"immutable video")
    service.commit_mapping(record.revision.revision_id, full_mapping(record, policy))
    repository = MediaRepository(connection, storage_checksum_reader=lambda key:
                                 checksum(storage_paths[key].read_bytes()))
    store = FileSystemArtifactStore(InMemoryObjectStore(), repository)
    yield service, record, repository, store, connection
    connection.close()


def observation_for(record, source_refs):
    return Observation.create(
        observation_id="observation-legacy",
        run_id="run-legacy", trace_id="trace-legacy", scope=scope_for(record),
        phase=CausalPhase.ANCHOR_LOCALIZE, phase_id="phase-legacy",
        tool_call_id="call-legacy", attempt_id="attempt-legacy",
        payload={"status": "succeeded", "items": []},
        source_refs=source_refs, provenance=("runtime:tool-executor",),
        created_at=CREATED_AT,
    )


@pytest.mark.parametrize("source_refs", [
    ("evidence-legacy",),
    ("facade:locate_video_candidates",),
])
def test_stored_runtime_observation_preserves_revision_readiness(revision_artifacts, source_refs):
    service, record, repository, store, _ = revision_artifacts
    revision_id = record.revision.revision_id
    assert service.validate_media_revision(revision_id).publishable
    observation = observation_for(record, source_refs)
    stored = store_observation_with_lease(observation, store)
    reference = stored.artifact_ref
    assert revision_id not in reference.source_refs
    assert record.revision.source_checksum not in reference.source_refs

    integrity = repository.artifact_integrity_for_revision(revision_id)

    assert integrity.valid, integrity.reasons
    assert integrity.artifact_count == 1
    assert service.validate_media_revision(revision_id).publishable
    assert store.get_reference(reference.artifact_id) == reference
    assert store_observation_with_lease(observation, store).artifact_ref == reference


@pytest.mark.parametrize("field,value", [
    ("content_digest", "sha256:" + "f" * 64),
    ("source_refs_json", '["different-source"]'),
    ("source_refs_json", '[{"malformed": "reference"}]'),
    ("source_refs_json", "null"),
    ("provenance_json", "null"),
    ("provenance_json", "{"),
    ("provenance_json", '{"artifact":["runtime:tool-executor"],"scope":["tampered"]}'),
    ("cleanup_status", "deleted"),
])
def test_legacy_runtime_compatibility_rejects_changed_identity_or_deleted_artifact(
    revision_artifacts, field, value,
):
    service, record, repository, store, connection = revision_artifacts
    stored = store_observation_with_lease(observation_for(record, ("evidence-legacy",)), store)
    # Deliberately corrupt an isolated fixture; the original artifact ID must
    # never certify changed immutable metadata merely because its kind matches.
    with connection:
        connection.execute(f"UPDATE physical_artifacts SET {field}=? WHERE artifact_id=?",
                           (value, stored.artifact_ref.artifact_id))

    integrity = repository.artifact_integrity_for_revision(record.revision.revision_id)

    assert not integrity.valid
    assert not service.validate_media_revision(record.revision.revision_id).publishable


def test_other_artifact_kinds_still_require_explicit_source_roots(revision_artifacts):
    service, record, repository, store, _ = revision_artifacts
    payload = b"derived evidence"
    reference = ArtifactRef.create(
        kind=ArtifactKind.EVIDENCE, scope=scope_for(record), storage_key="evidence/legacy.json",
        content_digest=checksum(payload), size_bytes=len(payload), media_type="application/json",
        source_refs=("evidence-parent",), provenance=("test:evidence",), created_at=CREATED_AT,
    )
    store.put(payload, reference)

    integrity = repository.artifact_integrity_for_revision(record.revision.revision_id)

    assert not integrity.valid
    assert f"artifact_source_refs_invalid:{reference.artifact_id}" in integrity.reasons
    assert not service.validate_media_revision(record.revision.revision_id).publishable
