from __future__ import annotations

import hashlib
import importlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind, ArtifactLease, ArtifactRef, ArtifactStorePort,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.object_store import ObjectStorePort
from tests.storage.test_artifact_gc import make_repository, make_scope


NOW = datetime.now(timezone.utc)


@pytest.fixture
def adapter():
    return importlib.import_module("xihevideo_causal_qa.storage.filesystem_store")


def reference(payload=b"observation", **overrides):
    values = dict(
        kind=ArtifactKind.RUNTIME_OBSERVATION, scope=make_scope(),
        storage_key="runtime/video-1/observation.json",
        content_digest="sha256:" + hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload), media_type="application/json",
        source_refs=("revision-1",), provenance=("runtime:observation",),
        created_at=NOW,
    )
    values.update(overrides)
    return ArtifactRef.create(**values)


@pytest.fixture
def artifact_store(adapter, tmp_path):
    _, seed = make_repository()
    connection = sqlite3.connect(tmp_path / "metadata.sqlite")
    seed.backup(connection)
    seed.close()
    objects = adapter.FileSystemObjectStore(tmp_path / "objects")
    repository = MediaRepository(
        connection, storage_checksum_reader=lambda key: "sha256:" + hashlib.sha256(objects.read(key)).hexdigest(),
    )
    yield adapter.FileSystemArtifactStore(objects, repository), objects, repository, connection
    connection.close()


def test_object_roundtrip_restart_and_missing(adapter, tmp_path):
    store = adapter.FileSystemObjectStore(tmp_path / "objects")
    assert isinstance(store, ObjectStorePort)
    store.put("a/b.bin", b"content")
    assert store.path_for("a/b.bin").read_bytes() == b"content"
    restarted = adapter.FileSystemObjectStore(tmp_path / "objects")
    assert restarted.read("a/b.bin") == b"content"
    restarted.delete("a/b.bin")
    restarted.delete("a/b.bin")
    with pytest.raises(FileNotFoundError):
        restarted.read("a/b.bin")


@pytest.mark.parametrize("key", [
    "", " ", ".", "..", "../escape", "a/../../escape", "/absolute",
    "C:/absolute", "C:relative", "\\\\server\\share", "a\\..\\escape",
    "a//b", "a/./b", "a/", "a/../b", "a:stream", "a/b:stream",
    "NUL", "nul.txt", "CON", "PRN", "AUX", "COM1.log", "LPT9", "a/NUL.txt",
    "NUL .txt", "CONIN$", "COM\u00b9.log",
    "a/last.", "a/last ", "a\x00b", "a\nb", "a?b", "a*b", "a|b", "a<b",
])
def test_rejects_unsafe_keys_for_every_operation(adapter, tmp_path, key):
    store = adapter.FileSystemObjectStore(tmp_path / "objects")
    for call in (store.path_for, store.read, store.delete, lambda value: store.put(value, b"x")):
        with pytest.raises(ValueError):
            call(key)


@pytest.mark.parametrize("is_directory", [True, False])
def test_rejects_symlink_escape(adapter, tmp_path, is_directory):
    root = tmp_path / "objects"
    store = adapter.FileSystemObjectStore(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "value").write_bytes(b"private")
    target = outside if is_directory else outside / "value"
    try:
        (root / "escape").symlink_to(target, target_is_directory=is_directory)
    except OSError as exc:
        if os.name == "nt" and exc.winerror == 1314:
            pytest.skip("Windows symlink creation privilege unavailable")
        raise
    key = "escape/value" if is_directory else "escape"
    for call in (store.path_for, store.read, store.delete, lambda value: store.put(value, b"changed")):
        with pytest.raises(ValueError):
            call(key)
    assert (outside / "value").read_bytes() == b"private"


def test_immutable_idempotence_and_concurrent_collisions(adapter, tmp_path):
    root = tmp_path / "objects"
    payloads = [bytes([index]) * 16384 for index in range(8)]

    def write(payload):
        store = adapter.FileSystemObjectStore(root)
        try:
            store.put("nested/object", payload)
            return payload
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, payloads))
    winners = [value for value in results if value is not None]
    assert len(winners) == 1
    store = adapter.FileSystemObjectStore(root)
    assert store.read("nested/object") == winners[0]
    original = store.path_for("nested/object").stat()
    store.put("nested/object", winners[0])
    assert store.path_for("nested/object").stat().st_mtime_ns == original.st_mtime_ns
    assert [p for p in root.rglob("*") if p.is_file()] == [store.path_for("nested/object")]


def test_failed_flush_never_publishes_partial_object(adapter, tmp_path, monkeypatch):
    store = adapter.FileSystemObjectStore(tmp_path / "objects")

    def fail_sync(fd):
        raise OSError("disk flush failed")

    monkeypatch.setattr(adapter.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="flush failed"):
        store.put("object", b"content")
    assert not store.path_for("object").exists()
    assert not [p for p in (tmp_path / "objects").rglob("*") if p.is_file()]


def test_only_complete_flushed_bytes_become_visible(adapter, tmp_path, monkeypatch):
    store = adapter.FileSystemObjectStore(tmp_path / "objects")
    sync = adapter.os.fsync
    flushed = []

    def observe_sync(fd):
        assert not store.path_for("object").exists()
        flushed.append(fd)
        return sync(fd)

    publish = adapter._publish

    def observe_publish(source, destination):
        assert flushed
        assert source.read_bytes() == b"complete payload"
        assert not destination.exists()
        return publish(source, destination)

    monkeypatch.setattr(adapter.os, "fsync", observe_sync)
    monkeypatch.setattr(adapter, "_publish", observe_publish)
    # The post-publication directory fsync is allowed to see the final object.
    monkeypatch.setattr(adapter, "_sync_directory", lambda path: None)
    store.put("object", b"complete payload")
    assert store.read("object") == b"complete payload"


@pytest.mark.skipif(os.name != "nt", reason="Windows junction protection")
def test_windows_junction_escape_and_root_replacement(adapter, tmp_path):
    import _winapi

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private").write_bytes(b"private")
    root = tmp_path / "objects"
    store = adapter.FileSystemObjectStore(root)
    _winapi.CreateJunction(str(outside), str(root / "escape"))
    try:
        for call in (store.path_for, store.read, store.delete, lambda key: store.put(key, b"modified")):
            with pytest.raises(ValueError):
                call("escape/private")
    finally:
        (root / "escape").rmdir()
    root.rmdir()
    _winapi.CreateJunction(str(outside), str(root))
    try:
        with pytest.raises(ValueError):
            store.read("private")
        with pytest.raises(ValueError):
            adapter.FileSystemObjectStore(root)
    finally:
        root.rmdir()
    assert (outside / "private").read_bytes() == b"private"


def test_object_bounds_and_bytes_validation(adapter, tmp_path):
    store = adapter.FileSystemObjectStore(tmp_path / "objects", max_object_bytes=3)
    with pytest.raises(TypeError):
        store.put("text", "abc")
    with pytest.raises(ValueError, match="size|limit"):
        store.put("large", b"four")
    store.path_for("large").write_bytes(b"four")
    with pytest.raises(ValueError, match="size|limit"):
        store.read("large")
    store.put("empty", b"")
    assert store.read("empty") == b""


def test_artifact_registry_and_lease_survive_restart(adapter, artifact_store, tmp_path):
    store, objects, repository, connection = artifact_store
    ref = reference()
    assert isinstance(store, ArtifactStorePort)
    assert store.put(b"observation", ref) == ref
    assert store.get_reference(ref.artifact_id) == ref
    lease = ArtifactLease.create(artifact_id=ref.artifact_id, owner_id="run-1", acquired_at=NOW, expires_at=NOW + timedelta(hours=1))
    assert store.acquire_lease(lease) == lease
    assert store.acquire_lease(lease) == lease
    assert connection.execute("SELECT ref_count FROM physical_artifacts").fetchone()[0] == 1

    reopened = sqlite3.connect(tmp_path / "metadata.sqlite")
    try:
        restarted = adapter.FileSystemArtifactStore(objects, MediaRepository(reopened, storage_checksum_reader=repository.read_storage_checksum))
        assert restarted.get_reference(ref.artifact_id) == ref
        assert restarted.read(ref) == b"observation"
        released = restarted.release_lease(lease.release(NOW + timedelta(seconds=1)))
        assert restarted.release_lease(lease) == released
        assert reopened.execute("SELECT ref_count FROM physical_artifacts").fetchone()[0] == 0
        assert reopened.execute("SELECT COUNT(*) FROM physical_segments").fetchone()[0] == 0
    finally:
        reopened.close()


def test_artifact_payload_integrity_and_scope_validation(artifact_store):
    store, objects, _, connection = artifact_store
    for bad in (reference(size_bytes=1), reference(content_digest="sha256:" + "0" * 64)):
        with pytest.raises(ValueError, match="integrity|digest|size"):
            store.put(b"observation", bad)
    wrong_scope = reference(scope=replace(make_scope(), tenant_id="other"))
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        store.put(b"observation", wrong_scope)
    assert connection.execute("SELECT COUNT(*) FROM physical_artifacts").fetchone()[0] == 0
    assert not objects.path_for(wrong_scope.storage_key).exists()
    ref = reference()
    store.put(b"observation", ref)
    objects.path_for(ref.storage_key).write_bytes(b"corruption!")
    with pytest.raises(ValueError, match="integrity|digest|size"):
        store.read(ref)


def test_unregistered_or_forged_reference_cannot_read_delete_or_lease(artifact_store):
    store, objects, _, _ = artifact_store
    ref = reference()
    with pytest.raises(KeyError):
        store.get_reference(ref.artifact_id)
    objects.put(ref.storage_key, b"observation")
    with pytest.raises(KeyError):
        store.read(ref)
    store.put(b"observation", ref)
    forged = reference(scope=replace(ref.scope, tenant_id="other"))
    for call in (store.read, store.delete):
        with pytest.raises((KeyError, ValueError)):
            call(forged)
    assert store.read(ref) == b"observation"


def test_immutable_artifact_metadata_and_idempotent_put(artifact_store):
    store, _, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    retried = replace(ref, created_at=NOW + timedelta(seconds=1))
    assert store.put(b"observation", retried) == retried
    assert store.get_reference(ref.artifact_id) == ref
    with pytest.raises((ValueError, FileExistsError)):
        store.put(b"observation", reference(provenance=("different",)))
    assert connection.execute("SELECT COUNT(*) FROM physical_artifacts").fetchone()[0] == 1


def test_delete_protects_leases_references_and_preserves_metadata(artifact_store):
    store, _, repository, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    lease = ArtifactLease.create(artifact_id=ref.artifact_id, owner_id="worker", acquired_at=NOW, expires_at=NOW + timedelta(hours=1))
    store.acquire_lease(lease)
    with pytest.raises(ValueError, match="protected|lease|reference"):
        store.delete(ref)
    store.release_lease(lease)
    active = repository.add_active_artifact_reference(ref.artifact_id, reference_type="answer", owner_id="answer-1", created_at=NOW)
    with pytest.raises(ValueError, match="protected|lease|reference"):
        store.delete(ref)
    repository.release_active_artifact_reference(active, released_at=NOW)
    store.delete(ref)
    store.delete(ref)
    assert store.get_reference(ref.artifact_id) == ref
    assert connection.execute("SELECT cleanup_status FROM physical_artifacts").fetchone()[0] == "deleted"
    assert connection.execute("SELECT COUNT(*) FROM active_artifact_references").fetchone()[0] == 1
    with pytest.raises(FileNotFoundError):
        store.read(ref)
    with pytest.raises(ValueError):
        store.acquire_lease(lease)


def test_failed_object_write_rolls_back_artifact_registry(artifact_store, monkeypatch):
    store, objects, _, connection = artifact_store

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(objects, "put", fail)
    with pytest.raises(OSError, match="disk full"):
        store.put(b"observation", reference())
    assert connection.execute("SELECT COUNT(*) FROM physical_artifacts").fetchone()[0] == 0


def test_delete_failure_preserves_metadata_and_is_retryable(artifact_store, monkeypatch):
    store, objects, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)

    def fail(*args):
        raise OSError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(objects, "delete", fail)
        with pytest.raises(OSError, match="busy"):
            store.delete(ref)
    assert store.get_reference(ref.artifact_id) == ref
    assert connection.execute("SELECT cleanup_status FROM physical_artifacts").fetchone()[0] == "cleanup_failed"
    store.delete(ref)


def test_runtime_observation_replay_uses_persisted_artifact(adapter, artifact_store, tmp_path):
    from xihevideo_causal_qa.query.causal.contracts import CausalPhase
    from xihevideo_causal_qa.runtime.artifacts import (
        PROJECTION_SCHEMA_VERSION, Observation, project_for_model, store_observation_with_lease,
    )
    from xihevideo_causal_qa.runtime.errors import ExecutionStatus

    store, objects, repository, _ = artifact_store
    observation = Observation.create(
        observation_id="observation-1", run_id="run-1", trace_id="trace-1",
        scope=make_scope(), phase=CausalPhase.ANCHOR_LOCALIZE, phase_id="phase-1",
        tool_call_id="call-1", attempt_id="attempt-1", payload={"frame_pts_ms": 1200},
        source_refs=("revision-1",), provenance=("runtime:locate",), created_at=NOW,
    )
    stored = store_observation_with_lease(observation, store)
    reopened = sqlite3.connect(tmp_path / "metadata.sqlite")
    try:
        restarted = adapter.FileSystemArtifactStore(objects, MediaRepository(reopened, storage_checksum_reader=repository.read_storage_checksum))
        loaded = restarted.get_reference(stored.artifact_ref.artifact_id)
        projected = project_for_model(loaded, PROJECTION_SCHEMA_VERSION, None, artifact_store=restarted)
        assert projected.status is ExecutionStatus.SUCCEEDED
        assert projected.payload == {"frame_pts_ms": 1200}
        restarted.release_lease(stored.lease)
    finally:
        reopened.close()


def test_missing_bytes_cannot_leave_new_active_lease(artifact_store):
    store, objects, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    objects.delete(ref.storage_key)
    lease = ArtifactLease.create(artifact_id=ref.artifact_id, owner_id="worker", acquired_at=NOW, expires_at=NOW + timedelta(hours=1))
    with pytest.raises(FileNotFoundError):
        store.acquire_lease(lease)
    assert connection.execute("SELECT ref_count FROM physical_artifacts").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM artifact_leases WHERE released_at IS NULL").fetchone()[0] == 0


def test_reacquiring_after_corruption_preserves_existing_lease(artifact_store):
    store, objects, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    lease = ArtifactLease.create(artifact_id=ref.artifact_id, owner_id="worker", acquired_at=NOW, expires_at=NOW + timedelta(hours=1))
    store.acquire_lease(lease)
    objects.path_for(ref.storage_key).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        store.acquire_lease(lease)
    assert connection.execute("SELECT ref_count FROM physical_artifacts").fetchone()[0] == 1
    assert connection.execute("SELECT released_at FROM artifact_leases").fetchone()[0] is None


def test_expired_lease_allows_cleanup_but_retention_prevents_it(artifact_store):
    store, _, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    old = NOW - timedelta(hours=2)
    store.acquire_lease(ArtifactLease.create(artifact_id=ref.artifact_id, owner_id="old", acquired_at=old, expires_at=old + timedelta(hours=1)))
    connection.execute("UPDATE physical_artifacts SET retention_until = ?", ((NOW + timedelta(hours=1)).isoformat(),))
    connection.commit()
    with pytest.raises(ValueError, match="protected"):
        store.delete(ref)
    connection.execute("UPDATE physical_artifacts SET retention_until = ?", (old.isoformat(),))
    connection.commit()
    store.delete(ref)
    assert store.get_reference(ref.artifact_id) == ref


def test_stored_metadata_corruption_is_detected_on_lookup(artifact_store):
    store, _, _, connection = artifact_store
    ref = reference()
    store.put(b"observation", ref)
    connection.execute("UPDATE physical_artifacts SET media_type = 'changed'")
    connection.commit()
    with pytest.raises(ValueError):
        store.get_reference(ref.artifact_id)
