"""Immutable disk objects and durable, revision-bound artifact references."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactLease, ArtifactRef
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.object_store import ObjectStorePort


DEFAULT_MAX_OBJECT_BYTES = 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_DEVICES = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9\u00b9\u00b2\u00b3]|LPT[1-9\u00b9\u00b2\u00b3]|CONIN\$|CONOUT\$) *(?:\.|$)", re.IGNORECASE)


def _key_parts(storage_key: str) -> tuple[str, ...]:
    if not isinstance(storage_key, str) or not storage_key.strip():
        raise ValueError("storage_key must be non-empty")
    parts = tuple(storage_key.split("/"))
    if (
        PureWindowsPath(storage_key).drive
        or any(c in storage_key for c in '\\:<>"|?*')
        or any(ord(c) < 32 or ord(c) == 127 for c in storage_key)
        or any(p in ("", ".", "..") or p.endswith((" ", ".")) or _DEVICES.match(p) for p in parts)
    ):
        raise ValueError("storage_key must be a relative, portable object path")
    return parts


def _check_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("max_object_bytes must be a positive integer")


def _check_payload(payload: bytes, limit: int) -> None:
    if not isinstance(payload, bytes):
        raise TypeError("object payload must be bytes")
    if len(payload) > limit:
        raise ValueError("object size exceeds configured limit")


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        # Windows publication uses MoveFileExW(MOVEFILE_WRITE_THROUGH).
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(source: Path, destination: Path) -> None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        # Deliberately omit REPLACE_EXISTING: collisions must never overwrite.
        if not move(str(source), str(destination), 0x8):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.link(source, destination, follow_symlinks=False)
        source.unlink()
        _sync_directory(destination.parent)


class FileSystemObjectStore:
    """Store raw bytes under a private root; keys never name links or devices.

    The root must be writable only by the application account. Files are flushed
    before atomic, non-replacing publication; POSIX directory entries are synced
    and Windows uses a write-through move.
    """

    def __init__(self, root: str | os.PathLike[str], *, max_object_bytes: int = DEFAULT_MAX_OBJECT_BYTES) -> None:
        _check_limit(max_object_bytes)
        requested = Path(root).absolute()
        if requested.exists() and _is_link(requested.lstat()):
            raise ValueError("object root cannot be a symlink or reparse point")
        requested.mkdir(parents=True, exist_ok=True)
        self.root = requested.resolve(strict=True)
        self.max_object_bytes = max_object_bytes

    def path_for(self, storage_key: str) -> Path:
        parts = _key_parts(storage_key)
        current = self.root
        for part in (None, *parts):
            if part is not None:
                current = current / part
            try:
                info = current.lstat()
            except FileNotFoundError:
                continue
            if _is_link(info):
                raise ValueError("object paths cannot contain symlinks or reparse points")
            if current != self.root.joinpath(*parts) and not stat.S_ISDIR(info.st_mode):
                raise ValueError("object parent must be a directory")
        root_name = os.path.normcase(os.path.abspath(os.fspath(self.root)))
        current_name = os.path.normcase(os.path.abspath(os.fspath(current)))
        try:
            common = os.path.commonpath((root_name, current_name))
        except ValueError:
            common = ""
        if common != root_name:
            raise ValueError("object path escapes storage root")
        return current

    def _make_parents(self, storage_key: str) -> Path:
        destination = self.path_for(storage_key)
        current = self.root
        for part in _key_parts(storage_key)[:-1]:
            parent = current
            current = current / part
            try:
                current.mkdir()
            except FileExistsError:
                pass
            self.path_for(storage_key)
            _sync_directory(parent)
        return destination

    def put(self, storage_key: str, payload: bytes) -> None:
        _check_payload(payload, self.max_object_bytes)
        destination = self._make_parents(storage_key)
        if destination.exists():
            if self.read(storage_key) != payload:
                raise FileExistsError("immutable object already exists with different bytes")
            return
        fd, temporary_name = tempfile.mkstemp(prefix=".object-", dir=destination.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            self.path_for(storage_key)
            try:
                _publish(temporary, destination)
            except FileExistsError:
                if self.read(storage_key) != payload:
                    raise FileExistsError("immutable object already exists with different bytes") from None
        finally:
            temporary.unlink(missing_ok=True)

    def read(self, storage_key: str) -> bytes:
        path = self.path_for(storage_key)
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or _is_link(info):
                raise ValueError("object must be a regular file")
            if info.st_size > self.max_object_bytes:
                raise ValueError("object size exceeds configured limit")
            # The stat size is already bounded by the configured limit. Read
            # only the object plus one byte so the guard does not allocate the
            # maximum capacity for every small artifact.
            payload = handle.read(info.st_size + 1)
            if len(payload) != info.st_size:
                raise ValueError('object changed during read')
        _check_payload(payload, self.max_object_bytes)
        return payload

    def delete(self, storage_key: str) -> None:
        path = self.path_for(storage_key)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        _sync_directory(path.parent)


class FileSystemArtifactStore:
    """ArtifactStorePort backed by objects and MediaRepository's existing schema.

    Generic artifacts have no physical-segment metadata. Until MediaRepository
    exposes a standalone insert/lookup API, this adapter shares its connection,
    transaction boundary and artifact decoder for the physical_artifacts registry.
    Callers own the repository connection and its normal SQLite threading rules.
    """

    def __init__(self, objects: ObjectStorePort, media_repository: MediaRepository) -> None:
        self.objects = objects
        self.media_repository = media_repository
        self._connection = media_repository._connection

    def _row(self, artifact_id: str) -> dict[str, object]:
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact_id must be non-empty")
        cursor = self._connection.execute("SELECT * FROM physical_artifacts WHERE artifact_id = ?", (artifact_id,))
        row = cursor.fetchone()
        if row is None:
            raise KeyError(artifact_id)
        return dict(zip((item[0] for item in cursor.description), row))

    def get_reference(self, artifact_id: str) -> ArtifactRef:
        """Return original immutable metadata, including for deleted objects."""
        row = self._row(artifact_id)
        scope = ScopeContext(
            tenant_id=row["tenant_id"], organization_id=row["organization_id"],
            video_id=row["video_id"], revision_id=row["original_video_revision_id"],
            source_checksum=row["source_checksum"], timeline_version=row["timeline_version"],
            provenance=("repository:artifact",),
        )
        return self.media_repository._artifact_from_row(row, scope)

    def _require_reference(self, reference: ArtifactRef) -> ArtifactRef:
        if not isinstance(reference, ArtifactRef):
            raise TypeError("artifact reference must be ArtifactRef")
        stored = self.get_reference(reference.artifact_id)
        if replace(reference, created_at=stored.created_at) != stored:
            raise ValueError("artifact reference conflicts with immutable metadata")
        return stored

    @staticmethod
    def _verify(payload: bytes, reference: ArtifactRef) -> None:
        if not isinstance(payload, bytes):
            raise TypeError("artifact payload must be bytes")
        digest = "sha256:" + hashlib.sha256(payload).hexdigest()
        if len(payload) != reference.size_bytes or digest != reference.content_digest:
            raise ValueError("artifact integrity failure: size or content digest mismatch")

    def put(self, payload: bytes, reference: ArtifactRef) -> ArtifactRef:
        if not isinstance(reference, ArtifactRef):
            raise TypeError("artifact reference must be ArtifactRef")
        self._verify(payload, reference)
        _key_parts(reference.storage_key)
        scope = reference.scope
        created_at = reference.created_at.isoformat()
        with self.media_repository._write_transaction():
            existing = self._connection.execute(
                "SELECT artifact_id FROM physical_artifacts WHERE storage_key = ?",
                (reference.storage_key,),
            ).fetchone()
            if existing is not None and existing[0] != reference.artifact_id:
                raise FileExistsError("storage key is already registered to a different artifact")
            self._connection.execute(
                """INSERT INTO physical_artifacts(
                    artifact_id, artifact_kind, tenant_id, organization_id, video_id,
                    original_video_revision_id, source_checksum, timeline_version,
                    storage_key, content_digest, size_bytes, media_type,
                    source_refs_json, provenance_json, ref_count, retention_until,
                    cleanup_status, created_at, status_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 'ready', ?, ?)
                ON CONFLICT(artifact_id) DO NOTHING""",
                (reference.artifact_id, reference.kind.value, scope.tenant_id, scope.organization_id,
                 scope.video_id, scope.revision_id, scope.source_checksum, scope.timeline_version,
                 reference.storage_key, reference.content_digest, reference.size_bytes, reference.media_type,
                 canonical_json(reference.source_refs), canonical_json({"artifact": reference.provenance, "scope": scope.provenance}),
                 created_at, created_at),
            )
            self._require_reference(reference)
            self.objects.put(reference.storage_key, payload)
            self._connection.execute(
                "UPDATE physical_artifacts SET cleanup_status = 'ready', status_updated_at = ? WHERE artifact_id = ?",
                (datetime.now(timezone.utc).isoformat(), reference.artifact_id),
            )
        return reference

    def read(self, reference: ArtifactRef) -> bytes:
        stored = self._require_reference(reference)
        if self._row(stored.artifact_id)["cleanup_status"] == "deleted":
            raise FileNotFoundError(stored.storage_key)
        payload = self.objects.read(stored.storage_key)
        self._verify(payload, stored)
        return payload

    def delete(self, reference: ArtifactRef) -> None:
        failure = None
        with self.media_repository._write_transaction():
            stored = self._require_reference(reference)
            row = self._row(stored.artifact_id)
            if row["cleanup_status"] == "deleted":
                return
            now = datetime.now(timezone.utc)
            leases = self._connection.execute(
                "SELECT expires_at FROM artifact_leases WHERE artifact_id = ? AND released_at IS NULL",
                (stored.artifact_id,),
            ).fetchall()
            active = sum(datetime.fromisoformat(lease[0]) > now for lease in leases)
            references = self._connection.execute(
                "SELECT COUNT(*) FROM active_artifact_references WHERE artifact_id = ? AND released_at IS NULL",
                (stored.artifact_id,),
            ).fetchone()[0]
            retention = row["retention_until"]
            if active or references or row["ref_count"] > len(leases) or (retention and datetime.fromisoformat(retention) > now):
                raise ValueError("artifact is protected by a lease, reference or retention policy")
            try:
                self.objects.delete(stored.storage_key)
            except Exception as exc:
                failure = exc
            self._connection.execute(
                "UPDATE physical_artifacts SET cleanup_status = ?, status_updated_at = ? WHERE artifact_id = ?",
                ("cleanup_failed" if failure is not None else "deleted", now.isoformat(), stored.artifact_id),
            )
        if failure is not None:
            raise failure

    def acquire_lease(self, lease: ArtifactLease) -> ArtifactLease:
        if not isinstance(lease, ArtifactLease) or lease.released_at is not None:
            raise ValueError("acquisition requires an unreleased ArtifactLease")
        reference = self.get_reference(lease.artifact_id)
        if self._row(lease.artifact_id)["cleanup_status"] == "deleted":
            raise ValueError("cannot lease a deleted artifact")
        existing = self._connection.execute(
            "SELECT lease_id FROM artifact_leases WHERE lease_id = ?", (lease.lease_id,)
        ).fetchone()
        self.read(reference)
        acquired = self.media_repository.acquire_artifact_lease(lease)
        try:
            self.read(reference)
        except Exception:
            if existing is None:
                self.media_repository.release_artifact_lease(
                    acquired, released_at=max(acquired.acquired_at, datetime.now(timezone.utc))
                )
            raise
        return acquired

    def release_lease(self, lease: ArtifactLease) -> ArtifactLease:
        if not isinstance(lease, ArtifactLease):
            raise TypeError("release requires ArtifactLease")
        released_at = lease.released_at or datetime.now(timezone.utc)
        if released_at < lease.acquired_at:
            raise ValueError("lease release cannot precede acquisition")
        return self.media_repository.release_artifact_lease(lease, released_at=released_at)


__all__ = ["FileSystemArtifactStore", "FileSystemObjectStore"]
