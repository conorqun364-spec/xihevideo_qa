"""A durable remote object store with a bounded local media materialization cache."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from threading import RLock

from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore, _is_link


_INTEGRITY_DIRECTORY = '.cache-integrity'
_HASH_CHUNK_BYTES = 1024 * 1024


class CachedObjectStore:
    """Validate every hit against a persisted digest established by the remote.

    Like FileSystemObjectStore, this requires an application-private root.
    The .cache-integrity directory is reserved for small digest records.
    Path validation hashes in chunks; remote.read and read retain the bytes API.
    """

    def __init__(self, root, remote, *, max_object_bytes=1024 * 1024 * 1024):
        self.cache = FileSystemObjectStore(root, max_object_bytes=max_object_bytes)
        self.root = self.cache.root
        self.remote = remote
        self.max_object_bytes = max_object_bytes
        self._lock = RLock()
        self._digests = FileSystemObjectStore(self.root / _INTEGRITY_DIRECTORY, max_object_bytes=256)

    def _path(self, storage_key):
        path = self.cache.path_for(storage_key)
        if path.relative_to(self.root).parts[0].casefold() == _INTEGRITY_DIRECTORY:
            raise ValueError('storage key uses the reserved cache integrity directory')
        return path

    def _digest_key(self, storage_key):
        relative = os.path.normcase(os.fspath(self._path(storage_key).relative_to(self.root)))
        return hashlib.sha256(relative.encode('utf-8')).hexdigest()

    def _expected(self, storage_key):
        try:
            record = json.loads(self._digests.read(self._digest_key(storage_key)))
        except (FileNotFoundError, ValueError, UnicodeError):
            return None
        if (not isinstance(record, dict) or type(record.get('size')) is not int
                or not 0 <= record['size'] <= self.max_object_bytes
                or not isinstance(record.get('sha256'), str) or len(record['sha256']) != 64
                or any(char not in '0123456789abcdef' for char in record['sha256'])):
            return None
        return record

    @staticmethod
    def _signature(payload):
        return {'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}

    def _matches(self, path, expected):
        if expected is None:
            return False
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            return False
        with os.fdopen(fd, 'rb') as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or _is_link(before):
                raise ValueError('cache object must be a regular file')
            if before.st_size != expected['size']:
                return False
            digest = hashlib.sha256()
            remaining = before.st_size
            while remaining:
                chunk = handle.read(min(_HASH_CHUNK_BYTES, remaining))
                if not chunk:
                    return False
                digest.update(chunk)
                remaining -= len(chunk)
            if handle.read(1):
                return False
            after = os.fstat(handle.fileno())
        return (digest.hexdigest() == expected['sha256']
                and (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                == (after.st_size, after.st_mtime_ns, after.st_ctime_ns))

    def _materialize(self, storage_key, payload, expected):
        if not isinstance(payload, bytes) or len(payload) > self.max_object_bytes:
            raise ValueError('invalid object payload size or type')
        actual = self._signature(payload)
        if expected is not None and actual != expected:
            raise ValueError('remote object integrity differs from the cached digest')
        path = self._path(storage_key)
        if not self._matches(path, actual):
            self.cache.delete(storage_key)
            self.cache.put(storage_key, payload)
        if expected is None:
            key = self._digest_key(storage_key)
            self._digests.delete(key)
            self._digests.put(key, json.dumps(actual, sort_keys=True).encode('ascii'))
        return path

    def put(self, storage_key, payload):
        self._path(storage_key)
        if not isinstance(payload, bytes) or len(payload) > self.max_object_bytes:
            raise ValueError('invalid object payload size or type')
        with self._lock:
            self.remote.put(storage_key, payload)
            self._materialize(storage_key, payload, self._expected(storage_key))

    def path_for(self, storage_key):
        with self._lock:
            path = self._path(storage_key)
            expected = self._expected(storage_key)
            if self._matches(path, expected):
                return path
            # Legacy or damaged files cannot become trusted merely by hashing them.
            self.cache.delete(storage_key)
            try:
                payload = self.remote.read(storage_key)
            except FileNotFoundError:
                return path
            return self._materialize(storage_key, payload, expected)

    def read(self, storage_key):
        with self._lock:
            self.path_for(storage_key)
            payload = self.cache.read(storage_key)
            if self._signature(payload) != self._expected(storage_key):
                raise ValueError('cache object integrity changed during read')
            return payload

    def publish_file(self, source, storage_key):
        source = Path(source)
        if not source.is_file() or source.stat().st_size > self.max_object_bytes:
            raise ValueError('upload file exceeds object limit')
        with source.open('rb') as handle:
            size = os.fstat(handle.fileno()).st_size
            if size > self.max_object_bytes:
                raise ValueError('upload file exceeds object limit')
            payload = handle.read(size + 1)
            if len(payload) != size:
                raise ValueError('upload changed during publication')
        self.put(storage_key, payload)

    def delete(self, storage_key):
        self._path(storage_key)
        with self._lock:
            self.remote.delete(storage_key)
            self.cache.delete(storage_key)
            self._digests.delete(self._digest_key(storage_key))
