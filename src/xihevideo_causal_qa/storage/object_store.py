"""Small object-store ports used by the media artifact lifecycle.

The production boundary is intentionally byte-oriented.  Metadata repositories
store references and lineage; this module owns neither revision state nor GC
policy.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable


@runtime_checkable
class ObjectStorePort(Protocol):
    def put(self, storage_key: str, payload: bytes) -> None: ...

    def read(self, storage_key: str) -> bytes: ...

    def delete(self, storage_key: str) -> None: ...


class InMemoryObjectStore:
    """Deterministic object-store double for contract and integration tests."""

    def __init__(
        self,
        objects: dict[str, bytes] | None = None,
        *,
        fail_delete: bool = False,
    ) -> None:
        self._objects = dict(objects or {})
        self.fail_delete = fail_delete

    def put(self, storage_key: str, payload: bytes) -> None:
        if not isinstance(storage_key, str) or not storage_key.strip():
            raise ValueError("storage_key must be non-empty")
        if not isinstance(payload, bytes):
            raise TypeError("object payload must be bytes")
        self._objects[storage_key] = bytes(payload)

    def read(self, storage_key: str) -> bytes:
        return bytes(self._objects[storage_key])

    def delete(self, storage_key: str) -> None:
        if self.fail_delete:
            raise OSError("injected object deletion failure")
        self._objects.pop(storage_key, None)

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._objects))

    def contains(self, storage_key: str) -> bool:
        return storage_key in self._objects


__all__ = ["InMemoryObjectStore", "ObjectStorePort"]
