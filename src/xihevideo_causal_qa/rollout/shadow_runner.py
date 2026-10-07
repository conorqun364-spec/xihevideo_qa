from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import sqlite3
from typing import Callable, Mapping

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest, to_canonical_data
from xihevideo_causal_qa.rollout.repository import RolloutRepository, scope_key
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.storage.object_store import ObjectStorePort


class ShadowObjectStore:
    def __init__(self, store: ObjectStorePort, namespace: str):
        self._store, self.namespace = store, namespace

    def key(self, relative: str):
        if (not isinstance(relative, str) or not relative or relative.startswith(("/", "\\"))
                or "\\" in relative or ":" in relative or any(p in {"", ".", ".."} for p in relative.split("/"))):
            raise ValueError("shadow artifacts require a confined relative key")
        return self.namespace + "/" + relative

    def put(self, storage_key, payload):
        self._store.put(self.key(storage_key), payload)

    def read(self, storage_key):
        return self._store.read(self.key(storage_key))

    def delete(self, storage_key):
        self._store.delete(self.key(storage_key))


@dataclass(frozen=True, slots=True)
class ShadowWorkspace:
    namespace: str
    connection: sqlite3.Connection
    objects: ShadowObjectStore


@dataclass(frozen=True, slots=True)
class ShadowAnswerTrace:
    shadow_id: str
    status: str
    artifact_key: str
    payload_digest: str
    input_digest: str
    reason: str = ""


def _redact(value):
    if isinstance(value, Mapping):
        return {k: ("[redacted]" if any(word in k.lower() for word in
                     ("token", "secret", "password", "authorization", "query_text", "api_key", "apikey",
                      "credential", "cookie")) else _redact(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    return value


class ShadowRunner:
    """Execute trusted factories with disposable metadata and confined artifacts.

    Factories receive no production repository/publisher. They must compose their
    providers against this workspace; callbacks are trusted application code.
    Only the redacted trace is returned to the caller, never an issued answer.
    """
    def __init__(self, repository: RolloutRepository, objects: ObjectStorePort):
        self.repository, self.objects = repository, objects

    def run_shadow_query(self, scope, shadow_id: str, input_digest: str,
                          execute: Callable[[ShadowWorkspace], Mapping]) -> ShadowAnswerTrace:
        return self._run(scope, shadow_id, input_digest, execute, kind="query")

    def _run(self, scope, shadow_id, input_digest, execute, *, kind):
        if not shadow_id or not input_digest:
            raise ValueError("shadow identity and input digest required")
        key = "shadow:" + sha256_digest((scope_key(scope), shadow_id)).split(":")[1]
        identity = {"scope": to_canonical_data(scope), "input_digest": input_digest, "kind": kind}
        claimed = self.repository.checkpoint(scope, key + ":input", "shadow_input", identity)
        prior = self.repository.read_checkpoint(scope, key + ":result")
        if prior:
            self.replay(scope, shadow_id)
            return ShadowAnswerTrace(**prior)
        if not claimed:
            raise ValueError("shadow run interrupted or already running; use a new attempt identity")
        namespace = "shadow/" + key.split(":")[1]
        connection = sqlite3.connect(":memory:")
        connection.execute("PRAGMA foreign_keys=ON")
        scoped_store = ShadowObjectStore(self.objects, namespace)
        try:
            MigrationRunner().apply(connection)
            payload = execute(ShadowWorkspace(namespace, connection, scoped_store))
            if not isinstance(payload, Mapping):
                raise ValueError("shadow callback must return trace metadata")
            payload = _redact(to_canonical_data(payload))
            status = "succeeded"
        except Exception as exc:
            status = "failed"
            payload = {"reason": type(exc).__name__, "status": "unresolved"}
        finally:
            connection.close()
        artifact_key = scoped_store.key("trace.json")
        reason = ""
        try:
            self.objects.put(artifact_key, canonical_json(payload).encode())
        except Exception:
            status, artifact_key, reason = "failed", "", "shadow_artifact_unavailable"
            payload = {"reason": reason, "status": "unresolved"}
        trace = ShadowAnswerTrace(shadow_id, status, artifact_key, sha256_digest(payload), input_digest, reason)
        with self.repository.transaction():
            self.repository.checkpoint(scope, key + ":result", "shadow_result", asdict(trace))
            self.repository.append_audit(scope, "shadow_" + status, asdict(trace), event_id=key + ":audit")
        return trace

    def replay(self, scope, shadow_id):
        key = "shadow:" + sha256_digest((scope_key(scope), shadow_id)).split(":")[1]
        identity = self.repository.read_checkpoint(scope, key + ":input")
        if identity is None or identity["scope"] != to_canonical_data(scope):
            raise ValueError("shadow replay scope mismatch")
        stored = self.repository.read_checkpoint(scope, key + ":result")
        if stored is None:
            raise ValueError("shadow trace unavailable")
        if stored["input_digest"] != identity["input_digest"]:
            raise ValueError("shadow input digest mismatch")
        if stored["reason"] == "shadow_artifact_unavailable" and stored["status"] == "failed":
            payload = {"reason": stored["reason"], "status": "unresolved"}
        else:
            if stored["artifact_key"] != "shadow/" + key.split(":")[1] + "/trace.json":
                raise ValueError("shadow artifact scope mismatch")
            payload = json.loads(self.objects.read(stored["artifact_key"]))
        if sha256_digest(payload) != stored["payload_digest"]:
            raise ValueError("shadow trace digest mismatch")
        return payload

    def run_shadow_preprocess(self, scope, shadow_id, input_digest, execute):
        return self._run(scope, shadow_id, input_digest, execute, kind="preprocess")
