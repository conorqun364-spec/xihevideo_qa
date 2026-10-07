from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from uuid import uuid4

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


def scope_key(scope: ScopeContext) -> str:
    if not isinstance(scope, ScopeContext):
        raise ValueError("rollout scope must be trusted")
    return sha256_digest((scope.tenant_id, scope.organization_id, scope.video_id))


class RolloutRepository:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    @contextmanager
    def transaction(self):
        nested = self.connection.in_transaction
        name = "rollout_" + uuid4().hex
        self.connection.execute(f"SAVEPOINT {name}" if nested else "BEGIN IMMEDIATE")
        try:
            yield
            self.connection.execute(f"RELEASE {name}" if nested else "COMMIT")
        except BaseException:
            if nested:
                self.connection.execute(f"ROLLBACK TO {name}")
                self.connection.execute(f"RELEASE {name}")
            else:
                self.connection.rollback()
            raise

    def append_audit(self, scope, event_type, payload, *, event_id=None):
        event_id = event_id or "rollout-" + uuid4().hex
        data = canonical_json(payload)
        with self.transaction():
            row = self.connection.execute("SELECT scope_key, event_type, payload_json FROM rollout_audit WHERE event_id=?", (event_id,)).fetchone()
            if row:
                if tuple(row) != (scope_key(scope), event_type, data):
                    raise ValueError("rollout audit identity conflict")
                return event_id
            self.connection.execute("INSERT INTO rollout_audit VALUES(?,?,?,?,?,?)",
                                    (event_id, scope_key(scope), event_type, data, sha256_digest(payload),
                                     datetime.now(timezone.utc).isoformat()))
        return event_id

    def checkpoint(self, scope, key, step, payload) -> bool:
        data = canonical_json(payload)
        with self.transaction():
            row = self.connection.execute("SELECT scope_key, step, payload_json FROM release_checkpoints WHERE checkpoint_key=?", (key,)).fetchone()
            if row:
                if tuple(row) != (scope_key(scope), step, data):
                    raise ValueError("release checkpoint identity conflict")
                return False
            self.connection.execute("INSERT INTO release_checkpoints VALUES(?,?,?,?,?,?)",
                                    (key, scope_key(scope), step, data, sha256_digest(payload), datetime.now(timezone.utc).isoformat()))
        return True

    def read_checkpoint(self, scope, key):
        row = self.connection.execute("SELECT payload_json, payload_digest FROM release_checkpoints WHERE checkpoint_key=? AND scope_key=?", (key, scope_key(scope))).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        if sha256_digest(payload) != row[1]:
            raise ValueError("release checkpoint digest mismatch")
        return payload

    def pointer_operation_unresolved(self, scope):
        """Call inside a write transaction before claiming another external CAS.

        Intent checkpoints remain the durable fence after a crash or an uncertain
        provider response. Only a confirmed successful result releases the fence.
        """
        rows = self.connection.execute(
            "SELECT checkpoint_key, step FROM release_checkpoints WHERE scope_key=? "
            "AND step IN ('publish_intent', 'rollback_intent', 'batch_index_intent')", (scope_key(scope),))
        for key, step in rows:
            result = self.read_checkpoint(scope, key.removesuffix(":intent") + ":result")
            if step == "batch_index_intent":
                if result is None or type(result.get("published")) is not bool:
                    return True
                continue
            expected = "published" if step == "publish_intent" else "restored"
            if result is None or result.get("status") != expected:
                return True
        return False

    def audit_events(self, scope):
        events = []
        for row in self.connection.execute(
            "SELECT event_id,event_type,payload_json,payload_digest FROM rollout_audit WHERE scope_key=? ORDER BY rowid",
            (scope_key(scope),),
        ):
            payload = json.loads(row[2])
            if sha256_digest(payload) != row[3]:
                raise ValueError("rollout audit digest mismatch")
            events.append({"event_id": row[0], "event_type": row[1], "payload": payload})
        return tuple(events)

    def pause(self, scope, *, operation_id, reason, generation):
        with self.transaction():
            self.checkpoint(scope, operation_id + ":paused", "paused",
                            {"reason": reason, "generation": generation})
            self.append_audit(scope, "paused", {"reason": reason, "generation": generation}, event_id=operation_id + ":pause-audit")

    def is_paused(self, scope, *, include_pending=True):
        paused = self.connection.execute(
            "SELECT 1 FROM release_checkpoints WHERE scope_key=? AND step='paused' LIMIT 1",
            (scope_key(scope),),
        ).fetchone() is not None
        return paused or (include_pending and self.pointer_operation_unresolved(scope))

    def generation_frozen(self, scope, generation):
        return any(json.loads(row[0])["generation"] == generation for row in self.connection.execute(
            "SELECT payload_json FROM release_checkpoints WHERE scope_key=? AND step='paused'", (scope_key(scope),)))
