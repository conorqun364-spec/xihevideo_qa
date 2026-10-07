"""Synchronous serialized transactions, with no await or external calls under a lock.

Use a dedicated connection per repository. BEGIN IMMEDIATE serializes admission
across processes; owner + monotonically increasing fence guards every write.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from threading import RLock
from uuid import uuid4

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus as Status
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot, ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef
from .checkpoint import Checkpoint, StageResult, resume_stage
from .contracts import (ACTIVE, BatchRequest, BatchRun, SchedulerLimits, WorkItem, WorkRecord,
                        aware, require, text)
from .lease import (CleanupReservation, LeaseRequest, ResourceLease, ResourceRevocationAuthority,
                    RevocationConfirmation, WorkClaim)
from .fairness import choose_next
from .retry import WorkFailure, retry_work


def utcnow():
    return datetime.now(timezone.utc)


def timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc)


@lru_cache(maxsize=4096)
def decode_work(payload):
    values = json.loads(payload)
    values["scope"] = ScopeContext(**values["scope"])
    values["policy"] = ProcessingPolicySnapshot(**values["policy"])
    values["deadline"] = datetime.fromisoformat(values["deadline"])
    return WorkItem(**values)


def decode_checkpoint(payload):
    values = json.loads(payload)
    artifacts = []
    for raw in values["artifacts"]:
        raw["scope"] = ScopeContext(**raw["scope"])
        raw["created_at"] = datetime.fromisoformat(raw["created_at"])
        artifacts.append(ArtifactRef(**raw))
    values["artifacts"] = tuple(artifacts)
    values["created_at"] = datetime.fromisoformat(values["created_at"])
    return Checkpoint(**values)


class BatchRepository:
    def __init__(self, connection: sqlite3.Connection, limits: SchedulerLimits):
        require(not connection.in_transaction, "scheduler requires a dedicated idle connection")
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA busy_timeout = 10000")
        self.limits = limits
        self._lock = RLock()
        with self.transaction():
            config = canonical_json(limits)
            self.connection.execute("INSERT OR IGNORE INTO scheduler_config VALUES (1, ?)", (config,))
            require(self.connection.execute("SELECT payload FROM scheduler_config").fetchone()[0] == config,
                    "scheduler instances must agree on shared limits", ErrorCode.CAS_CONFLICT)

    @contextmanager
    def transaction(self):
        with self._lock:
            require(not self.connection.in_transaction, "nested scheduler transaction", ErrorCode.CAS_CONFLICT)
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.connection.commit()
            except BaseException:
                self.connection.rollback()
                raise

    def _row(self, work_id):
        row = self.connection.execute("SELECT * FROM scheduler_work WHERE work_id=?", (work_id,)).fetchone()
        require(row is not None, "unknown work")
        return row

    @staticmethod
    def _record(row):
        return WorkRecord(decode_work(row["payload"]), Status(row["status"]), row["attempt"],
                          row["version"], row["reason"], row["output_digest"])

    def get_work(self, work_id):
        with self._lock:
            return self._record(self._row(work_id))

    def queue_depth(self):
        with self._lock:
            return self.connection.execute(
                "SELECT count(*) FROM scheduler_work WHERE status IN ('pending','running','failed_retryable')"
            ).fetchone()[0]

    def submit_batch(self, request: BatchRequest, *, now=None):
        now = now or utcnow()
        created = aware(now)
        with self.transaction():
            existing = self.connection.execute("SELECT * FROM scheduler_batches WHERE batch_id=?",
                                               (request.batch_id,)).fetchone()
            if existing is not None:
                require(existing["request_digest"] == sha256_digest(request),
                        "batch id already binds different inputs", ErrorCode.CAS_CONFLICT)
                return self.get_batch(request.batch_id)
            new = []
            for item in request.items:
                require(all(amount <= self.limits.capacities.get(resource, 0)
                            for resource, amount in item.resources.items()), "work exceeds resource capacity")
                row = self.connection.execute("SELECT * FROM scheduler_work WHERE work_id=?", (item.work_id,)).fetchone()
                if row is None:
                    new.append(item)
                else:
                    old = decode_work(row["payload"])
                    require(replace(old, batch_id=item.batch_id) == item,
                            "idempotency key binds different execution contract", ErrorCode.CAS_CONFLICT)
                    require(Status(row["status"]) not in ACTIVE,
                            "active work cannot belong to a second batch", ErrorCode.CAS_CONFLICT)
            require(self.queue_depth() + len(new) <= self.limits.queue_capacity, "queue_full", ErrorCode.BUDGET_EXHAUSTED)
            self.connection.execute("INSERT INTO scheduler_batches VALUES(?,?,?,NULL)",
                                    (request.batch_id, sha256_digest(request), created))
            for item in new:
                self.connection.execute(
                    "INSERT INTO scheduler_work(work_id,idempotency_key,payload,status,available_at,created_at) "
                    "VALUES(?,?,?,'pending',?,?)", (item.work_id, item.idempotency_key, canonical_json(item), created, created))
            for item in request.items:
                self.connection.execute("INSERT INTO scheduler_batch_items VALUES(?,?)", (request.batch_id, item.work_id))
            for item in new:
                self.connection.executemany("INSERT INTO scheduler_dependencies VALUES(?,?)",
                                            ((item.work_id, dep) for dep in item.dependencies))
            for publication in request.publications:
                self.connection.execute("INSERT INTO scheduler_publications(batch_id,scope_digest,payload) VALUES(?,?,?)",
                                        (request.batch_id, publication.scope.digest(), canonical_json(publication)))
            return self.get_batch(request.batch_id)

    def get_batch(self, batch_id):
        with self._lock:
            batch = self.connection.execute("SELECT * FROM scheduler_batches WHERE batch_id=?", (batch_id,)).fetchone()
            require(batch is not None, "unknown batch")
            counts = Counter(row[0] for row in self.connection.execute(
                "SELECT w.status FROM scheduler_work w JOIN scheduler_batch_items b USING(work_id) WHERE b.batch_id=?",
                (batch_id,)))
            publications = tuple(row[0] for row in self.connection.execute(
                "SELECT status FROM scheduler_publications WHERE batch_id=? ORDER BY scope_digest", (batch_id,)))
            active = any(counts.get(status.value) for status in ACTIVE)
            if active:
                status = Status.RUNNING if counts.get("running") else Status.PENDING
            elif counts.get("orphaned"):
                status = Status.ORPHANED
            elif batch["cancel_reason"]:
                status = Status.CANCELLED
            elif set(counts) == {"succeeded"} and all(p == "published" for p in publications):
                status = Status.SUCCEEDED
            elif set(counts) == {"succeeded"} and any(p in ("staging", "publishing") for p in publications):
                status = Status.PENDING
            else:
                status = Status.FAILED_TERMINAL
            return BatchRun(batch_id, status, dict(counts), publications)

    def progress(self, batch_id):
        """Projection grouped by video/shard/stage; these are not new authorities."""
        with self._lock:
            result = {}
            for row in self.connection.execute(
                "SELECT w.* FROM scheduler_work w JOIN scheduler_batch_items b USING(work_id) WHERE b.batch_id=?",
                (batch_id,)):
                work = decode_work(row["payload"])
                key = (work.tenant_id, work.scope.organization_id, work.video_id, work.shard_id, work.stage)
                result[key] = self._record(row)
            return result

    def _event(self, claim, event, **payload):
        payload.update(owner=claim.owner, fence=claim.fence, leases=claim.leases,
                       runtime_run_id=claim.item.runtime_run_id, input_digest=claim.item.input_digest,
                       idempotency_key=claim.item.idempotency_key, batch_id=claim.item.batch_id,
                       scope=claim.item.scope, stage=claim.item.stage, shard_id=claim.item.shard_id)
        self.connection.execute("INSERT INTO scheduler_events(work_id,attempt,event,payload) VALUES(?,?,?,?)",
                                (claim.item.work_id, claim.attempt, event, canonical_json(payload)))

    def resource_usage(self):
        with self._lock:
            usage = {key: 0 for key in self.limits.capacities}
            for row in self.connection.execute(
                "SELECT resource,sum(capacity) FROM scheduler_leases WHERE release_reason IS NULL GROUP BY resource"):
                usage[row[0]] = row[1]
            return usage

    @staticmethod
    def _lease(row):
        return ResourceLease(row["lease_id"], row["resource"], row["owner"], row["fence"], row["capacity"],
                             timestamp(row["expires_at"]), timestamp(row["heartbeat_at"]), timestamp(row["deadline"]),
                             row["release_reason"], row["work_id"])

    def _new_lease(self, resource, request, now, *, work_id=None, fence=1):
        expires = min(aware(now) + self.limits.lease_seconds, aware(request.deadline))
        lease_id = "lease-" + uuid4().hex
        self.connection.execute("INSERT INTO scheduler_leases VALUES(?,?,?,?,?,?,?,?,?,NULL)",
                                (lease_id, work_id, resource, request.owner, fence, request.capacity,
                                 expires, aware(now), aware(request.deadline)))
        return self._lease(self.connection.execute("SELECT * FROM scheduler_leases WHERE lease_id=?", (lease_id,)).fetchone())

    def acquire_resource_lease(self, resource, request, *, now=None, work_id=None):
        now = now or utcnow()
        require(work_id is None, "work leases may only be allocated by atomic claim")
        require(resource in self.limits.capacities and request.capacity <= self.limits.capacities[resource], "invalid resource")
        with self.transaction():
            self._reclaim(now)
            if now >= request.deadline or self.resource_usage()[resource] + request.capacity > self.limits.capacities[resource]:
                return None
            return self._new_lease(resource, request, now)

    def _guard_lease(self, lease, now, *, allow_released=False):
        row = self.connection.execute("SELECT * FROM scheduler_leases WHERE lease_id=?", (lease.lease_id,)).fetchone()
        require(row is not None and row["owner"] == lease.owner and row["fence"] == lease.fence,
                "lease owner/fence mismatch", ErrorCode.CAS_CONFLICT)
        if allow_released and row["release_reason"] is not None:
            return row
        require(row["release_reason"] is None and row["expires_at"] > aware(now), "lease expired", ErrorCode.CAS_CONFLICT)
        return row

    def heartbeat_lease(self, lease, *, now=None):
        now = now or utcnow()
        with self.transaction():
            row = self._guard_lease(lease, now)
            require(row["work_id"] is None, "work leases must heartbeat atomically with their claim")
            self.connection.execute("UPDATE scheduler_leases SET heartbeat_at=?,expires_at=? WHERE lease_id=?",
                                    (aware(now), min(aware(now) + self.limits.lease_seconds, row["deadline"]), lease.lease_id))
            return self._lease(self.connection.execute("SELECT * FROM scheduler_leases WHERE lease_id=?", (lease.lease_id,)).fetchone())

    def release_resource_lease(self, lease, reason, *, now=None):
        require(text(reason), "release requires reason")
        now = now or utcnow()
        with self.transaction():
            row = self._lease_owner(lease)
            require(row["work_id"] is None, "work leases must release with work completion")
            self._confirm_cleanup((lease.lease_id,), "owner:" + lease.owner, now)
            self.connection.execute("UPDATE scheduler_leases SET release_reason=coalesce(release_reason,?) WHERE lease_id=?",
                                    (reason, lease.lease_id))

    def _claim_from_row(self, row):
        leases = tuple(self._lease(r) for r in self.connection.execute(
            "SELECT * FROM scheduler_leases WHERE work_id=? AND fence=?", (row["work_id"], row["fence"])))
        return WorkClaim(decode_work(row["payload"]), row["owner"], row["fence"], row["attempt"],
                         f"{row['work_id']}:attempt:{row['attempt']}", leases)

    def _guard(self, claim, now, *, cancelling=False):
        row = self._row(claim.item.work_id)
        require(row["status"] == "running" and row["owner"] == claim.owner
                and row["fence"] == claim.fence and row["expires_at"] > aware(now)
                and row["attempt"] == claim.attempt
                and claim.attempt_id == f"{row['work_id']}:attempt:{row['attempt']}"
                and decode_work(row["payload"]) == claim.item,
                "work owner/fence expired or mismatched", ErrorCode.CAS_CONFLICT)
        require(not self.revocation_requested(claim), "work is reserved for cleanup/revocation", ErrorCode.CAS_CONFLICT)
        if not cancelling:
            require(not row["cancel_reason"], "work cancellation requested", ErrorCode.CANCELLED)
            require(now < claim.item.deadline, "work deadline exceeded", ErrorCode.DEADLINE_EXCEEDED)
        return row

    def is_cancel_requested(self, claim):
        with self._lock:
            row = self._row(claim.item.work_id)
            return bool(row["cancel_reason"]) or row["status"] != "running" or row["fence"] != claim.fence

    def _finish(self, claim, status, reason, now, *, available_at=None, output_digest=None):
        self._confirm_cleanup(tuple(row[0] for row in self.connection.execute(
            "SELECT lease_id FROM scheduler_leases WHERE work_id=? AND fence=?", (claim.item.work_id, claim.fence))),
            "owner:" + claim.owner, now)
        self.connection.execute(
            "UPDATE scheduler_work SET status=?,reason=?,output_digest=?,available_at=?,owner=NULL,expires_at=NULL,"
            "version=version+1 WHERE work_id=?", (status.value, reason, output_digest,
                aware(available_at or now), claim.item.work_id))
        self.connection.execute("UPDATE scheduler_leases SET release_reason=? WHERE work_id=? AND fence=? AND release_reason IS NULL",
                                (reason or "completed", claim.item.work_id, claim.fence))
        self._event(claim, "finished", status=status.value, reason=reason, output_digest=output_digest, at=now)

    def _reclaim(self, now):
        expired = tuple(self.connection.execute("SELECT * FROM scheduler_leases WHERE release_reason IS NULL AND expires_at<=?",
                                                (aware(now),)))
        for row in expired:
            self.connection.execute(
                "INSERT OR IGNORE INTO scheduler_lease_cleanup(lease_id,state,started_at,heartbeat_at) "
                "VALUES(?,'revocation_pending',?,?)", (row["lease_id"], aware(now), aware(now)))
        self.connection.execute(
            "UPDATE scheduler_lease_cleanup SET state='revocation_pending' WHERE state='cleanup' AND heartbeat_at<=?",
            (aware(now) - self.limits.lease_seconds,))
        return [self._lease(row) for row in expired]

    def reclaim_expired_leases(self, *, now=None):
        """Request revocation and retain capacity; expiry is not termination proof."""
        with self.transaction():
            return self._reclaim(now or utcnow())

    def _lease_owner(self, lease):
        row = self.connection.execute("SELECT * FROM scheduler_leases WHERE lease_id=?", (lease.lease_id,)).fetchone()
        require(row is not None and row["owner"] == lease.owner and row["fence"] == lease.fence,
                "lease owner/fence mismatch", ErrorCode.CAS_CONFLICT)
        return row

    def _cleanup_owner(self, claim):
        row = self._row(claim.item.work_id)
        require(row["status"] == "running" and row["owner"] == claim.owner and row["fence"] == claim.fence
                and row["attempt"] == claim.attempt and claim.attempt_id == f"{row['work_id']}:attempt:{row['attempt']}"
                and decode_work(row["payload"]) == claim.item,
                "cleanup owner/fence mismatch", ErrorCode.CAS_CONFLICT)
        return row

    def _reserve_cleanup(self, claim, now, state="cleanup"):
        for row in self.connection.execute("SELECT lease_id FROM scheduler_leases WHERE work_id=? AND fence=? AND release_reason IS NULL",
                                           (claim.item.work_id, claim.fence)):
            self.connection.execute(
                "INSERT INTO scheduler_lease_cleanup(lease_id,state,started_at,heartbeat_at) VALUES(?,?,?,?) "
                "ON CONFLICT(lease_id) DO UPDATE SET state=excluded.state,heartbeat_at=excluded.heartbeat_at "
                "WHERE scheduler_lease_cleanup.state NOT IN ('confirmed','quarantined')",
                (row[0], state, aware(now), aware(now)))

    def begin_cleanup(self, claim, *, now=None):
        with self.transaction():
            self._cleanup_owner(claim)
            self._reserve_cleanup(claim, now or utcnow())

    def heartbeat_cleanup(self, claim, *, now=None):
        """Refresh cleanup liveness, including after cancellation or deadline.

        This never renews the execution lease or permits further provider work.
        """
        self.begin_cleanup(claim, now=now)

    def revocation_requested(self, claim):
        with self._lock:
            return self.connection.execute(
                "SELECT 1 FROM scheduler_lease_cleanup c JOIN scheduler_leases l USING(lease_id) "
                "WHERE l.work_id=? AND l.fence=? AND l.release_reason IS NULL LIMIT 1",
                (claim.item.work_id, claim.fence)).fetchone() is not None

    def cleanup_reservations(self):
        with self._lock:
            return tuple(CleanupReservation(self._lease(row), row["state"], timestamp(row["cleanup_heartbeat"]))
                         for row in self.connection.execute(
                             "SELECT l.*,c.state,c.heartbeat_at AS cleanup_heartbeat FROM scheduler_lease_cleanup c "
                             "JOIN scheduler_leases l USING(lease_id) WHERE l.release_reason IS NULL ORDER BY l.lease_id"))

    def _confirm_cleanup(self, lease_ids, reference, now):
        self.connection.executemany(
            "UPDATE scheduler_lease_cleanup SET state='confirmed',confirmation_ref=?,confirmed_at=? "
            "WHERE lease_id=? AND state<>'confirmed'", ((reference, aware(now), key) for key in lease_ids))

    def confirm_lease_revocation(self, lease, *, authority: ResourceRevocationAuthority, now=None):
        """Ask the trusted resource manager outside SQLite, then fence its receipt."""
        with self._lock:
            row = self._lease_owner(lease)
            if row["release_reason"] is not None:
                return True
            reservation = self.connection.execute("SELECT * FROM scheduler_lease_cleanup WHERE lease_id=?", (lease.lease_id,)).fetchone()
            require(reservation is not None, "lease is not pending cleanup/revocation")
            current = self._lease(row)
        proof = authority.confirm_revocation(current)
        if proof is None:
            return False
        now = now or utcnow()
        require(isinstance(proof, RevocationConfirmation)
                and (proof.lease_id, proof.owner, proof.fence) == (current.lease_id, current.owner, current.fence)
                and reservation["started_at"] <= aware(proof.confirmed_at) <= aware(now),
                "resource authority returned an invalid revocation receipt", ErrorCode.CAS_CONFLICT)
        with self.transaction():
            row = self._lease_owner(lease)
            if row["release_reason"] is not None:
                return True
            self._confirm_cleanup((lease.lease_id,), canonical_json(proof), now)
            self.connection.execute("UPDATE scheduler_leases SET release_reason='revocation_confirmed' WHERE lease_id=?", (lease.lease_id,))
            if row["work_id"] is not None:
                work = self._row(row["work_id"])
                remaining = self.connection.execute("SELECT 1 FROM scheduler_leases WHERE work_id=? AND fence=? AND release_reason IS NULL",
                                                    (row["work_id"], row["fence"])).fetchone()
                if remaining is None and work["status"] == "running" and work["fence"] == row["fence"]:
                    claim = self._claim_from_row(work)
                    if work["cancel_reason"]:
                        self._finish(claim, Status.CANCELLED, work["cancel_reason"], now)
                    else:
                        decision = retry_work(claim, WorkFailure("lease_expired", retryable=True, uncertain=True), now=now)
                        self._finish(claim, decision.status, decision.reason, now)
            return True

    def finish_cleanup(self, claim, failure, *, now=None):
        """The owner has awaited every child; preserve the original retry budget."""
        now = now or utcnow()
        with self.transaction():
            row = self._cleanup_owner(claim)
            require(self.revocation_requested(claim), "cleanup was not started")
            if row["cancel_reason"]:
                self._finish(claim, Status.CANCELLED, row["cancel_reason"], now)
            else:
                decision = retry_work(claim, failure, now=now)
                self._finish(claim, decision.status, decision.reason, now, available_at=decision.available_at)

    def resume_batch(self, batch_id, *, now=None):
        self.reclaim_expired_leases(now=now)
        return self.get_batch(batch_id)

    def claim_next(self, owner, *, now=None, batch_id=None, admission=None):
        require(text(owner), "claim owner required")
        now = now or utcnow()
        admitted = None
        if admission is not None:
            with self._lock:
                pending = tuple(decode_work(row[0]) for row in self.connection.execute(
                    "SELECT payload FROM scheduler_work WHERE status IN ('pending','failed_retryable')"))
            admitted = {work.work_id for work in pending if admission(work)}
        with self.transaction():
            self._reclaim(now)
            all_rows = tuple(self.connection.execute(
                "SELECT * FROM scheduler_work WHERE status IN ('pending','running','failed_retryable') ORDER BY created_at,work_id"))
            running = [decode_work(row[0]) for row in self.connection.execute(
                "SELECT payload FROM scheduler_work w WHERE w.status='running' OR EXISTS "
                "(SELECT 1 FROM scheduler_leases l WHERE l.work_id=w.work_id AND l.release_reason IS NULL)")]
            candidates = []
            usage = self.resource_usage()
            for row in all_rows:
                if row["status"] == "running":
                    continue
                work = decode_work(row["payload"])
                if now >= work.deadline:
                    self.connection.execute("UPDATE scheduler_work SET status='deadline_exceeded',reason='deadline_exceeded',version=version+1 WHERE work_id=?", (work.work_id,))
                    continue
                deps = [self._row(dep)["status"] for dep in work.dependencies]
                if any(Status(status) not in ACTIVE and status != "succeeded" for status in deps):
                    self.connection.execute("UPDATE scheduler_work SET status='failed_terminal',reason='dependency_failed',version=version+1 WHERE work_id=?", (work.work_id,))
                    continue
                if any(status != "succeeded" for status in deps) or row["available_at"] > aware(now):
                    continue
                if batch_id is not None and work.batch_id != batch_id:
                    continue
                if admitted is not None and work.work_id not in admitted:
                    continue
                if sum(w.tenant_id == work.tenant_id for w in running) >= self.limits.max_per_tenant:
                    continue
                video_key = lambda w: (w.tenant_id, w.scope.organization_id, w.video_id)
                if sum(video_key(w) == video_key(work) for w in running) >= self.limits.max_per_video:
                    continue
                if sum(video_key(w) == video_key(work) and w.shard_id == work.shard_id for w in running) >= self.limits.max_per_shard:
                    continue
                if any(usage[r] + n > self.limits.capacities[r] for r, n in work.resources.items()):
                    continue
                candidates.append((row, work))
            if len(running) >= self.limits.max_running or not candidates:
                return None
            served = dict(self.connection.execute("SELECT subject,served FROM scheduler_fairness"))
            work = choose_next((work for _, work in candidates), self.limits, served=served, now=now,
                               created_at={work.work_id: row["created_at"] for row, work in candidates})
            row = next(row for row, candidate in candidates if candidate.work_id == work.work_id)
            fence = row["fence"] + 1
            expires = min(aware(now) + self.limits.lease_seconds, aware(work.deadline))
            self.connection.execute("UPDATE scheduler_work SET status='running',owner=?,fence=?,attempt=attempt+1,"
                                    "version=version+1,expires_at=?,reason=NULL WHERE work_id=?", (owner, fence, expires, work.work_id))
            for resource, amount in work.resources.items():
                self._new_lease(resource, LeaseRequest(owner=owner, capacity=amount, deadline=work.deadline),
                                now, work_id=work.work_id, fence=fence)
            for subject in (work.tenant_id, canonical_json((work.tenant_id, work.scope.organization_id, work.video_id))):
                self.connection.execute("INSERT INTO scheduler_fairness VALUES(?,1) ON CONFLICT(subject) DO UPDATE SET served=served+1", (subject,))
            claim = self._claim_from_row(self._row(work.work_id))
            self._event(claim, "claimed", at=now, queue_wait_ms=(aware(now) - row["created_at"]) * 1000)
            return claim

    def heartbeat(self, claim, *, now=None):
        now = now or utcnow()
        with self.transaction():
            self._guard(claim, now)
            expires = min(aware(now) + self.limits.lease_seconds, aware(claim.item.deadline))
            self.connection.execute("UPDATE scheduler_work SET expires_at=? WHERE work_id=?", (expires, claim.item.work_id))
            self.connection.execute("UPDATE scheduler_leases SET expires_at=?,heartbeat_at=? WHERE work_id=? AND fence=? AND release_reason IS NULL",
                                    (expires, aware(now), claim.item.work_id, claim.fence))
            return self._claim_from_row(self._row(claim.item.work_id))

    def _checkpoint(self, claim, result, now):
        from .artifact_scope import validate_artifacts
        prior = self.load_checkpoint(claim)
        validate_artifacts(claim, result.artifacts, inherited=prior.artifacts if prior else ())
        require(result.generation == claim.item.generation, "stage generation mismatch", ErrorCode.REVISION_MISMATCH)
        checkpoint = Checkpoint("checkpoint-" + uuid4().hex, claim.item.work_id, claim.item.scope.digest(),
                                claim.item.input_digest, claim.item.stage_version, claim.item.policy.digest(),
                                claim.attempt_id, result.state, result.artifacts, result.coverage, result.next_state, now)
        self.connection.execute("INSERT INTO scheduler_checkpoints(checkpoint_id,work_id,payload,digest) VALUES(?,?,?,?)",
                                (checkpoint.checkpoint_id, claim.item.work_id, canonical_json(checkpoint), checkpoint.digest()))
        return checkpoint

    def checkpoint_stage(self, claim, state, artifacts=(), *, coverage=0, next_state="resume", now=None):
        now = now or utcnow()
        result = StageResult(output_digest=sha256_digest(state), state=state, artifacts=artifacts,
                             coverage=coverage, next_state=next_state, generation=claim.item.generation)
        with self.transaction():
            self._guard(claim, now)
            return self._checkpoint(claim, result, now)

    def load_checkpoint(self, claim):
        from .artifact_scope import validate_artifacts
        with self._lock:
            rows = tuple(self.connection.execute("SELECT * FROM scheduler_checkpoints WHERE work_id=? ORDER BY sequence",
                                                 (claim.item.work_id,)))
            latest = None
            for row in rows:
                try:
                    checkpoint = decode_checkpoint(row["payload"])
                    require(checkpoint.digest() == row["digest"], "checkpoint digest mismatch")
                    resume_stage(checkpoint, claim.item)
                    attempt_prefix = claim.item.work_id + ":attempt:"
                    require(checkpoint.attempt_id.startswith(attempt_prefix), "checkpoint attempt belongs to another work")
                    attempt = int(checkpoint.attempt_id[len(attempt_prefix):])
                    require(1 <= attempt <= claim.attempt and checkpoint.attempt_id == attempt_prefix + str(attempt),
                            "checkpoint attempt is not in this work history")
                    lineage_claim = replace(claim, attempt_id=checkpoint.attempt_id, attempt=attempt)
                    # Replay valid snapshots forward so inherited references
                    # must originate in a prior validated attempt namespace.
                    validate_artifacts(lineage_claim, checkpoint.artifacts,
                                       inherited=latest.artifacts if latest else ())
                    latest = checkpoint
                except (ValueError, KeyError, TypeError):
                    continue
            require(latest is not None or not rows, "no safe checkpoint remains", ErrorCode.REPLAY_INCOMPLETE)
            return latest

    def complete(self, claim, result: StageResult, *, now=None):
        now = now or utcnow()
        require(isinstance(result, StageResult), "worker must return StageResult")
        with self.transaction():
            self._guard(claim, now)
            checkpoint = self._checkpoint(claim, result, now)
            complete = result.coverage == 1 and result.next_state == "complete"
            self._finish(claim, Status.SUCCEEDED if complete else Status.PARTIAL,
                         None if complete else "partial_coverage", now, output_digest=result.output_digest)
            return checkpoint

    def fail(self, claim, failure: WorkFailure, *, now=None):
        now = now or utcnow()
        with self.transaction():
            self._guard(claim, now, cancelling=True)
            decision = retry_work(claim, failure, now=now)
            self._finish(claim, decision.status, decision.reason, now, available_at=decision.available_at)
            return decision

    def request_cancel(self, batch_id, reason="cancelled", *, now=None):
        require(text(reason), "cancel reason required")
        with self.transaction():
            self.get_batch(batch_id)
            self.connection.execute("UPDATE scheduler_batches SET cancel_reason=? WHERE batch_id=?", (reason, batch_id))
            for row in tuple(self.connection.execute(
                "SELECT w.* FROM scheduler_work w JOIN scheduler_batch_items b USING(work_id) WHERE b.batch_id=? AND w.status='running'",
                (batch_id,))):
                self._reserve_cleanup(self._claim_from_row(row), now or utcnow())
            self.connection.execute("UPDATE scheduler_work SET cancel_reason=?,version=version+1 "
                                    "WHERE work_id IN (SELECT work_id FROM scheduler_batch_items WHERE batch_id=?) "
                                    "AND status IN ('pending','running','failed_retryable')", (reason, batch_id))
            self.connection.execute("UPDATE scheduler_work SET status='cancelled',reason=? WHERE cancel_reason=? "
                                    "AND status IN ('pending','failed_retryable') AND work_id IN "
                                    "(SELECT work_id FROM scheduler_batch_items WHERE batch_id=?)", (reason, reason, batch_id))

    def finish_cancel(self, claim, reason="cancelled", *, now=None):
        now = now or utcnow()
        with self.transaction():
            self._cleanup_owner(claim)
            self._reserve_cleanup(claim, now)
            self._finish(claim, Status.CANCELLED, reason, now)

    def acknowledge_termination(self, claim, status, reason, *, now=None):
        """Release after awaited cleanup, including when the deadline just elapsed.

        An expired claim can acknowledge its own cleanup, but never a reclaimed
        successor. No success or checkpoint writes use this exception.
        """
        require(status in (Status.CANCELLED, Status.DEADLINE_EXCEEDED), "invalid termination status")
        with self.transaction():
            row = self._row(claim.item.work_id)
            if row["status"] != "running" or row["owner"] != claim.owner or row["fence"] != claim.fence:
                return False
            self._finish(claim, status, reason, now or utcnow())
            return True

    def quarantine(self, claim, *, now=None):
        """Cleanup uncertainty retains capacity until authoritative confirmation."""
        with self.transaction():
            row = self._row(claim.item.work_id)
            if row["status"] != "running" or row["owner"] != claim.owner or row["fence"] != claim.fence:
                return False
            self._reserve_cleanup(claim, now or utcnow(), "quarantined")
            self.connection.execute("UPDATE scheduler_work SET status='orphaned',reason='cleanup_failed',version=version+1 WHERE work_id=?",
                                    (claim.item.work_id,))
            self._event(claim, "finished", status="orphaned", reason="cleanup_failed", output_digest=None, at=now or utcnow())
            return True

    def pending_events(self, limit=100):
        with self._lock:
            return tuple(dict(row) for row in self.connection.execute(
                "SELECT * FROM scheduler_events WHERE delivered=0 ORDER BY sequence LIMIT ?", (limit,)))

    def acknowledge_event(self, sequence):
        with self.transaction():
            self.connection.execute("UPDATE scheduler_events SET delivered=1 WHERE sequence=?", (sequence,))

    def operational_report(self, batch_id, *, now=None):
        """Durable rollout report; counters survive scheduler restarts."""
        now = now or utcnow()
        with self._lock:
            run = self.get_batch(batch_id)
            records = tuple(self.progress(batch_id).values())
            events = tuple(self.connection.execute(
                "SELECT e.event,e.payload FROM scheduler_events e JOIN scheduler_batch_items b USING(work_id) WHERE b.batch_id=?",
                (batch_id,)))
            waits = []
            tenants = Counter()
            recovered = 0
            for event in events:
                payload = json.loads(event["payload"])
                if event["event"] == "claimed":
                    waits.append(payload["queue_wait_ms"])
                    tenants[payload["scope"]["tenant_id"]] += 1
                elif payload.get("reason") == "lease_expired":
                    recovered += 1
            usage = self.resource_usage()
            return {"batch_id": batch_id, "status": run.status.value, "counts": dict(run.counts),
                    "success_rate": run.counts.get("succeeded", 0) / len(records),
                    "attempts": sum(record.attempt for record in records),
                    "recovered_attempts": recovered, "tenant_dispatches": dict(tenants),
                    "queue_wait_ms": {"count": len(waits), "max": max(waits, default=0),
                                      "mean": sum(waits) / len(waits) if waits else 0},
                    "resource_utilization": {key: usage[key] / capacity for key, capacity in self.limits.capacities.items()},
                    "publication_states": run.publication_states,
                    "cas_conflicts": self.connection.execute("SELECT count(*) FROM scheduler_publications WHERE batch_id=? AND reason='cas_conflict'", (batch_id,)).fetchone()[0]}
