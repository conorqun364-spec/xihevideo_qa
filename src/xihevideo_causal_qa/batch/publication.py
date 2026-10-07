"""Required-stage gate and recoverable dispatch to a publication authority."""
from __future__ import annotations

import json
from typing import Protocol

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.services.revision_service import PublishResult, RevisionReadiness, RevisionStageStatus
from .contracts import PublicationRequest, require


class PublicationPort(Protocol):
    def publish_revision_cas(self, request: PublicationRequest, readiness: RevisionReadiness,
                             *, idempotency_key: str) -> PublishResult: ...

    def resolve_publication(self, request: PublicationRequest, *, idempotency_key: str) -> PublishResult | None: ...


class RevisionPublicationPort:
    """Media-only adapter; generation publication needs the index authority port."""

    def __init__(self, service):
        self.service = service

    def publish_revision_cas(self, request, readiness, *, idempotency_key):
        require(request.generation is None, "index generation requires its publication authority", ErrorCode.INDEX_NOT_READY)
        require(readiness.revision_id == request.scope.revision_id and readiness.publishable,
                "required stages not ready", ErrorCode.REVISION_NOT_READY)
        self.service.get_revision(request.scope)
        return self.service.publish_if_ready(request.scope.revision_id, request.expected_active)

    def resolve_publication(self, request, *, idempotency_key):
        # The service has no public publication-receipt lookup. Do not infer one.
        return None


def _request(row):
    values = json.loads(row["payload"])
    values["scope"] = ScopeContext(**values["scope"])
    return PublicationRequest(**values)


def _key(batch_id, request):
    return sha256_digest({"batch": batch_id, "publication": request})


def _record_outcome(repository, batch_id, request, outcome, *, reason=None):
    if outcome is not None:
        require(isinstance(outcome, PublishResult), "publication port must return existing PublishResult")
        require(not outcome.published or outcome.active_revision_id == request.scope.revision_id,
                "publication receipt names wrong revision", ErrorCode.REVISION_MISMATCH)
    with repository.transaction():
        status = "manual_reconcile" if outcome is None else "published" if outcome.published else "failed"
        repository.connection.execute(
            "UPDATE scheduler_publications SET status=?,reason=? WHERE batch_id=? AND scope_digest=?",
            (status, reason or (outcome.error_code.value if outcome and outcome.error_code else None),
             batch_id, request.scope.digest()))


def publish_ready(repository, batch_id, port, *, telemetry=None):
    outcomes = []
    with repository._lock:
        rows = tuple(repository.connection.execute(
            "SELECT * FROM scheduler_publications WHERE batch_id=? AND status IN ('staging','blocked') ORDER BY scope_digest",
            (batch_id,)))
    for row in rows:
        request = _request(row)
        with repository.transaction():
            batch = repository.connection.execute("SELECT cancel_reason FROM scheduler_batches WHERE batch_id=?", (batch_id,)).fetchone()
            if batch[0]:
                continue
            records = [repository.get_work(work_id) for work_id in request.required_work_ids]
            if any(record.status is not ExecutionStatus.SUCCEEDED for record in records):
                continue
            require({record.item.stage for record in records} == set(request.required_stages), "required stage mismatch")
            require(all(record.item.scope == request.scope and record.item.generation == request.generation
                        for record in records), "publication scope/generation mismatch", ErrorCode.REVISION_MISMATCH)
            if port is None:
                repository.connection.execute("UPDATE scheduler_publications SET status='blocked',reason='publication_port_unavailable' "
                                              "WHERE batch_id=? AND scope_digest=?", (batch_id, row["scope_digest"]))
                continue
            changed = repository.connection.execute(
                "UPDATE scheduler_publications SET status='publishing' WHERE batch_id=? AND scope_digest=? AND status IN ('staging','blocked')",
                (batch_id, row["scope_digest"])).rowcount
        if not changed:
            continue
        readiness = RevisionReadiness(request.scope.revision_id,
                                      {stage: RevisionStageStatus.READY for stage in request.required_stages})
        try:
            outcome = port.publish_revision_cas(request, readiness, idempotency_key=_key(batch_id, request))
            _record_outcome(repository, batch_id, request, outcome)
        except Exception as exc:
            _record_outcome(repository, batch_id, request, None, reason=type(exc).__name__)
            continue
        outcomes.append(outcome)
        if telemetry:
            telemetry.increment("scheduler.cas_published" if outcome.published else "scheduler.cas_conflict")
    return tuple(outcomes)


def reconcile_publications(repository, batch_id, port):
    """Resolve durable receipts after process death; never republish on uncertainty."""
    with repository._lock:
        rows = tuple(repository.connection.execute(
            "SELECT * FROM scheduler_publications WHERE batch_id=? AND status IN ('publishing','manual_reconcile')", (batch_id,)))
    for row in rows:
        request = _request(row)
        try:
            outcome = port.resolve_publication(request, idempotency_key=_key(batch_id, request))
        except Exception:
            outcome = None
        _record_outcome(repository, batch_id, request, outcome, reason=None if outcome else "publication_outcome_unknown")
    return repository.get_batch(batch_id)
