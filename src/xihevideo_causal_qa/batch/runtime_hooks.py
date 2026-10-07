from __future__ import annotations

from datetime import datetime
import json

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerEntry, LedgerSubjectKind
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from .contracts import require


class RuntimeLedgerHook:
    """Replayable outbox projection through the existing ledger API.

    A trace sink receives the same scoped payload and lease IDs. It must dedupe
    on event sequence if it requires idempotent delivery.
    """

    def __init__(self, runtime_repository, *, trace_sink=None):
        self.repository = runtime_repository
        self.trace_sink = trace_sink

    def __call__(self, event):
        payload = json.loads(event["payload"])
        run_id = payload.get("runtime_run_id")
        if run_id:
            require(self.repository.get_run(run_id).scope_digest == ScopeContext(**payload["scope"]).digest(),
                    "scheduler ledger scope does not match AgentRun")
            for lease in payload["leases"]:
                if event["event"] == "claimed":
                    statuses = (ExecutionStatus.PENDING, ExecutionStatus.RUNNING)
                else:
                    terminal = ExecutionStatus(payload["status"])
                    if terminal is ExecutionStatus.PARTIAL:
                        terminal = ExecutionStatus.FAILED_TERMINAL
                    statuses = (terminal,)
                for status in statuses:
                    entry_id = "scheduler-ledger-" + sha256_digest((lease["lease_id"], status.value)).split(":")[1]
                    existing = self.repository.list_ledger(run_id=run_id, lease_id=lease["lease_id"])
                    if any(row.entry_id == entry_id for row in existing):
                        continue
                    entry = LedgerEntry.create(
                        entry_id=entry_id, run_id=run_id, subject_kind=LedgerSubjectKind.RESOURCE,
                        subject_id=lease["lease_id"], resource_id=lease["lease_id"], resource_class=lease["resource"],
                        lease_id=lease["lease_id"], event_type="scheduler.resource." + status.value, status=status,
                        input_digest=payload["input_digest"], idempotency_key=payload["idempotency_key"],
                        output_digest=payload.get("output_digest") if status is ExecutionStatus.SUCCEEDED else None,
                        reason_code=payload.get("reason") if status not in (ExecutionStatus.PENDING, ExecutionStatus.RUNNING, ExecutionStatus.SUCCEEDED) else None,
                        retry_count=event["attempt"] - 1, created_at=datetime.fromisoformat(payload["at"]),
                        metadata={key: payload[key] for key in ("scope", "batch_id", "stage", "shard_id", "owner", "fence")})
                    try:
                        self.repository.append_ledger(entry)
                    except ContractError:
                        if not any(row.entry_id == entry_id for row in self.repository.list_ledger(run_id=run_id, lease_id=lease["lease_id"])):
                            raise
        if self.trace_sink:
            self.trace_sink(event)
