from dataclasses import asdict, dataclass
from typing import Protocol

from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


class RevisionRestorePort(Protocol):
    def restore(self, scope: ScopeContext, *, expected_active: str, previous_active: str) -> str: ...


@dataclass(frozen=True, slots=True)
class RollbackResult:
    operation_id: str
    status: str
    expected_active: str
    previous_active: str
    reason: str


class RollbackController:
    def __init__(self, repository: RolloutRepository, publisher: RevisionRestorePort):
        self.repository = repository
        self.publisher = publisher

    def rollback_active_revision(self, scope: ScopeContext, *, expected_active: str,
                                 previous_active: str, reason: str, operator: str,
                                 operation_id: str) -> RollbackResult:
        values = dict(expected_active=expected_active, previous_active=previous_active,
                      reason=reason, operator=operator, operation_id=operation_id)
        if any(not isinstance(v, str) or not v for v in values.values()) or expected_active == previous_active:
            raise ValueError("rollback requires distinct revisions and an audited operator/reason")
        if self.repository.connection.in_transaction:
            raise ValueError("rollback requires a top-level transaction for durable intent")
        values["scope_digest"] = scope.digest()
        with self.repository.transaction():
            existing = self.repository.read_checkpoint(scope, operation_id + ":intent")
            if existing is not None and existing != values:
                raise ValueError("rollback intent identity conflict")
            completed = self.repository.read_checkpoint(scope, operation_id + ":result")
            if completed:
                return RollbackResult(**completed)
            self.repository.pause(scope, operation_id=operation_id, reason=reason, generation=expected_active)
            if self.repository.pointer_operation_unresolved(scope):
                result = RollbackResult(operation_id, "manual_reconcile", expected_active,
                                        previous_active, "pointer_operation_unresolved")
                self.repository.append_audit(scope, "rollback_blocked", dict(asdict(result), operator=operator))
                return result
            self.repository.checkpoint(scope, operation_id + ":intent", "rollback_intent", values)
        try:
            active = self.publisher.restore(scope, expected_active=expected_active, previous_active=previous_active)
            if active != previous_active:
                raise ValueError("restore did not confirm previous active revision")
            result = RollbackResult(operation_id, "restored", expected_active, previous_active, reason)
        except Exception as exc:
            result = RollbackResult(operation_id, "manual_reconcile", expected_active, previous_active, type(exc).__name__)
        with self.repository.transaction():
            self.repository.checkpoint(scope, operation_id + ":result", "rollback_result", asdict(result))
            self.repository.append_audit(scope, "rollback_" + result.status, asdict(result), event_id=operation_id + ":result-audit")
        return result
