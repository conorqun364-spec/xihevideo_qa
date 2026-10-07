from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, validate_revision_scope
from .contracts import aware, require, text


@dataclass(frozen=True, slots=True)
class OrphanCandidate:
    artifact_id: str
    scope: ScopeContext
    generation: str
    canonical: bool = False
    kind: str = "derived"

    def __post_init__(self):
        require(text(self.artifact_id) and isinstance(self.scope, ScopeContext) and text(self.generation), "invalid orphan candidate")


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    eligible: tuple[str, ...]
    deleted: tuple[str, ...]
    skipped: tuple[str, ...]
    dry_run: bool
    failed: dict[str, str]


def reconcile_orphans(candidates, port, *, now: datetime, dry_run=True, approved=False):
    if not dry_run and not approved:
        raise ContractError(ErrorCode.CLEANUP_FAILED,
                             "orphan cleanup requires explicit approval")
    aware(now)
    eligible, skipped, deleted, failed = [], [], [], {}
    for candidate in candidates:
        try:
            active = set(port.active_generations(candidate.scope))
            retention = port.read_retention(candidate.artifact_id, observed_at=now)
            validate_revision_scope(candidate.scope, retention.scope)
            require(retention.artifact_id == candidate.artifact_id and retention.observed_at == now, "stale retention snapshot")
            if candidate.canonical or candidate.kind == "canonical" or candidate.generation in active or retention.protected:
                skipped.append(candidate.artifact_id)
                continue
            eligible.append(candidate.artifact_id)
            if not dry_run:
                if port.delete_if_unreferenced(candidate) is True:
                    deleted.append(candidate.artifact_id)
                else:
                    skipped.append(candidate.artifact_id)
        except Exception as exc:
            failed[candidate.artifact_id] = type(exc).__name__
    return ReconcileReport(tuple(eligible), tuple(deleted), tuple(skipped), dry_run, failed)
