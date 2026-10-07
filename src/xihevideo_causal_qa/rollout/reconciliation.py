from dataclasses import dataclass
import math
from typing import Protocol

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, GlobalTimeSpan


@dataclass(frozen=True, slots=True)
class RevisionSummary:
    scope: ScopeContext
    duration_ms: int
    pts_ms: tuple[int, ...]
    coverage_ranges: tuple[GlobalTimeSpan, ...]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    frame_count: int
    occurrence_count: int
    evidence_ids: tuple[str, ...]
    maximum_pts_error_ms: float
    status: str

    def __post_init__(self):
        if (not isinstance(self.scope, ScopeContext) or type(self.duration_ms) is not int
                or self.duration_ms <= 0):
            raise ValueError("revision summary requires scope and duration")
        if any(type(value) is not int or value < 0 for value in (self.frame_count, self.occurrence_count)):
            raise ValueError("revision counts must be nonnegative integers")
        _validate_pts_tolerance(self.maximum_pts_error_ms)
        for name in ("pts_ms", "coverage_ranges", "gap_ranges", "evidence_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if any(type(p) is not int for p in self.pts_ms):
            raise ValueError("PTS must be integer milliseconds")
        if any(not isinstance(e, str) or not e.strip() for e in self.evidence_ids):
            raise ValueError("evidence lineage must contain nonempty identities")
        if any(not isinstance(span, GlobalTimeSpan) for span in (*self.coverage_ranges, *self.gap_ranges)):
            raise ValueError("coverage must use original global PTS spans")


def _validate_pts_tolerance(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("PTS error and tolerance must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    integrity_passed: bool
    blocking_reasons: tuple[str, ...]
    algorithm_differences: tuple[str, ...]
    old_digest: str
    new_digest: str


def compare_revisions(old: RevisionSummary, new: RevisionSummary, *, maximum_pts_error_ms=40) -> ReconciliationReport:
    _validate_pts_tolerance(maximum_pts_error_ms)
    reasons, differences = [], []
    for name in ("tenant_id", "organization_id", "video_id", "source_checksum"):
        if getattr(old.scope, name) != getattr(new.scope, name):
            reasons.append("source_mismatch:" + name)
    if new.status != "ready":
        reasons.append("technical_failure")
    if not new.pts_ms or any(a > b for a, b in zip(new.pts_ms, new.pts_ms[1:])) or any(
        p < 0 or p >= new.duration_ms for p in new.pts_ms
    ):
        reasons.append("timeline_nonmonotonic")
    end = 0
    for span in sorted(new.coverage_ranges, key=lambda s: s.start_ms):
        if span.start_ms > end:
            break
        end = max(end, span.end_ms)
    if new.gap_ranges or end != new.duration_ms:
        reasons.append("coverage_gap")
    if not new.evidence_ids:
        reasons.append("evidence_lineage_missing")
    if new.maximum_pts_error_ms > maximum_pts_error_ms:
        reasons.append("pts_error_exceeded")
    if old.duration_ms != new.duration_ms:
        reasons.append("duration_mismatch")
    if old.scope.timeline_version != new.scope.timeline_version:
        differences.append("timeline_version_changed")
    for name in ("frame_count", "occurrence_count"):
        if getattr(old, name) != getattr(new, name):
            differences.append(name + "_changed")
    return ReconciliationReport(not reasons, tuple(reasons), tuple(differences), sha256_digest(old), sha256_digest(new))


class ProtectedCleanupPort(Protocol):
    def candidates(self, scope: ScopeContext) -> tuple[str, ...]: ...
    def delete_if_unreferenced(self, scope: ScopeContext, artifact_id: str) -> bool:
        """Atomically check active/history/lease references and delete only derived data."""
        ...


@dataclass(frozen=True, slots=True)
class RepairReport:
    candidates: tuple[str, ...]
    deleted: tuple[str, ...]
    protected: tuple[str, ...]
    failed: tuple[str, ...]
    dry_run: bool


def repair_orphan_artifacts(scope, port: ProtectedCleanupPort, *, dry_run=True):
    if not isinstance(scope, ScopeContext) or type(dry_run) is not bool:
        raise ValueError("cleanup requires scope and explicit boolean mode")
    candidates = tuple(dict.fromkeys(port.candidates(scope)))
    deleted, protected, failed = [], [], []
    if not dry_run:
        for item in candidates:
            try:
                (deleted if port.delete_if_unreferenced(scope, item) else protected).append(item)
            except Exception:
                failed.append(item)
    return RepairReport(candidates, tuple(deleted), tuple(protected), tuple(failed), dry_run)
