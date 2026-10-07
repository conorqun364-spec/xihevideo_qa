from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import re

from xihevideo_causal_qa.contracts import sha256_digest

REQUIRED_CHECKS = (
    "phase0_4_tests", "occurrence_matrix_18", "react_trace", "migration_upgrade",
    "postgres_metadata", "milvus_live", "object_storage", "scoped_ann",
    "manifest_cas", "query_seed", "failure_closed", "scheduler_recovery",
    "shadow_isolation", "canary_drill", "rollback_drill", "claim_provenance",
)
REQUIRED_ROLES = ("architecture", "operations", "data", "security")
LIVE_CHECKS = frozenset({"postgres_metadata", "milvus_live", "object_storage",
                         "canary_drill", "rollback_drill"})


@dataclass(frozen=True, slots=True)
class ReleaseEvidence:
    check: str
    passed: bool
    artifact_ref: str
    artifact_digest: str
    commit_sha: str
    environment: str
    observed_at: datetime

    def __post_init__(self):
        if (type(self.passed) is not bool or not self.artifact_ref or not self.commit_sha
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.artifact_digest)
                or self.observed_at.tzinfo is None):
            raise ValueError("release evidence requires a versioned artifact and aware timestamp")


@dataclass(frozen=True, slots=True)
class Signoff:
    role: str
    operator: str
    candidate_digest: str
    signed_at: datetime

    def __post_init__(self):
        if self.role not in REQUIRED_ROLES or not self.operator or self.signed_at.tzinfo is None:
            raise ValueError("invalid release signoff")


@dataclass(frozen=True, slots=True)
class ReleaseCandidate:
    release_id: str
    commit_sha: str
    environment: str
    evidence: tuple[ReleaseEvidence, ...]
    signoffs: tuple[Signoff, ...]
    target_scope_digest: str = ""
    target_generation: str = ""

    def __post_init__(self):
        if not self.release_id or not self.commit_sha or not self.environment:
            raise ValueError("release identity required")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "signoffs", tuple(self.signoffs))

    def content_digest(self):
        return sha256_digest((self.release_id, self.commit_sha, self.environment,
                              self.target_scope_digest, self.target_generation,
                              tuple(sorted(self.evidence, key=lambda e: e.check))))


@dataclass(frozen=True, slots=True)
class ReleaseDecision:
    publishable: bool
    reasons: tuple[str, ...]
    candidate_digest: str


def validate_release_candidate(candidate: ReleaseCandidate, *, now=None, max_age=timedelta(days=7),
                               artifact_verifier=None) -> ReleaseDecision:
    now = now or datetime.now(timezone.utc)
    reasons = []
    if (not isinstance(candidate.target_scope_digest, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", candidate.target_scope_digest)
            or not isinstance(candidate.target_generation, str) or not candidate.target_generation.strip()):
        reasons.append("target_identity_required")
    if not callable(artifact_verifier):
        reasons.append("artifact_verifier_required")
    checks = {e.check: e for e in candidate.evidence}
    if len(checks) != len(candidate.evidence):
        reasons.append("duplicate_evidence")
    for name in REQUIRED_CHECKS:
        evidence = checks.get(name)
        if evidence is None:
            reasons.append("missing_check:" + name)
            continue
        if not evidence.passed:
            reasons.append("failed_check:" + name)
        if evidence.commit_sha != candidate.commit_sha:
            reasons.append("evidence_commit_mismatch:" + name)
        if evidence.observed_at > now or now - evidence.observed_at > max_age:
            reasons.append("stale_evidence:" + name)
        if name in LIVE_CHECKS and (evidence.environment != candidate.environment or evidence.environment == "local"):
            reasons.append("live_evidence_required:" + name)
        if callable(artifact_verifier):
            try:
                verified = artifact_verifier(evidence.artifact_ref, evidence.artifact_digest) is True
            except Exception:
                verified = False
            if not verified:
                reasons.append("artifact_verification_failed:" + name)
    digest = candidate.content_digest()
    roles = {s.role: s for s in candidate.signoffs}
    if len(roles) != len(candidate.signoffs):
        reasons.append("duplicate_signoff")
    for role in REQUIRED_ROLES:
        signoff = roles.get(role)
        if signoff is None or signoff.candidate_digest != digest or signoff.signed_at > now:
            reasons.append("missing_or_invalid_signoff:" + role)
    return ReleaseDecision(not reasons, tuple(reasons), digest)
