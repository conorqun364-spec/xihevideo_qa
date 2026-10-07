from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.rollout.metrics import OBSERVABLE_METRICS, RATE_METRICS, RolloutMetrics


def _thresholds():
    return {
        "localization_first_rate": ("minimum", 1.0),
        "claim_provenance_rate": ("minimum", 1.0),
        "before_coverage": ("minimum", 1.0), "target_coverage": ("minimum", 1.0),
        "after_coverage": ("minimum", 1.0), "milvus_readiness_rate": ("minimum", 1.0),
        "technical_failure_rate": ("maximum", 0.01), "unresolved_rate": ("maximum", 0.25),
        "pts_error_ms": ("maximum", 40.0), "queue_wait_ms": ("maximum", 30_000.0),
        "lease_wait_ms": ("maximum", 30_000.0), "cancel_latency_ms": ("maximum", 5_000.0),
        "cas_conflict_rate": ("maximum", 0.01),
    }


@dataclass(frozen=True, slots=True)
class GatePolicy:
    version: str = "release-gates-v1"
    thresholds: Mapping[str, tuple[str, float]] = field(default_factory=_thresholds)
    minimum_samples: int = 1
    max_age_seconds: float = 300
    allowed_failure_increase: float = 0

    def __post_init__(self):
        if (not isinstance(self.version, str) or not self.version.strip()
                or type(self.minimum_samples) is not int or self.minimum_samples < 1):
            raise ValueError("invalid gate policy")
        for value in (self.max_age_seconds, self.allowed_failure_increase):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid gate policy")
        if self.max_age_seconds == 0 or self.allowed_failure_increase > 1:
            raise ValueError("invalid gate policy")
        if not set(_thresholds()).issubset(self.thresholds):
            raise ValueError("required release gates cannot be removed")
        for name, (direction, limit) in self.thresholds.items():
            if (name not in OBSERVABLE_METRICS or direction not in {"minimum", "maximum"}
                    or type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0
                    or (name in RATE_METRICS and limit > 1)):
                raise ValueError("invalid release threshold")
        for name, (direction, limit) in _thresholds().items():
            chosen_direction, chosen_limit = self.thresholds[name]
            if (direction != chosen_direction or
                    (chosen_limit < limit if direction == "minimum" else chosen_limit > limit)):
                raise ValueError("required release gates cannot be relaxed")
        object.__setattr__(self, "thresholds", freeze_value(self.thresholds))


@dataclass(frozen=True, slots=True)
class GateReport:
    action: str
    reasons: tuple[str, ...]
    metrics_digest: str
    policy_digest: str

    def digest(self):
        return sha256_digest(self)


def check_release_gates(metrics: RolloutMetrics, baseline: RolloutMetrics | None = None,
                        *, policy: GatePolicy = GatePolicy(), now: datetime | None = None) -> GateReport:
    now = now or datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("gate timestamp must be timezone aware")
    missing = [f"missing_metric:{name}" for name in sorted(OBSERVABLE_METRICS)
                if name not in metrics.values or metrics.counts.get(name, 0) < policy.minimum_samples]
    if (now - metrics.window_end).total_seconds() > policy.max_age_seconds or now < metrics.window_end:
        missing.append("metrics_window_stale")
    failures = [f"gate_failed:{name}" for name, (direction, limit) in policy.thresholds.items()
                if name in metrics.values and
                ((metrics.values[name] < limit) if direction == "minimum" else (metrics.values[name] > limit))]
    if baseline is not None:
        if dict(baseline.scope) != dict(metrics.scope):
            missing.append("baseline_scope_mismatch")
        elif ("technical_failure_rate" not in baseline.values
              or baseline.counts.get("technical_failure_rate", 0) < policy.minimum_samples):
            missing.append("baseline_metric_missing")
        elif metrics.values.get("technical_failure_rate", 0) > baseline.values["technical_failure_rate"] + policy.allowed_failure_increase:
            failures.append("technical_failure_regression")
    action = "rollback" if failures else "pause" if missing else "pass"
    return GateReport(action, tuple(failures + missing), metrics.digest(), sha256_digest(policy))
