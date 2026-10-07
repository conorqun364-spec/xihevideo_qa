from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Mapping, Sequence

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest

LABELS = frozenset({"tenant_id", "video_id", "revision_id", "policy_version"})
MINIMUM_METRICS = frozenset({"localization_first_rate", "claim_provenance_rate",
                           "before_coverage", "target_coverage", "after_coverage",
                           "milvus_readiness_rate", "verification_pass_rate",
                           "qualified_candidate_rate", "sufficiency_pass_rate"})
OBSERVABLE_METRICS = frozenset({
    *MINIMUM_METRICS, "technical_failure_rate", "unresolved_rate", "pts_error_ms",
    "queue_wait_ms", "lease_wait_ms", "cancel_latency_ms", "cas_conflict_rate",
    "embedding_use", "embedding_skip", "embedding_forced", "embedding_unavailable",
    "probe_expansion", "probe_truncation", "fallback_rate", "sufficiency_pass_rate",
    "sufficiency_limitations_rate", "sufficiency_unresolved_rate", "cross_shard_occurrences",
    "duplicate_collapse_count",
})
RATE_METRICS = frozenset(name for name in OBSERVABLE_METRICS
                         if name.endswith("_rate") or name.endswith("_coverage"))


def _validate_labels(labels):
    if (not isinstance(labels, Mapping) or set(labels) != LABELS
            or any(not isinstance(v, str) or not v.strip() for v in labels.values())):
        raise ValueError("rollout metrics require bounded scope labels; member IDs belong in trace")


def _validate_value(name, value):
    if name not in OBSERVABLE_METRICS:
        raise ValueError("unknown rollout metric")
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError("rollout metric must be finite and nonnegative")
    if name in RATE_METRICS and value > 1:
        raise ValueError("rollout rates and coverage must be in [0,1]")


@dataclass(frozen=True, slots=True)
class MetricSample:
    name: str
    value: float
    labels: Mapping[str, str]
    observed_at: datetime

    def __post_init__(self):
        _validate_value(self.name, self.value)
        _validate_labels(self.labels)
        if not isinstance(self.observed_at, datetime) or self.observed_at.utcoffset() is None:
            raise ValueError("metric timestamp must be timezone aware")
        object.__setattr__(self, "labels", freeze_value(self.labels))


@dataclass(frozen=True, slots=True)
class RolloutMetrics:
    scope: Mapping[str, str]
    window_start: datetime
    window_end: datetime
    values: Mapping[str, float]
    counts: Mapping[str, int]

    def __post_init__(self):
        if (any(not isinstance(t, datetime) or t.utcoffset() is None
                for t in (self.window_start, self.window_end)) or self.window_end <= self.window_start):
            raise ValueError("invalid metric window")
        _validate_labels(self.scope)
        for name, value in self.values.items():
            _validate_value(name, value)
        if set(self.values) != set(self.counts) or any(type(v) is not int or v < 0 for v in self.counts.values()):
            raise ValueError("metric counts must be nonnegative integers matching values")
        for field in ("scope", "values", "counts"):
            object.__setattr__(self, field, freeze_value(getattr(self, field)))

    def digest(self):
        return sha256_digest(self)


def compute_rollout_metrics(samples: Sequence[MetricSample], scope: Mapping[str, str],
                            start: datetime, end: datetime) -> RolloutMetrics:
    grouped: dict[str, list[float]] = {}
    for sample in samples:
        if dict(sample.labels) == dict(scope) and start <= sample.observed_at < end:
            grouped.setdefault(sample.name, []).append(sample.value)
    # Gate inputs use worst-window values so averaging cannot hide a broken boundary.
    values = {name: (min(items) if name in MINIMUM_METRICS else max(items))
              for name, items in grouped.items()}
    return RolloutMetrics(scope, start, end, values, {k: len(v) for k, v in grouped.items()})
