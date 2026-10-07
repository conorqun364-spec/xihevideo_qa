from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class QueueDecisionKind(str, Enum):
    ADMIT = "admit"
    DEFER = "defer"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class QueueDecision:
    kind: QueueDecisionKind
    reason: str
    retry_after_seconds: float = 0


def apply_backpressure(metrics: Mapping[str, float], limits: Mapping[str, float]) -> QueueDecision:
    if metrics.get("queue_depth", 0) >= limits.get("queue_capacity", float("inf")):
        return QueueDecision(QueueDecisionKind.REJECT, "queue_full")
    if metrics.get("disk_watermark", 0) >= limits.get("disk_high_watermark", float("inf")):
        return QueueDecision(QueueDecisionKind.DEFER, "disk_high_watermark", 5)
    if metrics.get("provider_inflight", 0) >= limits.get("provider_capacity", float("inf")):
        return QueueDecision(QueueDecisionKind.DEFER, "provider_rate_limit", 1)
    if metrics.get("gpu_available", 1) <= 0:
        return QueueDecision(QueueDecisionKind.DEFER, "gpu_unavailable", 1)
    if metrics.get("low_priority", 0) and metrics.get("queue_depth", 0) >= limits.get("low_priority_watermark", float("inf")):
        return QueueDecision(QueueDecisionKind.DEFER, "low_priority_paused", 5)
    return QueueDecision(QueueDecisionKind.ADMIT, "capacity_available")
