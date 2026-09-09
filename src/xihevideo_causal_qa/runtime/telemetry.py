"""Small, dependency-free runtime telemetry snapshots.

The runtime deliberately keeps telemetry separate from the append-only ledger.
Ledger rows are the audit record; this module only aggregates counters and
latencies for operational reporting.  A snapshot is JSON-shaped and can be
persisted by a caller without making telemetry an additional authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Immutable counters and timing aggregates for one runtime observation."""

    captured_at: datetime
    counters: Mapping[str, int]
    timings_ms: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    gauges: Mapping[str, int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.captured_at.tzinfo is None:
            raise ValueError("telemetry captured_at must be timezone-aware")
        if any(
            not isinstance(key, str) or not key.strip()
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for key, value in self.counters.items()
        ):
            raise ValueError("telemetry counters must be non-negative integers")
        object.__setattr__(self, "counters", freeze_value(dict(self.counters)))
        object.__setattr__(self, "timings_ms", freeze_value(dict(self.timings_ms)))
        object.__setattr__(self, "gauges", freeze_value(dict(self.gauges)))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "captured_at": self.captured_at,
            "counters": dict(self.counters),
            "timings_ms": {
                str(name): dict(values)
                for name, values in self.timings_ms.items()
            },
            "gauges": dict(self.gauges),
        }

    def digest(self) -> str:
        return sha256_digest(self.to_mapping())


# A descriptive alias keeps callers independent of the concrete class name.
RuntimeMetricSnapshot = TelemetrySnapshot


class RuntimeTelemetry:
    """Thread-safe in-memory aggregation for runtime metrics.

    The object has no persistence side effects.  A service may periodically
    export :meth:`snapshot` and attach the resulting digest to its own audit
    report.
    """

    def __init__(self, *, clock: callable = _utc_now) -> None:
        self._clock = clock
        self._lock = RLock()
        self._counters: dict[str, int] = {}
        self._timings: dict[str, list[float]] = {}
        self._gauges: dict[str, int | float] = {}

    def increment(self, name: str, amount: int = 1) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("telemetry metric name must be non-empty")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("telemetry counter increments must be non-negative integers")
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def record(self, name: str, amount: int = 1) -> None:
        self.increment(name, amount)

    def observe_ms(self, name: str, duration_ms: float) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("telemetry timing name must be non-empty")
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)):
            raise ValueError("telemetry duration must be numeric")
        if duration_ms < 0:
            raise ValueError("telemetry duration cannot be negative")
        with self._lock:
            self._timings.setdefault(name, []).append(float(duration_ms))

    def set_gauge(self, name: str, value: int | float) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("telemetry gauge name must be non-empty")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("telemetry gauge must be numeric")
        with self._lock:
            self._gauges[name] = value

    def snapshot(self, *, captured_at: datetime | None = None) -> TelemetrySnapshot:
        timestamp = self._clock() if captured_at is None else captured_at
        with self._lock:
            timings: dict[str, dict[str, float]] = {}
            for name, values in self._timings.items():
                if not values:
                    continue
                timings[name] = {
                    "count": float(len(values)),
                    "total_ms": float(sum(values)),
                    "min_ms": float(min(values)),
                    "max_ms": float(max(values)),
                    "avg_ms": float(sum(values) / len(values)),
                }
            return TelemetrySnapshot(
                captured_at=timestamp,
                counters=dict(self._counters),
                timings_ms=timings,
                gauges=dict(self._gauges),
            )

    def metric_snapshot(self, *, captured_at: datetime | None = None) -> TelemetrySnapshot:
        return self.snapshot(captured_at=captured_at)


__all__ = [
    "RuntimeMetricSnapshot",
    "RuntimeTelemetry",
    "TelemetrySnapshot",
]
