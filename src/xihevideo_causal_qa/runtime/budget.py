"""Hierarchical, monotonic runtime budget accounting.

Budgets are deliberately kept separate from provider/tool implementations.  A
parent account reserves a child allocation before the child starts, so a retry
or a descendant cannot silently increase the amount of work available to a
run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import RLock
from typing import Mapping

from xihevideo_causal_qa.contracts import freeze_value
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


BUDGET_SCHEMA_VERSION = "1.0.0"


def _normalize_budget(
    value: Mapping[str, int | float],
    *,
    field_name: str = "budget",
) -> dict[str, int | float]:
    if not isinstance(value, Mapping):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{field_name} must be a mapping",
            details={"field": field_name},
        )
    normalized: dict[str, int | float] = {}
    for raw_key, amount in value.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                f"{field_name} keys must be non-empty strings",
            )
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                f"{field_name} values must be finite non-negative numbers",
                details={"resource": raw_key, "value": amount},
            )
        normalized[raw_key.strip()] = amount
    return dict(sorted(normalized.items()))


def _subtract(
    left: Mapping[str, int | float],
    right: Mapping[str, int | float],
) -> dict[str, int | float]:
    return {
        key: left[key] - right.get(key, 0)
        for key in sorted(left)
    }


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    """A read-only view of one budget account."""

    limit: Mapping[str, int | float]
    remaining: Mapping[str, int | float]
    consumed: Mapping[str, int | float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "limit", freeze_value(dict(self.limit)))
        object.__setattr__(self, "remaining", freeze_value(dict(self.remaining)))
        object.__setattr__(self, "consumed", freeze_value(dict(self.consumed)))


class BudgetAccount:
    """Thread-safe budget account with monotonic consumption and reservations."""

    def __init__(
        self,
        limit: Mapping[str, int | float],
        *,
        parent: "BudgetAccount | None" = None,
    ) -> None:
        normalized = _normalize_budget(limit)
        self._lock = RLock()
        self._limit = normalized
        self._remaining = dict(normalized)
        self._consumed = {key: 0 for key in normalized}
        self._parent = parent

    @property
    def limit(self) -> Mapping[str, int | float]:
        with self._lock:
            return freeze_value(dict(self._limit))

    @property
    def remaining(self) -> Mapping[str, int | float]:
        with self._lock:
            return freeze_value(dict(self._remaining))

    @property
    def consumed(self) -> Mapping[str, int | float]:
        with self._lock:
            return freeze_value(dict(self._consumed))

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return bool(self._remaining) and all(value == 0 for value in self._remaining.values())

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(
                limit=dict(self._limit),
                remaining=dict(self._remaining),
                consumed=dict(self._consumed),
            )

    def _validate_cost(self, cost: Mapping[str, int | float]) -> dict[str, int | float]:
        normalized = _normalize_budget(cost, field_name="cost")
        unknown = sorted(set(normalized).difference(self._remaining))
        if unknown:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "budget cost contains an unknown resource",
                details={"resources": unknown},
            )
        over = {
            key: amount
            for key, amount in normalized.items()
            if amount > self._remaining[key]
        }
        if over:
            raise ContractError(
                ErrorCode.BUDGET_EXHAUSTED,
                "budget cost exceeds remaining allowance",
                details={"requested": over, "remaining": dict(self._remaining)},
            )
        return normalized

    def consume(self, cost: Mapping[str, int | float]) -> BudgetSnapshot:
        """Consume cost atomically; failed consumption does not partially debit."""

        with self._lock:
            normalized = self._validate_cost(cost)
            for key, amount in normalized.items():
                self._remaining[key] -= amount
                self._consumed[key] += amount
            return self.snapshot()

    def allocate_child(
        self,
        allocation: Mapping[str, int | float],
    ) -> "BudgetAccount":
        """Reserve a child allocation without returning unused capacity implicitly."""

        with self._lock:
            normalized = _normalize_budget(allocation, field_name="child budget")
            unknown = sorted(set(normalized).difference(self._remaining))
            if unknown:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "child budget contains an unknown resource",
                    details={"resources": unknown},
                )
            over = {
                key: amount
                for key, amount in normalized.items()
                if amount > self._remaining[key]
            }
            if over:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "child budget exceeds the parent's remaining allowance",
                    details={"requested": over, "remaining": dict(self._remaining)},
                )
            for key, amount in normalized.items():
                self._remaining[key] -= amount
            return BudgetAccount(normalized, parent=self)

    def retry_allocation(self, allocation: Mapping[str, int | float]) -> "BudgetAccount":
        """Allocate a retry from remaining capacity; never reset the account."""

        return self.allocate_child(allocation)


def make_budget(limit: Mapping[str, int | float]) -> BudgetAccount:
    return BudgetAccount(limit)


def consume_budget(
    remaining: Mapping[str, int | float],
    cost: Mapping[str, int | float],
) -> Mapping[str, int | float]:
    """Pure helper for callers that do not need a long-lived account."""

    account = BudgetAccount(remaining)
    account.consume(cost)
    return account.remaining


__all__ = [
    "BUDGET_SCHEMA_VERSION",
    "BudgetAccount",
    "BudgetSnapshot",
    "consume_budget",
    "make_budget",
]
