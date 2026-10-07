from dataclasses import dataclass
from datetime import timedelta
import math

from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from .contracts import require, text


class WorkFailure(Exception):
    def __init__(self, reason, *, retryable=False, retry_after=0, uncertain=False):
        require(text(reason), "failure requires reason")
        require(math.isfinite(retry_after) and retry_after >= 0, "invalid retry delay")
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.retry_after = retry_after
        self.uncertain = uncertain


@dataclass(frozen=True, slots=True)
class RetryDecision:
    status: ExecutionStatus
    reason: str
    available_at: object


def retry_work(claim, failure, *, now):
    item = claim.item
    due = now + timedelta(seconds=max(failure.retry_after, min(60, 2 ** (claim.attempt - 1))))
    if now >= item.deadline:
        return RetryDecision(ExecutionStatus.DEADLINE_EXCEEDED, "deadline_exceeded", now)
    if failure.uncertain and not item.retry_safe:
        return RetryDecision(ExecutionStatus.ORPHANED, "manual_reconcile", now)
    if failure.retryable and item.retry_safe and claim.attempt < item.max_attempts:
        if due >= item.deadline:
            return RetryDecision(ExecutionStatus.DEADLINE_EXCEEDED, "deadline_exceeded", now)
        return RetryDecision(ExecutionStatus.FAILED_RETRYABLE, failure.reason, due)
    return RetryDecision(ExecutionStatus.FAILED_TERMINAL, failure.reason, now)
