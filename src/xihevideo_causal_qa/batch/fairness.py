from __future__ import annotations

from typing import Iterable

from xihevideo_causal_qa.contracts import canonical_json
from .contracts import WorkItem


def choose_next(queue_state: Iterable[WorkItem], capacities, *, served=None, created_at=None, now=None):
    """Weighted tenant service, bounded priority aging, and video round robin.

    Callers supply only quota/resource-eligible work and persist service counts
    in the same transaction as the claim.
    """
    candidates = tuple(queue_state)
    if not candidates:
        return None
    served = dict(served or {})
    created_at = created_at or {}
    weights = capacities.tenant_weights
    now_ts = now.timestamp()

    def score(item):
        weight = max(1, int(weights.get(item.tenant_id, 1)))
        deficit = served.get(item.tenant_id, 0.0) / weight
        created = created_at.get(item.work_id, now_ts)
        old = now_ts - created >= capacities.starvation_seconds
        video = canonical_json((item.tenant_id, item.scope.organization_id, item.video_id))
        return (deficit, 0 if old else 1, created if old else -item.priority,
                served.get(video, 0), item.deadline.timestamp(), item.work_id)

    return min(candidates, key=score)
