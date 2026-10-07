from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProbeDecision:
    limit: int
    expand: bool
    reason: str


def select_dynamic_candidates(hits, policy):
    from xihevideo_causal_qa.retrieval.contracts import select_eligible_hits
    return select_eligible_hits(tuple(hits), policy)


def expand_probe_if_needed(hits, policy, *, current_limit=None):
    ordered = tuple(sorted(hits, key=lambda h: (-h.calibrated_score, h.rank, h.candidate_id)))
    if not ordered:
        return ProbeDecision(policy.probe_initial, False, 'no_hits')
    selection = select_dynamic_candidates(ordered, policy)
    limit = current_limit or policy.probe_initial
    if len(ordered) >= limit and selection.dynamic_threshold is not None and ordered[-1].calibrated_score >= selection.dynamic_threshold:
        next_limit = min(policy.probe_max, max(policy.probe_initial, limit * policy.probe_growth_factor))
        return ProbeDecision(next_limit, next_limit > limit, 'qualified_range_incomplete' if limit >= policy.probe_max else 'expand')
    return ProbeDecision(min(policy.probe_max, max(policy.probe_initial, len(ordered))), False, 'threshold_satisfied')
