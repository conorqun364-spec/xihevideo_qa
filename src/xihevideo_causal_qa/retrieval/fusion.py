"""Candidate-only temporal clustering and family-aware reciprocal-rank fusion."""
from __future__ import annotations

from dataclasses import dataclass
import math

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.retrieval.contracts import CandidateSpan
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


@dataclass(frozen=True, slots=True)
class FusionProfile:
    profile_id: str = 'family-rrf-v1'
    reciprocal_rank_constant: int = 60
    max_gap_ms: int = 0
    channel_weights: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not self.profile_id or self.reciprocal_rank_constant < 1 or self.max_gap_ms < 0:
            raise ValueError('invalid fusion profile')
        weights = tuple(tuple(pair) for pair in self.channel_weights)
        if len(dict(weights)) != len(weights) or any(not name or not math.isfinite(weight) or weight <= 0 for name,weight in weights):
            raise ValueError('invalid channel fusion weights')
        object.__setattr__(self,'channel_weights',weights)


def cluster_and_fuse_occurrences(snapshot, hits, traces, policy, profile=FusionProfile()):
    # Complete-link time overlap prevents a long chain of weak overlaps merging distinct events.
    clusters = []
    for hit in sorted(hits, key=lambda h: (h.span.start_ms, h.span.end_ms, h.branch_id, h.rank)):
        cluster = next((items for items in clusters if all(
            hit.span.start_ms < other.span.end_ms + profile.max_gap_ms and
            other.span.start_ms < hit.span.end_ms + profile.max_gap_ms for other in items)), None)
        if cluster is None:
            clusters.append([hit])
        else:
            cluster.append(hit)
    incomplete = any(t.qualified_range_incomplete or t.qualified_but_not_scheduled for t in traces)
    best = {t.branch_id: t.best_score for t in traces if t.best_score is not None}
    thresholds = {t.branch_id: t.dynamic_threshold for t in traces if t.dynamic_threshold is not None}
    candidates = []
    weights = dict(profile.channel_weights)
    for cluster in clusters:
        branch_best = {}
        family_votes = {}
        for hit in cluster:
            prior = branch_best.get(hit.branch_id)
            if prior is None or (hit.rank, hit.candidate_id) < (prior.rank, prior.candidate_id):
                branch_best[hit.branch_id] = hit
            family = next((r for r in hit.provenance if r.startswith('root_family:')), hit.candidate_id)
            if hit.branch_id.startswith('query:'):
                family_votes[family] = max(family_votes.get(family, 0), weights.get(hit.channel,1.0) / (profile.reciprocal_rank_constant + hit.rank))
        query_hits = [h for h in branch_best.values() if h.branch_id.startswith('query:')]
        seed_hits = [h for h in branch_best.values() if h.branch_id.startswith('seed:')]
        query_score = sum(family_votes.values())
        seed_vote = min(policy.seed_total_weight_cap,
            max((weights.get(h.channel,1.0) / (profile.reciprocal_rank_constant + h.rank) for h in seed_hits), default=0))
        span = GlobalTimeSpan(min(h.span.start_ms for h in cluster), max(h.span.end_ms for h in cluster))
        candidates.append(CandidateSpan(
            candidate_id='candidate-' + sha256_digest((snapshot.scope, span)).split(':')[1][:24],
            scope=snapshot.scope, span=span, base_index_revision=snapshot.base_index_revision,
            index_generations=snapshot.index_generations,
            branch_contract_digests={h.branch_id: sha256_digest(tuple(getattr(h, k) for k in (
                'channel','model_id','model_version','dimension','normalization','metric','similarity_contract_id','index_generation','base_index_revision'))) for h in branch_best.values()},
            query_raw_scores={h.branch_id:h.raw_score for h in query_hits},
            query_calibrated_scores={h.branch_id:h.calibrated_score for h in query_hits},
            query_ranks={h.branch_id:h.rank for h in query_hits},
            seed_raw_scores={h.branch_id:h.raw_score for h in seed_hits},
            seed_calibrated_scores={h.branch_id:h.calibrated_score for h in seed_hits},
            seed_ranks={h.branch_id:h.rank for h in seed_hits}, branch_best_scores=best,
            branch_dynamic_thresholds=thresholds, eligibility_refs=tuple(sorted(branch_best)),
            query_fusion_score=query_score, seed_rank_vote=seed_vote, retrieval_score=query_score+seed_vote,
            adaptive_candidate_policy_id=policy.policy_id, qualified_count=len(cluster),
            truncation_status='qualified_range_incomplete' if incomplete else 'complete',
            # ANN eligibility is never an exhaustive event-absence coverage claim.
            coverage_complete=False, provenance=tuple(sorted({f'fusion:{profile.profile_id}', *(r for h in cluster for r in h.provenance)})),
        ))
    ordered = tuple(sorted(candidates, key=lambda c: (-c.retrieval_score, c.span.start_ms, c.candidate_id)))
    selected = ordered[:policy.verification_candidate_cap]
    omitted = ordered[policy.verification_candidate_cap:]
    if omitted:
        from dataclasses import replace
        selected = tuple(replace(c, truncation_status='qualified_range_incomplete') for c in selected)
    return selected, tuple(c.candidate_id for c in omitted)
