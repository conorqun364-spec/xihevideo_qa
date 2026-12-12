from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.retrieval.contracts import CandidateSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.query.intent_router import asks_first_occurrence


@dataclass(frozen=True, slots=True)
class QualifiedCandidateSet:
    candidates: tuple[CandidateSpan, ...]
    seeds: tuple
    qualified_count: int
    gaps: tuple[str, ...]
    ambiguous_subjects: bool = False


def rank_localization(payload, context, *, floor=.6, ratio=.85):
    snapshot = context.snapshot
    rows = tuple(payload.get('localization_observations', ()))
    seeds = context.localization_seed_authority._seeds
    receipts = context.localization_observation_authority._receipts
    qualified = []
    for row in rows:
        receipt = receipts.get(row.get('receipt_id'))
        if receipt is None or not context.localization_observation_authority.is_issued_receipt(receipt):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'localization source is not root issued')
        if (row['source_observation_id'] != receipt.source_observation_id or
            row['start_ms'] != receipt.span.start_ms or row['end_ms'] != receipt.span.end_ms or
            row['normalized_score'] != receipt.quality_score):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'localization receipt content mismatch')
        seed = next((item for item in seeds.values() if item.localization_receipt_id == receipt.receipt_id), None)
        if seed is not None and seed.qualified and receipt.coverage_complete:
            qualified.append((row, seed))
    best = max((row['normalized_score'] for row, _ in qualified), default=0)
    first = asks_first_occurrence(snapshot)
    threshold = floor if first else max(floor, best * ratio)
    ordered = sorted(((row, seed) for row, seed in qualified if row['normalized_score'] >= threshold),
        key=lambda pair: ((pair[1].span.start_ms, -pair[0]['normalized_score'], pair[1].source_observation_id)
            if first else (-pair[0]['normalized_score'], pair[1].span.start_ms, pair[1].source_observation_id)))
    kept = []
    for row, seed in ordered:
        if any(row['subject'] == other['subject'] and row.get('object_ref') == other.get('object_ref') and
               overlap(seed.span, old.span) >= .8 for other, old in kept):
            continue
        kept.append((row, seed))
    candidates = []
    for rank, (row, seed) in enumerate(kept, 1):
        branch = f'localization:{row["locator_role"]}'
        score = row['normalized_score']
        candidates.append(CandidateSpan(
            candidate_id=seed.source_observation_id, scope=snapshot.scope, span=seed.span,
            base_index_revision=snapshot.base_index_revision, index_generations=snapshot.index_generations,
            branch_contract_digests={branch: sha256_digest(seed)}, query_raw_scores={branch: row['raw_score']},
            query_calibrated_scores={branch: score}, query_ranks={branch: rank}, seed_raw_scores={},
            seed_calibrated_scores={}, seed_ranks={}, branch_best_scores={branch: best},
            branch_dynamic_thresholds={branch: threshold}, eligibility_refs=(seed.localization_receipt_id,),
            query_fusion_score=1/(60+rank), seed_rank_vote=0, retrieval_score=score,
            adaptive_candidate_policy_id=snapshot.adaptive_candidate_policy_id, qualified_count=len(kept),
            truncation_status='complete', coverage_complete=True,
            provenance=(*seed.provenance, f'subject:{row["subject"]}'),
        ))
    return QualifiedCandidateSet(tuple(candidates), tuple(seed for _, seed in kept), len(kept),
        tuple(payload.get('coverage', {}).get('gaps', ())), len({row['subject'] for row, _ in kept}) > 1)


def overlap(a, b):
    return max(0, min(a.end_ms, b.end_ms)-max(a.start_ms, b.start_ms)) / min(a.end_ms-a.start_ms, b.end_ms-b.start_ms)


def merge_candidates(local, expanded):
    # Fold duplicate roots/windows without creating new evidence-family votes.
    kept = list(local)
    for item in expanded:
        if any(item.candidate_id == old.candidate_id or
               (overlap(item.span, old.span) >= .8 and set(item.eligibility_refs) & set(old.eligibility_refs)) for old in kept):
            continue
        kept.append(item)
    return tuple(kept)


def cached_candidates(anchors, context, trace_id):
    from xihevideo_causal_qa.query.causal.contracts import EventOccurrence, OccurrenceFreshness, OccurrenceVerificationStatus
    snapshot = context.snapshot
    result = []
    authorities = context.authority_root._authorities.get('occurrence_verification', {}).values()
    for item in anchors:
        if (not isinstance(item, EventOccurrence) or item.query_snapshot_id != snapshot.query_snapshot_id or
            item.trace_id != trace_id or item.scope != snapshot.scope or item.run_id != snapshot.run_id or
            item.base_index_revision != snapshot.base_index_revision or item.index_generations != snapshot.index_generations or
            item.stale_status is not OccurrenceFreshness.FRESH or item.verification_status is not OccurrenceVerificationStatus.CONFIRMED or
            not any(authority.is_issued_occurrence(item) for authority in authorities)):
            continue
        result.append(CandidateSpan(item.member_observation_ids[0], snapshot.scope, item.span,
            snapshot.base_index_revision, snapshot.index_generations, {'cache': item.digest()},
            {'cache': 1.}, {'cache': 1.}, {'cache': 1}, {}, {}, {}, {'cache': 1.}, {'cache': 1.},
            item.supporting_evidence_ids, 1., 0., 1., snapshot.adaptive_candidate_policy_id, 1, 'complete', True,
            ('query:fresh-cached-anchor',)))
    return QualifiedCandidateSet(tuple(result), (), len(result), ())
