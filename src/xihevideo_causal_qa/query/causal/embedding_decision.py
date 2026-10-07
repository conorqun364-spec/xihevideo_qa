from xihevideo_causal_qa.retrieval.contracts import EmbeddingDecision, RequestedEmbeddingPolicy, EffectiveEmbeddingPolicy
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


def decide_embedding(snapshot, candidates, model_proposal=None, *, enabled=True, available=True, forced=False):
    proposal = model_proposal or 'use_embedding'
    try:
        requested = RequestedEmbeddingPolicy(proposal)
    except (ValueError, TypeError) as exc:
        raise ContractError(ErrorCode.INVALID_PHASE_TRANSITION, 'unknown structured embedding policy') from exc
    if not enabled or not available or not candidates.seeds:
        effective, reason = EffectiveEmbeddingPolicy.UNAVAILABLE, 'no_qualified_seed_or_embedding_disabled'
    elif forced:
        effective, reason = EffectiveEmbeddingPolicy.EMBEDDING_REQUIRED, 'server_policy_requires_expansion'
    elif requested is RequestedEmbeddingPolicy.SKIP_EMBEDDING:
        effective, reason = EffectiveEmbeddingPolicy.SKIP_EMBEDDING, 'model_proposed_skip'
    else:
        effective, reason = EffectiveEmbeddingPolicy.USE_EMBEDDING, 'qualified_localization_seed'
    return EmbeddingDecision(requested, effective, reason, snapshot.query_snapshot_id,
        snapshot.original_user_query_digest, snapshot.scope, snapshot.search_span, snapshot.base_index_revision,
        snapshot.index_generations, (), tuple(seed.retrieval_seed_id for seed in candidates.seeds),
        snapshot.adaptive_candidate_policy_id, ('query:embedding-policy:v1',))
