from __future__ import annotations

from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.retrieval.contracts import EffectiveEmbeddingPolicy
from xihevideo_causal_qa.runtime.errors import ErrorCode


HAPPY_PATH = {
    "scope_kind": "fresh",
    "phase": CausalPhase.ANCHOR_LOCALIZE,
    "expected_error": None,
}

STALE_REVISION = {
    "scope_kind": "stale",
    "phase": CausalPhase.ANCHOR_LOCALIZE,
    "expected_error": ErrorCode.REVISION_MISMATCH,
}

MILVUS_PROJECTION_PENDING = {
    "index_status": "projection_pending",
    "effective_policy": EffectiveEmbeddingPolicy.UNAVAILABLE,
    "expected_error": ErrorCode.INDEX_NOT_READY,
}

CAUSAL_MISSING_ROLE = {
    "missing_role": "causal_evidence",
    "expected_error": ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
}

EMBEDDING_BEFORE_LOCALIZATION = {
    "phase": CausalPhase.INTENT_READY,
    "action": "expand_similar_occurrences",
    "expected_error": ErrorCode.EMBEDDING_BEFORE_LOCALIZATION,
}
