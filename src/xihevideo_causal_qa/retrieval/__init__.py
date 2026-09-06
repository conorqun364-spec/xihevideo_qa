"""Query and retrieval-seed contracts."""
from xihevideo_causal_qa.retrieval.contracts import (
    AdaptiveCandidatePolicy,
    CandidateSearchResult,
    CandidateSpan,
    EffectiveEmbeddingPolicy,
    EmbeddingDecision,
    EmbeddingRecord,
    EmbeddingRecordStatus,
    LocalizationObservationAuthority,
    LocalizationObservationReceipt,
    LocalizationSeedAuthority,
    ProviderRetrievalHit,
    QueryEmbeddingContract,
    RetrievalHit,
    RetrievalSeedSpan,
)

__all__ = [
    "AdaptiveCandidatePolicy",
    "CandidateSearchResult",
    "CandidateSpan",
    "EffectiveEmbeddingPolicy",
    "EmbeddingDecision",
    "EmbeddingRecord",
    "EmbeddingRecordStatus",
    "LocalizationObservationAuthority",
    "LocalizationObservationReceipt",
    "LocalizationSeedAuthority",
    "ProviderRetrievalHit",
    "QueryEmbeddingContract",
    "RetrievalHit",
    "RetrievalSeedSpan",
]
