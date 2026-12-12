"""Frozen rollout and query policy; Phase 0 remains the snapshot authority."""
from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    PolicySnapshot, QueryRequest, QuerySnapshot, build_query_snapshot,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


@dataclass(frozen=True, slots=True)
class QueryConfig:
    progressive_causal_qa_enabled: bool = False
    embedding_enabled: bool = True
    force_embedding: bool = False
    boundary_refinement_enabled: bool = False
    media_enrichment_enabled: bool = False
    phase3c_ready: bool = False
    phase3d_ready: bool = False
    verification_limit: int = 8
    max_model_turns: int = 32
    temporal_window_ms: int = 10000
    max_media_span_ms: int = 5000
    rollout_context_digest: str = "local-disabled"
    selected_anchor_candidate_id: str | None = None
    retrieval_first_enabled: bool = False
    verification_batches_enabled: bool = False
    verification_batch_size: int = 4

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name.endswith(('enabled', 'ready')) or name == 'force_embedding':
                if type(value) is not bool:
                    raise ContractError(ErrorCode.CONTRACT_INVALID, f'{name} must be boolean')
            elif name == 'selected_anchor_candidate_id':
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ContractError(ErrorCode.CONTRACT_INVALID, 'selected anchor must identify a candidate')
            elif name != 'rollout_context_digest':
                if type(value) is not int or value <= 0:
                    raise ContractError(ErrorCode.CONTRACT_INVALID, f'{name} must be positive')
        if not self.rollout_context_digest:
            raise ContractError(ErrorCode.CONTRACT_INVALID, 'rollout context digest is required')
        if self.verification_batch_size > 4:
            raise ContractError(ErrorCode.CONTRACT_INVALID, 'verification batch size must not exceed four candidates')

    def digest(self):
        return sha256_digest(self)


__all__ = ['QueryConfig', 'PolicySnapshot', 'QueryRequest', 'QuerySnapshot', 'build_query_snapshot']
