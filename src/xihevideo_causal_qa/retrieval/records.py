from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.observation import EvidenceSpan
from xihevideo_causal_qa.retrieval.contracts import EmbeddingRecord, EmbeddingRecordStatus
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


@dataclass(frozen=True, slots=True)
class IndexGeneration:
    generation_id: str
    base_index_revision: str
    scope: ScopeContext
    contract: EncoderContract
    evidence_ids: tuple[str, ...]
    collection_name: str
    partition_name: str
    status: str = 'building'
    issues: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.generation_id or not self.base_index_revision:
            raise ValueError('generation and base revision required')
        if not isinstance(self.scope, ScopeContext) or not isinstance(self.contract, EncoderContract):
            raise ValueError('typed scope and encoder contract required')
        ids = tuple(sorted(set(self.evidence_ids)))
        if not ids or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError('generation must declare its complete evidence set')
        object.__setattr__(self, 'evidence_ids', ids)
        object.__setattr__(self, 'issues', tuple(self.issues))
        if self.status not in ('building', 'validating', 'ready', 'failed'):
            raise ValueError('unknown generation state')


def create_embedding_record(evidence: EvidenceSpan, generation: IndexGeneration) -> EmbeddingRecord:
    if not isinstance(evidence, EvidenceSpan):
        raise ValueError('indexing accepts Phase 3C evidence spans only')
    scope = generation.scope
    if (evidence.video_id, evidence.original_video_revision_id, evidence.timeline_version, evidence.source_checksum) != (
        scope.video_id, scope.revision_id, scope.timeline_version, scope.source_checksum
    ) or evidence.evidence_id not in generation.evidence_ids:
        raise ValueError('evidence revision or generation mismatch')
    c = generation.contract
    if evidence.modality.value not in c.input_modalities:
        raise ValueError('evidence modality incompatible with encoder')
    identity = sha256_digest((scope, generation.generation_id, c, evidence.digest())).split(':')[1]
    return EmbeddingRecord(
        embedding_record_id='embedding-' + identity,
        evidence_id=evidence.evidence_id, source_ref=evidence.storage_key,
        source_digest=evidence.source_digest, channel=c.channel,
        input_modality=evidence.modality.value, encoder_role='evidence',
        model_id=c.model_id, model_version=c.model_version, dimension=c.dimension,
        normalization=c.normalization, similarity_contract_id=c.similarity_contract_id,
        metric=c.metric, scope=scope, index_generation=generation.generation_id,
        base_index_revision=generation.base_index_revision, vector_primary_key='vector-' + identity,
        status=EmbeddingRecordStatus.PROJECTION_PENDING,
        provenance=(*evidence.provenance, 'indexer:phase3d', f'evidence_digest:{evidence.digest()}'),
    )
