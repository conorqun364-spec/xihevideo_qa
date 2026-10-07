from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from xihevideo_causal_qa.retrieval.encoders import vector_checksum
from xihevideo_causal_qa.retrieval.milvus_schema import build_milvus_schema
from xihevideo_causal_qa.retrieval.records import IndexGeneration, create_embedding_record
from xihevideo_causal_qa.services.index_manifest_contracts import VectorIndexEntry
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef


@dataclass(frozen=True, slots=True)
class IndexBuild:
    generation_id: str
    status: str
    issues: tuple[str, ...] = ()


def schema_for(generation, store):
    schema = build_milvus_schema(scope=generation.scope, contract=generation.contract,
        generation_id=generation.generation_id, database=store.database)
    if (schema.collection, schema.partition) != (generation.collection_name, generation.partition_name):
        raise ValueError('generation schema location mismatch')
    return schema


def row_metadata(record, evidence, schema, checksum):
    return dict(schema.filter_values(record.scope, record.base_index_revision),
        milvus_primary_key=record.vector_primary_key, evidence_id=evidence.evidence_id,
        root_evidence_family_id=evidence.root_evidence_family_id,
        global_start_ms=evidence.global_start_ms, global_end_ms=evidence.global_end_ms,
        vector_checksum=checksum, evidence_digest=evidence.digest())


class EvidenceIndexer:
    def __init__(self, repository, store, encoders, objects, artifact_lookup):
        self.repository = repository
        self.store = store
        self.encoders = encoders
        self.objects = objects
        self.artifact_lookup = artifact_lookup

    def validate_evidence(self, scope, evidence_id):
        evidence = self.repository.fresh_evidence(scope, evidence_id)
        artifact = self.artifact_lookup(evidence.artifact_id)
        if type(artifact) is not ArtifactRef:
            raise ValueError('typed artifact authority reference required')
        validate_revision_scope(scope, artifact.scope)
        if (artifact.artifact_id, artifact.storage_key, artifact.content_digest) != (
            evidence.artifact_id, evidence.storage_key, evidence.source_digest):
            raise ValueError('evidence artifact lineage mismatch')
        payload = self.objects.read(evidence.storage_key)
        if not isinstance(payload, bytes) or len(payload) != artifact.size_bytes or 'sha256:' + hashlib.sha256(payload).hexdigest() != evidence.source_digest:
            raise ValueError('source artifact digest mismatch')
        return evidence, payload

    def stage(self, scope, evidence_ids, contract, generation, base_index_revision):
        schema = build_milvus_schema(scope=scope, contract=contract, generation_id=generation, database=self.store.database)
        requested = IndexGeneration(generation, base_index_revision, scope, contract,
            tuple(evidence_ids), schema.collection, schema.partition)
        current = self.repository.create_generation(requested)
        if current.status == 'ready':
            return current
        self.repository.set_generation_state(generation, 'building')
        for evidence_id in current.evidence_ids:
            evidence = self.repository.fresh_evidence(scope, evidence_id)
            record = self.repository.stage_record(create_embedding_record(evidence, current))
            evidence, payload = self.validate_evidence(scope, evidence_id)
            vector = self.encoders.encode(payload, contract, role='evidence')
            checksum = vector_checksum(vector)
            row = row_metadata(record, evidence, schema, checksum)
            self.store.upsert_vectors(schema, (dict(row, vector=vector),))
            # Confirm one exact row before making the metadata mapping queryable.
            stored = [r for r in self.store.query_rows(schema) if r.get('milvus_primary_key') == record.vector_primary_key]
            if len(stored) != 1 or {k: v for k, v in stored[0].items() if k != 'vector'} != row:
                raise ValueError('Milvus projection readback mismatch')
            from xihevideo_causal_qa.retrieval.encoders import validate_vector
            if vector_checksum(validate_vector(stored[0]['vector'], contract)) != checksum:
                raise ValueError('Milvus vector readback mismatch')
            self.repository.bind_vector_primary_key(record, VectorIndexEntry(
                vector_index_entry_id='entry-' + record.embedding_record_id,
                embedding_record_id=record.embedding_record_id, scope=scope,
                base_index_revision=base_index_revision, milvus_database=schema.database,
                collection_name=schema.collection, partition_name=schema.partition,
                primary_key=record.vector_primary_key, index_generation=generation,
                schema_version=schema.schema_version, vector_field_name='vector',
                filter_scope_digest=scope.digest(), vector_checksum=checksum,
                write_status='ready', provenance=record.provenance, written_at=datetime.now(timezone.utc),
            ))
        return self.repository.set_generation_state(generation, 'validating')
