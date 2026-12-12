from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from xihevideo_causal_qa.retrieval.encoders import validate_vector, vector_checksum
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
    def __init__(self, repository, store, encoders, objects, artifact_lookup, *,
                 batch_size=32, max_batch_bytes=128 * 1024):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('positive integer encoder batch size required')
        if type(max_batch_bytes) is not int or max_batch_bytes < 1:
            raise ValueError('positive integer encoder batch byte budget required')
        self.repository = repository
        self.store = store
        self.encoders = encoders
        self.objects = objects
        self.artifact_lookup = artifact_lookup
        self.batch_size = batch_size
        self.max_batch_bytes = max_batch_bytes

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
        batch, batch_bytes = [], 0
        for evidence_id in current.evidence_ids:
            evidence, payload = self.validate_evidence(scope, evidence_id)
            if batch and batch_bytes + len(payload) > self.max_batch_bytes:
                self._stage_batch(current, schema, batch)
                batch, batch_bytes = [], 0
            record = self.repository.stage_record(create_embedding_record(evidence, current))
            batch.append((record, evidence, payload))
            batch_bytes += len(payload)
            # Preserve oversized evidence as a singleton rather than truncating it.
            if len(batch) >= self.batch_size or batch_bytes >= self.max_batch_bytes:
                self._stage_batch(current, schema, batch)
                batch, batch_bytes = [], 0
        if batch:
            self._stage_batch(current, schema, batch)
        return self.repository.set_generation_state(generation, 'validating')

    def _stage_batch(self, generation, schema, batch):
        contract = generation.contract
        lookup = getattr(self.store, 'lookup_vector', None)
        vectors, missing = [], []
        for index, (record, evidence, payload) in enumerate(batch):
            persisted = lookup(schema, record.vector_primary_key) if callable(lookup) else None
            if persisted is None:
                missing.append(index)
                vectors.append(None)
                continue
            vector = validate_vector(persisted['vector'], contract)
            expected = row_metadata(record, evidence, schema, vector_checksum(vector))
            if {k: v for k, v in persisted.items() if k != 'vector'} != expected:
                raise ValueError('persisted vector lineage mismatch')
            vectors.append(vector)
        if missing:
            payloads = tuple(batch[index][2] for index in missing)
            encode_many = getattr(self.encoders, 'encode_many', None)
            encoded = tuple(encode_many(payloads, contract, role='evidence')) if callable(encode_many) else tuple(
                self.encoders.encode(payload, contract, role='evidence') for payload in payloads)
            if len(encoded) != len(missing):
                raise ValueError('encoder batch cardinality mismatch')
            validated = tuple(validate_vector(vector, contract) for vector in encoded)
            for index, vector in zip(missing, validated):
                vectors[index] = vector
        rows = []
        for (record, evidence, _), vector in zip(batch, vectors):
            checksum = vector_checksum(vector)
            row = row_metadata(record, evidence, schema, checksum)
            rows.append(dict(row, vector=vector))
        if missing:
            self.store.upsert_vectors(schema, tuple(rows[index] for index in missing))
        # Validate the entire readback before exposing any mapping from this batch.
        if callable(lookup):
            stored_rows = [lookup(schema, record.vector_primary_key) for record, _, _ in batch]
        else:
            by_key = {}
            for row in self.store.query_rows(schema):
                key = row.get('milvus_primary_key')
                if key in by_key:
                    raise ValueError('Milvus projection readback mismatch')
                by_key[key] = row
            stored_rows = [by_key.get(record.vector_primary_key) for record, _, _ in batch]
        for row, stored in zip(rows, stored_rows):
            metadata = {k: v for k, v in row.items() if k != 'vector'}
            if stored is None or {k: v for k, v in stored.items() if k != 'vector'} != metadata:
                raise ValueError('Milvus projection readback mismatch')
            if vector_checksum(validate_vector(stored['vector'], contract)) != row['vector_checksum']:
                raise ValueError('Milvus vector readback mismatch')
        for (record, _, _), row in zip(batch, rows):
            self.repository.bind_vector_primary_key(record, VectorIndexEntry(
                vector_index_entry_id='entry-' + record.embedding_record_id,
                embedding_record_id=record.embedding_record_id, scope=generation.scope,
                base_index_revision=generation.base_index_revision, milvus_database=schema.database,
                collection_name=schema.collection, partition_name=schema.partition,
                primary_key=record.vector_primary_key, index_generation=generation.generation_id,
                schema_version=schema.schema_version, vector_field_name='vector',
                filter_scope_digest=generation.scope.digest(), vector_checksum=row['vector_checksum'],
                write_status='ready', provenance=record.provenance, written_at=datetime.now(timezone.utc),
            ))
