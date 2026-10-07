from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.retrieval.contracts import EmbeddingRecordStatus
from xihevideo_causal_qa.retrieval.encoders import validate_vector, vector_checksum
from xihevideo_causal_qa.retrieval.indexer import row_metadata, schema_for
from xihevideo_causal_qa.retrieval.records import create_embedding_record
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from dataclasses import replace


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    generation_id: str
    healthy: bool
    issues: tuple[str, ...]
    orphan_primary_keys: tuple[str, ...] = ()
    row_count: int = 0
    content_digest: str = ''


def reconcile_generation(generation, repository, store, validate_evidence, *, probe=True):
    issues = []
    orphans = ()
    count = 0
    digest = sha256_digest(())
    try:
        schema = schema_for(generation, store)
        store.require_loaded(schema)
        rows = store.query_rows(schema)
        count = len(rows)
        records = repository.records(generation.generation_id)
        entries = repository.entries(generation.generation_id)
        if len(records) != len(generation.evidence_ids) or {r.evidence_id for r in records} != set(generation.evidence_ids):
            issues.append('evidence_record_count_mismatch')
        by_key = {r.vector_primary_key: r for r in records}
        mappings = {e.primary_key: e for e in entries}
        if len(by_key) != len(records) or len(mappings) != len(entries) or set(by_key) != set(mappings):
            issues.append('mapping_not_bijective')
        row_keys = [row['milvus_primary_key'] for row in rows]
        if len(row_keys) != len(set(row_keys)):
            issues.append('duplicate_remote_primary_key')
        if set(by_key) - set(row_keys):
            issues.append('missing_milvus_rows')
        orphans = tuple(sorted(set(row_keys) - set(by_key)))
        if orphans:
            issues.append('orphan_milvus_rows')
        canonical_rows = []
        for row in rows:
            key = row['milvus_primary_key']
            if key not in by_key or key not in mappings:
                continue
            record, entry = by_key[key], mappings[key]
            evidence, _ = validate_evidence(generation.scope, record.evidence_id)
            expected_record = create_embedding_record(evidence, generation)
            if record.status is not EmbeddingRecordStatus.READY or replace(record, status=expected_record.status) != expected_record:
                issues.append(f'record_not_fresh:{key}')
            if (entry.embedding_record_id, entry.scope, entry.index_generation, entry.base_index_revision,
                entry.milvus_database, entry.collection_name, entry.partition_name, entry.schema_version,
                entry.vector_field_name, entry.filter_scope_digest, entry.write_status) != (
                record.embedding_record_id, generation.scope, generation.generation_id, generation.base_index_revision,
                schema.database, schema.collection, schema.partition, schema.schema_version,
                schema.vector_field, generation.scope.digest(), 'ready'):
                issues.append(f'mapping_contract_mismatch:{key}')
            metadata = row_metadata(record, evidence, schema, entry.vector_checksum)
            if {k: v for k, v in row.items() if k != 'vector'} != metadata:
                issues.append(f'row_metadata_mismatch:{key}')
            vector = validate_vector(row['vector'], generation.contract)
            if vector_checksum(vector) != entry.vector_checksum:
                issues.append(f'vector_checksum_mismatch:{key}')
            canonical_rows.append(metadata)
        digest = sha256_digest(sorted(canonical_rows, key=lambda r: r['milvus_primary_key']))
        if rows and probe and not issues:
            span = GlobalTimeSpan(min(r['global_start_ms'] for r in rows), max(r['global_end_ms'] for r in rows))
            hits = store.search_vectors(schema, rows[0]['vector'], generation.scope,
                base_index_revision=generation.base_index_revision, allowed_keys=tuple(by_key), span=span, limit=1)
            if not hits:
                issues.append('milvus_not_queryable')
    except Exception as exc:
        issues.append(f'reconciliation:{type(exc).__name__}:{exc}')
    return ReconciliationReport(generation.generation_id, not issues, tuple(issues), orphans, count, digest)
