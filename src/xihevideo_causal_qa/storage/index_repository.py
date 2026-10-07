"""SQLite metadata authority. No method accepts or serializes vector payloads."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone

from xihevideo_causal_qa.contracts import canonical_json, to_canonical_data
from xihevideo_causal_qa.retrieval.contracts import EmbeddingRecord, EmbeddingRecordStatus
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.retrieval.records import IndexGeneration
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.index_manifest_contracts import (
    BaseIndexRevision, IndexManifest, IndexPublishResult, VectorIndexEntry,
)
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository


def decode(payload, cls):
    value = json.loads(payload)
    if 'scope' in value:
        value['scope'] = ScopeContext(**value['scope'])
    if cls is IndexGeneration:
        value['contract'] = EncoderContract(**value['contract'])
    for key in ('written_at', 'created_at', 'validated_at', 'published_at'):
        if value.get(key) is not None:
            value[key] = datetime.fromisoformat(value[key])
    return cls(**value)


def metadata_json(value):
    data = to_canonical_data(value)
    def validate(item):
        if isinstance(item, dict):
            if set(item) & {'vector', 'embedding', 'vector_json', 'vector_bytes', 'embedding_payload'}:
                raise ValueError('actual vectors cannot enter metadata storage')
            for child in item.values():
                validate(child)
        elif isinstance(item, list):
            if item and all(isinstance(child, (float, int)) and not isinstance(child, bool) for child in item):
                raise ValueError('numeric arrays cannot enter index metadata')
            for child in item:
                validate(child)
    validate(data)
    return canonical_json(data)


class IndexRepository:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.occurrences = OccurrenceRepository(connection)

    @contextmanager
    def transaction(self):
        # Publication must own a durable transaction, not a caller's savepoint.
        if self.connection.in_transaction:
            raise RuntimeError('index operations require an idle metadata connection')
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def get_generation(self, generation_id):
        row = self.connection.execute('SELECT payload_json,status,scope_digest,base_index_revision,channel FROM index_generations WHERE generation_id=?', (generation_id,)).fetchone()
        if row is None:
            raise KeyError(generation_id)
        generation = decode(row[0], IndexGeneration)
        if generation.generation_id != generation_id or tuple(row[1:]) != (generation.status,generation.scope.digest(),generation.base_index_revision,generation.contract.channel):
            raise ValueError('generation metadata divergence')
        return generation

    def create_generation(self, generation):
        with self.transaction():
            row = self.connection.execute('SELECT payload_json FROM index_generations WHERE generation_id=?', (generation.generation_id,)).fetchone()
            if row:
                old = decode(row[0], IndexGeneration)
                if replace(old, status='building', issues=()) != generation:
                    raise ValueError('generation immutable identity conflict')
                return old
            self.connection.execute('INSERT INTO index_generations VALUES(?,?,?,?,?,?)', (
                generation.generation_id, generation.scope.digest(), generation.base_index_revision,
                generation.contract.channel, generation.status, canonical_json(generation)))
        return generation

    def set_generation_state(self, generation_id, status, issues=()):
        with self.transaction():
            old = self.get_generation(generation_id)
            if old.status == 'ready' and status != 'ready':
                raise ValueError('ready generations are immutable; reconcile without rewriting history')
            new = replace(old, status=status, issues=tuple(issues))
            self.connection.execute('UPDATE index_generations SET status=?,payload_json=? WHERE generation_id=?',
                (status, canonical_json(new), generation_id))
        return new

    def fresh_evidence(self, scope, evidence_id):
        source = self.connection.execute('''SELECT tenant_id,organization_id,video_id,source_checksum,timeline_version,status
            FROM original_video_revisions WHERE revision_id=?''', (scope.revision_id,)).fetchone()
        if source is None or tuple(source[:5]) != (scope.tenant_id,scope.organization_id,scope.video_id,scope.source_checksum,scope.timeline_version) or source[5] not in ('staged','active'):
            raise ValueError('source revision missing, stale, or incompatible')
        row = self.connection.execute(
            'SELECT stale_status, occurrence_revision_id FROM evidence_spans WHERE evidence_span_id=?', (evidence_id,)).fetchone()
        if row is None or row[0] != 'fresh':
            raise ValueError('evidence missing or stale')
        evidence = self.occurrences.get_evidence_span(evidence_id)
        if (evidence.video_id, evidence.original_video_revision_id, evidence.timeline_version, evidence.source_checksum) != (
            scope.video_id, scope.revision_id, scope.timeline_version, scope.source_checksum):
            raise ValueError('evidence source scope mismatch')
        if row[1] is not None:
            occurrence = self.connection.execute(
                '''SELECT latest.stale_status,latest.verification_status,latest.video_id,latest.original_video_revision_id,
                    latest.timeline_version,latest.source_checksum
                FROM event_occurrences linked JOIN event_occurrences latest ON latest.occurrence_id=linked.occurrence_id
                WHERE linked.occurrence_revision_id=? ORDER BY latest.occurrence_revision DESC LIMIT 1''', (row[1],)).fetchone()
            if occurrence is None or tuple(occurrence) != ('fresh','confirmed',scope.video_id,scope.revision_id,scope.timeline_version,scope.source_checksum):
                raise ValueError('evidence occurrence lineage stale')
        return evidence

    def stage_record(self, record):
        if type(record) is not EmbeddingRecord or record.status is not EmbeddingRecordStatus.PROJECTION_PENDING:
            raise ValueError('only typed pending metadata can be staged')
        with self.transaction():
            generation = self.get_generation(record.index_generation)
            if generation.status == 'ready':
                raise ValueError('ready generation cannot be modified')
            if generation.scope != record.scope or not generation.contract.matches(record) or generation.base_index_revision != record.base_index_revision:
                raise ValueError('record generation contract mismatch')
            evidence = self.fresh_evidence(record.scope, record.evidence_id)
            from xihevideo_causal_qa.retrieval.records import create_embedding_record
            if create_embedding_record(evidence, generation) != record:
                raise ValueError('record evidence lineage mismatch')
            existing = self.connection.execute('SELECT payload_json FROM embedding_records WHERE embedding_record_id=?', (record.embedding_record_id,)).fetchone()
            if existing:
                stored = decode(existing[0], EmbeddingRecord)
                if replace(stored, status=record.status) != record:
                    raise ValueError('immutable embedding identity conflict')
                return stored
            self.connection.execute('INSERT INTO embedding_records VALUES(?,?,?,?,?,?,?)', (
                record.embedding_record_id, record.evidence_id, record.index_generation, record.scope.digest(),
                record.vector_primary_key, record.status.value, canonical_json(record)))
        return record

    def bind_vector_primary_key(self, record, entry):
        if type(entry) is not VectorIndexEntry:
            raise ValueError('typed vector mapping required')
        with self.transaction():
            generation = self.get_generation(record.index_generation)
            if generation.status == 'ready':
                raise ValueError('ready generation cannot be modified')
            if (entry.embedding_record_id, entry.index_generation, entry.primary_key, entry.scope,
                entry.base_index_revision, entry.collection_name, entry.partition_name, entry.filter_scope_digest, entry.write_status) != (
                record.embedding_record_id, record.index_generation, record.vector_primary_key, record.scope,
                record.base_index_revision, generation.collection_name, generation.partition_name, record.scope.digest(), 'ready'):
                raise ValueError('vector mapping contract mismatch')
            self.fresh_evidence(record.scope, record.evidence_id)
            existing = self.connection.execute('SELECT payload_json FROM vector_index_entries WHERE embedding_record_id=?', (record.embedding_record_id,)).fetchone()
            if existing and replace(decode(existing[0], VectorIndexEntry), written_at=entry.written_at) != entry:
                raise ValueError('vector mapping immutable identity conflict')
            if not existing:
                self.connection.execute('INSERT INTO vector_index_entries VALUES(?,?,?,?,?,?,?)', (
                    entry.vector_index_entry_id, entry.embedding_record_id, entry.index_generation, entry.primary_key,
                    entry.vector_checksum, entry.write_status, canonical_json(entry)))
            ready = replace(record, status=EmbeddingRecordStatus.READY)
            cursor = self.connection.execute('UPDATE embedding_records SET status=?,payload_json=? WHERE embedding_record_id=?',
                ('ready', canonical_json(ready), record.embedding_record_id))
            if cursor.rowcount != 1:
                raise ValueError('orphan mapping')
        return ready

    def records(self, generation_id):
        rows = self.connection.execute('SELECT payload_json,status FROM embedding_records WHERE generation_id=? ORDER BY embedding_record_id', (generation_id,))
        return tuple(replace(decode(row[0], EmbeddingRecord), status=row[1]) for row in rows)

    def entries(self, generation_id):
        result = []
        for row in self.connection.execute('SELECT payload_json,embedding_record_id,primary_key,vector_checksum,write_status FROM vector_index_entries WHERE generation_id=? ORDER BY primary_key', (generation_id,)):
            entry = decode(row[0], VectorIndexEntry)
            if entry.index_generation != generation_id or tuple(row[1:]) != (entry.embedding_record_id,entry.primary_key,entry.vector_checksum,entry.write_status):
                raise ValueError('mapping metadata divergence')
            result.append(entry)
        return tuple(result)

    def get_ready_records(self, scope, generation_id):
        generation = self.get_generation(generation_id)
        if generation.scope != scope or generation.status != 'ready':
            return ()
        return tuple(r for r in self.records(generation_id) if r.status is EmbeddingRecordStatus.READY)

    def save_manifest(self, manifest):
        if type(manifest) is not IndexManifest:
            raise ValueError('typed manifest required')
        payload = metadata_json(manifest)
        with self.transaction():
            if self.get_generation(manifest.index_generation).status == 'ready':
                raise ValueError('ready manifest cannot be modified')
            self.connection.execute('INSERT INTO index_manifests VALUES(?,?,?,?) ON CONFLICT(manifest_id) DO UPDATE SET status=excluded.status,payload_json=excluded.payload_json',
                (manifest.manifest_id, manifest.index_generation, manifest.status.value, payload))

    def get_manifest(self, generation_id):
        row = self.connection.execute('SELECT payload_json,status,manifest_id FROM index_manifests WHERE generation_id=?', (generation_id,)).fetchone()
        if row is None:
            raise KeyError(generation_id)
        manifest = decode(row[0], IndexManifest)
        if manifest.index_generation != generation_id or tuple(row[1:]) != (manifest.status.value,manifest.manifest_id):
            raise ValueError('manifest metadata divergence')
        return manifest

    def get_active(self, scope):
        row = self.connection.execute('SELECT b.payload_json FROM active_index_revisions a JOIN base_index_revisions b ON b.base_index_revision=a.base_index_revision WHERE a.scope_digest=?', (scope.digest(),)).fetchone()
        return decode(row[0], BaseIndexRevision) if row else None

    def get_published_revision(self, base_revision):
        row = self.connection.execute('SELECT b.payload_json FROM base_index_revisions b WHERE b.base_index_revision=? AND EXISTS(SELECT 1 FROM index_publication_history h WHERE h.base_index_revision=b.base_index_revision)', (base_revision,)).fetchone()
        if row is None:
            raise KeyError(base_revision)
        return decode(row[0], BaseIndexRevision)

    def restore_base_index_revision(self, base_revision, expected_current, validate):
        with self.transaction():
            try:
                target = self.get_published_revision(base_revision)
            except KeyError:
                return IndexPublishResult(False, None, None, ErrorCode.INDEX_NOT_READY)
            current = self.get_active(target.scope)
            if (current.base_index_revision if current else None) != expected_current:
                return IndexPublishResult(False, current, current, ErrorCode.CAS_CONFLICT)
            try:
                if validate(target) is not True:
                    raise ValueError('historical generation no longer ready')
            except Exception:
                return IndexPublishResult(False, current, current, ErrorCode.INDEX_NOT_READY)
            self.connection.execute('UPDATE active_index_revisions SET base_index_revision=? WHERE scope_digest=?', (base_revision, target.scope.digest()))
            self.connection.execute('INSERT INTO index_publication_history(scope_digest,base_index_revision,predecessor,published_at) VALUES(?,?,?,?)', (
                target.scope.digest(), base_revision, expected_current, datetime.now(timezone.utc).isoformat()))
        return IndexPublishResult(True, target, current, None)

    def publish(self, candidate, expected_active, validate):
        with self.transaction():
            current = self.get_active(candidate.scope)
            current_id = current.base_index_revision if current else None
            if current_id != expected_active or candidate.predecessor != expected_active:
                return IndexPublishResult(False, current, current, ErrorCode.CAS_CONFLICT)
            if self.connection.execute('SELECT 1 FROM base_index_revisions WHERE base_index_revision=?', (candidate.base_index_revision,)).fetchone():
                return IndexPublishResult(False, current, current, ErrorCode.CAS_CONFLICT)
            # Revalidate remote projection and current evidence while holding the metadata CAS lock.
            try:
                active, manifests = validate(current, candidate)
            except Exception:
                return IndexPublishResult(False, current, current, ErrorCode.INDEX_NOT_READY)
            self.connection.execute('INSERT INTO base_index_revisions VALUES(?,?,?)', (active.base_index_revision, active.scope.digest(), canonical_json(active)))
            self.connection.execute('INSERT INTO active_index_revisions VALUES(?,?) ON CONFLICT(scope_digest) DO UPDATE SET base_index_revision=excluded.base_index_revision', (active.scope.digest(), active.base_index_revision))
            for manifest in manifests:
                self.connection.execute('UPDATE index_manifests SET status=?,payload_json=? WHERE manifest_id=?', ('ready', canonical_json(manifest), manifest.manifest_id))
            self.connection.execute('INSERT INTO index_publication_history(scope_digest,base_index_revision,predecessor,published_at) VALUES(?,?,?,?)', (
                active.scope.digest(), active.base_index_revision, expected_active, datetime.now(timezone.utc).isoformat()))
        return IndexPublishResult(True, active, current, None)

    def queue_orphans(self, generation_id, primary_keys):
        with self.transaction():
            generation = self.get_generation(generation_id)
            protected = self.connection.execute('SELECT 1 FROM index_publication_history WHERE base_index_revision=?', (generation.base_index_revision,)).fetchone()
            for primary_key in primary_keys:
                self.connection.execute('INSERT OR IGNORE INTO index_cleanup_queue VALUES(?,?,?,?)',
                    (generation_id, primary_key, 'orphan_vector', 'protected' if protected else 'review_required'))
