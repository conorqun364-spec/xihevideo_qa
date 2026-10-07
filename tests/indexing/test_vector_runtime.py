from __future__ import annotations

import importlib.util
import json
from dataclasses import replace

import pytest

from tests.indexing.vector_support import setup_index, build


def require_runtime():
    assert importlib.util.find_spec('xihevideo_causal_qa.retrieval.composition') is not None, 'production vector composition is missing'


def test_projection_publishes_exact_mapping_without_metadata_vectors():
    require_runtime()
    f = setup_index(count=2)
    result = build(f)
    assert result.status == 'ready'
    assert len(f.client.rows) == 2
    records = f.repository.get_ready_records(f.scope, 'generation-1')
    assert len(records) == 2
    assert all(r.vector_primary_key in {row['milvus_primary_key'] for row in f.client.rows} for r in records)
    for table in ('embedding_records', 'vector_index_entries', 'index_manifests', 'base_index_revisions'):
        columns = {row[1] for row in f.connection.execute(f'PRAGMA table_info({table})')}
        assert not {'vector', 'embedding', 'vector_json', 'vector_bytes'} & columns
    assert f.connection.execute('PRAGMA foreign_key_check').fetchall() == []
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'


@pytest.mark.parametrize('failure', ['upsert', 'flush', 'query_iterator', 'search'])
def test_failed_new_generation_keeps_old_active(failure):
    require_runtime()
    f = setup_index()
    build(f)
    f.client.fail = failure
    failed = f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-2', base_index_revision='base-2')
    assert failed.status != 'ready'
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'
    publication = f.runtime.publish_base_index_revision(('generation-2',), 'base-1')
    assert not publication.published


def test_idempotent_retry_does_not_reencode_or_rewrite_ready_generation():
    require_runtime()
    f = setup_index()
    build(f)
    before = len(f.encoder.calls), sum(name == 'upsert' for name, _ in f.client.calls)
    retry = f.runtime.index_evidence_revision(f.scope, ('evidence-0', 'evidence-0'), f.contract,
        generation='generation-1', base_index_revision='base-1')
    assert retry.status == 'ready'
    assert (len(f.encoder.calls), sum(name == 'upsert' for name, _ in f.client.calls)) == before


@pytest.mark.parametrize('damage', ['stale', 'missing_artifact', 'bad_digest', 'nan', 'wrong_dimension', 'foreign_artifact'])
def test_invalid_lineage_and_encoding_never_become_ready(damage):
    require_runtime()
    f = setup_index()
    if damage == 'stale':
        f.scope = replace(f.scope, timeline_version='timeline-v2')
    elif damage == 'missing_artifact':
        f.objects.delete(f.evidence[0].storage_key)
    elif damage == 'bad_digest':
        f.objects.put(f.evidence[0].storage_key, b'tampered')
    elif damage == 'nan':
        f.encoder.output = (float('nan'), 0, 0)
    elif damage == 'wrong_dimension':
        f.encoder.output = (1, 0)
    else:
        original = f.artifacts[f.evidence[0].artifact_id]
        # A different tenant's object reference cannot establish evidence ownership.
        from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef
        values = {k: getattr(original, k) for k in original.__dataclass_fields__ if k != 'artifact_id'}
        values['scope'] = replace(f.scope, tenant_id='other')
        f.artifacts[original.artifact_id] = ArtifactRef.create(**values)
    result = build(f)
    assert result.status != 'ready'
    assert result.issues
    assert f.repository.get_active(f.scope) is None


def test_provider_retry_is_bounded_and_nonfinite_is_not_retried():
    require_runtime()
    f = setup_index()
    f.encoder.failures = 1
    assert build(f).status == 'ready'
    assert len(f.encoder.calls) == 2


@pytest.mark.parametrize('damage', ['missing', 'orphan', 'checksum', 'dimension', 'scope', 'not_loaded'])
def test_reconciliation_detects_remote_corruption_without_deleting_history(damage):
    require_runtime()
    f = setup_index()
    build(f)
    row = f.client.rows[0]
    partition = next(iter(next(iter(f.client.collections.values()))['partitions'].values()))
    if damage == 'missing':
        partition.clear()
    elif damage == 'orphan':
        partition['orphan'] = dict(row, milvus_primary_key='orphan')
    elif damage == 'checksum':
        row['vector'] = [0.0, 1.0, 0.0]
    elif damage == 'dimension':
        row['vector'] = [1.0]
    elif damage == 'scope':
        row['tenant_id'] = 'other'
    else:
        f.client.loaded = False
    report = f.runtime.reconcile_generation('generation-1')
    assert not report.healthy
    assert report.issues
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'
    assert all(name not in ('delete', 'drop_partition') for name, _ in f.client.calls)


def test_persistent_cas_conflict_and_restart_preserve_old_generation(tmp_path):
    require_runtime()
    f = setup_index(str(tmp_path / 'index.sqlite'))
    build(f)
    assert f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-2', base_index_revision='base-2').status == 'ready'
    result = f.runtime.publish_base_index_revision(('generation-2',), None)
    assert not result.published
    assert result.error_code.value == 'cas_conflict'
    from xihevideo_causal_qa.storage.index_repository import IndexRepository
    import sqlite3
    restarted = IndexRepository(sqlite3.connect(str(tmp_path / 'index.sqlite')))
    assert restarted.get_active(f.scope).base_index_revision == 'base-1'
    assert f.runtime.publish_base_index_revision(('generation-2',), 'base-1').published
    assert restarted.get_active(f.scope).base_index_revision == 'base-2'
    assert len(f.client.rows) == 2


def test_persistent_restore_requires_expected_current_and_revalidates_history():
    require_runtime()
    f = setup_index()
    build(f)
    build(f, 'generation-2', 'base-2', 'base-1')
    assert not f.runtime.restore_base_index_revision('base-1', 'wrong').published
    restored = f.runtime.restore_base_index_revision('base-1', 'base-2')
    assert restored.published
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'
    f.client.rows[-1]['vector'] = [0, 1, 0]
    assert not f.runtime.restore_base_index_revision('base-2', 'base-1').published
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'
