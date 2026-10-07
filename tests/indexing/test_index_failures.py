from dataclasses import replace
import json
import sqlite3

import pytest

from tests.indexing.vector_support import build, setup_index
from xihevideo_causal_qa.services.index_manifest_contracts import IndexManifestStatus


@pytest.mark.parametrize('field,value', [('dimension', 99), ('metric','l2'), ('content_digest','tampered'), ('status','failed'), ('load_status','unloaded')])
def test_persistent_manifest_corruption_blocks_publish(field, value):
    f = setup_index()
    assert f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-1', base_index_revision='base-1').status == 'ready'
    payload = json.loads(f.connection.execute('SELECT payload_json FROM index_manifests').fetchone()[0])
    payload[field] = value
    f.connection.execute('UPDATE index_manifests SET payload_json=?', (json.dumps(payload),))
    f.connection.commit()
    assert not f.runtime.publish_base_index_revision(('generation-1',), None).published
    assert f.repository.get_active(f.scope) is None


def test_ready_generation_has_ready_staged_manifest_before_publication():
    f = setup_index()
    result = f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-1', base_index_revision='base-1')
    assert result.status == 'ready'
    manifest = f.repository.get_manifest('generation-1')
    assert manifest.status is IndexManifestStatus.READY
    assert manifest.publish_status.value == 'staged'


def test_generation_identity_conflict_does_not_poison_staging_work():
    f = setup_index()
    f.client.fail = 'upsert'
    first = f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-1', base_index_revision='base-1')
    old = f.repository.get_generation('generation-1')
    bad = f.runtime.index_evidence_revision(f.scope, ('evidence-0',), f.contract,
        generation='generation-1', base_index_revision='different')
    assert bad.status != 'ready'
    assert f.repository.get_generation('generation-1') == old


def test_real_mapping_constraints_reject_duplicate_and_orphan_primary_keys():
    f = setup_index(count=2)
    build(f)
    row = f.connection.execute('SELECT * FROM vector_index_entries LIMIT 1').fetchone()
    bad = list(row)
    bad[0] = 'duplicate-entry'
    with pytest.raises(sqlite3.IntegrityError):
        f.connection.execute('INSERT INTO vector_index_entries VALUES(?,?,?,?,?,?,?)', bad)
    f.connection.rollback()
    bad[1] = 'unregistered-record'
    bad[3] = 'unregistered-primary-key'
    with pytest.raises(sqlite3.IntegrityError):
        f.connection.execute('INSERT INTO vector_index_entries VALUES(?,?,?,?,?,?,?)', bad)
    f.connection.rollback()


@pytest.mark.parametrize('modality,channel', [('frame','frame_visual'), ('asr','text'), ('ocr','text'), ('audio','audio'), ('action','action_observation')])
def test_multimodal_evidence_projections_preserve_observational_authority(modality, channel):
    f = setup_index(modality=modality, channel=channel)
    assert build(f).status == 'ready'
    record = f.repository.get_ready_records(f.scope, 'generation-1')[0]
    assert record.input_modality == modality
    assert record.channel == channel
    assert f.connection.execute('SELECT COUNT(*) FROM event_occurrences').fetchone()[0] == 0


def test_failed_new_generation_can_be_retried_without_duplicate_vectors():
    f = setup_index(count=2)
    f.client.fail = 'flush'
    assert build(f).status != 'ready'
    assert f.repository.get_ready_records(f.scope,'generation-1') == ()
    f.client.fail = None
    assert build(f).status == 'ready'
    assert len(f.client.rows) == 2


def test_manifest_revalidation_rejects_registered_metadata_vector_payload():
    f = setup_index()
    build(f)
    manifest = f.repository.get_manifest('generation-1')
    with pytest.raises(ValueError):
        f.repository.save_manifest(replace(manifest, ann_params={'vector': [1.0,2.0]}))


@pytest.mark.parametrize('status',['stale','invalid'])
def test_source_revision_invalidation_blocks_historical_search_and_restore(status):
    f = setup_index()
    build(f)
    build(f,'generation-2','base-2','base-1')
    service = f.runtime.for_snapshot(f.snapshot)
    f.connection.execute('UPDATE original_video_revisions SET status=?',(status,))
    f.connection.commit()
    assert not f.runtime.restore_base_index_revision('base-1','base-2').published
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert not result.candidates and result.gap_reasons


@pytest.mark.parametrize('table,column,value', [
    ('index_generations','status','failed'), ('vector_index_entries','vector_checksum','forged'),
    ('vector_index_entries','write_status','invalid'), ('index_manifests','status','failed'),
])
def test_scalar_payload_divergence_fails_closed(table,column,value):
    f = setup_index()
    build(f)
    service = f.runtime.for_snapshot(f.snapshot)
    f.connection.execute(f'UPDATE {table} SET {column}=?',(value,))
    f.connection.commit()
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert result.candidates == () and result.gap_reasons


def test_ready_retry_validates_manifest_instead_of_only_projection():
    f = setup_index()
    build(f)
    payload = json.loads(f.connection.execute('SELECT payload_json FROM index_manifests').fetchone()[0])
    payload['content_digest'] = 'corrupt'
    f.connection.execute('UPDATE index_manifests SET payload_json=?',(json.dumps(payload),))
    f.connection.commit()
    result = f.runtime.index_evidence_revision(f.scope,('evidence-0',),f.contract,
        generation='generation-1',base_index_revision='base-1')
    assert result.status != 'ready'


def test_orphan_cleanup_is_only_queued_and_historical_active_is_protected():
    f = setup_index()
    build(f)
    row = f.client.rows[0]
    partition = next(iter(next(iter(f.client.collections.values()))['partitions'].values()))
    partition['orphan'] = dict(row,milvus_primary_key='orphan')
    assert not f.runtime.reconcile_generation('generation-1').healthy
    assert f.connection.execute('SELECT primary_key,status FROM index_cleanup_queue').fetchall() == [('orphan','protected')]


def test_manifest_metadata_rejects_vectors_while_staging():
    f = setup_index()
    f.client.fail = 'load_collection'
    build(f)
    f.client.fail = None
    generation = f.repository.get_generation('generation-1')
    from xihevideo_causal_qa.retrieval.manifest import build_index_manifest
    from xihevideo_causal_qa.retrieval.reconciliation import ReconciliationReport
    manifest = build_index_manifest(generation,f.store,ReconciliationReport('generation-1',False,('pending',),content_digest='sha256:pending'))
    with pytest.raises(ValueError):
        f.repository.save_manifest(replace(manifest,ann_params={'vector':[1.0,0.0,0.0]}))


def test_reconciliation_compares_persisted_manifest_digest():
    f = setup_index()
    build(f)
    payload = json.loads(f.connection.execute('SELECT payload_json FROM index_manifests').fetchone()[0])
    payload['content_digest'] = 'tampered'
    f.connection.execute('UPDATE index_manifests SET payload_json=?',(json.dumps(payload),))
    f.connection.commit()
    assert not f.runtime.reconcile_generation('generation-1').healthy


def test_generation_failure_persists_failed_manifest_and_pending_record():
    f = setup_index()
    f.client.fail = 'flush'
    assert build(f).status != 'ready'
    assert f.repository.get_manifest('generation-1').status is IndexManifestStatus.FAILED
    assert f.repository.records('generation-1')[0].status.value == 'projection_pending'
