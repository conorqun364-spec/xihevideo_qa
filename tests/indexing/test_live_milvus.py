"""Opt-in real server smoke; never substitutes Milvus Lite or fake search."""
import os
import uuid
from dataclasses import replace

import pytest

from tests.indexing.vector_support import setup_index, build
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore


@pytest.mark.skipif(not os.environ.get('XIHE_TEST_MILVUS_URI') and os.environ.get('XIHE_RUN_MILVUS_SMOKE') != '1',
    reason='set XIHE_TEST_MILVUS_URI for a real Milvus smoke')
def test_live_milvus_projection_manifest_scoped_search_and_reconciliation():
    import pymilvus
    uri = os.environ.get('XIHE_TEST_MILVUS_URI') or os.environ.get('MILVUS_URI')
    if not uri:
        pytest.fail('MILVUS_URI is required for an explicitly enabled smoke')
    store = MilvusStore(uri=uri,token=os.environ.get('MILVUS_TOKEN'),
        database=os.environ.get('MILVUS_DATABASE','default'),timeout=45)
    f = setup_index(count=2)
    f.contract = replace(f.contract,model_id='smoke-' + uuid.uuid4().hex)
    f.encoders.register(f.contract,f.encoder)
    f.runtime.store = f.runtime.indexer.store = store
    collection = 'xihevideo_' + f.contract.digest().split(':')[1][:24]
    try:
        result = build(f)
        assert result.status == 'ready', result.issues
        search = f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot,f.policy)
        assert search.candidates, search.gap_reasons
        assert f.runtime.reconcile_generation('generation-1').healthy
        manifest = f.repository.get_manifest('generation-1')
        assert manifest.actual_row_count == manifest.expected_row_count == 2
        from xihevideo_causal_qa.retrieval.indexer import schema_for
        schema = schema_for(f.repository.get_generation('generation-1'),store)
        rows = store.query_rows(schema)
        assert len(rows) == 2
        with pytest.raises(ValueError,match='dimension'):
            store.upsert_vectors(schema,(dict(rows[0],vector=[1.0,0.0]),))
        with pytest.raises(ValueError,match='non-finite'):
            store.upsert_vectors(schema,(dict(rows[0],vector=[float('nan'),0.0,0.0]),))
        with pytest.raises(ValueError,match='dimension'):
            store.validate_schema(replace(schema,contract=replace(f.contract,dimension=4)))
        next_build = f.runtime.index_evidence_revision(f.scope,tuple(e.evidence_id for e in f.evidence),f.contract,
            generation='generation-2',base_index_revision='base-2')
        assert next_build.status == 'ready', next_build.issues
        assert not f.runtime.publish_base_index_revision(('generation-2',),'wrong').published
        assert f.runtime.publish_base_index_revision(('generation-2',),'base-1').published
        assert f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot,f.policy).candidates
        assert f.runtime.restore_base_index_revision('base-1','base-2').published
        assert f.runtime.reconcile_generation('generation-1').healthy
        assert f.runtime.reconcile_generation('generation-2').healthy
        orphan = dict(rows[0],milvus_primary_key='live-smoke-orphan')
        store.upsert_vectors(schema,(orphan,))
        report = f.runtime.reconcile_generation('generation-1')
        assert not report.healthy and report.orphan_primary_keys == ('live-smoke-orphan',)
        assert f.connection.execute('SELECT status FROM index_cleanup_queue').fetchone()[0] == 'protected'
    finally:
        # Only the unique collection created for this explicit smoke is removed.
        if store.client.has_collection(collection_name=collection,timeout=store.timeout):
            store.client.drop_collection(collection_name=collection,timeout=store.timeout)
        store.client.close()
        f.connection.close()
