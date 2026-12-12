from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import sqlite3

import pytest

from tests.indexing.vector_support import setup_index, build
from xihevideo_causal_qa.retrieval.encoders import vector_checksum
from xihevideo_causal_qa.retrieval.indexer import schema_for
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def store_at(path):
    assert importlib.util.find_spec('xihevideo_causal_qa.retrieval.sqlite_store'), 'local vector store missing'
    from xihevideo_causal_qa.retrieval.sqlite_store import SQLiteVectorStore
    return SQLiteVectorStore(path)


@pytest.fixture
def local(tmp_path):
    f = setup_index(count=3)
    f.path = tmp_path/'vectors.sqlite3'
    f.store = store_at(f.path)
    f.runtime.store = f.runtime.indexer.store = f.store
    try:
        result = build(f)
        assert result.status=='ready', result
        f.schema = schema_for(f.repository.get_generation('generation-1'),f.store)
        f.rows = f.store.query_rows(f.schema)
        yield f
    finally:
        f.store.close()
        f.connection.close()


def search(f, *, store=None, scope=None, keys=None, span=None):
    return (store or f.store).search_vectors(f.schema,(1.,0.,0.),scope or f.scope,
        base_index_revision='base-1',allowed_keys=keys or tuple(row['milvus_primary_key'] for row in f.rows),
        span=span or GlobalTimeSpan(0,10000),limit=10)


def test_local_database_survives_reopen_and_preserves_publication(local):
    local.store.close()
    store = store_at(local.path)
    try:
        assert store.query_rows(local.schema)==local.rows
        assert len(search(local,store=store))==3
        assert search(local,store=store)[0].raw_score==pytest.approx(1)
        local.runtime.store = local.runtime.indexer.store = store
        assert local.runtime.reconcile_generation('generation-1').healthy
    finally:
        store.close()


@pytest.mark.parametrize('field', ['tenant_id','organization_id','video_id','revision_id','timeline_version','source_checksum'])
def test_search_excludes_foreign_scope_even_when_keys_are_known(local, field):
    assert search(local,scope=replace(local.scope,**{field:'foreign-value'}))==()


def test_time_span_and_allowlist_are_applied_before_top_k(local):
    selected=next(row for row in local.rows if row['evidence_id']=='evidence-1')
    hits=search(local,keys=(selected['milvus_primary_key'],),span=GlobalTimeSpan(3000,6000))
    assert [row.primary_key for row in hits]==[selected['milvus_primary_key']]
    assert search(local,keys=(selected['milvus_primary_key'],),span=GlobalTimeSpan(0,2000))==()


@pytest.mark.parametrize('metric,expected', [('cosine',[1.,0.,-1.]),('inner_product',[1.,0.,-1.]),('l2',[0.,2.,4.])])
def test_scores_and_order_match_existing_retrieval_contract(local,metric,expected):
    contract=replace(local.contract,metric=metric)
    schema=replace(local.schema,collection='metric_'+metric,contract=contract)
    rows=[]
    for row,vector in zip(local.rows,[(1.,0.,0.),(0.,1.,0.),(-1.,0.,0.)]):
        rows.append(dict(row,metric=metric,vector=vector,vector_checksum=vector_checksum(vector)))
    local.store.upsert_vectors(schema,rows)
    local.schema=schema
    hits=search(local)
    assert [h.raw_score for h in hits]==pytest.approx(expected,abs=1e-6)


def test_invalid_batch_is_atomic_and_schema_drift_fails(local):
    first=dict(local.rows[0],vector=(0.,1.,0.),vector_checksum=vector_checksum((0.,1.,0.)))
    invalid=dict(local.rows[1],vector_checksum='sha256:wrong')
    with pytest.raises(ValueError):
        local.store.upsert_vectors(local.schema,[first,invalid])
    assert local.store.query_rows(local.schema)==local.rows
    with pytest.raises(ValueError):
        local.store.ensure_collection(replace(local.schema,contract=replace(local.contract,dimension=4)))


def test_independent_connections_read_and_write_without_losing_rows(local):
    def run(row):
        with store_at(local.path) as store:
            store.upsert_vectors(local.schema,[row])
            return len(search(local,store=store))
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(run,local.rows))==[3,3,3]


def test_database_health_checks_real_extension_and_writability(tmp_path):
    with store_at(tmp_path/'vectors.sqlite3') as store:
        store.check_available()
    with sqlite3.connect(tmp_path/'vectors.sqlite3') as connection:
        assert connection.execute('pragma quick_check').fetchone()[0]=='ok'


def test_local_runtime_runs_actual_scoped_retrieval(local):
    result=local.runtime.for_snapshot(local.snapshot).search_video_embeddings(local.snapshot,local.policy)
    assert result.query_branch_status=='succeeded', result.gap_reasons
    assert result.candidates


def test_runtime_can_search_and_close_on_different_worker_threads(local):
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert len(pool.submit(search,local).result())==3
        pool.submit(local.store.close).result()


def test_corrupt_persisted_vector_is_detected_during_reconciliation(local):
    with sqlite3.connect(local.path) as connection:
        connection.execute('UPDATE vectors SET vector=?',(b'bad',))
    assert not local.runtime.reconcile_generation('generation-1').healthy


def test_existing_vector_cannot_be_replaced_by_a_late_concurrent_write(local):
    changed=dict(local.rows[0],vector=(0.,1.,0.),vector_checksum=vector_checksum((0.,1.,0.)))
    with pytest.raises(ValueError,match='immutable'):
        local.store.upsert_vectors(local.schema,[changed])
    assert local.store.query_rows(local.schema)==local.rows
    assert local.runtime.reconcile_generation('generation-1').healthy


def test_inner_product_ranks_large_non_normalized_vectors_without_cosine_rounding(local):
    schema=replace(local.schema,collection='raw_ip',contract=replace(local.contract,metric='inner_product',normalization='none'))
    rows=[]
    for row,vector in zip(local.rows,[(1.,1e8,0.),(.5,0.,0.),(0.,0.,0.)]):
        rows.append(dict(row,metric='inner_product',normalization='none',vector=vector,vector_checksum=vector_checksum(vector)))
    local.store.upsert_vectors(schema,rows)
    hits=local.store.search_vectors(schema,(1e8,0.,0.),local.scope,base_index_revision='base-1',
        allowed_keys=tuple(r['milvus_primary_key'] for r in rows),span=GlobalTimeSpan(0,10000),limit=3)
    assert [h.raw_score for h in hits]==pytest.approx([1e8,5e7,0])


def test_partial_local_build_reuses_committed_vectors_when_encoder_changes(tmp_path):
    f=setup_index(count=2)
    with store_at(tmp_path/'resume.sqlite3') as store:
        f.runtime.store=f.runtime.indexer.store=store
        original=store.upsert_vectors
        def interrupt(schema,rows):
            original(schema,rows)
            raise ConnectionError('interrupted after durable vector')
        store.upsert_vectors=interrupt
        assert build(f).status!='ready'
        f.encoder.output=(0.,1.,0.)
        store.upsert_vectors=original
        assert build(f).status=='ready'
        assert len(f.encoder.calls)==2
        assert f.runtime.reconcile_generation('generation-1').healthy
    f.connection.close()
