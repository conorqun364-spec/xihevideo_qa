import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.indexing.vector_support import build, setup_index, FakeMilvusClient
from xihevideo_causal_qa.retrieval.indexer import schema_for
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore


def test_constructor_uses_real_milvusclient_and_datatypes_lazily(monkeypatch):
    calls = []
    client = FakeMilvusClient()
    def constructor(**kwargs):
        calls.append(kwargs)
        return client
    monkeypatch.setitem(sys.modules,'pymilvus',SimpleNamespace(MilvusClient=constructor,
        DataType=SimpleNamespace(VARCHAR=21,FLOAT_VECTOR=101,INT64=5)))
    store = MilvusStore(uri='http://milvus.example:19530',token='test-token',database='production')
    assert store.client is client
    assert calls == [{'uri':'http://milvus.example:19530','token':'test-token','db_name':'production','timeout':10.0}]


@pytest.mark.parametrize('uri',['local.db',':memory:','file:///vectors.db'])
def test_no_local_vector_fallback(uri):
    with pytest.raises(ValueError):
        MilvusStore(uri=uri)


@pytest.mark.parametrize('damage',['missing_filter','dimension','metric','primary','index_type','dynamic_fields'])
def test_remote_schema_drift_blocks_query(damage):
    f = setup_index()
    build(f)
    service = f.runtime.for_snapshot(f.snapshot)
    collection = next(iter(f.client.collections.values()))
    fields = collection['schema'].fields
    if damage == 'missing_filter':
        fields[:] = [field for field in fields if field['field_name'] != 'tenant_id']
    elif damage == 'dimension':
        next(field for field in fields if field['field_name'] == 'vector')['dim'] = 100
    elif damage == 'metric':
        collection['index'].items[0]['metric_type'] = 'L2'
    elif damage == 'primary':
        fields[0]['is_primary'] = False
    elif damage == 'index_type':
        collection['index'].items[0]['index_type'] = 'HNSW'
    else:
        original = f.client.describe_collection
        f.client.describe_collection = lambda **kwargs: dict(original(**kwargs),enable_dynamic_field=True)
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert not result.candidates and result.gap_reasons


def test_transient_milvus_errors_never_create_collections_during_search():
    f = setup_index()
    build(f)
    service = f.runtime.for_snapshot(f.snapshot)
    f.client.collections.clear()
    f.client.calls.clear()
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert result.gap_reasons
    assert not any(name in ('create_collection','create_partition','upsert') for name,_ in f.client.calls)


def test_partial_upsert_is_not_acknowledged_as_ready():
    f = setup_index()
    original = f.client.upsert
    def partial(**kwargs):
        original(**kwargs)
        return {'upsert_count':0}
    f.client.upsert = partial
    assert build(f).status != 'ready'
    assert f.repository.get_ready_records(f.scope,'generation-1') == ()


def test_filter_escapes_identifiers():
    f = setup_index()
    build(f)
    schema = schema_for(f.repository.get_generation('generation-1'),f.store)
    hostile = replace(f.scope,tenant_id='tenant" or status != "ready')
    expression = schema.expression(hostile,'base-1')
    assert 'tenant\\" or status != \\"ready' in expression
    assert ' and organization_id == "org-1"' in expression


@pytest.mark.parametrize('metric,sdk_metric',[('inner_product','IP'),('l2','L2'),('cosine','COSINE')])
def test_search_and_index_use_actual_sdk_metric_names(metric,sdk_metric):
    f = setup_index()
    f.contract = replace(f.contract,metric=metric)
    f.encoders.register(f.contract,f.encoder)
    assert build(f).status == 'ready'
    result = f.runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot,f.policy)
    assert result.candidates
    assert all(k['search_params']['metric_type'] == sdk_metric for n,k in f.client.calls if n == 'search')


def test_duplicate_readback_fails_manifest_validation():
    f = setup_index()
    build(f)
    original = f.store.query_rows
    f.store.query_rows = lambda schema: original(schema) * 2
    assert not f.runtime.reconcile_generation('generation-1').healthy


def test_sdk_named_primary_key_mapping_is_supported_without_id_alias():
    from collections import UserDict
    f = setup_index()
    build(f)
    service = f.runtime.for_snapshot(f.snapshot)
    original = f.client.search
    def sdk_shape(**kwargs):
        batches = original(**kwargs)
        return [[UserDict(milvus_primary_key=hit['id'],distance=hit['distance'],entity=hit['entity'])
            for hit in batch] for batch in batches]
    f.client.search = sdk_shape
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert result.candidates, result.gap_reasons


def test_sdk_conflicting_primary_key_alias_is_rejected():
    f = setup_index()
    build(f)
    service = f.runtime.for_snapshot(f.snapshot)
    original = f.client.search
    def mismatch(**kwargs):
        batches = original(**kwargs)
        for batch in batches:
            for hit in batch:
                hit['milvus_primary_key'] = 'forged-outer-key'
        return batches
    f.client.search = mismatch
    result = service.search_video_embeddings(f.snapshot,f.policy)
    assert not result.candidates and result.gap_reasons


def test_numpy_float32_provider_payload_is_valid_real_numeric_data():
    np = pytest.importorskip('numpy')
    f = setup_index()
    f.encoder.output = np.array([1,0,0],dtype=np.float32)
    result = build(f)
    assert result.status == 'ready', result.issues
