from __future__ import annotations

import asyncio
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from tests.indexing.vector_support import RecordingEncoder, build, setup_index
from xihevideo_causal_qa.app.indexing import TextEmbeddingProvider, build_index_runtime
from xihevideo_causal_qa.retrieval.encoders import EncoderRegistry, validate_vector, vector_checksum
from xihevideo_causal_qa.retrieval.indexer import EvidenceIndexer, schema_for
from xihevideo_causal_qa.retrieval.milvus_schema import build_milvus_schema
from xihevideo_causal_qa.retrieval.sqlite_store import SQLiteVectorStore


class BatchEncoder(RecordingEncoder):
    def __init__(self):
        super().__init__()
        self.batches = []
        self.damage = None

    @staticmethod
    def vector(value):
        return (1.0, float(value.rsplit(b' ', 1)[-1]) + 1.0, 0.0)

    def encode_many(self, values, *, role, contract):
        self.batches.append((tuple(values), role, contract))
        if self.failures:
            self.failures -= 1
            raise TimeoutError('encoder timed out')
        vectors = [self.vector(value) for value in values]
        if self.damage == 'short':
            return vectors[:-1]
        if self.damage == 'long':
            return vectors + [vectors[0]]
        if self.damage == 'dimension':
            vectors[-1] = (1.0, 0.0)
        if self.damage == 'nan':
            vectors[-1] = (float('nan'), 0.0, 0.0)
        if self.damage == 'zero':
            vectors[-1] = (0.0, 0.0, 0.0)
        return vectors


class CountingStore(SQLiteVectorStore):
    def __init__(self, path):
        super().__init__(path)
        self.scans = 0
        self.writes = []
        self.lookups = []

    def query_rows(self, schema):
        self.scans += 1
        return super().query_rows(schema)

    def upsert_vectors(self, schema, rows):
        rows = tuple(rows)
        self.writes.append(rows)
        return super().upsert_vectors(schema, rows)

    def lookup_vector(self, schema, key):
        self.lookups.append(key)
        return super().lookup_vector(schema, key)


def use_provider(f, provider):
    registry = EncoderRegistry()
    registry.register(f.contract, provider)
    f.encoder = provider
    f.encoders = f.runtime.encoders = f.runtime.indexer.encoders = registry


@pytest.fixture
def make_index(tmp_path):
    fixtures = []

    def make(*, count=4, local=True, batch=True):
        f = setup_index(count=count, modality='asr', channel='text')
        fixtures.append(f)
        if local:
            f.store = CountingStore(tmp_path / f'vectors-{len(fixtures)}.sqlite3')
            f.runtime.store = f.runtime.indexer.store = f.store
        if batch:
            use_provider(f, BatchEncoder())
        return f

    yield make
    for f in fixtures:
        if isinstance(f.store, SQLiteVectorStore):
            f.store.close()
        f.connection.close()


def stage(f):
    return f.runtime.indexer.stage(f.scope, [e.evidence_id for e in reversed(f.evidence)],
        f.contract, 'generation-1', 'base-1')


def test_default_chunks_reduce_requests_and_preserve_ordered_vector_mapping(make_index):
    f = make_index(count=65)
    assert build(f).status == 'ready'
    assert [len(values) for values, _, _ in f.encoder.batches] == [32, 32, 1]
    assert f.encoder.calls == []
    assert [len(rows) for rows in f.store.writes] == [32, 32, 1]
    expected = sorted(e.evidence_id for e in f.evidence)
    assert [row['evidence_id'] for rows in f.store.writes for row in rows] == expected
    for rows in f.store.writes:
        for row in rows:
            payload = f.objects.read('evidence/' + row['evidence_id'].split('-')[-1])
            assert row['vector'] == validate_vector(BatchEncoder.vector(payload), f.contract, normalize=True)
    assert len(f.repository.entries('generation-1')) == 65


def test_exact_key_stage_readback_does_not_scan_generation_per_vector(make_index):
    f = make_index(count=5)
    assert stage(f).status == 'validating'
    assert f.store.scans == 0
    assert len(f.store.lookups) == 10
    assert len(f.repository.entries('generation-1')) == 5


def test_full_build_keeps_only_existing_final_and_publication_reconciliations(make_index):
    f = make_index(count=12)
    assert build(f).status == 'ready'
    assert f.store.scans == 3


def test_remote_store_and_single_item_provider_remain_compatible(make_index):
    f = make_index(count=5, local=False, batch=False)
    assert build(f).status == 'ready'
    assert len(f.encoder.calls) == 5
    assert sum(name == 'upsert' for name, _ in f.client.calls) == 1
    assert sum(name == 'query_iterator' for name, _ in f.client.calls) == 4
    assert len(f.repository.get_ready_records(f.scope, 'generation-1')) == 5


@pytest.mark.parametrize('damage', ['short', 'long', 'dimension', 'nan', 'zero'])
def test_bad_batch_never_writes_or_publishes_over_existing_generation(make_index, damage):
    f = make_index()
    assert build(f).status == 'ready'
    writes = len(f.store.writes)
    f.encoder.damage = damage
    f.encoder.batches.clear()
    result = build(f, 'generation-2', 'base-2', 'base-1')
    assert result.status == 'failed'
    assert len(f.encoder.batches) == 1
    assert len(f.store.writes) == writes
    assert f.repository.entries('generation-2') == ()
    assert f.repository.get_active(f.scope).base_index_revision == 'base-1'
    assert not f.runtime.publish_base_index_revision(('generation-2',), 'base-1').published


def test_transient_batch_retries_match_single_encode_policy(make_index):
    f = make_index()
    f.encoder.failures = 1
    assert build(f).status == 'ready'
    assert len(f.encoder.batches) == 2
    assert f.encoder.batches[0] == f.encoder.batches[1]
    assert f.encoder.calls == []


def test_exhausted_batch_retries_do_not_write_vectors(make_index):
    f = make_index()
    f.encoder.failures = 3
    assert build(f).status == 'failed_retryable'
    assert len(f.encoder.batches) == 2
    assert f.store.writes == []


def test_registry_batch_falls_back_to_individually_retried_legacy_provider(make_index):
    f = make_index(batch=False)
    f.encoder.failures = 1
    f.encoder.output = (2.0, 0.0, 0.0)
    result = f.encoders.encode_many([b'first', b'second'], f.contract, role='evidence')
    assert result == ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert [value for _, value, _ in f.encoder.calls] == [b'first', b'first', b'second']


def test_registry_empty_batch_and_role_guards(make_index):
    f = make_index()
    assert f.encoders.encode_many([], f.contract, role='evidence') == ()
    for role in ('invalid', 'seed'):
        with pytest.raises(ValueError):
            f.encoders.encode_many([b'evidence content 0'], f.contract, role=role)
    with pytest.raises(ConnectionError):
        EncoderRegistry().encode_many([b'evidence content 0'], f.contract, role='evidence')
    assert f.encoder.batches == []


def test_text_provider_batches_utf8_and_query_text_in_one_model_request():
    calls = []

    def embed(texts):
        calls.append(texts)
        return [[1.0, float(i + 1)] for i in range(len(texts))]

    provider = TextEmbeddingProvider(SimpleNamespace(embed=embed))
    result = provider.encode_many([b'first', 'second'], role='evidence', contract=None)
    assert result == [[1.0, 1.0], [1.0, 2.0]]
    assert calls == [['first', 'second']]
    assert provider.encode_many([], role='query', contract=None) == []
    assert len(calls) == 1


@pytest.mark.parametrize('bad', [b'\xff', '', '  ', object()])
def test_text_provider_validates_all_inputs_before_request(bad):
    calls = []
    provider = TextEmbeddingProvider(SimpleNamespace(embed=lambda texts: calls.append(texts)))
    with pytest.raises(ValueError):
        provider.encode_many(['valid', bad], role='evidence', contract=None)
    assert calls == []


@pytest.mark.parametrize('vectors', [[], [[1.0]], [[1.0], []], [[1.0], [2.0], [3.0]]])
def test_text_provider_rejects_missing_or_extra_batch_vectors(vectors):
    provider = TextEmbeddingProvider(SimpleNamespace(embed=lambda texts: vectors))
    with pytest.raises(ValueError):
        provider.encode_many(['first', 'second'], role='evidence', contract=None)


@pytest.mark.parametrize('method', ['encode', 'encode_many'])
@pytest.mark.parametrize('failure', [False, True])
def test_text_provider_times_model_request_in_thread_context(tmp_path, monkeypatch, method, failure):
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    clock = [0.0]
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])

    def embed(texts):
        clock[0] += 0.25
        if failure:
            raise TimeoutError('model timeout')
        return [[1.0, 0.0] for _ in texts]

    provider = TextEmbeddingProvider(SimpleNamespace(embed=embed))
    metrics = QueryTelemetry('embedding-test', tmp_path)
    value = 'first' if method == 'encode' else ['first', 'second']

    async def invoke():
        with metrics.activate():
            return await asyncio.to_thread(getattr(provider, method), value,
                role='evidence', contract=None)

    if failure:
        with pytest.raises(TimeoutError, match='model timeout'):
            asyncio.run(invoke())
    else:
        assert asyncio.run(invoke())
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 250.0, 'count': 1}]


def test_text_provider_records_each_transient_retry(make_index, tmp_path, monkeypatch):
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    f = make_index()
    clock, attempts = [0.0], []
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])

    def embed(texts):
        attempts.append(texts)
        clock[0] += 0.25
        if len(attempts) == 1:
            raise TimeoutError('model timeout')
        return [[1.0, 0.0, 0.0] for _ in texts]

    use_provider(f, TextEmbeddingProvider(SimpleNamespace(embed=embed)))
    metrics = QueryTelemetry('embedding-retry', tmp_path)
    with metrics.activate():
        assert len(f.encoders.encode_many(['first', 'second'], f.contract, role='evidence')) == 2
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 500.0, 'count': 2}]


def test_text_provider_works_when_optional_telemetry_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, 'xihevideo_causal_qa.app.telemetry', None)
    provider = TextEmbeddingProvider(SimpleNamespace(embed=lambda texts: [[1.0, 0.0] for _ in texts]))
    assert provider.encode('first', role='query', contract=None) == [1.0, 0.0]
    assert provider.encode_many(['first', 'second'], role='evidence', contract=None) == [
        [1.0, 0.0], [1.0, 0.0]]


def test_text_budget_flushes_without_truncating_evidence(make_index):
    f = make_index(count=5)
    f.runtime.indexer = EvidenceIndexer(f.repository, f.store, f.encoders, f.objects,
        f.artifacts.__getitem__, batch_size=32, max_batch_bytes=36)
    assert stage(f).status == 'validating'
    assert [len(values) for values, _, _ in f.encoder.batches] == [2, 2, 1]
    assert all(sum(map(len, values)) <= 36 for values, _, _ in f.encoder.batches)
    assert [value for values, _, _ in f.encoder.batches for value in values] == [
        f.objects.read(e.storage_key) for e in f.evidence]


def test_oversized_evidence_is_an_unmodified_singleton(make_index):
    f = make_index(count=2)
    f.runtime.indexer = EvidenceIndexer(f.repository, f.store, f.encoders, f.objects,
        f.artifacts.__getitem__, max_batch_bytes=1)
    assert stage(f).status == 'validating'
    assert [values for values, _, _ in f.encoder.batches] == [
        (f.objects.read(e.storage_key),) for e in f.evidence]


def test_retry_reuses_atomic_persisted_batch_after_metadata_bind_failure(make_index, monkeypatch):
    f = make_index()
    bind = f.repository.bind_vector_primary_key
    failed = False

    def fail_once(record, entry):
        nonlocal failed
        if not failed:
            failed = True
            raise TimeoutError('metadata interrupted after vector commit')
        return bind(record, entry)

    monkeypatch.setattr(f.repository, 'bind_vector_primary_key', fail_once)
    assert build(f).status == 'failed_retryable'
    assert f.repository.entries('generation-1') == ()
    assert len(f.encoder.batches) == 1
    assert len(f.store.writes[0]) == 4
    assert build(f).status == 'ready'
    assert len(f.encoder.batches) == 1
    assert len(f.store.writes) == 1
    assert len(f.repository.entries('generation-1')) == 4


def test_readback_validates_whole_batch_before_binding_any_mapping(make_index, monkeypatch):
    f = make_index()
    lookup = f.store.lookup_vector

    def corrupted(schema, key):
        row = lookup(schema, key)
        if row is not None and row['evidence_id'] == 'evidence-3':
            return dict(row, vector=[0.0, 1.0, 0.0])
        return row

    monkeypatch.setattr(f.store, 'lookup_vector', corrupted)
    assert build(f).status == 'failed'
    assert f.repository.entries('generation-1') == ()
    assert f.repository.get_active(f.scope) is None


def test_retry_batches_only_missing_vectors_in_a_partly_persisted_chunk(make_index, monkeypatch):
    f = make_index()
    f.runtime.indexer.batch_size = 1
    bind = f.repository.bind_vector_primary_key

    def interrupted(record, entry):
        raise TimeoutError('interrupted after first singleton vector')

    monkeypatch.setattr(f.repository, 'bind_vector_primary_key', interrupted)
    assert build(f).status == 'failed_retryable'
    original_vector = f.store.writes[0][0]['vector']
    monkeypatch.setattr(f.repository, 'bind_vector_primary_key', bind)
    monkeypatch.setattr(f.encoder, 'vector', lambda value: (0.0, 1.0, 0.0))
    f.runtime.indexer.batch_size = 32
    assert build(f).status == 'ready'
    assert [len(values) for values, _, _ in f.encoder.batches] == [1, 3]
    assert [row['evidence_id'] for row in f.store.writes[1]] == [
        'evidence-1', 'evidence-2', 'evidence-3']
    schema = schema_for(f.repository.get_generation('generation-1'), f.store)
    rows = {row['evidence_id']: row for row in f.store.query_rows(schema)}
    assert tuple(rows['evidence-0']['vector']) == original_vector
    assert all(rows[f'evidence-{i}']['vector'] == [0.0, 1.0, 0.0] for i in range(1, 4))


def test_late_immutable_conflict_rolls_back_batch_before_binding(make_index, monkeypatch):
    f = make_index()
    upsert = f.store.upsert_vectors

    def concurrent_write(schema, rows):
        changed = dict(rows[-1], vector=(0.0, 1.0, 0.0),
            vector_checksum=vector_checksum((0.0, 1.0, 0.0)))
        upsert(schema, (changed,))
        return upsert(schema, rows)

    monkeypatch.setattr(f.store, 'upsert_vectors', concurrent_write)
    result = build(f)
    assert result.status == 'failed'
    assert 'immutable vector projection conflict' in result.issues[0]
    schema = schema_for(f.repository.get_generation('generation-1'), f.store)
    rows = f.store.query_rows(schema)
    assert len(rows) == 1
    assert rows[0]['evidence_id'] == 'evidence-3'
    assert rows[0]['vector'] == [0.0, 1.0, 0.0]
    assert f.repository.entries('generation-1') == ()
    assert f.repository.get_active(f.scope) is None


def test_cancellation_after_batch_request_prevents_write_and_next_request(make_index):
    f = make_index(count=35)
    event = Event()

    class Cancelled(RuntimeError):
        pass

    class CancellableBatchEncoder:
        def encode(self, *args, **kwargs):
            return f.encoders.encode(*args, **kwargs)

        def encode_many(self, *args, **kwargs):
            if event.is_set():
                raise Cancelled('cancelled')
            result = f.encoders.encode_many(*args, **kwargs)
            event.set()
            if event.is_set():
                raise Cancelled('cancelled')
            return result

    f.runtime.indexer.encoders = CancellableBatchEncoder()
    result = build(f)
    assert result.status == 'failed'
    assert 'cancelled' in result.issues[0]
    assert len(f.encoder.batches) == 1
    assert f.store.writes == []
    assert f.repository.entries('generation-1') == ()


@pytest.mark.parametrize('batch_size', [2, None])
def test_app_runtime_uses_batch_setting_with_legacy_settings_default(make_index, monkeypatch, batch_size):
    f = make_index()
    settings = SimpleNamespace(embedding_model=f.contract.model_id)
    if batch_size is not None:
        settings.embedding_batch_size = batch_size
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store', lambda settings: f.store)
    runtime, contract = build_index_runtime(f.connection, f.objects, SimpleNamespace(),
        settings, root=f.root, contract=f.contract)
    assert contract == f.contract
    assert runtime.indexer.batch_size == (32 if batch_size is None else batch_size)


@pytest.mark.parametrize('method', ['encode', 'encode_many'])
@pytest.mark.parametrize('failures', [0, 1, 2])
@pytest.mark.parametrize('guarded', [False, True])
def test_embedding_timing_has_one_owner_per_physical_attempt(
        make_index, tmp_path, monkeypatch, method, failures, guarded):
    from xihevideo_causal_qa.app.query_providers import GuardedModels, QueryCancellation
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    f = make_index()
    clock, requests = [0.0], []
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])

    def embed(texts):
        requests.append(texts)
        clock[0] += 0.25
        if len(requests) <= failures:
            raise TimeoutError('controlled embedding timeout')
        return [[1.0, 0.0, 0.0] for _ in texts]

    metrics = QueryTelemetry('embedding-owner', tmp_path)
    with metrics.activate():
        models = SimpleNamespace(embed=embed)
        if guarded:
            models = GuardedModels(models, QueryCancellation(Event()))
        use_provider(f, TextEmbeddingProvider(models))
        value = 'first' if method == 'encode' else ['first', 'second']
        if failures == 2:
            with pytest.raises(TimeoutError, match='controlled embedding timeout'):
                getattr(f.encoders, method)(value, f.contract, role='evidence')
        else:
            assert getattr(f.encoders, method)(value, f.contract, role='evidence')
    attempts = min(failures + 1, 2)
    assert len(requests) == attempts
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 250.0 * attempts, 'count': attempts}]


@pytest.mark.parametrize('guarded', [False, True])
def test_contract_probe_and_evidence_batches_each_record_one_request(
        make_index, tmp_path, monkeypatch, guarded):
    from xihevideo_causal_qa.app.query_providers import GuardedModels, QueryCancellation
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    f = make_index(count=65)
    clock, requests = [0.0], []
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store', lambda settings: f.store)

    def embed(texts):
        requests.append(texts)
        clock[0] += 0.25
        return [[1.0, 0.0, 0.0] for _ in texts]

    metrics = QueryTelemetry('embedding-probe', tmp_path)
    with metrics.activate():
        models = SimpleNamespace(embed=embed)
        if guarded:
            models = GuardedModels(models, QueryCancellation(Event()))
        runtime, contract = build_index_runtime(f.connection, f.objects, models,
            SimpleNamespace(embedding_model='clip'), root=f.root)
        runtime.indexer.artifact_lookup = f.artifacts.__getitem__
        result = runtime.index_evidence_revision(f.scope, tuple(e.evidence_id for e in f.evidence),
            contract, generation='generation-1', base_index_revision='base-1')
        assert result.status == 'ready', result
        assert runtime.publish_base_index_revision(('generation-1',), None).published
    assert requests[0] == ['video evidence']
    assert list(map(len, requests)) == [1, 32, 32, 1]
    assert f.store.scans == 3
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 1000.0, 'count': 4}]


@pytest.mark.parametrize('failure', [False, True])
def test_contract_probe_times_raw_model_success_and_failure(tmp_path, monkeypatch, failure):
    from xihevideo_causal_qa.app.indexing import discover_text_contract
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    clock, requests = [0.0], []
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])

    def embed(texts):
        requests.append(texts)
        clock[0] += 0.25
        if failure:
            raise TimeoutError('contract probe timeout')
        return [[1.0, 0.0, 0.0]]

    metrics = QueryTelemetry('contract-probe', tmp_path)
    with metrics.activate():
        if failure:
            with pytest.raises(TimeoutError, match='contract probe timeout'):
                discover_text_contract(SimpleNamespace(embed=embed), SimpleNamespace(embedding_model='clip'))
        else:
            assert discover_text_contract(SimpleNamespace(embed=embed),
                SimpleNamespace(embedding_model='clip')).dimension == 3
    assert requests == [['video evidence']]
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 250.0, 'count': 1}]


def test_guarded_model_created_before_telemetry_still_records_embedding(tmp_path, monkeypatch):
    from xihevideo_causal_qa.app.query_providers import GuardedModels, QueryCancellation
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    clock = [0.0]
    monkeypatch.setattr('xihevideo_causal_qa.app.telemetry.monotonic', lambda: clock[0])

    def embed(texts):
        clock[0] += 0.25
        return [[1.0, 0.0] for _ in texts]

    models = GuardedModels(SimpleNamespace(embed=embed), QueryCancellation(Event()))
    metrics = QueryTelemetry('late-embedding-context', tmp_path)
    with metrics.activate():
        assert TextEmbeddingProvider(models).encode('query', role='query', contract=None)
    assert metrics.snapshot()['stages'] == [
        {'name': 'model.embedding', 'total_ms': 250.0, 'count': 1}]


@contextmanager
def trace_vector_sql(store):
    statements = []
    store.connection.set_trace_callback(statements.append)
    try:
        yield statements
    finally:
        store.connection.set_trace_callback(None)


def vector_sql_counts(statements):
    statements = [' '.join(statement.upper().split()) for statement in statements]
    commands = Counter(statement.split()[0] for statement in statements)
    schema_dml = sum(statement.startswith(('INSERT ', 'UPDATE ', 'DELETE ', 'REPLACE '))
        and any(table in statement for table in ('VECTOR_COLLECTIONS', 'VECTOR_PARTITIONS'))
        for statement in statements)
    return commands['BEGIN'], commands['COMMIT'], commands['ROLLBACK'], schema_dml


def test_local_batch_counts_actual_sql_transactions_and_schema_dml(make_index):
    f = make_index(count=65)
    with trace_vector_sql(f.store) as statements:
        assert stage(f).status == 'validating'
    # One lazy schema initialization, then three atomic vector batches.
    assert vector_sql_counts(statements) == (4, 4, 0, 8)
    assert [len(rows) for rows in f.store.writes] == [32, 32, 1]
    assert len(f.store.lookups) == 130
    assert f.store.scans == 0


def test_local_resume_uses_no_vector_database_write_transactions(make_index):
    f = make_index(count=65)
    assert stage(f).status == 'validating'
    f.encoder.batches.clear()
    f.store.writes.clear()
    with trace_vector_sql(f.store) as statements:
        assert stage(f).status == 'validating'
    assert f.encoder.batches == []
    assert f.store.writes == []
    assert vector_sql_counts(statements) == (0, 0, 0, 0)
    assert all(statement.lstrip().upper().startswith('SELECT ') for statement in statements)


@pytest.mark.parametrize('missing', ['collection', 'partition'])
def test_lookup_initializes_missing_schema_once(make_index, missing):
    f = make_index()
    schema = build_milvus_schema(scope=f.scope, contract=f.contract,
        generation_id='generation-1', database=f.store.database)
    if missing == 'partition':
        f.store.ensure_collection(replace(schema, partition='previous-partition', generation_id='previous'))
    with trace_vector_sql(f.store) as initial:
        assert f.store.lookup_vector(schema, 'missing-vector') is None
    assert vector_sql_counts(initial) == (1, 1, 0, 2)
    with trace_vector_sql(f.store) as repeated:
        assert f.store.lookup_vector(schema, 'missing-vector') is None
        f.store.require_loaded(schema)
    assert vector_sql_counts(repeated) == (0, 0, 0, 0)


def test_initialized_exact_lookup_works_on_query_only_connection(make_index):
    f = make_index()
    assert stage(f).status == 'validating'
    schema = schema_for(f.repository.get_generation('generation-1'), f.store)
    key = f.repository.entries('generation-1')[0].primary_key
    f.store.connection.execute('PRAGMA query_only=ON')
    try:
        with trace_vector_sql(f.store) as statements:
            assert f.store.lookup_vector(schema, key)['milvus_primary_key'] == key
            assert f.store.lookup_vector(schema, 'missing-vector') is None
    finally:
        f.store.connection.execute('PRAGMA query_only=OFF')
    assert vector_sql_counts(statements) == (0, 0, 0, 0)
    assert all(statement.lstrip().upper().startswith('SELECT ') for statement in statements)


@pytest.mark.parametrize('damage', ['signature', 'generation', 'contract', 'database'])
def test_exact_lookup_revalidates_immutable_schema_without_writes(make_index, damage):
    f = make_index()
    assert stage(f).status == 'validating'
    schema = schema_for(f.repository.get_generation('generation-1'), f.store)
    key = f.repository.entries('generation-1')[0].primary_key
    assert f.store.lookup_vector(schema, key) is not None
    if damage == 'signature':
        with f.store.connection:
            f.store.connection.execute('UPDATE vector_collections SET signature=?', ('corrupt',))
    elif damage == 'generation':
        with f.store.connection:
            f.store.connection.execute('UPDATE vector_partitions SET generation=?', ('foreign',))
    elif damage == 'contract':
        schema = replace(schema, contract=replace(schema.contract, dimension=4))
    else:
        schema = replace(schema, database='foreign')
    with trace_vector_sql(f.store) as statements:
        with pytest.raises(ValueError, match='(schema|generation|database)'):
            f.store.lookup_vector(schema, key)
    assert vector_sql_counts(statements) == (0, 0, 0, 0)
