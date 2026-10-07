"""Inspectable Milvus SDK double; never installed as a production fallback."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.events.observation import EvidenceSpan
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from tests.media.test_revision_scope_contract import make_scope
from tests.retrieval.test_query_seed_contract import make_policy, make_snapshot


class FakeSchema:
    def __init__(self):
        self.fields = []

    def add_field(self, **kwargs):
        self.fields.append(kwargs)


class FakeIndex:
    def __init__(self):
        self.items = []

    def add_index(self, **kwargs):
        self.items.append(kwargs)


class FakeIterator:
    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def next(self):
        rows, self.rows = self.rows[:1000], self.rows[1000:]
        return rows

    def close(self):
        self.closed = True


def matches(row, expression):
    # The double accepts only the conjunction grammar emitted by the adapter.
    if not expression:
        return True
    clauses = re.split(r' and (?=[a-z_]+ (?:==|>=|<=|in))', expression)
    for clause in clauses:
        match = re.fullmatch(r'([a-z_]+) (==|>=|<=|in) (.+)', clause)
        if not match:
            raise AssertionError(f"unexpected filter: {expression}")
        key, op, literal = match.groups()
        value = json.loads(literal)
        actual = row.get(key)
        if op == '==' and actual != value:
            return False
        if op == 'in' and actual not in value:
            return False
        if op == '>=' and actual < value:
            return False
        if op == '<=' and actual > value:
            return False
    return True


class FakeMilvusClient:
    def __init__(self):
        self.collections = {}
        self.calls = []
        self.loaded = True
        self.fail = None
        self.inject_hit = None
        self.scores = {}

    def _call(self, name, kwargs):
        self.calls.append((name, kwargs))
        if self.fail == name:
            raise TimeoutError(f"injected {name} timeout")

    def create_schema(self, **kwargs):
        self._call('create_schema', kwargs)
        return FakeSchema()

    def prepare_index_params(self):
        return FakeIndex()

    def has_collection(self, **kwargs):
        self._call('has_collection', kwargs)
        return kwargs['collection_name'] in self.collections

    def create_collection(self, **kwargs):
        self._call('create_collection', kwargs)
        self.collections[kwargs['collection_name']] = {
            'schema': kwargs['schema'], 'index': kwargs['index_params'],
            'partitions': {},
        }

    def describe_collection(self, **kwargs):
        self._call('describe_collection', kwargs)
        schema = self.collections[kwargs['collection_name']]['schema']
        return {'fields': [dict(f, type=f['datatype'], params={
            k: v for k, v in f.items() if k in ('dim', 'max_length')
        }) for f in schema.fields], 'enable_dynamic_field': False}

    def describe_index(self, **kwargs):
        self._call('describe_index', kwargs)
        return self.collections[kwargs['collection_name']]['index'].items[0]

    def has_partition(self, **kwargs):
        self._call('has_partition', kwargs)
        return kwargs['partition_name'] in self.collections[kwargs['collection_name']]['partitions']

    def create_partition(self, **kwargs):
        self._call('create_partition', kwargs)
        self.collections[kwargs['collection_name']]['partitions'][kwargs['partition_name']] = {}

    def upsert(self, **kwargs):
        self._call('upsert', kwargs)
        rows = self.collections[kwargs['collection_name']]['partitions'][kwargs['partition_name']]
        for row in kwargs['data']:
            rows[row['milvus_primary_key']] = dict(row)
        return {'upsert_count': len(kwargs['data'])}

    def flush(self, **kwargs):
        self._call('flush', kwargs)

    def load_collection(self, **kwargs):
        self._call('load_collection', kwargs)

    def get_load_state(self, **kwargs):
        self._call('get_load_state', kwargs)
        return {'state': 'Loaded' if self.loaded else 'NotLoad'}

    def _rows(self, kwargs):
        partitions = self.collections[kwargs['collection_name']]['partitions']
        return [dict(row) for name in kwargs.get('partition_names', partitions)
                for row in partitions[name].values()
                if matches(row, kwargs['filter'])]

    def query_iterator(self, **kwargs):
        self._call('query_iterator', kwargs)
        return FakeIterator(self._rows(kwargs))

    def search(self, **kwargs):
        self._call('search', kwargs)
        rows = self._rows(kwargs)
        if self.inject_hit is not None:
            rows = [self.inject_hit]
        hits = [dict(id=r['milvus_primary_key'], entity={k:r[k] for k in kwargs['output_fields']},
                     distance=self.scores.get(r['evidence_id'], 0.9)) for r in rows]
        reverse = kwargs['search_params']['metric_type'] != 'L2'
        hits.sort(key=lambda h: (-h['distance'] if reverse else h['distance'], h['id']))
        return [hits[:kwargs['limit']]]

    @property
    def rows(self):
        return [r for c in self.collections.values() for p in c['partitions'].values()
                for r in p.values()]


class RecordingEncoder:
    def __init__(self):
        self.calls = []
        self.output = (1.0, 0.0, 0.0)
        self.failures = 0

    def encode(self, value, *, role, contract):
        self.calls.append((role, value, contract))
        if self.failures:
            self.failures -= 1
            raise TimeoutError('encoder timed out')
        return self.output


def setup_index(path=':memory:', *, count=1, modality='frame', channel='frame_visual', allow_seed_encoding=False):
    from xihevideo_causal_qa.retrieval.encoders import EncoderContract, EncoderRegistry
    from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
    from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
    from xihevideo_causal_qa.storage.index_repository import IndexRepository

    connection = sqlite3.connect(path)
    connection.execute('PRAGMA foreign_keys = ON')
    MigrationRunner().apply(connection)
    scope = make_scope()
    connection.execute('INSERT INTO processing_policy_snapshots VALUES(?,?,?,?,?,?)',
        ('vector-policy','1','{}','policy-digest','sampling-digest','2026-10-07'))
    connection.execute('INSERT INTO original_videos(tenant_id,organization_id,video_id,created_at,updated_at) VALUES(?,?,?,?,?)',
        (scope.tenant_id,scope.organization_id,scope.video_id,'2026-10-07','2026-10-07'))
    connection.execute('''INSERT INTO original_video_revisions(revision_id,tenant_id,organization_id,video_id,
        source_checksum,storage_checksum,media_fingerprint,timeline_version,policy_snapshot_id,
        policy_config_hash,sampling_profile_hash,storage_key,duration_ms,source_timebase,status,
        provenance_json,created_at,status_updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
        (scope.revision_id,scope.tenant_id,scope.organization_id,scope.video_id,scope.source_checksum,
         scope.source_checksum,'sha256:media-a',scope.timeline_version,'vector-policy','policy-digest',
         'sampling-digest','source/video',60000,'1/1000','active','["fixture"]','2026-10-07','2026-10-07'))
    connection.commit()
    occurrences = OccurrenceRepository(connection)
    objects = InMemoryObjectStore()
    artifacts = {}
    evidence = []
    for i in range(count):
        payload = f'evidence content {i}'.encode()
        digest = 'sha256:' + hashlib.sha256(payload).hexdigest()
        artifact = ArtifactRef.create(
            kind=ArtifactKind.EVIDENCE, scope=scope, storage_key=f'evidence/{i}',
            content_digest=digest, size_bytes=len(payload), media_type='text/plain',
            source_refs=('source:1',), provenance=('fixture',),
            created_at=datetime.now(timezone.utc),
        )
        objects.put(artifact.storage_key, payload)
        artifacts[artifact.artifact_id] = artifact
        evidence.append(EvidenceSpan(
            evidence_id=f'evidence-{i}', artifact_id=artifact.artifact_id,
            storage_key=artifact.storage_key, source_digest=digest, modality=modality,
            video_id=scope.video_id, original_video_revision_id=scope.revision_id,
            global_start_ms=1000 + i * 3000, global_end_ms=2000 + i * 3000,
            source_model='observer', model_version='1', source_schema_version='1',
            root_family_seed=f'family-{i}', root_evidence_family_id=f'family-{i}',
            timestamp_mapping_version='pts-v1', timeline_version=scope.timeline_version,
            source_checksum=scope.source_checksum, provenance=('fixture',),
        ))
    occurrences.append_evidence_spans(tuple(evidence))
    contract = EncoderContract(channel, 'clip', '1', 3, 'l2', 'cosine', 'clip-v1', (modality,), allow_seed_encoding)
    encoder = RecordingEncoder()
    encoders = EncoderRegistry()
    encoders.register(contract, encoder)
    client = FakeMilvusClient()
    store = MilvusStore(client)
    repository = IndexRepository(connection)
    root = create_phase0_authority_root(root_id='vector-test-root', provenance=('fixture',))
    runtime = VectorIndexRuntime(repository, store, encoders, objects, artifacts.__getitem__, root)
    return SimpleNamespace(**locals(), policy=make_policy(), snapshot=make_snapshot())


def build(fixture, generation='generation-1', base='base-1', expected=None):
    result = fixture.runtime.index_evidence_revision(
        fixture.scope, tuple(e.evidence_id for e in fixture.evidence), fixture.contract,
        generation=generation, base_index_revision=base,
    )
    if result.status == 'ready':
        publication = fixture.runtime.publish_base_index_revision((generation,), expected)
        assert publication.published, publication
    return result
