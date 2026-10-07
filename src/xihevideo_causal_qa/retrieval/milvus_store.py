"""MilvusClient adapter; injected clients implement the same public SDK methods."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from xihevideo_causal_qa.retrieval.encoders import validate_vector, vector_checksum
from xihevideo_causal_qa.retrieval.milvus_schema import MilvusSchema, json_string


METRICS = {'cosine': 'COSINE', 'inner_product': 'IP', 'l2': 'L2'}


@dataclass(frozen=True, slots=True)
class MilvusHit:
    primary_key: str
    raw_score: float
    metadata: dict


@dataclass(frozen=True, slots=True)
class UpsertReport:
    count: int
    primary_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MilvusHealth:
    healthy: bool
    generation_id: str
    issues: tuple[str, ...] = ()


class MilvusStore:
    def __init__(self, client=None, *, uri=None, token=None, database='default', timeout=10.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('positive finite Milvus timeout required')
        self._datatypes = {'VARCHAR': 21, 'FLOAT_VECTOR': 101, 'INT64': 5}
        if client is None:
            if not isinstance(uri, str) or not uri.startswith(('http://', 'https://', 'grpc://')):
                raise ValueError('a remote Milvus URI is required')
            try:
                from pymilvus import MilvusClient, DataType
            except ImportError as exc:
                raise RuntimeError('install optional pymilvus for the Milvus adapter') from exc
            self._datatypes = {key: getattr(DataType, key) for key in self._datatypes}
            client = MilvusClient(uri=uri, token=token or '', db_name=database, timeout=timeout)
        self.client = client
        self.database = database
        self.timeout = timeout

    def ensure_collection(self, schema: MilvusSchema):
        if schema.database != self.database:
            raise ValueError('Milvus database mismatch')
        if not self.client.has_collection(collection_name=schema.collection, timeout=self.timeout):
            raw = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            for spec in schema.fields():
                field = dict(spec)
                field['datatype'] = self._datatypes[field['datatype']]
                raw.add_field(**field)
            params = self.client.prepare_index_params()
            params.add_index(field_name=schema.vector_field, index_name='vector_ann', index_type='AUTOINDEX', metric_type=METRICS[schema.contract.metric], params={})
            self.client.create_collection(collection_name=schema.collection, schema=raw, index_params=params, consistency_level='Strong', timeout=self.timeout)
        self.validate_schema(schema)
        if not self.client.has_partition(collection_name=schema.collection, partition_name=schema.partition, timeout=self.timeout):
            self.client.create_partition(collection_name=schema.collection, partition_name=schema.partition, timeout=self.timeout)
        return schema

    def validate_schema(self, schema):
        description = self.client.describe_collection(collection_name=schema.collection, timeout=self.timeout)
        if description.get('enable_dynamic_field', False):
            raise ValueError('Milvus dynamic schema is forbidden')
        fields = {field.get('field_name', field.get('name')): field for field in description['fields']}
        for spec in schema.fields():
            field = fields.get(spec['field_name'])
            if field is None or int(field.get('type', field.get('datatype', -1))) != int(self._datatypes[spec['datatype']]):
                raise ValueError('Milvus field schema mismatch')
            if 'dim' in spec and int(field.get('params', {}).get('dim', field.get('dim', 0))) != spec['dim']:
                raise ValueError('Milvus vector dimension mismatch')
            if spec.get('is_primary') and not field.get('is_primary', False):
                raise ValueError('Milvus primary key mismatch')
        index = self.client.describe_index(collection_name=schema.collection, index_name='vector_ann', timeout=self.timeout)
        if index.get('metric_type') != METRICS[schema.contract.metric] or index.get('field_name') != schema.vector_field:
            raise ValueError('Milvus index metric mismatch')
        if index.get('index_type') != 'AUTOINDEX':
            raise ValueError('Milvus ANN type mismatch')

    def upsert_vectors(self, schema: MilvusSchema, rows):
        values = []
        for row in rows:
            if set(row) != {f['field_name'] for f in schema.fields()}:
                raise ValueError('vector row schema mismatch')
            if row['index_generation'] != schema.generation_id or any(row[name] != getattr(schema.contract, name) for name in ('channel', 'model_id', 'model_version', 'dimension', 'normalization', 'metric', 'similarity_contract_id')):
                raise ValueError('vector generation contract mismatch')
            vector = validate_vector(row[schema.vector_field], schema.contract)
            if row['vector_checksum'] != vector_checksum(vector) or row['status'] != 'ready':
                raise ValueError('vector checksum or status mismatch')
            values.append(dict(row, **{schema.vector_field: list(vector)}))
        keys = tuple(row['milvus_primary_key'] for row in values)
        if len(set(keys)) != len(keys) or not keys:
            raise ValueError('duplicate or empty vector projection')
        self.ensure_collection(schema)
        result = self.client.upsert(collection_name=schema.collection, partition_name=schema.partition, data=values, timeout=self.timeout)
        if result.get('upsert_count') != len(values):
            raise ValueError('partial Milvus upsert')
        self.client.flush(collection_name=schema.collection, timeout=self.timeout)
        self.client.load_collection(collection_name=schema.collection, timeout=self.timeout)
        return UpsertReport(len(values), keys)

    def require_loaded(self, schema):
        self.validate_schema(schema)
        state = self.client.get_load_state(collection_name=schema.collection, partition_name=schema.partition, timeout=self.timeout)['state']
        if str(state).lower() not in ('loaded', 'loadstate.loaded', '3'):
            raise ConnectionError('collection_not_loaded')

    def search_vectors(self, schema, query_vector, scope, *, base_index_revision, allowed_keys, span, limit):
        if not allowed_keys:
            return ()
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 16384:
            raise ValueError('Milvus probe exceeds supported resource bounds')
        self.require_loaded(schema)
        vector = validate_vector(query_vector, schema.contract)
        expression = schema.expression(scope, base_index_revision)
        expression += f' and milvus_primary_key in {json_string(sorted(set(allowed_keys)))}'
        expression += f' and global_start_ms >= {span.start_ms} and global_end_ms <= {span.end_ms}'
        result = self.client.search(
            collection_name=schema.collection, partition_names=[schema.partition], data=[list(vector)],
            anns_field=schema.vector_field, limit=limit,
            search_params={'metric_type': METRICS[schema.contract.metric], 'params': {}},
            filter=expression, output_fields=[f['field_name'] for f in schema.fields() if f['field_name'] != schema.vector_field],
            consistency_level='Strong', timeout=self.timeout,
        )
        if len(result) != 1 or len(result[0]) > limit:
            raise ValueError('malformed Milvus result')
        expected = schema.filter_values(scope, base_index_revision)
        hits = []
        for hit in result[0]:
            if not isinstance(hit, Mapping):
                raise ValueError('malformed Milvus hit')
            entity = hit.get('entity')
            if entity is None:
                entity = {key: value for key, value in hit.items()
                    if key not in ('distance', 'score', 'id')}
            primary_value = hit.get('id', entity.get('milvus_primary_key'))
            if primary_value is None:
                raise ValueError('Milvus hit has no primary key')
            primary_key = str(primary_value)
            if hit.get('milvus_primary_key', primary_key) != primary_key:
                raise ValueError('conflicting Milvus primary keys')
            if primary_key not in allowed_keys or entity.get('milvus_primary_key') != primary_key or any(entity.get(k) != v for k, v in expected.items()):
                raise ValueError('cross-scope or unregistered Milvus hit')
            if not span.start_ms <= entity['global_start_ms'] < entity['global_end_ms'] <= span.end_ms:
                raise ValueError('Milvus hit outside frozen search span')
            raw = float(hit['distance'])
            if not math.isfinite(raw):
                raise ValueError('non-finite Milvus score')
            hits.append(MilvusHit(primary_key, raw, dict(entity)))
        if len({h.primary_key for h in hits}) != len(hits):
            raise ValueError('duplicate Milvus hit')
        return tuple(hits)

    def health_check(self, schema):
        try:
            self.require_loaded(schema)
        except Exception as exc:
            return MilvusHealth(False, schema.generation_id, (f'milvus_health:{type(exc).__name__}',))
        return MilvusHealth(True, schema.generation_id)

    def query_rows(self, schema):
        # Inspect the complete partition, including corrupt generation/scope fields.
        iterator = self.client.query_iterator(collection_name=schema.collection, partition_names=[schema.partition],
            filter='', batch_size=1000, output_fields=[f['field_name'] for f in schema.fields()],
            consistency_level='Strong', timeout=self.timeout)
        rows = []
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            iterator.close()
        return tuple(rows)
