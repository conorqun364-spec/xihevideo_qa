"""Persistent scoped vector search using SQLite transactions and sqlite-vec."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import struct
from uuid import uuid4
from functools import wraps
from threading import RLock

import sqlite_vec

from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.retrieval.encoders import validate_vector, vector_checksum
from xihevideo_causal_qa.retrieval.milvus_store import MilvusHit, MilvusHealth, UpsertReport


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self,*args,**kwargs)
    return call


def _inner_product(left, right):
    if len(left)!=len(right) or len(left)%4:
        raise ValueError('vector dimension mismatch')
    return math.fsum(a[0]*b[0] for a,b in zip(struct.iter_unpack('<f',left),struct.iter_unpack('<f',right)))


class SQLiteVectorStore:
    """One connection per runtime; vector payloads stay out of the metadata DB.

    The legacy schema/primary-key names are retained so immutable index
    manifests, checksum validation and historical snapshots remain compatible.
    """

    database = 'default'
    search_provenance = 'sqlite-vec:scoped_exact'
    index_type = 'FLAT'

    def __init__(self, path, *, timeout=10.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('positive finite SQLite timeout required')
        if not str(path).strip() or str(path) == ':memory:':
            raise ValueError('a persistent vector database path is required')
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.connection = sqlite3.connect(self.path, timeout=timeout,check_same_thread=False)
        # Preserve the runtime's existing client.close() ownership contract.
        self.client = self
        try:
            self.connection.enable_load_extension(True)
            try:
                sqlite_vec.load(self.connection)
            finally:
                self.connection.enable_load_extension(False)
            self.connection.create_function('vector_inner_product',2,_inner_product,deterministic=True)
            self.connection.execute('PRAGMA foreign_keys=ON')
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA synchronous=FULL')
            with self.connection:
                self.connection.executescript('''
                    CREATE TABLE IF NOT EXISTS vector_store_identity (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS vector_collections (
                        collection TEXT PRIMARY KEY, signature TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS vector_partitions (
                        collection TEXT NOT NULL REFERENCES vector_collections(collection),
                        partition TEXT NOT NULL, generation TEXT NOT NULL,
                        PRIMARY KEY(collection, partition));
                    CREATE TABLE IF NOT EXISTS vectors (
                        collection TEXT NOT NULL, partition TEXT NOT NULL, primary_key TEXT NOT NULL,
                        metadata TEXT NOT NULL CHECK(json_valid(metadata)),
                        vector BLOB NOT NULL, norm REAL NOT NULL,
                        PRIMARY KEY(collection, partition, primary_key),
                        FOREIGN KEY(collection, partition) REFERENCES vector_partitions(collection, partition));
                ''')
                self.connection.execute('INSERT OR IGNORE INTO vector_store_identity VALUES(1,?)',(uuid4().hex,))
            self.identity = self.connection.execute('SELECT value FROM vector_store_identity WHERE id=1').fetchone()[0]
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @_serialized
    def close(self):
        self.connection.close()

    @_serialized
    def check_available(self):
        if not self.connection.execute('SELECT vec_version()').fetchone()[0]:
            raise RuntimeError('vector extension unavailable')
        # A short rolled-back write verifies the actual persistent database.
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            self.connection.execute('UPDATE vector_collections SET signature=signature WHERE 0')
            distance = self.connection.execute("SELECT vec_distance_cosine('[1,0]', '[1,0]')").fetchone()[0]
            if distance != 0:
                raise RuntimeError('vector extension self-check failed')
        finally:
            self.connection.rollback()

    @staticmethod
    def _signature(schema):
        return canonical_json(dict(contract=schema.contract, fields=schema.fields(),
            schema_version=schema.schema_version, vector_field=schema.vector_field))

    def _ensure(self, schema):
        if schema.database != self.database:
            raise ValueError('vector database mismatch')
        signature = self._signature(schema)
        self.connection.execute('INSERT OR IGNORE INTO vector_collections VALUES (?,?)',
            (schema.collection, signature))
        self.validate_schema(schema)
        self.connection.execute('INSERT OR IGNORE INTO vector_partitions VALUES (?,?,?)',
            (schema.collection, schema.partition, schema.generation_id))
        self.require_loaded(schema)

    @_serialized
    def ensure_collection(self, schema):
        with self.connection:
            self._ensure(schema)
        return schema

    @_serialized
    def validate_schema(self, schema):
        row = self.connection.execute('SELECT signature FROM vector_collections WHERE collection=?',
            (schema.collection,)).fetchone()
        if schema.database != self.database or row is None or row[0] != self._signature(schema):
            raise ValueError('local vector schema missing or incompatible')

    @_serialized
    def require_loaded(self, schema):
        self.validate_schema(schema)
        row = self.connection.execute('SELECT generation FROM vector_partitions WHERE collection=? AND partition=?',
            (schema.collection, schema.partition)).fetchone()
        if row is None or row[0] != schema.generation_id:
            raise ValueError('local vector generation missing or incompatible')

    @staticmethod
    def _validate_row(schema, row):
        if set(row) != {field['field_name'] for field in schema.fields()}:
            raise ValueError('vector row schema mismatch')
        if row['index_generation'] != schema.generation_id or any(
                row[name] != getattr(schema.contract, name) for name in (
                    'channel','model_id','model_version','dimension','normalization','metric','similarity_contract_id')):
            raise ValueError('vector generation contract mismatch')
        for field in schema.fields():
            value = row[field['field_name']]
            if field['datatype'] == 'VARCHAR' and (not isinstance(value,str) or not value or len(value)>field['max_length']):
                raise ValueError('invalid vector metadata string')
            if field['datatype'] == 'INT64' and (type(value) is not int or not -(2**63)<=value<2**63):
                raise ValueError('invalid vector metadata integer')
        if not 0 <= row['global_start_ms'] < row['global_end_ms']:
            raise ValueError('invalid vector time interval')
        vector = validate_vector(row[schema.vector_field], schema.contract)
        norm = math.sqrt(math.fsum(v*v for v in vector))
        if schema.contract.metric == 'cosine' and not norm:
            raise ValueError('cosine requires nonzero vectors')
        if row['status'] != 'ready' or row['vector_checksum'] != vector_checksum(vector):
            raise ValueError('vector checksum or status mismatch')
        return vector, norm

    @_serialized
    def upsert_vectors(self, schema, rows):
        values, keys = [], []
        for row in rows:
            vector, norm = self._validate_row(schema,row)
            key = row['milvus_primary_key']
            metadata = {k:v for k,v in row.items() if k != schema.vector_field}
            values.append((schema.collection,schema.partition,key,canonical_json(metadata),
                struct.pack(f'<{len(vector)}f',*vector),norm))
            keys.append(key)
        if not keys or len(keys) != len(set(keys)):
            raise ValueError('duplicate or empty vector projection')
        with self.connection:
            self.connection.execute('BEGIN IMMEDIATE')
            self._ensure(schema)
            for value in values:
                old=self.connection.execute('SELECT metadata,vector,norm FROM vectors WHERE collection=? AND partition=? AND primary_key=?',value[:3]).fetchone()
                if old is not None and old!=value[3:]:
                    raise ValueError('immutable vector projection conflict')
                self.connection.execute('INSERT OR IGNORE INTO vectors VALUES(?,?,?,?,?,?)',value)
        return UpsertReport(len(keys),tuple(keys))

    @_serialized
    def lookup_vector(self, schema, key):
        if schema.database != self.database:
            raise ValueError('vector database mismatch')
        stored = self.connection.execute('''SELECT c.signature,p.generation
            FROM vector_collections c LEFT JOIN vector_partitions p
            ON p.collection=c.collection AND p.partition=? WHERE c.collection=?''',
            (schema.partition,schema.collection)).fetchone()
        if stored is not None:
            if stored[0] != self._signature(schema):
                raise ValueError('local vector schema missing or incompatible')
            if stored[1] is not None and stored[1] != schema.generation_id:
                raise ValueError('local vector generation missing or incompatible')
        # Preserve lazy creation, but initialized lookups never take a writer lock.
        if stored is None or stored[1] is None:
            self.ensure_collection(schema)
        row=self.connection.execute('SELECT metadata,vector FROM vectors WHERE collection=? AND partition=? AND primary_key=?',
            (schema.collection,schema.partition,key)).fetchone()
        if row is None:
            return None
        result=dict(json.loads(row[0]),**{schema.vector_field:list(struct.unpack(f'<{schema.contract.dimension}f',row[1]))})
        self._validate_row(schema,result)
        return result

    @_serialized
    def query_rows(self, schema):
        self.require_loaded(schema)
        stored = self.connection.execute('SELECT metadata,vector FROM vectors WHERE collection=? AND partition=? ORDER BY primary_key',
            (schema.collection,schema.partition)).fetchall()
        rows = []
        for metadata, blob in stored:
            row = dict(json.loads(metadata), **{schema.vector_field:list(struct.unpack(f'<{schema.contract.dimension}f',blob))})
            self._validate_row(schema,row)
            rows.append(row)
        return tuple(rows)

    @_serialized
    def search_vectors(self, schema, query_vector, scope, *, base_index_revision, allowed_keys, span, limit):
        if not allowed_keys:
            return ()
        if type(limit) is not int or not 1<=limit<=16384:
            raise ValueError('vector probe exceeds supported resource bounds')
        self.require_loaded(schema)
        vector = validate_vector(query_vector,schema.contract)
        norm = math.sqrt(math.fsum(v*v for v in vector))
        if schema.contract.metric == 'cosine' and not norm:
            raise ValueError('cosine requires nonzero query vector')
        blob = struct.pack(f'<{len(vector)}f',*vector)
        expected = schema.filter_values(scope,base_index_revision)
        clauses = ['collection=?','partition=?','primary_key IN (SELECT value FROM json_each(?))']
        params = [schema.collection,schema.partition,canonical_json(sorted(set(allowed_keys)))]
        for field,value in expected.items():
            clauses.append('json_extract(metadata,?)=?')
            params.extend((f'$.{field}',value))
        clauses.extend(["json_extract(metadata,'$.global_start_ms')>=?", "json_extract(metadata,'$.global_end_ms')<=?"])
        params.extend((span.start_ms,span.end_ms))
        metric = schema.contract.metric
        if metric == 'l2':
            distance, score_args = 'vec_distance_L2(vector,?)', [blob]
            score, order = 'distance*distance', 'ASC'
        elif metric == 'inner_product':
            distance,score_args='vector_inner_product(vector,?)',[blob]
            score,order='distance','DESC'
        else:
            distance, score_args = 'CASE WHEN norm=0 OR ?=0 THEN 0 ELSE (1-vec_distance_cosine(vector,?)) END', [norm,blob]
            score, order = 'distance', 'DESC'
        sql = f'''WITH candidates AS (SELECT primary_key,metadata,norm,{distance} AS distance
            FROM vectors WHERE {' AND '.join(clauses)})
            SELECT primary_key,metadata,{score} AS raw_score FROM candidates
            ORDER BY raw_score {order},primary_key LIMIT ?'''
        args = [*score_args,*params,limit]
        hits = []
        for key,metadata,raw in self.connection.execute(sql,args):
            value = json.loads(metadata)
            if key not in allowed_keys or value.get('milvus_primary_key') != key or any(value.get(k)!=v for k,v in expected.items()):
                raise ValueError('cross-scope or unregistered vector hit')
            if not span.start_ms<=value['global_start_ms']<value['global_end_ms']<=span.end_ms or raw is None or not math.isfinite(raw):
                raise ValueError('invalid vector hit score or interval')
            hits.append(MilvusHit(key,float(raw),value))
        return tuple(hits)

    def health_check(self, schema):
        try:
            self.require_loaded(schema)
        except Exception as exc:
            return MilvusHealth(False,schema.generation_id,(f'local_vector_health:{type(exc).__name__}',))
        return MilvusHealth(True,schema.generation_id)
