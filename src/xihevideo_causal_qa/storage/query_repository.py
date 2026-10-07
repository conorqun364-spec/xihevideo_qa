"""Immutable query audit records. JSON replay never reissues fact authority."""
import json

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class QueryRepository:
    def __init__(self, connection):
        self.connection = connection

    def freeze(self, snapshot, config):
        values = (snapshot.run_id, snapshot.query_snapshot_id, snapshot.digest(), config.digest(),
                  canonical_json(snapshot), canonical_json(config))
        row = self.connection.execute('SELECT snapshot_digest, config_digest FROM causal_query_snapshots WHERE run_id=?', (snapshot.run_id,)).fetchone()
        if row is not None:
            if tuple(row) != values[2:4]:
                raise ContractError(ErrorCode.CAS_CONFLICT, 'query snapshot or rollout config changed during execution')
            return
        with self.connection:
            self.connection.execute('INSERT INTO causal_query_snapshots VALUES (?,?,?,?,?,?)', values)

    def put(self, run_id, kind, record_id, payload):
        digest = sha256_digest(payload)
        row = self.connection.execute('SELECT content_digest FROM causal_query_records WHERE run_id=? AND record_kind=? AND record_id=?', (run_id, kind, record_id)).fetchone()
        if row is not None:
            if row[0] != digest:
                raise ContractError(ErrorCode.CAS_CONFLICT, 'immutable query record changed')
            return digest
        with self.connection:
            self.connection.execute('INSERT INTO causal_query_records VALUES (?,?,?,?,?)',
                (run_id, kind, record_id, digest, canonical_json(payload)))
        return digest

    def get(self, run_id, kind, record_id):
        row = self.connection.execute('SELECT content_digest, payload_json FROM causal_query_records WHERE run_id=? AND record_kind=? AND record_id=?', (run_id, kind, record_id)).fetchone()
        if row is None:
            raise KeyError(record_id)
        payload = json.loads(row[1])
        if sha256_digest(payload) != row[0]:
            raise ContractError(ErrorCode.REPLAY_INCOMPLETE, 'query record digest mismatch')
        return payload

    def list_records(self, run_id, kind):
        ids = self.connection.execute('SELECT record_id FROM causal_query_records WHERE run_id=? AND record_kind=? ORDER BY record_id', (run_id, kind)).fetchall()
        return tuple(self.get(run_id, kind, row[0]) for row in ids)
