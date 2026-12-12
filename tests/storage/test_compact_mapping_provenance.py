import json
import sqlite3
from dataclasses import replace

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
from xihevideo_causal_qa.runtime.errors import ContractError
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from tests.media.test_integration_revision_timeline import CREATED_AT, create_revision, make_service


@pytest.fixture
def mapping_store(tmp_path):
    connection = sqlite3.connect(':memory:')
    paths = {}
    service, policy = make_service(connection, paths)
    record = create_revision(service, tmp_path, paths, 'compact', b'immutable source')
    repository = MediaRepository(connection, storage_checksum_reader=lambda key: record.revision.source_checksum)
    def make(count):
        return build_pts_mapping(tuple(RawTimestamp(0, index * 3000, '1/90000', 3000)
                                       for index in range(count)), record.revision, policy=policy)
    yield connection, repository, record, make
    connection.close()


def stored_rows(connection):
    cursor = connection.execute('SELECT * FROM original_pts_mappings ORDER BY local_pts')
    names = [item[0] for item in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def test_mapping_stores_timestamp_list_once_and_grows_linearly(mapping_store):
    connection, repository, record, make = mapping_store
    mapping = make(120)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    rows = stored_rows(connection)
    payloads = [json.loads(row['provenance_json']) for row in rows]
    assert sum('mapping' in value for value in payloads) == 1
    assert all(value['schema_version'] == 'original_pts_mapping.v2' for value in payloads)
    assert sum(len(row['provenance_json']) for row in rows) < 120 * 1600
    saved = repository.list_pts_mappings(record.revision.revision_id)[0]
    assert saved.rows == mapping.rows
    assert saved.source_origin_ms == mapping.source_origin_ms
    before = stored_rows(connection)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    assert stored_rows(connection) == before


def test_legacy_provenance_still_decodes_without_rewriting(mapping_store):
    from xihevideo_causal_qa.storage.media_repository import _mapping_provenance
    connection, repository, record, make = mapping_store
    mapping = make(6)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    for stored, original in zip(stored_rows(connection), mapping.rows):
        connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
                           (_mapping_provenance(mapping, original), stored['pts_mapping_id']))
    connection.commit()
    before = stored_rows(connection)
    assert repository.list_pts_mappings(record.revision.revision_id)[0].rows == mapping.rows
    assert stored_rows(connection) == before


@pytest.mark.parametrize('damage', ['missing_anchor', 'duplicate_anchor', 'bad_digest', 'foreign_scope', 'mixed_version', 'row_mismatch'])
def test_invalid_compact_reference_fails_closed(mapping_store, damage):
    connection, repository, record, make = mapping_store
    repository.commit_pts_mapping(make(4), committed_at=CREATED_AT)
    rows = stored_rows(connection)
    first, second = [json.loads(row['provenance_json']) for row in rows[:2]]
    assert first['schema_version'] == 'original_pts_mapping.v2'
    target, changed = rows[1], second
    if damage == 'missing_anchor':
        target, changed = rows[0], first
        changed.pop('mapping')
    elif damage == 'duplicate_anchor':
        changed['mapping'] = first['mapping']
    elif damage == 'bad_digest':
        changed['mapping_digest'] = 'sha256:' + '0' * 64
    elif damage == 'foreign_scope':
        connection.execute('PRAGMA foreign_keys=OFF')
        connection.execute('UPDATE original_pts_mappings SET tenant_id=? WHERE pts_mapping_id=?',
                           ('foreign', rows[1]['pts_mapping_id']))
        connection.commit()
        connection.execute('PRAGMA foreign_keys=ON')
        # Direct grouped decoding must reject cross-scope input as well.
        with pytest.raises(ContractError):
            repository._decode_stored_mapping(tuple(stored_rows(connection)), revision_id=record.revision.revision_id,
                source_checksum=record.revision.source_checksum, timeline_version=record.revision.timeline_version)
        return
    elif damage == 'mixed_version':
        changed = {'schema_version': 'original_pts_mapping.v1', 'mapping': first['mapping'], 'row': second['row']}
    else:
        changed['row']['original_pts'] += 1
    connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
                       (json.dumps(changed), target['pts_mapping_id']))
    connection.commit()
    with pytest.raises(ContractError):
        repository.list_pts_mappings(record.revision.revision_id)


def test_changed_mapping_under_same_version_remains_rejected(mapping_store):
    connection, repository, _, make = mapping_store
    mapping = make(4)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    changed = replace(mapping, source_origin_ms=1)
    with pytest.raises(ContractError):
        repository.commit_pts_mapping(changed, committed_at=CREATED_AT)


def test_missing_row_is_detected_even_when_anchor_survives(mapping_store):
    connection, repository, record, make = mapping_store
    repository.commit_pts_mapping(make(4), committed_at=CREATED_AT)
    rows = stored_rows(connection)
    with connection:
        connection.execute('DELETE FROM original_pts_mappings WHERE pts_mapping_id=?', (rows[1]['pts_mapping_id'],))
    with pytest.raises(ContractError):
        repository.list_pts_mappings(record.revision.revision_id)


def test_tenfold_more_timestamps_has_linear_storage_cost(mapping_store):
    connection, repository, _, make = mapping_store
    sizes = []
    for count in (100, 1000):
        mapping = make(count)
        repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
        sizes.append(connection.execute('SELECT sum(length(provenance_json)) FROM original_pts_mappings '
            'WHERE timestamp_mapping_version=?', (mapping.timestamp_mapping_version,)).fetchone()[0])
    assert 9 < sizes[1] / sizes[0] < 11


@pytest.mark.parametrize('damage', ['boundary', 'matching_sql', 'replace_row', 'duplicate_input'])
def test_group_digest_binds_all_rows_including_boundary(mapping_store, damage):
    connection, repository, record, make = mapping_store
    repository.commit_pts_mapping(make(4), committed_at=CREATED_AT)
    rows = stored_rows(connection)
    target = rows[-1] if damage == 'boundary' else rows[1]
    value = json.loads(target['provenance_json'])
    if damage == 'duplicate_input':
        rows[2] = rows[1]
        with pytest.raises(ContractError):
            repository._decode_stored_mapping(tuple(rows), revision_id=record.revision.revision_id,
                source_checksum=record.revision.source_checksum, timeline_version=record.revision.timeline_version)
        return
    if damage == 'boundary':
        value['row']['is_boundary'] = not value['row']['is_boundary']
    elif damage == 'matching_sql':
        value['row']['original_pts'] += 17
        connection.execute('UPDATE original_pts_mappings SET original_pts=? WHERE pts_mapping_id=?',
                           (value['row']['original_pts'], target['pts_mapping_id']))
    else:
        value = json.loads(rows[2]['provenance_json'])
        from xihevideo_causal_qa.storage.mapping_provenance import ROW_FIELDS
        connection.execute('UPDATE original_pts_mappings SET ' + ','.join(key+'=?' for key in ROW_FIELDS)
                           + ' WHERE pts_mapping_id=?', (*[rows[2][key] for key in ROW_FIELDS],target['pts_mapping_id']))
    connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
                       (json.dumps(value), target['pts_mapping_id']))
    connection.commit()
    with pytest.raises(ContractError):
        repository.list_pts_mappings(record.revision.revision_id)


@pytest.mark.parametrize('change', ['timestamps', 'failure_reasons'])
def test_same_version_cannot_change_shared_content(mapping_store, change):
    _, repository, _, make = mapping_store
    mapping = make(4)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    changed = replace(mapping, **({change: ()} if change == 'timestamps' else {change: ('new_failure',)}))
    with pytest.raises(ContractError):
        repository.commit_pts_mapping(changed, committed_at=CREATED_AT)


def test_idempotent_decode_happens_outside_writer_transaction(mapping_store, monkeypatch):
    from xihevideo_causal_qa.storage import mapping_provenance
    connection, repository, _, make = mapping_store
    mapping = make(4)
    original = mapping_provenance.header_digest
    states = []
    def measured(*args):
        states.append(connection.in_transaction)
        return original(*args)
    monkeypatch.setattr(mapping_provenance, 'header_digest', measured)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    assert states and not any(states)


def test_existing_group_changed_before_writer_lock_is_rejected(mapping_store, monkeypatch):
    from contextlib import contextmanager
    from xihevideo_causal_qa.runtime.errors import ErrorCode
    connection, repository, _, make = mapping_store
    mapping = make(4)
    repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    transaction = repository._write_transaction
    @contextmanager
    def interleaved():
        with connection:
            connection.execute('UPDATE original_pts_mappings SET created_at=?', ('2026-10-24T00:00:00+00:00',))
        with transaction():
            yield
    monkeypatch.setattr(repository, '_write_transaction', interleaved)
    with pytest.raises(ContractError) as exc:
        repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
    assert exc.value.code == ErrorCode.CAS_CONFLICT
    assert connection.execute('SELECT DISTINCT created_at FROM original_pts_mappings').fetchall() == [('2026-10-24T00:00:00+00:00',)]
