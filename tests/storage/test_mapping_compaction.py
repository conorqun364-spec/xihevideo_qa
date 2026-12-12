from __future__ import annotations

import importlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from tests.media.test_integration_revision_timeline import CREATED_AT, create_revision, make_service
from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping, validate_mapping
from xihevideo_causal_qa.media.timeline import TimestampPair
from xihevideo_causal_qa.storage.mapping_provenance import COMPACT, LEGACY, decode_group, encode_compact, scope_of
from xihevideo_causal_qa.storage.media_repository import MediaRepository, _mapping_provenance


def compactor():
    name = 'xihevideo_causal_qa.storage.compact_mappings'
    assert importlib.util.find_spec(name), 'offline metadata compactor is missing'
    return importlib.import_module(name)


def rows(connection):
    cursor = connection.execute('SELECT * FROM original_pts_mappings ORDER BY local_pts, pts_mapping_id')
    return [dict(zip([column[0] for column in cursor.description], row)) for row in cursor]


def snapshot(connection):
    result = {}
    names = [row[0] for row in connection.execute("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")]
    for name in names:
        quoted = '"' + name.replace('"', '""') + '"'
        columns = [row[1] for row in connection.execute(f'PRAGMA table_info({quoted})')]
        if name == 'original_pts_mappings':
            columns.remove('provenance_json')
        fields = ','.join('"' + column.replace('"', '""') + '"' for column in columns)
        result[name] = sorted(connection.execute(f'SELECT {fields} FROM {quoted}').fetchall(), key=repr)
    return result


def semantic(connection):
    grouped = {}
    for row in rows(connection):
        grouped.setdefault((row['original_video_revision_id'], row['timestamp_mapping_version']), []).append(row)
    return {key: [(row['pts_mapping_id'], mapping, payload) for row, mapping, payload in decode_group(group)]
            for key, group in grouped.items()}


@pytest.fixture
def database(tmp_path):
    source = tmp_path / 'source.sqlite3'
    connection = sqlite3.connect(source)
    paths = {}
    service, policy = make_service(connection, paths)
    record = create_revision(service, tmp_path, paths, 'compaction', b'original source')
    repository = MediaRepository(connection, storage_checksum_reader=lambda _: record.revision.source_checksum)

    def add(count=12, *, legacy=True):
        mapping = build_pts_mapping(tuple(RawTimestamp(0, i * 1000, '1/3000', 1000)
                                         for i in range(count)), record.revision, policy=policy)
        repository.commit_pts_mapping(mapping, committed_at=CREATED_AT)
        if legacy:
            stored = [row for row in rows(connection) if row['timestamp_mapping_version'] == mapping.timestamp_mapping_version]
            for stored_row, original in zip(stored, mapping.rows):
                connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
                    (_mapping_provenance(mapping, original), stored_row['pts_mapping_id']))
            connection.commit()
        return mapping

    add()
    connection.execute('CREATE TABLE compaction_history(id INTEGER PRIMARY KEY, payload BLOB, note TEXT)')
    connection.execute('INSERT INTO compaction_history VALUES (7, ?, ?)', (b'\x00\xff', 'history unchanged'))
    connection.commit()
    yield source, connection, add, record
    connection.close()


def test_copy_compacts_vacuums_and_preserves_source_and_all_other_data(database, tmp_path):
    source, connection, add, record = database
    add(150)
    before_bytes, before_data, before_semantic = source.read_bytes(), snapshot(connection), semantic(connection)
    before_mapping = MediaRepository(connection, storage_checksum_reader=lambda _: '').list_pts_mappings(record.revision.revision_id)
    output, report = tmp_path / 'candidate.sqlite3', tmp_path / 'report.json'
    progress = []
    result = compactor().compact_database(source, output, report, progress=progress.append, backup_pages=8)
    assert source.read_bytes() == before_bytes
    assert result['status'] == 'validated'
    assert result['conversion']['groups_converted'] == 2
    assert result['conversion']['rows_converted'] > 150
    assert result['conversion']['bytes_after'] < result['conversion']['bytes_before'] / 5
    assert output.stat().st_size < len(before_bytes) / 3
    assert json.loads(report.read_text()) == result
    with sqlite3.connect(output) as candidate:
        assert snapshot(candidate) == before_data
        assert semantic(candidate) == before_semantic
        assert candidate.execute('PRAGMA freelist_count').fetchone()[0] == 0
        assert candidate.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        assert candidate.execute('PRAGMA foreign_key_check').fetchall() == []
        after_mapping = MediaRepository(candidate, storage_checksum_reader=lambda _: '').list_pts_mappings(record.revision.revision_id)
        assert after_mapping == before_mapping
    assert any(event['phase'] == 'backup' for event in progress)
    assert any(event['phase'] == 'converting' and event['group_rows'] == 100 for event in progress)
    assert all(isinstance(value, (int, float)) for event in progress for key, value in event.items() if key != 'phase')


def test_convert_is_semantically_idempotent_and_accepts_v1_and_v2_groups(database):
    _, connection, add, _ = database
    add(9, legacy=False)
    expected, events = semantic(connection), []
    result = compactor().convert_mappings(connection, progress=events.append)
    assert result['groups_converted'] == 1
    assert result['groups_skipped'] == 1
    assert semantic(connection) == expected
    after = rows(connection)
    assert compactor().convert_mappings(connection)['groups_converted'] == 0
    assert rows(connection) == after
    assert not connection.in_transaction


def test_unknown_nested_provenance_is_preserved(database):
    _, connection, _, _ = database
    for index, row in enumerate(rows(connection)):
        value = json.loads(row['provenance_json'])
        value['mapping']['extra'] = {'values': [1, True, None, '\u4e2d'], 'float': 1.25}
        value['row']['extra_observer'] = {'raw': '\u8bc1\u636e', 'labels': ['a', 'b']}
        identity = 'pts-row-' + sha256_digest({'revision_id': row['original_video_revision_id'],
            'timestamp_mapping_version': row['timestamp_mapping_version'],
            'row_index': index, 'row': value['row']}).split(':', 1)[1][:24]
        connection.execute('UPDATE original_pts_mappings SET provenance_json=?,pts_mapping_id=? WHERE pts_mapping_id=?',
            (json.dumps(value), identity, row['pts_mapping_id']))
    connection.commit()
    expected = semantic(connection)
    compactor().convert_mappings(connection)
    assert semantic(connection) == expected


@pytest.mark.parametrize('damage', ['common', 'timestamp', 'row', 'boundary', 'top_key', 'duplicate_key',
                                  'mixed', 'scope', 'version', 'json', 'nonfinite', 'numeric_type'])
def test_invalid_legacy_group_is_rejected_atomically(database, damage):
    _, connection, _, _ = database
    stored = rows(connection)
    target = stored[-1]
    value = json.loads(target['provenance_json'])
    if damage == 'common':
        value['mapping']['failure_reasons'] = ['changed']
    elif damage == 'timestamp':
        value['mapping']['timestamps'][0]['original']['pts'] += 1
    elif damage == 'row':
        value['row']['local_pts'] += 1
    elif damage == 'boundary':
        value['row']['is_boundary'] = 1
    elif damage == 'top_key':
        value['unrecognized'] = 'must not disappear'
    elif damage == 'mixed':
        value['schema_version'] = COMPACT
    elif damage == 'scope':
        connection.execute('PRAGMA foreign_keys=OFF')
        connection.execute('UPDATE original_pts_mappings SET tenant_id=? WHERE pts_mapping_id=?',
            ('foreign', target['pts_mapping_id']))
    elif damage == 'version':
        value['schema_version'] = 'unrecognized'
    elif damage == 'numeric_type':
        value['mapping']['requested_start_ms'] = float(value['mapping']['requested_start_ms'])
    elif damage == 'nonfinite':
        value['row']['extra'] = float('nan')
    raw = json.dumps(value)
    if damage == 'json':
        raw = '{'
    elif damage == 'duplicate_key':
        raw = raw[:-1] + ', "schema_version": "' + LEGACY + '"}'
    connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
        (raw, target['pts_mapping_id']))
    connection.commit()
    before = rows(connection)
    with pytest.raises(ValueError):
        compactor().convert_mappings(connection)
    assert rows(connection) == before
    assert not connection.in_transaction


@pytest.mark.parametrize('damage', ['anchor', 'digest', 'count', 'row'])
def test_invalid_v2_is_rejected_without_changes(database, damage):
    _, connection, _, _ = database
    compactor().convert_mappings(connection)
    target = rows(connection)[0]
    value = json.loads(target['provenance_json'])
    if damage == 'anchor':
        value.pop('mapping', None)
        connection.execute("UPDATE original_pts_mappings SET provenance_json=json_remove(provenance_json, '$.mapping')")
    elif damage == 'digest':
        value['mapping_digest'] = 'bad'
    elif damage == 'count':
        value['row_count'] += 1
    else:
        value['row']['original_pts'] += 1
    if damage != 'anchor':
        connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
            (json.dumps(value), target['pts_mapping_id']))
    connection.commit()
    before = rows(connection)
    with pytest.raises(ValueError):
        compactor().convert_mappings(connection)
    assert rows(connection) == before


def test_partial_update_failure_rolls_back_complete_group(database):
    _, connection, _, _ = database
    before = rows(connection)
    key = before[-1]['pts_mapping_id'].replace("'", "''")
    connection.execute(f"CREATE TRIGGER stop_compaction BEFORE UPDATE ON original_pts_mappings "
        f"WHEN OLD.pts_mapping_id='{key}' BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
    connection.commit()
    with pytest.raises(sqlite3.DatabaseError):
        compactor().convert_mappings(connection)
    assert rows(connection) == before


def test_progress_interruption_rolls_back_group(database):
    _, connection, add, _ = database
    add(105)
    before = {row['pts_mapping_id']: row for row in rows(connection)}

    def interrupt(event):
        if event['phase'] == 'converting' and event['group_rows'] == 100:
            raise InterruptedError('stop')

    with pytest.raises(InterruptedError):
        compactor().convert_mappings(connection, progress=interrupt)
    after = rows(connection)
    unchanged = [row for row in after if json.loads(row['provenance_json'])['schema_version'] == LEGACY]
    assert len(unchanged) >= 105
    assert all(row == before[row['pts_mapping_id']] for row in unchanged)
    assert not connection.in_transaction


@pytest.mark.parametrize('existing', ['output', 'report', 'source_alias', 'source_sidecar'])
def test_existing_or_alias_paths_are_never_overwritten(database, tmp_path, existing):
    source, _, _, _ = database
    output, report = tmp_path / 'candidate.sqlite3', tmp_path / 'report.json'
    if existing == 'output':
        output.write_bytes(b'existing candidate')
    elif existing == 'report':
        report.write_bytes(b'existing report')
    elif existing == 'source_alias':
        output = source
    else:
        report = Path(str(source) + '-wal')
    before = source.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        compactor().compact_database(source, output, report)
    assert source.read_bytes() == before
    if existing == 'output':
        assert output.read_bytes() == b'existing candidate'
    elif existing == 'report':
        assert report.read_bytes() == b'existing report'


def test_failed_candidate_report_is_sanitized_and_not_resumable_by_cli(database, tmp_path):
    source, connection, _, _ = database
    connection.execute("UPDATE original_pts_mappings SET provenance_json=?", ('secret invalid payload',))
    connection.commit()
    before = source.read_bytes()
    output, report = tmp_path / 'candidate.sqlite3', tmp_path / 'report.json'
    with pytest.raises(ValueError):
        compactor().compact_database(source, output, report)
    assert source.read_bytes() == before
    data = json.loads(report.read_text())
    assert data['status'] == 'failed'
    assert 'secret' not in report.read_text()
    assert output.exists()
    with pytest.raises(FileExistsError):
        compactor().compact_database(source, output, tmp_path / 'retry.json')


def test_cli_uses_explicit_paths_and_numeric_progress(database, tmp_path):
    source, _, _, _ = database
    script = Path(__file__).resolve().parents[2] / 'scripts/compact-mapping-metadata.py'
    assert script.is_file(), 'offline compaction CLI is missing'
    output, report = tmp_path / 'candidate.sqlite3', tmp_path / 'report.json'
    result = subprocess.run([sys.executable, str(script), '--source', str(source), '--output', str(output),
        '--report', str(report)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(report.read_text())['status'] == 'validated'
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert events and all(isinstance(value, (int, float)) for event in events
                          for key, value in event.items() if key != 'phase')


def rewrite_group(connection, mutate, *, compact=False):
    stored = rows(connection)
    common = json.loads(stored[0]['provenance_json'])['mapping']
    mutate(common)
    payloads = [json.loads(row['provenance_json'])['row'] for row in stored]
    encoded = encode_compact(scope_of(stored[0]), common, payloads) if compact else [
        json.dumps(dict(schema_version=LEGACY, mapping=common, row=payload)) for payload in payloads]
    connection.executemany('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
        ((raw, row['pts_mapping_id']) for raw, row in zip(encoded, stored)))
    connection.commit()


HEADER_DEFECTS = [
    ('missing_origin', lambda value: value.pop('source_origin_ms')),
    ('missing_timestamps', lambda value: value.pop('timestamps')),
    ('empty_timestamps', lambda value: value.update(timestamps=[])),
    ('bool_requested_start', lambda value: value.update(requested_start_ms=False)),
    ('bool_original_pts', lambda value: value['timestamps'][0]['original'].update(pts=False)),
    ('unknown_order', lambda value: value.update(timestamp_order='bogus')),
    ('string_failures', lambda value: value.update(failure_reasons='failed')),
    ('missing_status', lambda value: value.pop('mapping_status')),
    ('unknown_status', lambda value: value.update(mapping_status='ready')),
    ('wrong_origin_type', lambda value: value.update(source_origin_ms=0.0)),
    ('bad_fraction', lambda value: value.update(source_origin_ms='1/0')),
    ('non_text_failure', lambda value: value.update(failure_reasons=[False])),
    ('missing_pair_field', lambda value: value['timestamps'][0].pop('mapping_error_ms')),
    ('bad_pair_shape', lambda value: value['timestamps'].__setitem__(0, [])),
    ('bad_timestamp_shape', lambda value: value['timestamps'][0].update(local=[])),
    ('bool_stream', lambda value: value['timestamps'][0]['local'].update(stream_index=True)),
    ('float_duration', lambda value: value['timestamps'][0]['local'].update(duration_pts=1000.0)),
    ('zero_timebase', lambda value: value['timestamps'][0]['local'].update(time_base='0/1')),
    ('float_error', lambda value: value['timestamps'][0].update(mapping_error_ms=0.0)),
    ('false_checksum', lambda value: value['timestamps'][0].update(source_checksum=False)),
    ('changed_evidence', lambda value: value['timestamps'][1]['original'].update(pts=1001)),
    ('duplicate_timestamp', lambda value: value['timestamps'].__setitem__(1, value['timestamps'][0])),
    ('origin_disagrees', lambda value: value.update(source_origin_ms='-1/1')),
]


@pytest.mark.parametrize('compact', [False, True], ids=['legacy', 'compact'])
@pytest.mark.parametrize('name,mutate', HEADER_DEFECTS, ids=[item[0] for item in HEADER_DEFECTS])
def test_consistently_malformed_header_never_certifies_candidate(database, tmp_path, name, mutate, compact):
    source, connection, _, _ = database
    rewrite_group(connection, mutate, compact=compact)
    original = source.read_bytes()
    original_rows = rows(connection)
    output, report = tmp_path / 'bad-candidate.sqlite3', tmp_path / 'bad-report.json'
    with pytest.raises(ValueError, match='mapping compaction validation failed'):
        compactor().compact_database(source, output, report)
    assert source.read_bytes() == original
    assert json.loads(report.read_text())['status'] == 'failed'
    with sqlite3.connect(output) as candidate:
        assert rows(candidate) == original_rows


@pytest.mark.parametrize('compact', [False, True], ids=['legacy', 'compact'])
def test_invalid_failure_mapping_history_is_preserved(database, compact):
    _, connection, _, record = database
    repository = MediaRepository(connection, storage_checksum_reader=lambda _: '')
    from tests.media.test_integration_revision_timeline import policy
    timestamps = tuple(TimestampPair(RawTimestamp(0, i * 1000, '1/3000', 1000),
        RawTimestamp(0, i * 1000, '1/3000', 1000), record.revision.source_checksum,
        mapping_error_ms=Fraction(9)) for i in range(3))
    failed = build_pts_mapping(timestamps, record.revision, policy=policy())
    assert failed.mapping_status == 'mapping_invalid' and failed.rows and failed.failure_reasons
    assert not validate_mapping(failed, 1).valid
    repository.commit_pts_mapping(failed, committed_at=CREATED_AT)
    if not compact:
        failed_rows = [row for row in rows(connection) if row['timestamp_mapping_version'] == failed.timestamp_mapping_version]
        for row, original in zip(failed_rows, failed.rows):
            connection.execute('UPDATE original_pts_mappings SET provenance_json=? WHERE pts_mapping_id=?',
                (_mapping_provenance(failed, original), row['pts_mapping_id']))
        connection.commit()
    expected = repository.list_pts_mappings(record.revision.revision_id)
    before = snapshot(connection)
    compactor().convert_mappings(connection)
    assert repository.list_pts_mappings(record.revision.revision_id) == expected
    assert snapshot(connection) == before
    assert compactor().convert_mappings(connection)['groups_converted'] == 0


def test_repository_unreadable_created_at_is_rejected_before_conversion(database):
    _, connection, _, _ = database
    connection.execute("UPDATE original_pts_mappings SET created_at='invalid-date'")
    connection.commit()
    before = rows(connection)
    with pytest.raises(ValueError, match='mapping compaction validation failed'):
        compactor().convert_mappings(connection)
    assert rows(connection) == before


def test_valid_group_immutable_version_binds_original_mapping(database):
    _, connection, _, _ = database
    stored = rows(connection)
    for index, row in enumerate(stored):
        value = json.loads(row['provenance_json'])
        version = 'pts-' + '0' * 64 + '-1'
        value['row']['timestamp_mapping_version'] = version
        key = 'pts-row-' + sha256_digest({'revision_id': row['original_video_revision_id'],
            'timestamp_mapping_version': version, 'row_index': index, 'row': value['row']}).split(':')[1][:24]
        connection.execute('UPDATE original_pts_mappings SET timestamp_mapping_version=?,pts_mapping_id=?,provenance_json=? '
            'WHERE pts_mapping_id=?', (version, key, json.dumps(value), row['pts_mapping_id']))
    connection.commit()
    before = rows(connection)
    with pytest.raises(ValueError, match='mapping compaction validation failed'):
        compactor().convert_mappings(connection)
    assert rows(connection) == before
