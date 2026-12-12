"""Offline, representation-only compaction of a separate SQLite candidate.

convert_mappings owns one transaction per mapping group and never vacuums.
compact_database opens its source read-only, backs it up to a new file, then
converts, validates and vacuums that candidate. Neither API activates a file.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from fractions import Fraction
from pathlib import Path
import sqlite3
import struct
from time import monotonic

from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.media.pts_mapping import _timestamp_ms, validate_mapping
from xihevideo_causal_qa.media.timeline import OriginalPtsMapping, TimestampPair
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot
from xihevideo_causal_qa.storage.mapping_provenance import (
    COMPACT, LEGACY, ROW_FIELDS, SCOPE_FIELDS, decode_group, encode_compact, scope_of,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository


_TABLE = 'original_pts_mappings'
_INVALID = 'mapping compaction validation failed'


def _quoted(name):
    return '"' + name.replace('"', '""') + '"'


def _emit(progress, phase, **counts):
    if progress is not None:
        progress(dict(phase=phase, **counts))


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError(_INVALID)
    return result


def _invalid_constant(value):
    raise ValueError(_INVALID)


def _parse(raw):
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise ValueError(_INVALID)
        return value
    except (ValueError, TypeError, RecursionError):
        raise ValueError(_INVALID) from None


def _exact_json(value):
    # C-backed serialization compares every nested value and distinguishes
    # booleans, integers and floats, unlike Python's container equality.
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _columns(connection, table):
    return tuple(row[1] for row in connection.execute(f'PRAGMA table_info({_quoted(table)})'))


def _group_rows(connection, group, columns):
    cursor = connection.execute(
        f'SELECT {",".join(map(_quoted, columns))} FROM {_TABLE} '
        'WHERE original_video_revision_id=? AND timestamp_mapping_version=? '
        'ORDER BY local_pts, pts_mapping_id', group)
    # Only scalar SQL columns are retained, never the repeated legacy JSON.
    return [dict(zip(columns, row)) for row in cursor]


def _check_scope(connection, rows):
    scope = scope_of(rows[0])
    if any(scope_of(row) != scope for row in rows):
        raise ValueError(_INVALID)
    revision = connection.execute(
        'SELECT tenant_id,organization_id,video_id,source_checksum,timeline_version '
        'FROM original_video_revisions WHERE revision_id=?',
        (scope['original_video_revision_id'],)).fetchone()
    if revision is None or tuple(revision) != tuple(scope[key] for key in (
            'tenant_id', 'organization_id', 'video_id', 'source_checksum', 'timeline_version')):
        raise ValueError(_INVALID)
    return scope


def _check_row(row, payload):
    if not isinstance(payload, dict) or type(payload.get('is_boundary')) is not bool:
        raise ValueError(_INVALID)
    if any(key not in payload or type(payload[key]) is not type(row[key]) or payload[key] != row[key]
           for key in ROW_FIELDS):
        raise ValueError(_INVALID)


def _fraction(value):
    if type(value) not in (str, int):
        raise ValueError(_INVALID)
    return Fraction(value)


def _timestamp(value):
    if not isinstance(value, dict):
        raise ValueError(_INVALID)
    timestamp = RawTimestamp(*(value[key] for key in ('stream_index', 'pts', 'time_base', 'duration_pts')))
    _timestamp_ms(timestamp)
    return timestamp


def _validate_semantics(repository, rows, common):
    """Validate known fields without stripping extension metadata or history."""
    try:
        origin = _fraction(common['source_origin_ms'])
        requested = common['requested_start_ms']
        order, status = common['timestamp_order'], common['mapping_status']
        failures, timestamps = common['failure_reasons'], common['timestamps']
        if (type(requested) is not int or requested < 0
                or order not in ('presentation', 'decode')
                or status not in ('valid', 'mapping_invalid')
                or not isinstance(failures, list)
                or any(not isinstance(reason, str) or not reason.strip() for reason in failures)
                or not isinstance(timestamps, list) or not timestamps):
            raise ValueError(_INVALID)
        pairs = []
        for value in timestamps:
            if (not isinstance(value, dict) or not isinstance(value['source_checksum'], str)
                    or not value['source_checksum'].strip()):
                raise ValueError(_INVALID)
            pairs.append(TimestampPair(_timestamp(value['local']), _timestamp(value['original']),
                value['source_checksum'], _fraction(value['mapping_error_ms'])))
        for row in rows:
            if (any(type(row[key]) is not int for key in ('local_pts', 'original_pts', 'requested_start_ms'))
                    or row['requested_start_ms'] != requested or row['mapping_status'] != status):
                raise ValueError(_INVALID)
            for key in ('local_ms', 'global_ms', 'actual_first_decode_pts_ms', 'mapping_error_ms'):
                _fraction(row[key])
            for key in ('local_timebase', 'source_timebase'):
                if not isinstance(row[key], str) or Fraction(row[key]) <= 0:
                    raise ValueError(_INVALID)
        scope = scope_of(rows[0])
        # Decode the exact compact projection through the application's reader;
        # never ask it to materialize every repeated legacy blob in a revision.
        restored = repository._decode_stored_mapping(tuple(rows),
            revision_id=scope['original_video_revision_id'], source_checksum=scope['source_checksum'],
            timeline_version=scope['timeline_version'])
        if status == 'mapping_invalid':
            # Failed mappings are retained as history. They may exceed the frozen
            # error budget or contain nonmonotonic evidence and cannot publish.
            return
        record = repository.get_revision_metadata(scope['original_video_revision_id']).record
        stored_policy = repository._connection.execute(
            'SELECT policy_version,settings_json,config_hash,sampling_profile_hash '
            'FROM processing_policy_snapshots WHERE policy_snapshot_id=?',
            (record.policy_snapshot_id,)).fetchone()
        if stored_policy is None:
            raise ValueError(_INVALID)
        policy = ProcessingPolicySnapshot.freeze(_parse(stored_policy[1]),
            policy_snapshot_id=record.policy_snapshot_id, policy_version=stored_policy[0])
        if ((policy.config_hash, policy.sampling_profile_hash) != tuple(stored_policy[2:])
                or (policy.config_hash, policy.sampling_profile_hash) != (
                    record.policy_config_hash, record.sampling_profile_hash)):
            raise ValueError(_INVALID)
        mapping = OriginalPtsMapping(record.revision, policy, tuple(pairs), restored.rows,
            origin, requested, order, scope['timestamp_mapping_version'], status, tuple(failures))
        if not validate_mapping(mapping, policy.settings.get('mapping_max_error_ms')).valid:
            raise ValueError(_INVALID)
    except Exception:
        raise ValueError(_INVALID) from None


def _verify_compact(rows, common, payloads):
    try:
        count = 0
        decoded_common = None
        for index, (row, mapping, payload) in enumerate(decode_group(rows)):
            if decoded_common is None:
                if _exact_json(mapping) != _exact_json(common):
                    raise ValueError(_INVALID)
                decoded_common = mapping
            if (index >= len(payloads) or mapping is not decoded_common
                    or _exact_json(payload) != _exact_json(payloads[index])):
                raise ValueError(_INVALID)
            _check_row(row, payload)
            count += 1
        if count != len(rows):
            raise ValueError(_INVALID)
    except Exception:
        raise ValueError(_INVALID) from None


def convert_mappings(connection: sqlite3.Connection, progress=None) -> dict[str, int]:
    """Convert only provenance_json in a candidate; return fixed-size counters.

    The connection must be idle and exclusively owned by the caller. Progress
    receives dictionaries containing a fixed phase label and numeric counters,
    every 100 parsed rows and after each committed group. On failure, the current
    group rolls back; earlier committed groups remain valid. Existing v2 groups
    are validated and skipped. This function does not copy or activate files.
    """
    if connection.in_transaction:
        raise ValueError('compaction requires an idle connection')
    repository = MediaRepository(connection, storage_checksum_reader=lambda _: None)
    # A dedicated cursor avoids changing the caller's connection row factory.
    connection_cursor = connection.cursor()
    connection_cursor.row_factory = None
    columns = tuple(row[1] for row in connection_cursor.execute(f'PRAGMA table_info({_TABLE})'))
    required = {*SCOPE_FIELDS, *ROW_FIELDS, 'provenance_json', 'pts_mapping_id'}
    if not required <= set(columns):
        raise ValueError('mapping table schema is incompatible')
    scalar_columns = tuple(column for column in columns if column != 'provenance_json')
    groups = connection_cursor.execute(
        f'SELECT original_video_revision_id,timestamp_mapping_version FROM {_TABLE} '
        'GROUP BY original_video_revision_id,timestamp_mapping_version '
        'ORDER BY original_video_revision_id,timestamp_mapping_version').fetchall()
    stats = dict(groups_total=len(groups), groups_converted=0, groups_skipped=0,
                 rows_validated=0, rows_converted=0, bytes_before=0, bytes_after=0)
    for group_index, group in enumerate(groups, 1):
        connection.execute('BEGIN IMMEDIATE')
        try:
            stored = _group_rows(connection, group, scalar_columns)
            scope = _check_scope(connection, stored)
            common, common_text, version = None, None, None
            payloads, bytes_before = [], 0
            for index, row in enumerate(stored, 1):
                raw = connection.execute(f'SELECT provenance_json FROM {_TABLE} WHERE pts_mapping_id=?',
                    (row['pts_mapping_id'],)).fetchone()[0]
                value = _parse(raw)
                current_version = value.get('schema_version')
                if current_version not in (LEGACY, COMPACT) or (version is not None and current_version != version):
                    raise ValueError(_INVALID)
                version = current_version
                if version == LEGACY:
                    if set(value) != {'schema_version', 'mapping', 'row'} or not isinstance(value['mapping'], dict):
                        raise ValueError(_INVALID)
                    serialized = _exact_json(value['mapping'])
                    if common_text is None:
                        common, common_text = value['mapping'], serialized
                    elif serialized != common_text:
                        raise ValueError(_INVALID)
                else:
                    expected = {'schema_version', 'mapping_digest', 'row_count', 'row'}
                    if set(value) not in (expected, expected | {'mapping'}):
                        raise ValueError(_INVALID)
                    if 'mapping' in value:
                        if common is not None or not isinstance(value['mapping'], dict):
                            raise ValueError(_INVALID)
                        common = value['mapping']
                    row['provenance_json'] = raw
                payload = value.get('row')
                _check_row(row, payload)
                payloads.append(payload)
                bytes_before += len(raw.encode('utf-8'))
                del value, raw
                if index % 100 == 0:
                    _emit(progress, 'converting', group=group_index, groups_total=len(groups),
                          group_rows=index, group_total=len(stored), rows_validated=stats['rows_validated'] + index)
            if common is None:
                raise ValueError(_INVALID)
            if version == LEGACY:
                encoded = encode_compact(scope, common, payloads)
                if len(encoded) != len(stored):
                    raise ValueError(_INVALID)
                for row, raw in zip(stored, encoded):
                    row['provenance_json'] = raw
                _verify_compact(stored, common, payloads)
                _validate_semantics(repository, stored, common)
                connection.executemany(f'UPDATE {_TABLE} SET provenance_json=? WHERE pts_mapping_id=?',
                    ((row['provenance_json'], row['pts_mapping_id']) for row in stored))
                readback = _group_rows(connection, group, columns)
                if readback != stored:
                    raise ValueError(_INVALID)
                _verify_compact(readback, common, payloads)
            else:
                _verify_compact(stored, common, payloads)
                _validate_semantics(repository, stored, common)
            bytes_after = sum(len(row['provenance_json'].encode('utf-8')) for row in stored)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        stats['groups_converted' if version == LEGACY else 'groups_skipped'] += 1
        stats['rows_validated'] += len(stored)
        stats['rows_converted'] += len(stored) if version == LEGACY else 0
        stats['bytes_before'] += bytes_before
        stats['bytes_after'] += bytes_after
        _emit(progress, 'group_complete', group=group_index, **stats)
    connection_cursor.close()
    return stats


def _feed(digest, value):
    if value is None:
        payload, kind = b'', b'n'
    elif isinstance(value, bytes):
        payload, kind = value, b'b'
    elif isinstance(value, str):
        payload, kind = value.encode('utf-8'), b's'
    elif isinstance(value, int):
        payload, kind = str(value).encode('ascii'), b'i'
    else:
        payload, kind = struct.pack('!d', value), b'f'
    digest.update(kind + len(payload).to_bytes(8, 'big'))
    digest.update(payload)


def _inventory(connection):
    """Hash every non-provenance value without retaining table contents."""
    schema = tuple(connection.execute(
        'SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name'))
    result = {}
    for kind, name, _, _ in schema:
        if kind != 'table':
            continue
        columns = _columns(connection, name)
        info = tuple(connection.execute(f'PRAGMA table_info({_quoted(name)})'))
        keys = [row[1] for row in sorted(info, key=lambda row: row[5]) if row[5]]
        selected = tuple(column for column in columns if name != _TABLE or column != 'provenance_json')
        fields = ','.join(map(_quoted, selected))
        order = ','.join(map(_quoted, keys or selected))
        digest, count = hashlib.sha256(), 0
        for row in connection.execute(f'SELECT {fields} FROM {_quoted(name)} ORDER BY {order}'):
            digest.update(b'row')
            for value in row:
                _feed(digest, value)
            count += 1
        result[name] = dict(rows=count, sha256=digest.hexdigest())
    return dict(schema=schema, tables=result,
                user_version=connection.execute('PRAGMA user_version').fetchone()[0],
                application_id=connection.execute('PRAGMA application_id').fetchone()[0])


def _check_database(connection):
    if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise ValueError('candidate integrity check failed')
    if connection.execute('PRAGMA foreign_key_check').fetchone() is not None:
        raise ValueError('candidate foreign key check failed')


def _validate_paths(source, output, report):
    paths = [Path(path).expanduser().resolve() for path in (source, output, report)]
    source, output, report = paths
    if not source.is_file():
        raise ValueError('source database does not exist')
    reserved = {os.path.normcase(str(path)) for path in paths[:2]}
    reserved.update(os.path.normcase(str(path) + suffix) for path in paths[:2]
                    for suffix in ('-wal', '-shm', '-journal'))
    if source == output or os.path.normcase(str(report)) in reserved or any(
            os.path.normcase(str(output)) == os.path.normcase(str(source) + suffix)
            for suffix in ('-wal', '-shm', '-journal')):
        raise ValueError('source, candidate and report paths must be separate')
    for path in (output, report):
        if path.exists() or path.is_symlink():
            raise FileExistsError('candidate or report already exists')
        if not path.parent.is_dir():
            raise ValueError('output and report directories must exist')
    if any(Path(str(output) + suffix).exists() for suffix in ('-wal', '-shm', '-journal')):
        raise FileExistsError('candidate SQLite sidecar already exists')
    return source, output, report


def compact_database(source, output, report, *, progress=None, backup_pages=4096) -> dict:
    """Read-only backup -> separate candidate -> validate -> VACUUM -> report.

    Existing candidates/reports are never overwritten. A failed candidate is
    retained for inspection with a failed report, and is never auto-resumed or
    activated. Use convert_mappings directly only on an owned offline candidate.
    """
    if type(backup_pages) is not int or backup_pages < 1:
        raise ValueError('backup page count must be positive')
    source, output, report = _validate_paths(source, output, report)
    started = monotonic()
    result = dict(status='failed')
    with report.open('x', encoding='utf-8') as report_file:
        try:
            with output.open('xb'):
                pass
            with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as original:
                original.execute('PRAGMA query_only=ON')
                with closing(sqlite3.connect(output)) as candidate:
                    def backup_progress(status, remaining, total):
                        _emit(progress, 'backup', pages_copied=total - remaining, pages_total=total)

                    original.backup(candidate, pages=backup_pages, progress=backup_progress, sleep=.05)
                    candidate.execute('PRAGMA journal_mode=DELETE')
                    candidate.execute('PRAGMA foreign_keys=ON')
                    candidate.execute('PRAGMA synchronous=FULL')
                    candidate.execute('PRAGMA cache_size=-32768')
                    _emit(progress, 'validating_source_copy')
                    _check_database(candidate)
                    before = _inventory(candidate)
                    size_before = output.stat().st_size
                    result['conversion'] = convert_mappings(candidate, progress=progress)
                    _emit(progress, 'validating_conversion')
                    if _inventory(candidate) != before:
                        raise ValueError('candidate non-provenance content changed')
                    _check_database(candidate)
                    _emit(progress, 'vacuum')
                    candidate.execute('VACUUM')
                    _emit(progress, 'validating_candidate')
                    _check_database(candidate)
                    if _inventory(candidate) != before:
                        raise ValueError('candidate non-provenance content changed')
                    result.update(status='validated', bytes_before=size_before, bytes_after=output.stat().st_size,
                        table_counts={name: entry['rows'] for name, entry in before['tables'].items()},
                        integrity_check='ok', foreign_key_check='ok', non_provenance_unchanged=True)
            result['elapsed_seconds'] = round(monotonic() - started, 3)
            _emit(progress, 'complete', bytes_before=result['bytes_before'], bytes_after=result['bytes_after'],
                  elapsed_seconds=result['elapsed_seconds'])
            return result
        except BaseException as exc:
            result.update(status='failed', error_type=type(exc).__name__,
                          elapsed_seconds=round(monotonic() - started, 3))
            raise
        finally:
            json.dump(result, report_file, ensure_ascii=True, allow_nan=False, indent=2)
            report_file.write('\n')
            report_file.flush()
            os.fsync(report_file.fileno())
