"""Versioned, scoped PTS provenance with one shared header per mapping group."""
import json

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


LEGACY = 'original_pts_mapping.v1'
COMPACT = 'original_pts_mapping.v2'
SCOPE_FIELDS = ('tenant_id', 'organization_id', 'video_id', 'original_video_revision_id',
                'source_checksum', 'timeline_version', 'timestamp_mapping_version')
ROW_FIELDS = ('local_pts', 'local_timebase', 'original_pts', 'source_timebase', 'source_checksum',
              'local_ms', 'global_ms', 'requested_start_ms', 'actual_first_decode_pts_ms',
              'mapping_error_ms', 'timestamp_mapping_version', 'mapping_status')


def invalid():
    return ContractError(ErrorCode.MAPPING_INVALID, 'stored PTS mapping provenance is invalid')


def scope_of(row):
    return {key: row[key] for key in SCOPE_FIELDS}


def header_digest(scope, mapping, row_payloads):
    return sha256_digest({'scope': scope, 'mapping': mapping, 'rows': row_payloads})


def encode_compact(scope, mapping, row_payloads):
    """Build once before entering a write transaction; total size is linear."""
    row_payloads = tuple(row_payloads)
    if not row_payloads or set(scope) != set(SCOPE_FIELDS):
        raise invalid()
    digest = header_digest(scope, mapping, row_payloads)
    return tuple(canonical_json({
        'schema_version': COMPACT, 'mapping_digest': digest, 'row_count': len(row_payloads),
        'row': row, **({'mapping': mapping} if index == 0 else {}),
    }) for index, row in enumerate(row_payloads))


def decode_group(rows):
    """Yield common/row metadata; reject incomplete or cross-scope references."""
    if not rows:
        raise invalid()
    try:
        first = json.loads(rows[0]['provenance_json'])
        version = first['schema_version']
        if version == LEGACY:
            for row in rows:
                value = json.loads(row['provenance_json'])
                if value['schema_version'] != LEGACY:
                    raise invalid()
                yield row, value['mapping'], value['row']
            return
        if version != COMPACT:
            raise invalid()
        scope = scope_of(rows[0])
        if len({row['pts_mapping_id'] for row in rows}) != len(rows):
            raise invalid()
        values = [json.loads(row['provenance_json']) for row in rows]
        anchors = [value for value in values if 'mapping' in value]
        if len(anchors) != 1:
            raise invalid()
        mapping = anchors[0]['mapping']
        digest = header_digest(scope, mapping, tuple(value['row'] for value in values))
        for index, (row, value) in enumerate(zip(rows, values)):
            expected_id = 'pts-row-' + sha256_digest({
                'revision_id': scope['original_video_revision_id'],
                'timestamp_mapping_version': scope['timestamp_mapping_version'],
                'row_index': index, 'row': value['row'],
            }).split(':', 1)[1][:24]
            if (value['schema_version'] != COMPACT or value['mapping_digest'] != digest
                    or row['pts_mapping_id'] != expected_id
                    or type(value['row_count']) is not int or value['row_count'] != len(rows)
                    or scope_of(row) != scope or type(value['row']['is_boundary']) is not bool
                    or any(value['row'][key] != row[key] for key in ROW_FIELDS)):
                raise invalid()
            yield row, mapping, value['row']
    except (KeyError, TypeError, ValueError) as exc:
        raise invalid() from exc
