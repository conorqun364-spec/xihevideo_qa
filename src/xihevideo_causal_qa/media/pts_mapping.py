"""Exact PTS lookup/interpolation with explicit coverage and frozen policy gates.

Bare RawTimestamp inputs are original-source timestamps, never rebased cut PTS.
Rebased media must supply TimestampPair correspondences. Decode-order input must
be declared; sorting paired local PTS must still yield strictly increasing source
PTS. A source normalization origin is explicit and must be reused across cuts.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from fractions import Fraction
from math import ceil, floor
from typing import Sequence
from uuid import uuid4

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.media.timeline import (
    AnalysisWindowMapping, LocalTimeSpan, MappedRange, MappingValidation,
    OriginalPtsMapping, PhysicalSegment, PtsMappingRow, TimelineContext,
    TimestampPair, _normalize_timebase,
)
from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan, OriginalVideoRevision, ProcessingPolicySnapshot, TimeBasis,
)
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef


def _invalid(reason: str, **details: object) -> CausalQAError:
    return CausalQAError(
        ErrorCode.MAPPING_INVALID, reason,
        details={"mapping_status": "mapping_invalid", "publishable": False, **details},
    )


def _integer(value: object, name: str, *, nonnegative: bool = False) -> int:
    if type(value) is not int or (nonnegative and value < 0):
        raise _invalid(f"{name} must be an integer" + (" >= 0" if nonnegative else ""))
    return value


def _rational(value: object, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise _invalid(f"{name} must be an exact integer or Fraction")
    return Fraction(value)


def _threshold(policy: ProcessingPolicySnapshot | None) -> int:
    if not isinstance(policy, ProcessingPolicySnapshot):
        raise _invalid("a frozen processing policy is required")
    try:
        canonical = ProcessingPolicySnapshot.freeze(
            policy.settings, policy_snapshot_id=policy.policy_snapshot_id,
            policy_version=policy.policy_version,
        )
    except CausalQAError as error:
        raise _invalid("invalid frozen processing policy") from error
    if (canonical.config_hash, canonical.sampling_profile_hash) != (
        policy.config_hash, policy.sampling_profile_hash,
    ):
        raise _invalid("processing policy hash mismatch")
    return _integer(policy.settings.get("mapping_max_error_ms"),
                    "mapping_max_error_ms", nonnegative=True)


def _timebase(value: str) -> str:
    if not isinstance(value, str):
        raise _invalid("missing timebase")
    try:
        return _normalize_timebase(value)
    except CausalQAError as error:
        raise _invalid("invalid timebase") from error


def _fraction_payload(value: Fraction) -> tuple[int, int]:
    resolved = Fraction(value)
    return resolved.numerator, resolved.denominator


def _timestamp_payload(timestamp: RawTimestamp) -> dict[str, object]:
    return {
        "stream_index": timestamp.stream_index,
        "pts": timestamp.pts,
        "time_base": timestamp.time_base,
        "duration_pts": timestamp.duration_pts,
    }


def _pair_payload(pair: TimestampPair) -> dict[str, object]:
    return {
        "local": _timestamp_payload(pair.local),
        "original": _timestamp_payload(pair.original),
        "source_checksum": pair.source_checksum,
        "mapping_error_ms": _fraction_payload(Fraction(pair.mapping_error_ms)),
    }


def _row_identity_payload(row: PtsMappingRow) -> dict[str, object]:
    return {
        "local_pts": row.local_pts,
        "local_timebase": row.local_timebase,
        "original_pts": row.original_pts,
        "source_timebase": row.source_timebase,
        "source_checksum": row.source_checksum,
        "local_ms": _fraction_payload(row.local_ms),
        "global_ms": _fraction_payload(row.global_ms),
        "requested_start_ms": row.requested_start_ms,
        "actual_first_decode_pts_ms": _fraction_payload(
            row.actual_first_decode_pts_ms
        ),
        "mapping_error_ms": _fraction_payload(row.mapping_error_ms),
        "is_boundary": row.is_boundary,
    }


def _mapping_content_digest(
    mapping: OriginalPtsMapping,
    rows: Sequence[PtsMappingRow],
) -> str:
    """Digest every immutable input and derived row, excluding the version itself."""
    return sha256_digest(
        {
            "revision": mapping.revision,
            "policy": mapping.policy,
            "timestamps": tuple(_pair_payload(pair) for pair in mapping.timestamps),
            "rows": tuple(_row_identity_payload(row) for row in rows),
            "source_origin_ms": _fraction_payload(mapping.source_origin_ms),
            "requested_start_ms": mapping.requested_start_ms,
            "timestamp_order": mapping.timestamp_order,
        }
    ).split(":", 1)[1]


def _version_digest(version: str) -> str | None:
    if not isinstance(version, str) or not version.startswith("pts-"):
        return None
    parts = version.split("-")
    if len(parts) != 3 or len(parts[1]) != 64:
        return None
    try:
        int(parts[1], 16)
        int(parts[2], 16)
    except ValueError:
        return None
    return parts[1]


def _version_binds_content(
    mapping: OriginalPtsMapping,
    rows: Sequence[PtsMappingRow],
) -> bool:
    return _version_digest(mapping.timestamp_mapping_version) == _mapping_content_digest(
        mapping, rows
    )


def _timestamp_ms(timestamp: RawTimestamp) -> Fraction:
    if not isinstance(timestamp, RawTimestamp):
        raise _invalid("a typed RawTimestamp is required")
    _integer(timestamp.stream_index, "stream_index", nonnegative=True)
    _integer(timestamp.pts, "pts")
    if timestamp.duration_pts is not None:
        _integer(timestamp.duration_pts, "duration_pts", nonnegative=True)
    timebase = Fraction(_timebase(timestamp.time_base))
    return timestamp.pts * timebase * 1000


def _derive_rows(mapping: OriginalPtsMapping) -> tuple[PtsMappingRow, ...]:
    if not isinstance(mapping.revision, OriginalVideoRevision):
        raise _invalid("a typed original revision is required")
    _threshold(mapping.policy)
    source_origin = _rational(mapping.source_origin_ms, "source_origin_ms")
    _integer(mapping.requested_start_ms, "requested_start_ms", nonnegative=True)
    if mapping.timestamp_order not in {"presentation", "decode"}:
        raise _invalid("timestamp_order must be presentation or decode")
    if not isinstance(mapping.timestamp_mapping_version, str) or not mapping.timestamp_mapping_version.strip():
        raise _invalid("missing timestamp mapping version")
    if not mapping.timestamps:
        raise _invalid("missing timestamps")

    measured: list[tuple[Fraction, Fraction, TimestampPair]] = []
    streams: set[tuple[int, int]] = set()
    timebases: set[tuple[Fraction, Fraction]] = set()
    for pair in mapping.timestamps:
        if not isinstance(pair, TimestampPair):
            raise _invalid("a typed timestamp pair is required")
        if pair.source_checksum != mapping.revision.source_checksum:
            raise _invalid("mixed or mismatched source checksum")
        local, original = _timestamp_ms(pair.local), _timestamp_ms(pair.original)
        error = _rational(pair.mapping_error_ms, "mapping_error_ms")
        if error < 0:
            raise _invalid("negative mapping error bound")
        streams.add((pair.local.stream_index, pair.original.stream_index))
        timebases.add((Fraction(pair.local.time_base), Fraction(pair.original.time_base)))
        measured.append((local, original, pair))
    if len(streams) != 1 or len(timebases) != 1:
        raise _invalid("mixed streams or timebases")

    actual_first_decode = measured[0][1]
    if mapping.timestamp_order == "decode":
        measured.sort(key=lambda item: item[0])
    local_origin = measured[0][0]
    # A terminal endpoint is proved only by durations on both sides of a pair.
    last = measured[-1][2]
    if last.local.duration_pts and last.original.duration_pts:
        terminal = TimestampPair(
            replace(last.local, pts=last.local.pts + last.local.duration_pts, duration_pts=None),
            replace(last.original, pts=last.original.pts + last.original.duration_pts, duration_pts=None),
            last.source_checksum, last.mapping_error_ms,
        )
        measured.append((_timestamp_ms(terminal.local), _timestamp_ms(terminal.original), terminal))
    if len(measured) < 2:
        raise _invalid("no proved nonempty mapping coverage")

    rows: list[PtsMappingRow] = []
    for index, (local, original, pair) in enumerate(measured):
        if index and (local <= measured[index - 1][0] or original <= measured[index - 1][1]):
            raise _invalid("nonmonotonic PTS correspondence")
        if original < source_origin:
            raise _invalid("negative global PTS requires an explicit source origin")
        rows.append(PtsMappingRow(
            local_pts=pair.local.pts, local_timebase=_timebase(pair.local.time_base),
            original_pts=pair.original.pts, source_timebase=_timebase(pair.original.time_base),
            source_checksum=pair.source_checksum, local_ms=local - local_origin,
            global_ms=original - source_origin, requested_start_ms=mapping.requested_start_ms,
            actual_first_decode_pts_ms=actual_first_decode,
            mapping_error_ms=Fraction(pair.mapping_error_ms),
            timestamp_mapping_version=mapping.timestamp_mapping_version, mapping_status="valid",
            is_boundary=index == len(mapping.timestamps),
        ))
    return tuple(rows)


def build_pts_mapping(
    raw_timestamps: Sequence[RawTimestamp | TimestampPair],
    revision: OriginalVideoRevision,
    *,
    policy: ProcessingPolicySnapshot | None = None,
    requested_start_ms: int = 0,
    source_origin_ms: int | Fraction = 0,
    timestamp_order: str = "presentation",
) -> OriginalPtsMapping:
    """Rebuild into a fresh version; malformed evidence returns mapping_invalid.

The policy must contain mapping_max_error_ms (nonnegative integer). No ambient
policy, average FPS, requested-cut offset, or implied terminal cadence is used.
"""
    pairs = tuple(
        TimestampPair(item, item, revision.source_checksum)
        if isinstance(item, RawTimestamp) and isinstance(revision, OriginalVideoRevision)
        else item for item in raw_timestamps
    )
    mapping = OriginalPtsMapping(
        revision, policy, pairs, (), source_origin_ms, requested_start_ms,
        timestamp_order, f"pts-pending-{uuid4().hex}", "valid",
    )
    try:
        rows = _derive_rows(mapping)
        content_digest = _mapping_content_digest(mapping, rows)
        version = f"pts-{content_digest}-{uuid4().hex}"
        rows = tuple(
            replace(row, timestamp_mapping_version=version) for row in rows
        )
        mapping = replace(
            mapping,
            rows=rows,
            timestamp_mapping_version=version,
        )
        validation = validate_mapping(mapping, _threshold(policy))
        if validation.valid:
            return mapping
        reasons = validation.reasons
    except CausalQAError as error:
        reasons = (str(error),)
    return replace(
        mapping, mapping_status="mapping_invalid", failure_reasons=reasons,
        rows=tuple(replace(row, mapping_status="mapping_invalid") for row in mapping.rows),
    )


def validate_mapping(mapping: OriginalPtsMapping, max_error_ms: int) -> MappingValidation:
    """A caller may tighten, but never relax, the frozen mapping error budget."""
    if not isinstance(mapping, OriginalPtsMapping):
        return MappingValidation(False, "mapping_invalid", Fraction(0),
                                 ("a typed original PTS mapping is required",), "")
    maximum = Fraction(0)
    try:
        limit = min(_integer(max_error_ms, "max_error_ms", nonnegative=True), _threshold(mapping.policy))
        expected = _derive_rows(mapping)
        maximum = max(row.mapping_error_ms for row in expected)
        if maximum > limit:
            raise _invalid("mapping error exceeds frozen validation threshold")
        if mapping.rows != expected:
            raise _invalid("mapping rows do not match original timestamp evidence")
        if not _version_binds_content(mapping, expected):
            raise _invalid("timestamp mapping version is not bound to its contents")
        if mapping.mapping_status != "valid" or mapping.failure_reasons:
            raise _invalid("mapping is invalid or stale")
    except CausalQAError as error:
        return MappingValidation(False, "mapping_invalid", maximum, (str(error),), mapping.timestamp_mapping_version)
    return MappingValidation(True, "valid", maximum, (), mapping.timestamp_mapping_version)


def _require_valid(mapping: OriginalPtsMapping) -> None:
    if not isinstance(mapping, OriginalPtsMapping):
        raise _invalid("a typed original PTS mapping is required")
    validation = validate_mapping(mapping, _threshold(mapping.policy))
    if not validation.valid:
        raise _invalid("mapping validation failed", reasons=validation.reasons)


def _lookup(rows: tuple[PtsMappingRow, ...], local_ms: Fraction) -> Fraction:
    index = bisect_left([row.local_ms for row in rows], local_ms)
    if index < len(rows) and rows[index].local_ms == local_ms:
        return rows[index].global_ms
    if index == 0 or index == len(rows):
        raise _invalid("range extrapolates outside proved PTS coverage")
    left, right = rows[index - 1], rows[index]
    ratio = (local_ms - left.local_ms) / (right.local_ms - left.local_ms)
    return left.global_ms + ratio * (right.global_ms - left.global_ms)


def map_local_range(mapping: OriginalPtsMapping, local_start_ms: int, local_end_ms: int) -> MappedRange:
    _require_valid(mapping)
    start = _integer(local_start_ms, "local_start_ms", nonnegative=True)
    end = _integer(local_end_ms, "local_end_ms", nonnegative=True)
    if end <= start:
        raise _invalid("local range must be nonempty and half-open")
    exact_start = _lookup(mapping.rows, Fraction(start))
    exact_end = _lookup(mapping.rows, Fraction(end))
    # Project inward: integer public ranges cannot claim unproved fractional tails.
    global_start, global_end = ceil(exact_start), floor(exact_end)
    rounding_error = max(global_start - exact_start, exact_end - global_end)
    error = max(row.mapping_error_ms for row in mapping.rows) + rounding_error
    if global_end <= global_start or error > _threshold(mapping.policy):
        raise _invalid("integer range projection is empty or exceeds the frozen error budget")
    return MappedRange(
        LocalTimeSpan(start, end, TimeBasis.PHYSICAL_SEGMENT_LOCAL),
        GlobalTimeSpan(global_start, global_end), exact_start, exact_end, error,
        mapping.timestamp_mapping_version,
    )


def _project_full_coverage(
    mapping: OriginalPtsMapping,
) -> tuple[LocalTimeSpan, GlobalTimeSpan, Fraction, Fraction, Fraction]:
    """Project the complete proved fractional coverage inward to public integers."""
    if len(mapping.rows) < 2:
        raise _invalid("mapping has no complete coverage")
    first, last = mapping.rows[0], mapping.rows[-1]
    local_start_exact, local_end_exact = first.local_ms, last.local_ms
    global_start_exact, global_end_exact = first.global_ms, last.global_ms
    local_start, local_end = ceil(local_start_exact), floor(local_end_exact)
    global_start, global_end = ceil(global_start_exact), floor(global_end_exact)
    if local_end <= local_start or global_end <= global_start:
        raise _invalid("proved mapping coverage projects to an empty range")
    rounding_error = max(
        local_start - local_start_exact,
        local_end_exact - local_end,
        global_start - global_start_exact,
        global_end_exact - global_end,
    )
    error = max(row.mapping_error_ms for row in mapping.rows) + rounding_error
    if error > _threshold(mapping.policy):
        raise _invalid("projected mapping coverage exceeds the frozen error budget")
    return (
        LocalTimeSpan(
            local_start,
            local_end,
            TimeBasis.PHYSICAL_SEGMENT_LOCAL,
        ),
        GlobalTimeSpan(global_start, global_end),
        local_start_exact,
        local_end_exact,
        error,
    )


def map_physical_segment(segment: PhysicalSegment, mapping: OriginalPtsMapping) -> AnalysisWindowMapping:
    _require_valid(mapping)
    if not isinstance(segment, PhysicalSegment) or not isinstance(segment.artifact, ArtifactRef):
        raise _invalid("a physical segment with a typed artifact reference is required")
    scope = segment.artifact.scope
    revision = mapping.revision
    if (scope.revision_id, scope.video_id, scope.source_checksum, scope.timeline_version) != (
        revision.revision_id, revision.video_id, revision.source_checksum, revision.timeline_version,
    ):
        raise _invalid("segment revision identity mismatch")
    if not isinstance(segment.actual_range, GlobalTimeSpan) or not isinstance(segment.requested_range, GlobalTimeSpan):
        raise _invalid("segment ranges must be typed global ranges")
    if (
        segment.artifact.kind is not ArtifactKind.MEDIA_SEGMENT
        or segment.timestamp_mapping_version != mapping.timestamp_mapping_version
        or segment.policy_config_hash != mapping.policy.config_hash
        or segment.content_hash != segment.artifact.content_digest
        or segment.cache_status != "ready"
        or _rational(segment.timeline_origin_ms, "timeline_origin_ms") != mapping.timeline_origin_ms
        or _timebase(segment.source_timebase) != mapping.rows[0].source_timebase
        or segment.requested_range.start_ms != mapping.requested_start_ms
    ):
        raise _invalid("segment provenance or mapping identity mismatch")
    if not segment.physical_segment_id or not segment.provenance:
        raise _invalid("segment identity and provenance are required")
    local_range, global_range, _, _, _ = _project_full_coverage(mapping)
    if global_range != segment.actual_range:
        raise _invalid("segment actual range differs from proved mapping coverage")
    return AnalysisWindowMapping(
        segment.physical_segment_id,
        TimelineContext(revision.revision_id, revision.source_checksum, revision.timeline_version),
        local_range, global_range, mapping.timestamp_mapping_version,
        mapping.policy.config_hash,
    )


def require_mapping_dependency(dependency: AnalysisWindowMapping, mapping: OriginalPtsMapping) -> None:
    try:
        _require_valid(mapping)
        dependency.context.require(
            mapping.revision.revision_id, mapping.revision.source_checksum, mapping.revision.timeline_version,
        )
        if (dependency.timestamp_mapping_version != mapping.timestamp_mapping_version
                or dependency.policy_config_hash != mapping.policy.config_hash):
            raise _invalid("dependency was produced by a different mapping version or policy")
        mapped = map_local_range(
            mapping,
            dependency.local_range.start_ms,
            dependency.local_range.end_ms,
        )
        if mapped.global_range != dependency.global_range:
            local_range, global_range, _, _, _ = _project_full_coverage(mapping)
            if (
                dependency.local_range != local_range
                or dependency.global_range != global_range
            ):
                raise _invalid("dependency range no longer matches mapping")
    except CausalQAError as error:
        raise _invalid(str(error), dependency_status="stale") from error


__all__ = [
    "build_pts_mapping", "map_local_range", "validate_mapping", "map_physical_segment",
    "TimestampPair", "PhysicalSegment",
]
