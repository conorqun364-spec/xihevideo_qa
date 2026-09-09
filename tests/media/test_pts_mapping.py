from __future__ import annotations

import importlib
import json
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan, OriginalVideoRevision, ProcessingPolicySnapshot, ScopeContext,
)
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef


FIXTURES = Path(__file__).parents[1] / "fixtures" / "media"
CHECKSUM = "sha256:" + "1" * 64


@pytest.fixture
def api():
    # A behavioral assertion keeps the initial missing implementation RED explicit.
    assert importlib.util.find_spec("xihevideo_causal_qa.media.pts_mapping"), "missing PTS mapper"
    return importlib.import_module("xihevideo_causal_qa.media.pts_mapping")


def revision():
    return OriginalVideoRevision("rev-1", "video-1", CHECKSUM, "fp-1", "tl-1", ("source",))


def policy(threshold=1):
    return ProcessingPolicySnapshot.freeze({
        "frame_sampling_method": "fps_change", "mapping_max_error_ms": threshold,
    })


def fixture(name):
    if name in {"stream_copy_offset", "negative_pts"}:
        return json.loads((FIXTURES / f"{name}.json").read_text())
    return json.loads((FIXTURES / "pts_mapping_cases.json").read_text())[name]


def samples(api, name):
    data = fixture(name)
    if "local_pts" in data:
        return [api.TimestampPair(
            local=RawTimestamp(0, local, data["time_base"], duration),
            original=RawTimestamp(0, original, data["time_base"], duration),
            source_checksum=CHECKSUM,
        ) for local, original, duration in zip(
            data["local_pts"], data["original_pts"], data["durations"], strict=True,
        )]
    return [RawTimestamp(0, pts, data["time_base"], duration)
            for pts, duration in zip(data["pts"], data["durations"], strict=True)]


def build(api, name="cfr", **kwargs):
    return api.build_pts_mapping(samples(api, name), revision(), policy=policy(), **kwargs)


def assert_invalid(api, mapping):
    validation = api.validate_mapping(mapping, 1)
    assert not validation.valid
    assert not validation.publishable
    assert validation.mapping_status == "mapping_invalid"
    assert validation.error_code is ErrorCode.MAPPING_INVALID
    with pytest.raises(CausalQAError) as error:
        api.map_local_range(mapping, 0, 1)
    assert error.value.code is ErrorCode.MAPPING_INVALID


def test_cfr_mapping_is_monotonic_and_half_open(api):
    mapping = build(api)
    assert api.validate_mapping(mapping, 1).publishable
    assert [r.global_ms for r in mapping.rows[:4]] == [
        Fraction(0), Fraction(1001, 30), Fraction(1001, 15), Fraction(1001, 10),
    ]
    mapped = api.map_local_range(mapping, 0, 100)
    assert mapped.global_range == GlobalTimeSpan(0, 100)
    assert mapped.global_range.contains(99)
    assert not mapped.global_range.contains(100)
    assert all(isinstance(row.global_ms, Fraction) for row in mapping.rows)


def test_vfr_mapping_uses_packet_pts_not_average_fps(api):
    mapping = build(api, "vfr")
    assert [row.local_ms for row in mapping.rows[:4]] == [
        Fraction(0), Fraction(1001, 30), Fraction(1001, 10), Fraction(2002, 15),
    ]
    assert api.map_local_range(mapping, 34, 100).global_range == GlobalTimeSpan(34, 100)


def test_paired_vfr_uses_actual_lookup_and_interpolation(api):
    mapping = build(api, "paired_vfr")
    assert api.map_local_range(mapping, 40, 100).global_range == GlobalTimeSpan(1050, 1140)
    mapped = api.map_local_range(mapping, 60, 80)
    assert (mapped.exact_start_ms, mapped.exact_end_ms) == (Fraction(1080), Fraction(1110))


def test_b_frame_decode_reorder_is_explicit_and_preserves_pts(api):
    mapping = build(api, "b_frames", timestamp_order="decode")
    assert [row.original_pts for row in mapping.rows] == [0, 40, 80, 120, 160, 200]
    assert api.map_local_range(mapping, 0, 200).global_range == GlobalTimeSpan(0, 200)
    assert_invalid(api, build(api, "b_frames"))


def test_stream_copy_uses_actual_first_pts_and_preserves_480ms_offset(api):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    assert mapping.timeline_origin_ms == 179520
    assert mapping.actual_first_decode_pts_ms == 179520
    mapped = api.map_local_range(mapping, 4000, 7000)
    assert mapped.global_range == GlobalTimeSpan(183520, 186520)
    for row in mapping.rows:
        assert row.requested_start_ms == 180000
        assert row.actual_first_decode_pts_ms == 179520
        assert row.timestamp_mapping_version == mapping.timestamp_mapping_version
        assert row.mapping_status == "valid"
        assert row.local_timebase == row.source_timebase == "1/90000"
        assert row.mapping_error_ms == 0


def test_negative_start_pts_are_normalized_with_explicit_origin(api):
    mapping = build(api, "negative_pts", source_origin_ms=-80)
    assert mapping.source_origin_ms == -80
    assert mapping.actual_first_decode_pts_ms == -80
    assert mapping.timeline_origin_ms == 0
    assert mapping.rows[0].original_pts == -7200
    assert api.map_local_range(mapping, 0, 160).global_range == GlobalTimeSpan(0, 160)
    assert_invalid(api, build(api, "negative_pts"))


@pytest.mark.parametrize("order", ["presentation", "decode"])
def test_non_monotonic_mapping_is_invalid_and_blocks_publish(api, order):
    assert_invalid(api, build(api, "nonmonotonic", timestamp_order=order))


def test_mixed_checksum_is_invalid(api):
    raw = samples(api, "stream_copy_offset")
    raw[1] = replace(raw[1], source_checksum="different")
    assert_invalid(api, api.build_pts_mapping(raw, revision(), policy=policy()))


@pytest.mark.parametrize("timebase", [None, "", "1/0", "0/1", "-1/1000", True])
def test_missing_or_invalid_timebase_fails_closed(api, timebase):
    raw = samples(api, "cfr")
    raw[0] = replace(raw[0], time_base=timebase)
    assert_invalid(api, api.build_pts_mapping(raw, revision(), policy=policy()))


def test_mapping_error_over_threshold_marks_stale_dependency(api):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    dependency = api.map_physical_segment(segment(api, mapping), mapping)
    raw = samples(api, "stream_copy_offset")
    raw[1] = replace(raw[1], mapping_error_ms=Fraction(3, 2))
    bad = api.build_pts_mapping(raw, revision(), policy=policy(), requested_start_ms=180000)
    assert_invalid(api, bad)
    with pytest.raises(CausalQAError) as error:
        dependency.require_fresh(bad)
    assert error.value.code is ErrorCode.MAPPING_INVALID
    assert error.value.details["dependency_status"] == "stale"


def test_policy_threshold_is_frozen_and_cannot_be_relaxed(api):
    raw = samples(api, "paired_vfr")
    raw[0] = replace(raw[0], mapping_error_ms=Fraction(3, 2))
    mapping = api.build_pts_mapping(raw, revision(), policy=policy(1))
    assert not api.validate_mapping(mapping, 1000).valid
    allowed = api.build_pts_mapping(raw, revision(), policy=policy(2))
    assert api.validate_mapping(allowed, 2).valid
    assert not api.validate_mapping(allowed, 1).valid


@pytest.mark.parametrize("threshold", [None, -1, True, 1.5, "1"])
def test_invalid_frozen_threshold_is_not_defaulted(api, threshold):
    assert_invalid(api, api.build_pts_mapping(samples(api, "cfr"), revision(), policy=policy(threshold)))


def test_missing_policy_threshold_is_not_defaulted(api):
    snapshot = ProcessingPolicySnapshot.freeze({"frame_sampling_method": "fps_change"})
    assert_invalid(api, api.build_pts_mapping(samples(api, "cfr"), revision(), policy=snapshot))


@pytest.mark.parametrize("start,end", [(-1, 10), (0, 134), (133, 134), (10, 10), (20, 10), (False, 10), (0, 1.5)])
def test_range_extrapolation_and_invalid_bounds_fail_closed(api, start, end):
    with pytest.raises(CausalQAError) as error:
        api.map_local_range(build(api), start, end)
    assert error.value.code is ErrorCode.MAPPING_INVALID


def test_terminal_duration_proves_half_open_end_without_extrapolation(api):
    mapping = build(api, "negative_pts", source_origin_ms=-80)
    assert mapping.rows[-1].is_boundary
    assert mapping.rows[-1].local_ms == 160
    assert api.map_local_range(mapping, 120, 160).global_range == GlobalTimeSpan(120, 160)
    with pytest.raises(CausalQAError):
        api.map_local_range(mapping, 120, 161)


def test_missing_terminal_duration_does_not_invent_coverage(api):
    raw = samples(api, "negative_pts")
    raw[-1] = replace(raw[-1], duration_pts=None)
    mapping = api.build_pts_mapping(raw, revision(), policy=policy(), source_origin_ms=-80)
    assert api.map_local_range(mapping, 0, 120).global_range == GlobalTimeSpan(0, 120)
    with pytest.raises(CausalQAError):
        api.map_local_range(mapping, 0, 121)


def test_fractional_global_rounding_never_expands_proven_coverage(api):
    pairs = [api.TimestampPair(RawTimestamp(0, p, "1/1000"),
                              RawTimestamp(0, q, "1/3000"), CHECKSUM)
             for p, q in [(0, 1), (10, 31)]]
    mapping = api.build_pts_mapping(pairs, revision(), policy=policy())
    mapped = api.map_local_range(mapping, 0, 10)
    assert mapped.exact_start_ms == Fraction(1, 3)
    assert mapped.exact_end_ms == Fraction(31, 3)
    assert mapped.global_range == GlobalTimeSpan(1, 10)
    with pytest.raises(CausalQAError):
        api.map_local_range(mapping, 0, 1)


def segment(api, mapping, **kwargs):
    scope = ScopeContext("tenant", "org", "video-1", CHECKSUM, "rev-1", "tl-1", ("source",))
    artifact = ArtifactRef.create(
        kind=ArtifactKind.MEDIA_SEGMENT, scope=scope, storage_key="derived/segment.mp4",
        content_digest="sha256:segment", size_bytes=10, media_type="video/mp4",
        source_refs=("source",), provenance=("cut",), created_at=datetime(2026, 9, 7, tzinfo=timezone.utc),
    )
    fields = dict(physical_segment_id="segment-1", artifact=artifact,
                  requested_range=GlobalTimeSpan(180000, 189520),
                  actual_range=GlobalTimeSpan(179520, 189560),
                  timeline_origin_ms=Fraction(179520), source_timebase="1/90000",
                  timestamp_mapping_version=mapping.timestamp_mapping_version,
                  policy_config_hash=mapping.policy.config_hash,
                  content_hash=artifact.content_digest, provenance=("cut",))
    fields.update(kwargs)
    return api.PhysicalSegment(**fields)


def test_map_physical_segment_retains_identity_and_actual_coverage(api):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    physical = segment(api, mapping)
    window = api.map_physical_segment(physical, mapping)
    assert window.global_range == physical.actual_range
    assert (window.local_range.start_ms, window.local_range.end_ms) == (0, 10040)
    assert window.timestamp_mapping_version == mapping.timestamp_mapping_version
    window.require_fresh(mapping)


def test_rebuild_changes_version_and_invalidates_old_dependency(api):
    first = build(api, "stream_copy_offset", requested_start_ms=180000)
    window = api.map_physical_segment(segment(api, first), first)
    second = build(api, "stream_copy_offset", requested_start_ms=180000)
    assert first.timestamp_mapping_version != second.timestamp_mapping_version
    with pytest.raises(CausalQAError) as error:
        window.require_fresh(second)
    assert error.value.details["dependency_status"] == "stale"
    assert api.validate_mapping(first, 1).valid


@pytest.mark.parametrize("overrides", [
    {"timestamp_mapping_version": "old"}, {"policy_config_hash": "other"},
    {"timeline_origin_ms": Fraction(180000)}, {"source_timebase": "1/1000"},
    {"actual_range": GlobalTimeSpan(179520, 189561)},
    {"requested_range": GlobalTimeSpan(180001, 189520)},
    {"content_hash": "other"}, {"cache_status": "stale"},
])
def test_segment_mismatches_block_mapping(api, overrides):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    with pytest.raises(CausalQAError) as error:
        api.map_physical_segment(segment(api, mapping, **overrides), mapping)
    assert error.value.code is ErrorCode.MAPPING_INVALID


def test_segment_wrong_revision_identity_is_rejected(api):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    other = replace(mapping, revision=replace(revision(), revision_id="rev-2"))
    with pytest.raises(CausalQAError):
        api.map_physical_segment(segment(api, mapping), other)


def test_mapping_rows_are_immutable_and_revalidated(api):
    mapping = build(api)
    with pytest.raises(FrozenInstanceError):
        mapping.rows[0].global_ms = 42
    altered = replace(mapping, rows=(replace(mapping.rows[0], global_ms=Fraction(42)), *mapping.rows[1:]))
    assert_invalid(api, altered)


@pytest.mark.parametrize("mutation", ["empty", "duplicate", "stream", "duration", "pts"])
def test_invalid_raw_timestamps_fail_closed(api, mutation):
    raw = samples(api, "cfr")
    if mutation == "empty":
        raw = []
    elif mutation == "duplicate":
        raw[1] = raw[0]
    elif mutation == "stream":
        raw[1] = replace(raw[1], stream_index=1)
    elif mutation == "duration":
        raw[-1] = replace(raw[-1], duration_pts=-1)
    else:
        raw[0] = replace(raw[0], pts=True)
    assert_invalid(api, api.build_pts_mapping(raw, revision(), policy=policy()))


@pytest.mark.parametrize("timebase", [None, "", "1/0"])
def test_segment_invalid_timebase_uses_mapping_error_code(api, timebase):
    mapping = build(api, "stream_copy_offset", requested_start_ms=180000)
    with pytest.raises(CausalQAError) as error:
        api.map_physical_segment(segment(api, mapping, source_timebase=timebase), mapping)
    assert error.value.code is ErrorCode.MAPPING_INVALID


def test_corrupted_policy_is_mapping_invalid_at_every_entrypoint(api):
    mapping = build(api)
    corrupted = replace(mapping, policy=replace(mapping.policy,
        settings={"frame_sampling_method": "not-a-method", "mapping_max_error_ms": 1}))
    assert_invalid(api, corrupted)


def test_untyped_mapping_validation_is_fail_closed(api):
    validation = api.validate_mapping(None, 1)
    assert not validation.publishable
    assert validation.error_code is ErrorCode.MAPPING_INVALID


def test_distinct_local_and_source_timebases_and_large_pts_remain_exact(api):
    origin = 2 ** 54
    pairs = [api.TimestampPair(
        RawTimestamp(1, local, "1/48000", 1920),
        RawTimestamp(0, original, "1/90000", 3600), CHECKSUM,
    ) for local, original in [(48000, origin), (49920, origin + 3600)]]
    mapping = api.build_pts_mapping(pairs, revision(), policy=policy())
    result = api.map_local_range(mapping, 0, 80)
    assert result.exact_start_ms == Fraction(origin, 90)
    assert result.exact_end_ms == Fraction(origin, 90) + 80
    assert mapping.rows[1].local_ms == 40


@pytest.mark.parametrize("side", ["local", "original"])
def test_one_sided_duration_cannot_prove_terminal_coverage(api, side):
    pairs = samples(api, "paired_vfr")
    pairs[-1] = replace(pairs[-1], **{side: replace(getattr(pairs[-1], side), duration_pts=None)})
    mapping = api.build_pts_mapping(pairs, revision(), policy=policy())
    assert mapping.rows[-1].local_ms == 160
    assert not mapping.rows[-1].is_boundary
    assert api.map_local_range(mapping, 100, 160).global_range == GlobalTimeSpan(1140, 1200)
    with pytest.raises(CausalQAError):
        api.map_local_range(mapping, 160, 161)


def test_decode_order_pairs_are_sorted_together_not_independently(api):
    pairs = samples(api, "paired_vfr")
    reordered = [pairs[i] for i in [0, 3, 1, 2]]
    mapping = api.build_pts_mapping(reordered, revision(), policy=policy(), timestamp_order="decode")
    assert api.map_local_range(mapping, 40, 100).global_range == GlobalTimeSpan(1050, 1140)


def test_projection_error_is_included_in_frozen_budget(api):
    pairs = [api.TimestampPair(RawTimestamp(0, p, "1/1000"),
                              RawTimestamp(0, q, "1/3000"), CHECKSUM, Fraction(1, 2))
             for p, q in [(0, 1), (10, 31)]]
    mapping = api.build_pts_mapping(pairs, revision(), policy=policy())
    assert api.validate_mapping(mapping, 1).valid
    with pytest.raises(CausalQAError) as error:
        api.map_local_range(mapping, 0, 10)
    assert error.value.code is ErrorCode.MAPPING_INVALID


def changed_curve_with_old_version(api):
    def curve(midpoint):
        pairs = [api.TimestampPair(RawTimestamp(0, local, "1/1000"),
                                   RawTimestamp(0, original, "1/1000"), CHECKSUM)
                 for local, original in [(0, 0), (100, midpoint), (200, 200)]]
        return api.build_pts_mapping(pairs, revision(), policy=policy())

    original, changed = curve(100), curve(150)
    dependency = api.map_physical_segment(segment(
        api, original, requested_range=GlobalTimeSpan(0, 200),
        actual_range=GlobalTimeSpan(0, 200), timeline_origin_ms=Fraction(0),
        source_timebase="1/1000",
    ), original)
    assert api.map_local_range(original, 50, 100).global_range == GlobalTimeSpan(50, 100)
    assert api.map_local_range(changed, 50, 100).global_range == GlobalTimeSpan(75, 150)
    assert api.map_local_range(original, 0, 200).global_range == api.map_local_range(changed, 0, 200).global_range
    forged = replace(
        changed, timestamp_mapping_version=original.timestamp_mapping_version,
        rows=tuple(replace(row, timestamp_mapping_version=original.timestamp_mapping_version)
                   for row in changed.rows),
    )
    return original, dependency, forged


def test_review_version_reuse_with_changed_internal_curve_is_invalid(api):
    original, _, forged = changed_curve_with_old_version(api)
    assert api.validate_mapping(original, 1).valid
    assert_invalid(api, forged)


def test_review_dependency_rejects_version_reuse_despite_same_endpoints(api):
    original, dependency, forged = changed_curve_with_old_version(api)
    dependency.require_fresh(original)
    with pytest.raises(CausalQAError) as error:
        dependency.require_fresh(forged)
    assert error.value.code is ErrorCode.MAPPING_INVALID
    assert error.value.details["dependency_status"] == "stale"


def fractional_tail_segment(api):
    pairs = [api.TimestampPair(RawTimestamp(0, local, "1/3000"),
                               RawTimestamp(0, original, "1/3000"), CHECKSUM)
             for local, original in [(0, 2), (1000, 1002)]]
    mapping = api.build_pts_mapping(pairs, revision(), policy=policy())
    physical = segment(
        api, mapping, requested_range=GlobalTimeSpan(0, 334),
        actual_range=GlobalTimeSpan(1, 334), timeline_origin_ms=Fraction(2, 3),
        source_timebase="1/3000",
    )
    return mapping, physical


def test_review_segment_keeps_proven_fractional_tail(api):
    mapping, physical = fractional_tail_segment(api)
    assert mapping.rows[-1].local_ms == Fraction(1000, 3)
    assert mapping.rows[-1].global_ms == Fraction(334)
    assert api.validate_mapping(mapping, 1).valid
    window = api.map_physical_segment(physical, mapping)
    assert window.global_range == GlobalTimeSpan(1, 334)
    assert (window.local_range.start_ms, window.local_range.end_ms) == (0, 333)
    # The integer local projection is not the complete segment coverage.
    assert api.map_local_range(mapping, 0, 333).global_range == GlobalTimeSpan(1, 333)
    window.require_fresh(mapping)


def test_review_fractional_tail_does_not_authorize_extrapolation(api):
    mapping, physical = fractional_tail_segment(api)
    with pytest.raises(CausalQAError) as error:
        api.map_physical_segment(replace(physical, actual_range=GlobalTimeSpan(1, 335)), mapping)
    assert error.value.code is ErrorCode.MAPPING_INVALID
    with pytest.raises(CausalQAError) as error:
        api.map_local_range(mapping, 0, 334)
    assert error.value.code is ErrorCode.MAPPING_INVALID
