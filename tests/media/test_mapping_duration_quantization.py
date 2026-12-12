"""Publication compares rounded metadata without rounding source PTS evidence."""
from contextlib import ExitStack, closing
from dataclasses import replace
from fractions import Fraction
import json
from types import SimpleNamespace

import pytest

from tests.media.test_integration_revision_timeline import (
    CREATED_AT, FIXTURE_PATH, create_revision, make_service, scope_for,
)
from tests.media.test_pts_mapping import fixture as packet_fixture
from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult, RawTimestamp
from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping, map_local_range
from xihevideo_causal_qa.media.timeline import TimestampPair
from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot
from xihevideo_causal_qa.services.revision_service import RevisionService


@pytest.fixture
def source(tmp_path):
    import sqlite3

    with ExitStack() as stack:
        def make(*, duration="16.1669921875", timebase="1/10240", threshold=1):
            connection = stack.enter_context(closing(sqlite3.connect(":memory:")))
            storage_paths = {}
            initial, policy = make_service(connection, storage_paths)
            policy = ProcessingPolicySnapshot.freeze(
                {**policy.settings, "mapping_max_error_ms": threshold},
                policy_snapshot_id=policy.policy_snapshot_id,
            )
            payload = json.loads(FIXTURE_PATH.read_text("utf-8"))
            payload["format"]["duration"] = duration
            payload["streams"][0]["time_base"] = timebase
            runner = SimpleNamespace(run=lambda *args, **kwargs: FfprobeResult(0, json.dumps(payload)))
            service = RevisionService(initial._repository, policy_snapshot=policy,
                probe_runner=runner, clock=lambda: CREATED_AT)
            record = create_revision(service, tmp_path, storage_paths, "quantized", b"source fixture")
            return service, record, policy

        yield make


def endpoint_mapping(record, policy, end, *, origin_pts=0, source_origin=None, boundary=True, error=0):
    timebase = record.source_timebase
    ticks = Fraction(end) / (Fraction(timebase) * 1000)
    assert ticks.denominator == 1
    middle = ticks.numerator // 2
    pts = (0, middle) if boundary else (0, ticks.numerator)
    durations = (middle, ticks.numerator - middle) if boundary else (None, None)
    pairs = tuple(TimestampPair(
        RawTimestamp(0, stamp + origin_pts, timebase, duration),
        RawTimestamp(0, stamp + origin_pts, timebase, duration),
        record.revision.source_checksum, Fraction(error),
    ) for stamp, duration in zip(pts, durations))
    origin = origin_pts * Fraction(timebase) * 1000 if source_origin is None else source_origin
    return build_pts_mapping(pairs, record.revision, policy=policy, source_origin_ms=origin)


@pytest.mark.parametrize("origin_pts", [0, 20480, -20480])
def test_observed_fractional_endpoint_publishes_without_mutating_pts(source, origin_pts):
    service, record, policy = source()
    end = Fraction(2069375, 128)
    assert record.duration_ms == 16167
    mapping = endpoint_mapping(record, policy, end, origin_pts=origin_pts)
    assert mapping.mapping_status == "valid"
    assert mapping.rows[-1].local_ms == mapping.rows[-1].global_ms == end
    assert mapping.rows[-1].is_boundary
    service.commit_mapping(record.revision.revision_id, mapping)
    before = service._repository.list_pts_mappings(record.revision.revision_id)
    ready = service.validate_media_revision(record.revision.revision_id)
    assert ready.mapping_coverage.complete, ready.failure_reasons
    assert ready.mapping_coverage.covered_local_end_ms == end
    assert ready.publishable
    assert service.publish_if_ready(record.revision.revision_id, None).published
    assert service.get_revision(scope_for(record)) == record
    assert service._repository.list_pts_mappings(record.revision.revision_id) == before
    assert before[0].rows == mapping.rows
    with pytest.raises(CausalQAError, match="extrapolates"):
        map_local_range(mapping, 0, record.duration_ms)


@pytest.mark.parametrize("name,duration,expected,end", [
    ("cfr", "0.133466667", 133, Fraction(2002, 15)),
    ("vfr", "0.166833333", 167, Fraction(1001, 6)),
])
def test_cfr_and_vfr_duration_quantization_uses_actual_packet_end(source, name, duration, expected, end):
    packets = packet_fixture(name)
    service, record, policy = source(duration=duration, timebase=packets["time_base"])
    assert record.duration_ms == expected
    mapping = build_pts_mapping(tuple(RawTimestamp(0, pts, packets["time_base"], length)
        for pts, length in zip(packets["pts"], packets["durations"])), record.revision, policy=policy)
    service.commit_mapping(record.revision.revision_id, mapping)
    assert mapping.rows[-1].local_ms == end
    outcome = service.publish_if_ready(record.revision.revision_id, None)
    assert outcome.published, outcome.readiness.failure_reasons
    assert outcome.readiness.mapping_coverage.covered_local_end_ms == end


@pytest.mark.parametrize("duration,end,complete", [
    ("1.001", Fraction(2001, 2), True),  # Half-up, not Python's half-even round().
    ("1.001", Fraction(2001, 2) - Fraction(1, 10**14), False),
    ("1.001", Fraction(2001, 2) + Fraction(1, 10**14), True),
    ("1.001", Fraction(1000), False),
    ("1.001", Fraction(1001), True),
    ("16.167", Fraction(16166499, 1000), False),
    ("16.167", Fraction(32333, 2), True),
    ("16.167", Fraction(16166), False),
    ("16.167", Fraction(16167) - Fraction(1001, 30), False),
])
def test_exact_half_millisecond_threshold_does_not_become_frame_tolerance(source, duration, end, complete):
    service, record, policy = source(duration=duration, timebase=f"1/{end.denominator * 1000}")
    mapping = endpoint_mapping(record, policy, end)
    service.commit_mapping(record.revision.revision_id, mapping)
    outcome = service.publish_if_ready(record.revision.revision_id, None)
    assert outcome.published is complete, outcome.readiness.failure_reasons
    coverage = outcome.readiness.mapping_coverage
    assert coverage.covered_local_end_ms == end
    assert coverage.complete is complete
    assert coverage.reasons == (() if complete else ("mapping_coverage_partial",))


def test_rounded_endpoint_without_proved_packet_boundary_is_still_partial(source):
    service, record, policy = source()
    mapping = endpoint_mapping(record, policy, Fraction(2069375, 128), boundary=False)
    assert mapping.mapping_status == "valid" and not mapping.rows[-1].is_boundary
    service.commit_mapping(record.revision.revision_id, mapping)
    result = service.publish_if_ready(record.revision.revision_id, None)
    assert not result.published
    assert result.readiness.mapping_coverage.reasons == ("mapping_coverage_partial",)


def test_rounded_local_endpoint_cannot_conceal_a_real_source_gap(source):
    service, record, policy = source(duration="1.001", timebase="1/10000")
    mapping = build_pts_mapping((
        TimestampPair(RawTimestamp(0, 0, "1/10000", 5000),
                      RawTimestamp(0, 0, "1/10000", 5000), record.revision.source_checksum),
        TimestampPair(RawTimestamp(0, 5000, "1/10000", 5006),
                      RawTimestamp(0, 5000, "1/10000", 5000), record.revision.source_checksum),
    ), record.revision, policy=policy)
    assert mapping.mapping_status == "valid"
    assert mapping.rows[-1].local_ms == Fraction(5003, 5)
    assert mapping.rows[-1].global_ms == 1000
    service.commit_mapping(record.revision.revision_id, mapping)
    assert not service.publish_if_ready(record.revision.revision_id, None).published


@pytest.mark.parametrize("source_origin", [Fraction(-1, 1000), Fraction(1, 1000)])
def test_quantized_end_does_not_hide_bad_global_origin(source, source_origin):
    service, record, policy = source()
    mapping = endpoint_mapping(record, policy, Fraction(2069375, 128), source_origin=source_origin)
    if mapping.mapping_status == "valid":
        service.commit_mapping(record.revision.revision_id, mapping)
    else:
        with pytest.raises(CausalQAError):
            service.commit_mapping(record.revision.revision_id, mapping)
    result = service.publish_if_ready(record.revision.revision_id, None)
    assert not result.published
    assert not result.readiness.mapping_coverage.complete


def test_quantized_end_does_not_hide_nonzero_local_origin(source):
    service, record, policy = source()
    mapping = endpoint_mapping(record, policy, Fraction(2069375, 128))
    service.commit_mapping(record.revision.revision_id, mapping)
    stored, = service._repository.list_pts_mappings(record.revision.revision_id)
    invalid = replace(stored, rows=(replace(stored.rows[0], local_ms=Fraction(1, 1000)), *stored.rows[1:]))
    coverage = service._mapping_coverage(record, (invalid,))
    assert not coverage.complete
    assert coverage.reasons == ("mapping_coverage_partial",)


@pytest.mark.parametrize("threshold,error,valid", [(0, 0, True), (1, 1, True),
    (0, Fraction(1, 1000), False), (1, Fraction(1001, 1000), False)])
def test_duration_quantization_does_not_relax_frozen_mapping_error_budget(source, threshold, error, valid):
    service, record, policy = source(threshold=threshold)
    mapping = endpoint_mapping(record, policy, Fraction(2069375, 128), error=error)
    if valid:
        service.commit_mapping(record.revision.revision_id, mapping)
        assert service.publish_if_ready(record.revision.revision_id, None).published
    else:
        with pytest.raises(CausalQAError) as failure:
            service.commit_mapping(record.revision.revision_id, mapping)
        assert failure.value.code is ErrorCode.MAPPING_INVALID
        assert not service.publish_if_ready(record.revision.revision_id, None).published


@pytest.mark.parametrize("field,value", [("revision_id", "other-revision"), ("video_id", "other-video"),
    ("source_checksum", "sha256:" + "f" * 64), ("timeline_version", "other-timeline")])
def test_rounded_endpoint_cannot_cross_revision_scope(source, field, value):
    service, record, policy = source()
    other = replace(record, revision=replace(record.revision, **{field: value}))
    mapping = endpoint_mapping(other, policy, Fraction(2069375, 128))
    with pytest.raises(CausalQAError) as failure:
        service.commit_mapping(record.revision.revision_id, mapping)
    assert failure.value.code is ErrorCode.REVISION_MISMATCH
    assert not service.publish_if_ready(record.revision.revision_id, None).published
