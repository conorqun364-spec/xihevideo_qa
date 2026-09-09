from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone, tzinfo
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.media import (
    LocalTimeSpan,
    MediaRevisionRecord,
    MediaRevisionStatus,
    TimelineContext,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    TimeBasis,
)


CREATED_AT = datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc)


def make_revision() -> OriginalVideoRevision:
    return OriginalVideoRevision(
        revision_id="revision-1",
        video_id="video-1",
        source_checksum=f"sha256:{'1' * 64}",
        media_fingerprint=f"sha256:{'2' * 64}",
        timeline_version="timeline-v1",
        provenance=("upload:source-1",),
    )


def make_policy() -> ProcessingPolicySnapshot:
    return ProcessingPolicySnapshot.freeze(
        {
            "frame_sampling_method": "fps_change",
            "max_frames": 120,
            "scan_step_ms": 500,
        },
        policy_snapshot_id="policy-1",
    )


class PseudoAwareTimezone(tzinfo):
    def utcoffset(self, dt: datetime | None) -> None:
        return None


class ExplodingTimezone(tzinfo):
    def __init__(self, exception_type: type[Exception]) -> None:
        self._exception_type = exception_type

    def utcoffset(self, dt: datetime | None) -> None:
        raise self._exception_type("cannot determine UTC offset")


def bind_record(
    policy: object | None = None,
    **overrides: object,
) -> MediaRevisionRecord:
    values: dict[str, object] = {
        "revision": make_revision(),
        "policy": make_policy() if policy is None else policy,
        "storage_key": "source/video-1/revision-1.mp4",
        "duration_ms": 60_000,
        "source_timebase": "1/90000",
        "created_at": CREATED_AT,
    }
    values.update(overrides)
    return MediaRevisionRecord.bind(**values)  # type: ignore[arg-type]


def test_media_revision_record_requires_phase0_policy_snapshot() -> None:
    policy = make_policy()
    impostors = (
        {
            "policy_snapshot_id": policy.policy_snapshot_id,
            "config_hash": policy.config_hash,
            "sampling_profile_hash": policy.sampling_profile_hash,
        },
        SimpleNamespace(
            policy_snapshot_id=policy.policy_snapshot_id,
            config_hash=policy.config_hash,
            sampling_profile_hash=policy.sampling_profile_hash,
        ),
    )

    for impostor in impostors:
        with pytest.raises(ContractError) as exc_info:
            bind_record(impostor)
        assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


def test_media_revision_record_preserves_phase0_policy_identity() -> None:
    revision = make_revision()
    policy = make_policy()

    record = MediaRevisionRecord.bind(
        revision=revision,
        policy=policy,
        storage_key="source/video-1/revision-1.mp4",
        duration_ms=60_000,
        source_timebase="1/90000",
        created_at=CREATED_AT,
    )

    assert record.revision is revision
    assert record.policy_snapshot_id == policy.policy_snapshot_id
    assert record.policy_config_hash == policy.config_hash
    assert record.sampling_profile_hash == policy.sampling_profile_hash
    assert record.storage_key == "source/video-1/revision-1.mp4"
    assert record.duration_ms == 60_000
    assert record.source_timebase == "1/90000"
    assert record.created_at is CREATED_AT
    assert record.digest().startswith("sha256:")
    assert tuple(status.value for status in MediaRevisionStatus) == (
        "staged",
        "active",
        "stale",
        "invalid",
    )


@pytest.mark.parametrize(
    "source_timebase",
    (
        "",
        "   ",
        "abc",
        "1/0",
        "0/1",
        "-1/90000",
        "1/-90000",
        "1",
        "1.0",
    ),
)
def test_media_revision_record_rejects_invalid_source_timebase(
    source_timebase: str,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        bind_record(source_timebase=source_timebase)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "source_timebase"


def test_media_revision_record_normalizes_equivalent_source_timebase() -> None:
    canonical = bind_record(source_timebase="1/90000")
    equivalent = bind_record(source_timebase="2/180000")

    assert equivalent.source_timebase == "1/90000"
    assert equivalent.digest() == canonical.digest()


@pytest.mark.parametrize(
    "created_at",
    (
        CREATED_AT.replace(tzinfo=None),
        CREATED_AT.replace(tzinfo=PseudoAwareTimezone()),
    ),
)
def test_media_revision_record_rejects_non_aware_created_at(
    created_at: datetime,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        bind_record(created_at=created_at)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "created_at"


@pytest.mark.parametrize("exception_type", (TypeError, ValueError, RuntimeError))
def test_media_revision_record_wraps_created_at_offset_errors(
    exception_type: type[Exception],
) -> None:
    created_at = CREATED_AT.replace(tzinfo=ExplodingTimezone(exception_type))

    with pytest.raises(ContractError) as exc_info:
        bind_record(created_at=created_at)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "created_at"


def test_media_revision_record_is_frozen() -> None:
    record = bind_record()

    with pytest.raises(FrozenInstanceError):
        record.storage_key = "source/video-1/revision-2.mp4"  # type: ignore[misc]


@pytest.mark.parametrize("storage_key", ("", "   "))
def test_media_revision_record_rejects_empty_storage_key(storage_key: str) -> None:
    with pytest.raises(ContractError) as exc_info:
        bind_record(storage_key=storage_key)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "storage_key"


@pytest.mark.parametrize("duration_ms", (-1, 1.5, "60000", True, None))
def test_media_revision_record_rejects_invalid_duration(duration_ms: object) -> None:
    with pytest.raises(ContractError) as exc_info:
        bind_record(duration_ms=duration_ms)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "duration_ms"


def test_media_revision_record_allows_zero_duration_for_probe_validation() -> None:
    assert bind_record(duration_ms=0).duration_ms == 0


def test_local_time_span_is_half_open_non_empty_and_not_global() -> None:
    span = LocalTimeSpan(
        start_ms=100,
        end_ms=200,
        time_basis=TimeBasis.PHYSICAL_SEGMENT_LOCAL,
    )

    assert span.contains(100)
    assert span.contains(199)
    assert not span.contains(200)
    assert LocalTimeSpan(
        start_ms=0,
        end_ms=1,
        time_basis=TimeBasis.ANALYSIS_WINDOW_LOCAL,
    ).time_basis is TimeBasis.ANALYSIS_WINDOW_LOCAL

    invalid_ranges = (
        (-1, 1, TimeBasis.PHYSICAL_SEGMENT_LOCAL),
        (100, 100, TimeBasis.PHYSICAL_SEGMENT_LOCAL),
        (200, 100, TimeBasis.ANALYSIS_WINDOW_LOCAL),
        (100, 200, TimeBasis.ORIGINAL_GLOBAL_PTS),
    )
    for start_ms, end_ms, time_basis in invalid_ranges:
        with pytest.raises(ContractError) as exc_info:
            LocalTimeSpan(start_ms, end_ms, time_basis)
        assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


def test_timeline_context_rejects_mismatched_revision_or_timeline() -> None:
    context = TimelineContext(
        revision_id="revision-1",
        source_checksum=f"sha256:{'1' * 64}",
        timeline_version="timeline-v1",
    )
    context.require(
        revision_id="revision-1",
        source_checksum=f"sha256:{'1' * 64}",
        timeline_version="timeline-v1",
    )

    mismatches = (
        (
            "revision-2",
            f"sha256:{'1' * 64}",
            "timeline-v1",
            ErrorCode.REVISION_MISMATCH,
        ),
        (
            "revision-1",
            f"sha256:{'3' * 64}",
            "timeline-v1",
            ErrorCode.REVISION_MISMATCH,
        ),
        (
            "revision-1",
            f"sha256:{'1' * 64}",
            "timeline-v2",
            ErrorCode.TIMELINE_MISMATCH,
        ),
    )
    for revision_id, source_checksum, timeline_version, error_code in mismatches:
        with pytest.raises(RevisionMismatchError) as exc_info:
            context.require(
                revision_id=revision_id,
                source_checksum=source_checksum,
                timeline_version=timeline_version,
            )
        assert exc_info.value.code is error_code
        assert exc_info.value.details["mismatched_fields"]
