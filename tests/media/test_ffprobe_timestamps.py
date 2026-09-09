from __future__ import annotations

import hashlib
import io
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import (
    FfprobeResult,
    FfprobeRunner,
    iter_packet_timestamps,
    probe_media,
)
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.services.media_fingerprint import (
    compute_media_fingerprint,
    compute_source_checksum,
)


FIXTURES = Path(__file__).parents[1] / "fixtures" / "media"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeRunner(FfprobeRunner):
    def __init__(self, responses: list[FfprobeResult | BaseException]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def run(
        self,
        command: tuple[str, ...],
        *,
        idempotency_key: str,
    ) -> FfprobeResult:
        self.calls.append((command, idempotency_key))
        if not self._responses:
            raise AssertionError("unexpected ffprobe invocation")
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def successful_result(fixture_name: str) -> FfprobeResult:
    return FfprobeResult(
        returncode=0,
        stdout=fixture_text(fixture_name),
        stderr="",
    )


def test_probe_preserves_vfr_packet_pts_without_interpolation() -> None:
    runner = FakeRunner([successful_result("vfr.json")])

    timestamps = tuple(
        iter_packet_timestamps("source-vfr.mp4", "v:0", runner)
    )

    assert [(item.pts, item.time_base) for item in timestamps] == [
        (0, "1/90000"),
        (3003, "1/90000"),
        (9009, "1/90000"),
        (12012, "1/90000"),
    ]
    assert [item.duration_pts for item in timestamps] == [3003, 6006, 3003, 3003]
    assert [
        timestamps[index + 1].pts - timestamps[index].pts
        for index in range(len(timestamps) - 1)
    ] == [3003, 6006, 3003]
    assert len(runner.calls) == 1
    assert runner.calls[0][0] == (
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-show_packets",
        "-show_entries",
        "stream=index,time_base:packet=stream_index,pts,duration",
        "-of",
        "json",
        "source-vfr.mp4",
    )


def test_probe_retains_stream_metadata_and_calls_runner_once() -> None:
    runner = FakeRunner([successful_result("cfr.json")])

    probe = probe_media("source-cfr.mp4", runner)

    assert probe.duration_seconds == 2.002
    assert probe.ffprobe_version == "7.1.1"
    assert [stream.index for stream in probe.streams] == [0, 1]
    video, audio = probe.streams
    assert video.codec_type == "video"
    assert video.codec_name == "h264"
    assert video.time_base == "1/90000"
    assert video.start_pts == 180000
    assert video.frame_count == 60
    assert video.packet_count is None
    assert (video.width, video.height) == (1920, 1080)
    assert audio.codec_type == "audio"
    assert audio.frame_count is None
    assert audio.packet_count == 95
    assert audio.sample_rate == 48000
    assert probe.primary_video_stream is video
    assert len(runner.calls) == 1
    command, idempotency_key = runner.calls[0]
    assert command == (
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-count_packets",
        "-show_program_version",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        "source-cfr.mp4",
    )
    assert idempotency_key.startswith("sha256:")


def test_probe_rejects_missing_video_stream() -> None:
    runner = FakeRunner([successful_result("missing_video.json")])

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("audio-only.m4a", runner)

    assert exc_info.value.code is ErrorCode.MEDIA_INVALID
    assert exc_info.value.details["retryable"] is False
    assert len(runner.calls) == 1


def test_probe_rejects_audio_plus_attached_artwork_as_missing_primary_video() -> None:
    runner = FakeRunner([successful_result("attached_artwork.json")])

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("audio-with-cover-art.m4a", runner)

    assert exc_info.value.code is ErrorCode.MEDIA_INVALID
    assert exc_info.value.details["retryable"] is False
    assert len(runner.calls) == 1


@pytest.mark.parametrize("disposition", ["timed_thumbnails", "still_image"])
def test_probe_rejects_equivalent_non_timeline_video_streams(
    disposition: str,
) -> None:
    payload = json.loads(fixture_text("attached_artwork.json"))
    artwork = payload["streams"][1]
    artwork["disposition"]["attached_pic"] = 0
    artwork["disposition"][disposition] = 1
    runner = FakeRunner(
        [FfprobeResult(returncode=0, stdout=json.dumps(payload), stderr="")]
    )

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("audio-with-thumbnail.m4a", runner)

    assert exc_info.value.code is ErrorCode.MEDIA_INVALID
    assert len(runner.calls) == 1


@pytest.mark.parametrize("duration", ["0", "-0.001"])
def test_probe_rejects_non_positive_duration(duration: str) -> None:
    payload = json.loads(fixture_text("cfr.json"))
    payload["format"]["duration"] = duration
    runner = FakeRunner(
        [FfprobeResult(returncode=0, stdout=json.dumps(payload), stderr="")]
    )

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("invalid-duration.mp4", runner)

    assert exc_info.value.code is ErrorCode.MEDIA_INVALID
    assert exc_info.value.details["retryable"] is False


def test_fingerprint_changes_when_source_checksum_changes() -> None:
    runner = FakeRunner([successful_result("cfr.json")])
    probe = probe_media("source-cfr.mp4", runner)

    first = compute_media_fingerprint(probe, f"sha256:{'1' * 64}")
    second = compute_media_fingerprint(probe, f"sha256:{'2' * 64}")

    assert first.startswith("sha256:")
    assert first != second


def test_fingerprint_accepts_canonical_sha256_source_checksum() -> None:
    runner = FakeRunner([successful_result("cfr.json")])
    probe = probe_media("source-cfr.mp4", runner)

    fingerprint = compute_media_fingerprint(probe, f"sha256:{'a' * 64}")

    assert fingerprint.startswith("sha256:")


@pytest.mark.parametrize(
    "source_checksum",
    [
        "a" * 64,
        f"sha256:{'a' * 63}",
        f"sha256:{'a' * 65}",
        f"sha256:{'A' * 64}",
        f"sha256:{'g' * 64}",
        f"SHA256:{'a' * 64}",
        f"sha256:{'a' * 64} ",
    ],
)
def test_fingerprint_rejects_noncanonical_source_checksum(
    source_checksum: str,
) -> None:
    runner = FakeRunner([successful_result("cfr.json")])
    probe = probe_media("source-cfr.mp4", runner)

    with pytest.raises(CausalQAError) as exc_info:
        compute_media_fingerprint(probe, source_checksum)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "source_checksum"


def test_fingerprint_changes_with_order_codec_or_duration() -> None:
    runner = FakeRunner([successful_result("cfr.json")])
    probe = probe_media("source-cfr.mp4", runner)
    checksum = f"sha256:{'1' * 64}"
    baseline = compute_media_fingerprint(probe, checksum)

    reordered = replace(probe, streams=tuple(reversed(probe.streams)))
    changed_codec = replace(
        probe,
        streams=(replace(probe.streams[0], codec_name="hevc"), *probe.streams[1:]),
    )
    changed_duration = replace(probe, duration_seconds=probe.duration_seconds + 0.001)

    assert compute_media_fingerprint(reordered, checksum) != baseline
    assert compute_media_fingerprint(changed_codec, checksum) != baseline
    assert compute_media_fingerprint(changed_duration, checksum) != baseline


def test_probe_timeout_is_retryable_but_malformed_json_is_not() -> None:
    timeout = subprocess.TimeoutExpired(cmd=("ffprobe",), timeout=30)
    retrying_runner = FakeRunner([timeout, successful_result("cfr.json")])

    probe = probe_media("source-cfr.mp4", retrying_runner)

    assert probe.duration_seconds == 2.002
    assert len(retrying_runner.calls) == 2
    assert retrying_runner.calls[0] == retrying_runner.calls[1]

    malformed_runner = FakeRunner(
        [FfprobeResult(returncode=0, stdout="{not-json", stderr="")]
    )
    with pytest.raises(CausalQAError) as exc_info:
        probe_media("malformed.mp4", malformed_runner)

    assert exc_info.value.code is ErrorCode.PROBE_FAILED
    assert exc_info.value.details["retryable"] is False
    assert len(malformed_runner.calls) == 1


@pytest.mark.parametrize("operation", ["probe", "packets"])
def test_separate_top_level_calls_use_distinct_idempotency_keys(
    operation: str,
) -> None:
    fixture_name = "cfr.json" if operation == "probe" else "vfr.json"
    runner = FakeRunner(
        [successful_result(fixture_name), successful_result(fixture_name)]
    )

    for _ in range(2):
        if operation == "probe":
            probe_media("same-source.mp4", runner)
        else:
            tuple(iter_packet_timestamps("same-source.mp4", "v:0", runner))

    assert len(runner.calls) == 2
    assert runner.calls[0][0] == runner.calls[1][0]
    assert runner.calls[0][1] != runner.calls[1][1]


def test_second_timeout_is_failed_retryable() -> None:
    runner = FakeRunner(
        [
            subprocess.TimeoutExpired(cmd=("ffprobe",), timeout=30),
            subprocess.TimeoutExpired(cmd=("ffprobe",), timeout=30),
        ]
    )

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("timed-out.mp4", runner)

    assert exc_info.value.code is ErrorCode.PROBE_FAILED
    assert exc_info.value.details["retryable"] is True
    assert (
        exc_info.value.details["execution_status"]
        == ExecutionStatus.FAILED_RETRYABLE.value
    )
    assert exc_info.value.details["job_status"] == "revision_failed_retryable"
    assert len(runner.calls) == 2
    assert runner.calls[0] == runner.calls[1]


def test_nonzero_ffprobe_exit_is_not_retried() -> None:
    runner = FakeRunner(
        [FfprobeResult(returncode=1, stdout="", stderr="invalid data")]
    )

    with pytest.raises(CausalQAError) as exc_info:
        probe_media("broken.mp4", runner)

    assert exc_info.value.code is ErrorCode.PROBE_FAILED
    assert exc_info.value.details["retryable"] is False
    assert exc_info.value.details["returncode"] == 1
    assert len(runner.calls) == 1


def test_compute_source_checksum_reads_in_bounded_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"0123456789"
    returned_sizes: list[int] = []

    class TrackingReader(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            chunk = super().read(size)
            returned_sizes.append(len(chunk))
            return chunk

    def fake_open(path: str, mode: str) -> TrackingReader:
        assert path == "source.mp4"
        assert mode == "rb"
        return TrackingReader(payload)

    monkeypatch.setattr("builtins.open", fake_open)

    checksum = compute_source_checksum("source.mp4", chunk_size=4)

    assert checksum == f"sha256:{hashlib.sha256(payload).hexdigest()}"
    assert returned_sizes == [4, 4, 2, 0]


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_compute_source_checksum_rejects_invalid_chunk_size(
    chunk_size: object,
) -> None:
    with pytest.raises(ValueError):
        compute_source_checksum("source.mp4", chunk_size=chunk_size)  # type: ignore[arg-type]
