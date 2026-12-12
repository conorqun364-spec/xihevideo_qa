from __future__ import annotations

import json
import math
import re
import subprocess
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterator, Mapping, Protocol

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ErrorCode,
    ExecutionStatus,
)


_INTEGER_PATTERN = re.compile(r"[+-]?[0-9]+")
_NON_TIMELINE_VIDEO_DISPOSITIONS = frozenset(
    {"attached_pic", "timed_thumbnails", "still_image"}
)


@dataclass(frozen=True, slots=True)
class FfprobeResult:
    returncode: int
    stdout: str
    stderr: str = ""


class FfprobeRunner(Protocol):
    def run(
        self,
        command: tuple[str, ...],
        *,
        idempotency_key: str,
    ) -> FfprobeResult: ...


@dataclass(frozen=True, slots=True)
class MediaStream:
    index: int
    codec_type: str
    codec_name: str
    time_base: str
    start_pts: int | None
    frame_count: int | None
    packet_count: int | None
    width: int | None
    height: int | None
    sample_rate: int | None
    disposition: tuple[str, ...] = ()

    @property
    def is_timeline_video(self) -> bool:
        return self.codec_type == "video" and not (
            _NON_TIMELINE_VIDEO_DISPOSITIONS.intersection(self.disposition)
        )


@dataclass(frozen=True, slots=True)
class MediaProbe:
    duration_seconds: float
    streams: tuple[MediaStream, ...]
    ffprobe_version: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "streams", tuple(self.streams))

    @property
    def duration(self) -> float:
        return self.duration_seconds

    @property
    def primary_video_stream(self) -> MediaStream:
        for stream in self.streams:
            if stream.is_timeline_video:
                return stream
        raise RuntimeError("validated media probe has no primary video stream")


@dataclass(frozen=True, slots=True)
class RawTimestamp:
    stream_index: int
    pts: int
    time_base: str
    duration_pts: int | None = None


class _FfprobeSchemaError(ValueError):
    pass


def _probe_failure(
    message: str,
    *,
    retryable: bool,
    details: Mapping[str, object] | None = None,
) -> CausalQAError:
    failure_details = dict(details or {})
    failure_details["retryable"] = retryable
    failure_details.setdefault(
        "execution_status",
        (
            ExecutionStatus.FAILED_RETRYABLE.value
            if retryable
            else ExecutionStatus.FAILED_TERMINAL.value
        ),
    )
    return CausalQAError(ErrorCode.PROBE_FAILED, message, details=failure_details)


def _media_invalid(message: str, **details: object) -> CausalQAError:
    return CausalQAError(
        ErrorCode.MEDIA_INVALID,
        message,
        details={"retryable": False, **details},
    )


def _operation_key() -> str:
    return sha256_digest({"operation_id": uuid.uuid4().hex})


def _coerce_output(value: object, field: str) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _probe_failure(
                "ffprobe output is not valid UTF-8",
                retryable=False,
                details={"field": field},
            ) from exc
    if not isinstance(value, str):
        raise _probe_failure(
            "ffprobe runner returned an invalid result",
            retryable=False,
            details={"field": field},
        )
    return value


def _run_ffprobe(command: tuple[str, ...], runner: FfprobeRunner) -> str:
    idempotency_key = _operation_key()
    for attempt in (1, 2):
        try:
            result = runner.run(command, idempotency_key=idempotency_key)
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            if attempt == 1:
                continue
            raise _probe_failure(
                "ffprobe timed out after one retry",
                retryable=True,
                details={
                    "attempts": attempt,
                    "idempotency_key": idempotency_key,
                    "job_status": "revision_failed_retryable",
                },
            ) from exc
        except OSError as exc:
            raise _probe_failure(
                "ffprobe could not be executed",
                retryable=False,
                details={"exception_type": type(exc).__name__},
            ) from exc

        returncode = getattr(result, "returncode", None)
        if isinstance(returncode, bool) or not isinstance(returncode, int):
            raise _probe_failure(
                "ffprobe runner returned an invalid result",
                retryable=False,
                details={"field": "returncode"},
            )
        if returncode != 0:
            stderr = _coerce_output(getattr(result, "stderr", ""), "stderr")
            raise _probe_failure(
                "ffprobe exited with a non-zero status",
                retryable=False,
                details={
                    "returncode": returncode,
                    "stderr": stderr.strip(),
                },
            )
        return _coerce_output(getattr(result, "stdout", None), "stdout")

    raise RuntimeError("unreachable ffprobe retry state")


def _reject_json_constant(value: str) -> None:
    raise _FfprobeSchemaError(f"non-finite JSON number is not allowed: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _FfprobeSchemaError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_payload(stdout: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            stdout,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, _FfprobeSchemaError) as exc:
        raise _probe_failure(
            "ffprobe returned malformed JSON",
            retryable=False,
            details={"reason": "malformed_json"},
        ) from exc
    if not isinstance(payload, dict):
        raise _probe_failure(
            "ffprobe JSON root must be an object",
            retryable=False,
            details={"reason": "invalid_schema"},
        )
    return payload


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise _FfprobeSchemaError(f"{field} must be an object")
    return value


def _sequence(value: object, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise _FfprobeSchemaError(f"{field} must be an array")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _FfprobeSchemaError(f"{field} must be a non-empty string")
    return value


def _integer(
    value: object,
    field: str,
    *,
    non_negative: bool = False,
    positive: bool = False,
) -> int:
    if isinstance(value, bool):
        raise _FfprobeSchemaError(f"{field} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and _INTEGER_PATTERN.fullmatch(value.strip()):
        parsed = int(value)
    else:
        raise _FfprobeSchemaError(f"{field} must be an integer")
    if non_negative and parsed < 0:
        raise _FfprobeSchemaError(f"{field} must be non-negative")
    if positive and parsed <= 0:
        raise _FfprobeSchemaError(f"{field} must be positive")
    return parsed


def _optional_integer(
    source: Mapping[str, Any],
    names: tuple[str, ...],
    field: str,
    *,
    non_negative: bool = False,
    positive: bool = False,
) -> int | None:
    for name in names:
        if name not in source or source[name] in (None, "N/A"):
            continue
        return _integer(
            source[name],
            field,
            non_negative=non_negative,
            positive=positive,
        )
    return None


def _time_base(value: object, field: str) -> str:
    raw = _text(value, field)
    try:
        parsed = Fraction(raw)
    except (ValueError, ZeroDivisionError) as exc:
        raise _FfprobeSchemaError(f"{field} must be a rational time base") from exc
    if parsed <= 0:
        raise _FfprobeSchemaError(f"{field} must be a positive time base")
    return raw


def _disposition(source: Mapping[str, Any], field: str) -> tuple[str, ...]:
    if "disposition" not in source or source["disposition"] is None:
        return ()
    disposition = _mapping(source["disposition"], f"{field}.disposition")
    active: list[str] = []
    for name, value in disposition.items():
        flag = _integer(value, f"{field}.disposition.{name}", non_negative=True)
        if flag not in (0, 1):
            raise _FfprobeSchemaError(
                f"{field}.disposition.{name} must be zero or one"
            )
        if flag:
            active.append(name)
    return tuple(sorted(active))


def _duration_seconds(value: object, field: str = "format.duration") -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise _FfprobeSchemaError(f"{field} must be numeric")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise _FfprobeSchemaError(f"{field} must be numeric") from exc
    if not parsed.is_finite():
        raise _FfprobeSchemaError(f"{field} must be finite")
    duration = float(parsed)
    if not math.isfinite(duration):
        raise _FfprobeSchemaError(f"{field} must be finite")
    return duration


def stream_duration_seconds(stream: Mapping[str, Any], *, allow_zero: bool = False) -> float | None:
    """Parse stream length; only auxiliary resource accounting permits zero."""
    value = stream.get("duration")
    seconds = None
    if value not in (None, "N/A"):
        seconds = _duration_seconds(value, "stream.duration")
        if seconds < 0 or (seconds == 0 and not allow_zero):
            raise _FfprobeSchemaError("stream.duration must be nonnegative or positive for video")
    ticks = _optional_integer(stream, ("duration_ts",), "stream.duration_ts",
                              positive=not allow_zero, non_negative=allow_zero)
    if ticks is not None:
        # duration_ts is a length, not an endpoint; never add start_pts.
        time_base = _time_base(stream.get("time_base"), "stream.time_base")
        try:
            seconds = float(ticks * Fraction(time_base))
        except OverflowError as exc:
            raise _FfprobeSchemaError("stream duration must be finite") from exc
        if not math.isfinite(seconds) or seconds < 0 or (seconds == 0 and not allow_zero):
            raise _FfprobeSchemaError("stream duration must be finite with valid sign")
    return seconds


def _parse_streams(payload: Mapping[str, Any]) -> tuple[MediaStream, ...]:
    streams = _sequence(payload.get("streams"), "streams")
    parsed: list[MediaStream] = []
    indexes: set[int] = set()
    for position, raw_stream in enumerate(streams):
        field = f"streams[{position}]"
        stream = _mapping(raw_stream, field)
        index = _integer(stream.get("index"), f"{field}.index", non_negative=True)
        if index in indexes:
            raise _FfprobeSchemaError("stream indexes must be unique")
        indexes.add(index)
        parsed.append(
            MediaStream(
                index=index,
                codec_type=_text(stream.get("codec_type"), f"{field}.codec_type"),
                codec_name=_text(stream.get("codec_name"), f"{field}.codec_name"),
                time_base=_time_base(stream.get("time_base"), f"{field}.time_base"),
                start_pts=_optional_integer(
                    stream,
                    ("start_pts",),
                    f"{field}.start_pts",
                ),
                frame_count=_optional_integer(
                    stream,
                    ("nb_read_frames", "nb_frames"),
                    f"{field}.frame_count",
                    non_negative=True,
                ),
                packet_count=_optional_integer(
                    stream,
                    ("nb_read_packets", "nb_packets"),
                    f"{field}.packet_count",
                    non_negative=True,
                ),
                width=_optional_integer(
                    stream,
                    ("width",),
                    f"{field}.width",
                    positive=True,
                ),
                height=_optional_integer(
                    stream,
                    ("height",),
                    f"{field}.height",
                    positive=True,
                ),
                sample_rate=_optional_integer(
                    stream,
                    ("sample_rate",),
                    f"{field}.sample_rate",
                    positive=True,
                ),
                disposition=_disposition(stream, field),
            )
        )
    return tuple(parsed)


def _parse_probe(stdout: str) -> MediaProbe:
    payload = _load_payload(stdout)
    try:
        program_version = _mapping(
            payload.get("program_version"),
            "program_version",
        )
        ffprobe_version = _text(
            program_version.get("version"),
            "program_version.version",
        )
        format_metadata = _mapping(payload.get("format"), "format")
        duration_seconds = _duration_seconds(format_metadata.get("duration"))
        streams = _parse_streams(payload)
        primary_position = next((index for index, stream in enumerate(streams)
                                 if stream.is_timeline_video), None)
        if primary_position is not None:
            video_duration = stream_duration_seconds(payload["streams"][primary_position])
            if video_duration is not None:
                duration_seconds = video_duration
    except _FfprobeSchemaError as exc:
        raise _probe_failure(
            "ffprobe returned metadata with an invalid schema",
            retryable=False,
            details={"reason": "invalid_schema", "schema_error": str(exc)},
        ) from exc

    if duration_seconds <= 0:
        raise _media_invalid(
            "media duration must be positive",
            duration_seconds=duration_seconds,
        )
    if not any(stream.is_timeline_video for stream in streams):
        raise _media_invalid("media has no primary video stream")
    return MediaProbe(
        duration_seconds=duration_seconds,
        streams=streams,
        ffprobe_version=ffprobe_version,
    )


def _probe_command(path: str) -> tuple[str, ...]:
    return (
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
        path,
    )


def _packet_command(path: str, stream_selector: str) -> tuple[str, ...]:
    return (
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream_selector,
        "-show_streams",
        "-show_packets",
        "-show_entries",
        "stream=index,time_base:packet=stream_index,pts,duration",
        "-of",
        "json",
        path,
    )


def probe_media(path: str, runner: FfprobeRunner) -> MediaProbe:
    return _parse_probe(_run_ffprobe(_probe_command(path), runner))


def iter_packet_timestamps(
    path: str,
    stream_selector: str,
    runner: FfprobeRunner,
) -> Iterator[RawTimestamp]:
    stdout = _run_ffprobe(_packet_command(path, stream_selector), runner)
    payload = _load_payload(stdout)
    try:
        streams = _sequence(payload.get("streams"), "streams")
        time_bases: dict[int, str] = {}
        for position, raw_stream in enumerate(streams):
            field = f"streams[{position}]"
            stream = _mapping(raw_stream, field)
            index = _integer(
                stream.get("index"),
                f"{field}.index",
                non_negative=True,
            )
            if index in time_bases:
                raise _FfprobeSchemaError("stream indexes must be unique")
            time_bases[index] = _time_base(
                stream.get("time_base"),
                f"{field}.time_base",
            )

        packets = _sequence(payload.get("packets"), "packets")
        timestamps: list[RawTimestamp] = []
        for position, raw_packet in enumerate(packets):
            field = f"packets[{position}]"
            packet = _mapping(raw_packet, field)
            stream_index = _integer(
                packet.get("stream_index"),
                f"{field}.stream_index",
                non_negative=True,
            )
            if stream_index not in time_bases:
                raise _FfprobeSchemaError(
                    f"{field}.stream_index has no matching stream time base"
                )
            timestamps.append(
                RawTimestamp(
                    stream_index=stream_index,
                    pts=_integer(packet.get("pts"), f"{field}.pts"),
                    time_base=time_bases[stream_index],
                    duration_pts=_optional_integer(
                        packet,
                        ("duration",),
                        f"{field}.duration",
                        non_negative=True,
                    ),
                )
            )
    except _FfprobeSchemaError as exc:
        raise _probe_failure(
            "ffprobe returned packet timestamps with an invalid schema",
            retryable=False,
            details={"reason": "invalid_schema", "schema_error": str(exc)},
        ) from exc
    return iter(timestamps)


__all__ = [
    "FfprobeResult",
    "FfprobeRunner",
    "MediaProbe",
    "MediaStream",
    "RawTimestamp",
    "iter_packet_timestamps",
    "probe_media",
]
