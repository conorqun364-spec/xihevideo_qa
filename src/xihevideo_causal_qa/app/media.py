from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

from xihevideo_causal_qa.media.ffprobe_timestamps import stream_duration_seconds

from .settings import Settings


_CONTAINERS = "mov,matroska,webm,avi,mpeg,mpegts,flv,asf,ogg,wav,mp3"
DEFAULT_FRAME_FPS = 3


@dataclass(frozen=True, slots=True)
class MediaInfo:
    duration_ms: int
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass(frozen=True, slots=True)
class Frame:
    path: Path
    timestamp_ms: int


class MediaError(RuntimeError):
    def __init__(self, code: str, *, returncode: int | None = None):
        self.code = code
        self.returncode = returncode
        super().__init__(f"Media processing: {code}")


class MediaProcessor:
    """Local, bounded FFmpeg operations. Frame timestamps retain source PTS."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._process_slots = BoundedSemaphore(settings.max_workers)

    def _input(self, path: str | Path) -> Path:
        path = Path(path).resolve()
        try:
            if not path.is_file():
                raise MediaError("input_unreadable")
            if path.stat().st_size > self.settings.max_upload_bytes:
                raise MediaError("input_too_large")
        except OSError:
            raise MediaError("input_unreadable") from None
        return path

    def _run(self, command: list[str], *, deadline: float, output_directory: Path | None = None,
             output_limit: int = 128 * 1024 * 1024) -> bytes:
        if not self._process_slots.acquire(timeout=max(0, deadline - time.monotonic())):
            raise MediaError("process_timeout")
        try:
            return self._run_process(command, deadline=deadline, output_directory=output_directory,
                                     output_limit=output_limit)
        finally:
            self._process_slots.release()

    def _run_process(self, command: list[str], *, deadline: float, output_directory: Path | None,
                     output_limit: int) -> bytes:
        # Disk-backed streams bound memory; polling bounds generated artifacts
        # and kills/reaps the child on timeouts, errors, and cancellation.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError:
                raise MediaError("binary_unavailable") from None
            try:
                while True:
                    returncode = process.poll()
                    if time.monotonic() >= deadline:
                        raise MediaError("process_timeout")
                    # Do not disturb file offsets shared with the writing child.
                    if os.fstat(stdout.fileno()).st_size > 32 * 1024 * 1024 or os.fstat(stderr.fileno()).st_size > 1024 * 1024:
                        raise MediaError("process_output_limit")
                    if output_directory is not None and sum(item.stat().st_size for item in output_directory.iterdir() if item.is_file()) > output_limit:
                        raise MediaError("output_size_limit")
                    if returncode is not None:
                        if returncode:
                            raise MediaError("process_failed", returncode=returncode)
                        stdout.seek(0)
                        return stdout.read()
                    time.sleep(min(0.025, max(0, deadline - time.monotonic())))
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()

    def _probe_json(self, path: Path, options: list[str], deadline: float) -> dict[str, Any]:
        raw = self._run([self.settings.ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe",
                         "-format_whitelist", _CONTAINERS,
                         *options, "-of", "json", str(path)], deadline=deadline)
        try:
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError
            return result
        except (ValueError, UnicodeError):
            raise MediaError("invalid_metadata") from None

    def _probe(self, path: Path, deadline: float) -> MediaInfo:
        data = self._probe_json(path, ["-show_streams", "-show_format"], deadline)
        try:
            streams = data["streams"]
            video = next((item for item in streams if item["codec_type"] == "video"), None)
            if video is None:
                raise MediaError("no_video")
            durations: list[float] = []
            for stream in streams:
                value = stream.get("duration")
                if value not in (None, "N/A"):
                    durations.append(float(value))
                if stream.get("duration_ts") not in (None, "N/A"):
                    durations.append(stream_duration_seconds(stream, allow_zero=stream is not video))
            format_duration = data["format"].get("duration")
            if format_duration not in (None, "N/A"):
                durations.append(float(format_duration))
            resource_seconds = max(durations)
            seconds = stream_duration_seconds(video)
            if seconds is None:
                seconds = resource_seconds
            width, height = int(video["width"]), int(video["height"])
            rate = video.get("avg_frame_rate", "0/0")
            if rate in {"0/0", "0/1"}:
                rate = video.get("r_frame_rate", "0/0")
            fps = float(Fraction(rate))
            if (not math.isfinite(resource_seconds) or not math.isfinite(seconds)
                    or seconds <= 0 or width <= 0 or height <= 0 or fps <= 0):
                raise ValueError
            # Timeline duration is video-only; resource limits still cover audio/container tails.
            if max(resource_seconds, seconds) > self.settings.max_duration_seconds:
                raise MediaError("duration_limit")
            if width * height > 4096 * 4096:
                raise MediaError("resolution_limit")
            return MediaInfo(round(seconds * 1000), width, height, fps,
                             any(item.get("codec_type") == "audio" for item in streams))
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
            raise MediaError("invalid_metadata") from None

    def probe(self, path: str | Path) -> MediaInfo:
        return self._probe(self._input(path), time.monotonic() + self.settings.timeout)

    def _ffmpeg(self, source: Path) -> list[str]:
        return [self.settings.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                "-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file,pipe",
                "-format_whitelist", _CONTAINERS,
                "-i", str(source)]

    def frames(self, path: str | Path, directory: str | Path, *, interval_seconds: float = 1 / DEFAULT_FRAME_FPS,
               max_frames: int = 120) -> tuple[Frame, ...]:
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be finite and positive")
        if type(max_frames) is not int or not 1 <= max_frames <= 1000:
            raise ValueError("max_frames must be between 1 and 1000")
        deadline = time.monotonic() + self.settings.timeout
        source = self._input(path)
        self._probe(source, deadline)
        metadata = self._probe_json(source, ["-select_streams", "v:0", "-show_frames", "-show_entries",
                                            "frame=best_effort_timestamp_time"], deadline)
        selected: list[tuple[int, int]] = []
        try:
            origin = None
            previous = None
            boundary = 0
            interval = Decimal(str(interval_seconds))
            for index, frame in enumerate(metadata["frames"]):
                pts = Decimal(frame["best_effort_timestamp_time"])
                if not pts.is_finite() or (previous is not None and pts < previous):
                    raise ValueError
                previous = pts
                if origin is None:
                    origin = pts
                if pts >= origin + interval * boundary:
                    selected.append((index, round(pts * 1000)))
                    boundary = int((pts - origin) // interval) + 1
                    if len(selected) == max_frames:
                        break
            if not selected:
                raise ValueError
        except (KeyError, TypeError, ValueError, InvalidOperation):
            raise MediaError("invalid_timestamps") from None

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        run_directory = Path(tempfile.mkdtemp(prefix="frames-", dir=directory))
        try:
            select = "+".join(f"eq(n,{index})" for index, _ in selected)
            filters = f"select='{select}',scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease"
            self._run(self._ffmpeg(source) + ["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filters,
                      "-vsync", "0", "-frames:v", str(len(selected)), "-threads", "1", "-q:v", "3",
                      "-f", "image2", str(run_directory / "%06d.jpg")], deadline=deadline,
                      output_directory=run_directory)
            files = sorted(run_directory.glob("*.jpg"))
            if len(files) != len(selected) or any(file.stat().st_size == 0 for file in files):
                raise MediaError("incomplete_frames")
            return tuple(Frame(file, timestamp) for file, (_, timestamp) in zip(files, selected))
        except BaseException:
            shutil.rmtree(run_directory)
            raise

    def audio(self, path: str | Path, output: str | Path) -> Path:
        deadline = time.monotonic() + self.settings.timeout
        source, output = self._input(path), Path(output)
        if output.exists() or output.is_symlink():
            raise MediaError("output_exists")
        if not self._probe(source, deadline).has_audio:
            raise MediaError("no_audio")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="audio-", dir=output.parent) as temporary:
            folder = Path(temporary)
            pending = folder / "audio.wav"
            self._run(self._ffmpeg(source) + ["-map", "0:a:0", "-vn", "-sn", "-dn", "-threads", "1",
                      "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", str(pending)],
                      deadline=deadline, output_directory=folder, output_limit=64 * 1024 * 1024)
            if not pending.is_file() or pending.stat().st_size <= 44:
                raise MediaError("incomplete_audio")
            # Exclusive creation preserves an existing destination even in a race.
            try:
                with output.open("xb") as destination:
                    try:
                        with pending.open("rb") as handle:
                            shutil.copyfileobj(handle, destination)
                    except BaseException:
                        destination.close()
                        output.unlink(missing_ok=True)
                        raise
            except FileExistsError:
                raise MediaError("output_exists") from None
        return output
