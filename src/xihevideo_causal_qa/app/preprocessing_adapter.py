"""Real FFmpeg decoding bound to the core scan, frame and PTS contracts."""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from PIL import Image

from xihevideo_causal_qa.app.media import DEFAULT_FRAME_FPS
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY
from xihevideo_causal_qa.frames.contracts import DecodedFrame
from xihevideo_causal_qa.frames.curvestream_strategy import CurveStreamStrategy
from xihevideo_causal_qa.frames.fps_change_strategy import FpsChangeStrategy
from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult, iter_packet_timestamps
from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
from xihevideo_causal_qa.preprocessing.pipeline import PreprocessingPipeline
from xihevideo_causal_qa.preprocessing.scanner import ScanFrame, ScanGap, scan_revision
from xihevideo_causal_qa.preprocessing.segment_planner import plan_segments
from xihevideo_causal_qa.preprocessing.shard_planner import build_analysis_windows, materialize_shards
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.storage.preprocessing_repository import PreprocessingRepository


class IngestionCancelled(ContractError):
    def __init__(self):
        super().__init__(ErrorCode.CANCELLED, "Ingestion cancelled")


def check_cancel(event):
    if event is not None and event.is_set():
        raise IngestionCancelled()


def run_process(command, *, timeout, cancel_event):
    telemetry = CURRENT_TELEMETRY.get()
    with telemetry.measure('media.process') if telemetry is not None else nullcontext():
        return _run_process(command, timeout=timeout, cancel_event=cancel_event)


def _run_process(command, *, timeout, cancel_event):
    check_cancel(cancel_event)
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        started = time.monotonic()
        try:
            while True:
                check_cancel(cancel_event)
                if time.monotonic() - started > timeout:
                    raise TimeoutError("media_process_timeout")
                # Do not disturb file offsets shared with the writing child.
                if os.fstat(stdout.fileno()).st_size > 64 * 1024 * 1024 or os.fstat(stderr.fileno()).st_size > 2 * 1024 * 1024:
                    raise ValueError("media_process_output_limit")
                if process.poll() is not None:
                    stdout.seek(0)
                    stderr.seek(0)
                    return subprocess.CompletedProcess(command, process.returncode, stdout.read(), stderr.read())
                time.sleep(.025)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class ProbeRunner:
    def __init__(self, settings, cancel_event=None):
        self.settings, self.cancel_event = settings, cancel_event

    def run(self, command, *, idempotency_key):
        result = run_process([self.settings.ffprobe, "-protocol_whitelist", "file,pipe", *command[1:]],
                             timeout=max(30, self.settings.timeout), cancel_event=self.cancel_event)
        # ffprobe errors can contain source paths; expose only the stable failure.
        return FfprobeResult(result.returncode, result.stdout.decode("utf-8", "replace"),
                             "ffprobe_failed" if result.returncode else "")


def source_mapping(path, revision, policy, runner, repository, revision_service):
    packets = tuple(iter_packet_timestamps(str(path), "v:0", runner))
    if not packets:
        raise ValueError("source_pts_missing")
    origin = min(Fraction(item.pts) * Fraction(item.time_base) * 1000 for item in packets)
    mapping = build_pts_mapping(packets, revision, policy=policy,
                                source_origin_ms=origin, timestamp_order="decode")
    if mapping.mapping_status != "valid":
        raise ValueError("source_pts_mapping_invalid")
    # Reuse the committed mapping identity so reruns retain evidence identities.
    comparable = tuple(replace(row, timestamp_mapping_version="") for row in mapping.rows)
    for previous in repository.list_pts_mappings(revision.revision_id):
        if previous.mapping_status == "valid" and comparable == tuple(
                replace(row, timestamp_mapping_version="") for row in previous.rows):
            return replace(mapping, rows=previous.rows,
                           timestamp_mapping_version=previous.timestamp_mapping_version), packets
    revision_service.commit_mapping(revision.revision_id, mapping)
    return mapping, packets


@dataclass(frozen=True)
class SampledFrame:
    path: Path
    timestamp_ms: int
    end_ms: int
    pts: int
    gray_values: tuple[int, ...]


class PreprocessingAdapter:
    def __init__(self, settings, path, directory, duration_ms, mapping, packets, cancel_event):
        self.settings = settings
        self.path, self.directory = Path(path), Path(directory)
        self.duration_ms, self.mapping = duration_ms, mapping
        self.packets, self.cancel_event = packets, cancel_event
        self.frames = ()

    def extract(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        frame_limit = max(1, math.ceil(Fraction(self.duration_ms * DEFAULT_FRAME_FPS, 1000)))
        # Select one actual source frame per 1/3-second bucket. Anchoring buckets
        # to the first PTS avoids cumulative drift on VFR or non-divisible FPS.
        bucket = f"floor((t-start_t)*{DEFAULT_FRAME_FPS}+0.0000001)"
        previous_bucket = f"floor((prev_selected_t-start_t)*{DEFAULT_FRAME_FPS}+0.0000001)"
        filters = (f"select=if(isnan(prev_selected_t)\\,1\\,gt({bucket}\\,{previous_bucket})),"
                   "scale=w='min(640,iw)':h='min(640,ih)':force_original_aspect_ratio=decrease,showinfo")
        result = run_process([
            self.settings.ffmpeg, "-hide_banner", "-loglevel", "info", "-nostdin", "-threads", "1",
            "-filter_threads", "1", "-protocol_whitelist", "file,pipe", "-copyts", "-i", str(self.path),
            "-map", "0:v:0", "-vf", filters, "-vsync", "0", "-frames:v", str(frame_limit),
            "-q:v", "3", "-y", str(self.directory / "frame-%04d.jpg"),
        ], timeout=max(60, self.settings.timeout), cancel_event=self.cancel_event)
        if result.returncode:
            raise ValueError("frame_decode_failed")
        observed = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:",
                              result.stderr.decode("utf-8", "replace"))
        packets = {item.pts: item for item in self.packets}
        files = sorted(self.directory.glob("frame-*.jpg"))
        if not files or len(observed) < len(files) or len(files) > frame_limit:
            raise ValueError("frame_pts_count_mismatch")
        frames = []
        for index, path in enumerate(files):
            check_cancel(self.cancel_event)
            number, raw_pts = observed[index]
            pts = int(raw_pts)
            if int(number) != index or pts not in packets:
                raise ValueError("decoded_frame_not_in_source_pts")
            packet = packets[pts]
            exact = pts * Fraction(packet.time_base) * 1000 - self.mapping.source_origin_ms
            start = math.ceil(exact)
            if not packet.duration_pts:
                raise ValueError("decoded_frame_duration_missing")
            end = min(self.duration_ms, math.floor(exact + packet.duration_pts * Fraction(packet.time_base) * 1000))
            if end <= start:
                raise ValueError("decoded_frame_interval_invalid")
            with Image.open(path) as image:
                gray = tuple(image.convert("L").resize((64, 36)).tobytes())
            frames.append(SampledFrame(path, start, end, pts, gray))
        self.frames = tuple(frames)
        return self.frames

    def iter_scan_frames(self, revision, policy):
        cursor = 0
        for frame in self.frames:
            check_cancel(self.cancel_event)
            if cursor < frame.timestamp_ms:
                yield ScanGap(cursor, frame.timestamp_ms, "bounded_frame_sampling")
            yield ScanFrame(frame.timestamp_ms, frame.gray_values)
            cursor = frame.end_ms
        if cursor < self.duration_ms:
            yield ScanGap(cursor, self.duration_ms, "bounded_frame_sampling")

    def decode(self, window):
        previous = None
        for frame in self.frames:
            check_cancel(self.cancel_event)
            difference = (sum(abs(a - b) for a, b in zip(frame.gray_values, previous.gray_values))
                          / len(frame.gray_values)) if previous else 0.0
            previous = frame
            if window.span.contains(frame.timestamp_ms):
                yield DecodedFrame(frame.timestamp_ms, frame.pts, True, difference, 0.0,
                                   difference / 255, 0.0,
                                   f"source-frame:{self.mapping.revision.source_checksum}:{frame.pts}", "decoded")

    def run(self, connection, record, policy):
        self.extract()
        pipeline = PreprocessingPipeline(
            repository=PreprocessingRepository(connection),
            revision_loader=lambda _: record.revision, policy_loader=lambda _: policy,
            duration_loader=lambda _: self.duration_ms,
            scanner=lambda revision, snapshot: scan_revision(revision, snapshot, self),
            segment_planner=plan_segments, shard_planner=materialize_shards,
            window_builder=build_analysis_windows,
            strategy_registry=FrameStrategyRegistry({
                "fps_change": FpsChangeStrategy(self),
                "curvestream": CurveStreamStrategy(self),
            }),
            curvestream_available=True,
        )
        result = pipeline.run_preprocessing(pipeline.prepare_video_revision(
            record.revision.revision_id, policy.policy_snapshot_id))
        check_cancel(self.cancel_event)
        if result.readiness.stage_status.get("frame_selection") != "succeeded":
            raise ValueError("frame_selection_incomplete")
        selected = {selection.pts for batch in result.frame_batches for selection in batch.selections}
        frames = tuple(frame for frame in self.frames if frame.pts in selected)
        if not frames:
            raise ValueError("no_selected_frames")
        return result, frames
