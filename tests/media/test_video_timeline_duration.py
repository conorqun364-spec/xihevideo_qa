"""Video timelines exclude audio tails without weakening whole-media limits."""
from contextlib import closing
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from threading import Event
from types import SimpleNamespace

import pytest

from tests.media.test_ffprobe_timestamps import FakeRunner, fixture_text
from tests.media.test_integration_revision_timeline import (
    CREATED_AT, create_revision, make_service,
)
from tests.media.test_mapping_duration_quantization import endpoint_mapping
from xihevideo_causal_qa.app.media import MediaError, MediaProcessor
from xihevideo_causal_qa.app.preprocessing_adapter import ProbeRunner, source_mapping
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult, probe_media
from xihevideo_causal_qa.runtime.errors import CausalQAError
from xihevideo_causal_qa.services.media_fingerprint import compute_media_fingerprint
from xihevideo_causal_qa.services.revision_service import RevisionService


def metadata(video_fields=None):
    payload = json.loads(fixture_text("cfr.json"))
    payload["streams"][0].update(
        time_base="1/15360", start_pts=0, avg_frame_rate="30/1",
        **(video_fields or {}),
    )
    payload["streams"][1]["duration"] = "62.740000"
    payload["format"]["duration"] = "62.740000"
    return payload


def app_probe(payload, monkeypatch, *, maximum=1800):
    processor = MediaProcessor(Settings(max_duration_seconds=maximum))
    monkeypatch.setattr(processor, "_probe_json", lambda *args: payload)
    return processor._probe(Path("unused.mp4"), 0)


def core_probe(payload):
    return probe_media("unused.mp4", FakeRunner([FfprobeResult(0, json.dumps(payload))]))


@pytest.mark.parametrize("video_fields,expected", [
    ({"duration_ts": 963072, "duration": "62.700000"}, 62700),
    ({"duration_ts": "963072", "duration": "N/A"}, 62700),
    ({"duration_ts": "N/A", "duration": "62.700000"}, 62700),
    ({"duration": "62.700000"}, 62700),
    ({}, 62740),
    ({"duration_ts": None, "duration": "N/A"}, 62740),
])
def test_app_and_revision_probe_share_video_timeline_duration(
    monkeypatch, video_fields, expected
):
    payload = metadata(video_fields)
    assert app_probe(payload, monkeypatch).duration_ms == expected
    assert RevisionService._duration_ms(core_probe(payload).duration_seconds) == expected


def test_duration_ticks_preserve_precision_and_do_not_add_source_origin(monkeypatch):
    payload = metadata({"duration_ts": 248325, "duration": "16.166992"})
    payload["streams"][0]["start_pts"] = 30720
    seconds = Fraction(248325, 15360)
    assert core_probe(payload).duration_seconds == float(seconds)
    assert app_probe(payload, monkeypatch).duration_ms == 16167


@pytest.mark.parametrize("video_fields", [
    {"duration": "0"}, {"duration": "-1"}, {"duration": "nan"},
    {"duration": "inf"}, {"duration": "invalid"}, {"duration": True},
    {"duration_ts": 0}, {"duration_ts": -1}, {"duration_ts": 1.5},
    {"duration_ts": True}, {"duration_ts": "invalid"},
])
def test_invalid_video_duration_is_not_hidden_by_valid_container(
    monkeypatch, video_fields
):
    payload = metadata(video_fields)
    with pytest.raises(MediaError, match="invalid_metadata"):
        app_probe(payload, monkeypatch)
    with pytest.raises(CausalQAError):
        core_probe(payload)


@pytest.mark.parametrize("long_duration", ["container", "audio"])
def test_short_video_does_not_bypass_whole_media_duration_limit(monkeypatch, long_duration):
    payload = metadata({"duration_ts": 15360, "duration": "1"})
    payload["format"]["duration"] = "1"
    payload["streams"][1]["duration"] = "1"
    if long_duration == "container":
        payload["format"]["duration"] = "3600"
    else:
        payload["streams"][1]["duration"] = "3600"
    with pytest.raises(MediaError, match="duration_limit"):
        app_probe(payload, monkeypatch, maximum=60)


def test_audio_duration_ticks_cannot_bypass_resource_limit(monkeypatch):
    payload = metadata({"duration": "1"})
    payload["format"]["duration"] = "1"
    payload["streams"][1].update(duration="N/A", duration_ts=48000 * 3600)
    with pytest.raises(MediaError, match="duration_limit"):
        app_probe(payload, monkeypatch, maximum=60)


@pytest.mark.parametrize("duration,ticks", [("0", 0), ("N/A", 0), ("0", "N/A")])
def test_zero_duration_auxiliary_stream_is_allowed(monkeypatch, duration, ticks):
    payload = metadata({"duration": "1"})
    payload["streams"].append(dict(codec_type="subtitle", time_base="1/1000000",
        duration=duration, duration_ts=ticks))
    assert app_probe(payload, monkeypatch).duration_ms == 1000


@pytest.mark.parametrize("duration,ticks", [("-1", -1), ("N/A", -1), ("nan", 0)])
def test_invalid_auxiliary_ticks_or_duration_remains_rejected(monkeypatch, duration, ticks):
    payload = metadata({"duration": "1"})
    payload["streams"].append(dict(codec_type="subtitle", time_base="1/1000000",
        duration=duration, duration_ts=ticks))
    with pytest.raises(MediaError, match="invalid_metadata"):
        app_probe(payload, monkeypatch)


def test_real_video_with_zero_duration_subtitle_can_be_probed(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Real ffmpeg and ffprobe are required")
    source = tmp_path / "zero-subtitle.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
        "testsrc2=size=64x48:rate=10:duration=1", "-f", "srt", "-i", "pipe:0",
        "-map", "0:v", "-map", "1:s", "-c:v", "mpeg4", "-c:s", "mov_text",
        "-threads", "1", str(source)], input=b"1\n00:00:00,000 --> 00:00:00,000\nzero duration\n",
        check=True, capture_output=True, timeout=15)
    assert MediaProcessor(Settings()).probe(source).duration_ms == 1000


@pytest.mark.parametrize("gap_ms", [0, 40])
def test_video_duration_still_requires_exact_video_coverage(tmp_path, gap_ms):
    with closing(sqlite3.connect(":memory:")) as connection:
        paths = {}
        initial, policy = make_service(connection, paths)
        payload = metadata({"duration_ts": 963072, "duration": "62.700000"})
        payload["streams"][0]["time_base"] = "1/1000"
        payload["streams"][0]["duration_ts"] = 62700
        runner = SimpleNamespace(run=lambda *args, **kwargs: FfprobeResult(0, json.dumps(payload)))
        service = RevisionService(initial._repository, policy_snapshot=policy,
            probe_runner=runner, clock=lambda: CREATED_AT)
        record = create_revision(service, tmp_path, paths, "exact", b"source fixture")
        assert record.duration_ms == 62700
        mapping = endpoint_mapping(record, policy, Fraction(62700 - gap_ms))
        service.commit_mapping(record.revision.revision_id, mapping)
        outcome = service.publish_if_ready(record.revision.revision_id, None)
        assert outcome.published is (gap_ms == 0)
        assert outcome.readiness.mapping_coverage.reasons == (
            () if gap_ms == 0 else ("mapping_coverage_partial",)
        )


def test_missing_or_matching_video_duration_retains_fingerprint():
    payload = json.loads(fixture_text("cfr.json"))
    checksum = "sha256:" + "1" * 64
    original = core_probe(payload)
    payload["streams"][0]["duration"] = payload["format"]["duration"]
    assert core_probe(payload) == original
    assert compute_media_fingerprint(core_probe(payload), checksum) == (
        compute_media_fingerprint(original, checksum)
    )


def test_audio_tail_does_not_extend_new_revision_or_relax_exact_mapping(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Real ffmpeg and ffprobe are required")
    source = tmp_path / "audio-tail.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=1",
        "-f", "lavfi", "-i", "sine=sample_rate=16000:duration=1.2",
        "-c:v", "mpeg4", "-c:a", "aac", "-threads", "1", str(source),
    ], check=True, capture_output=True, timeout=15)
    settings = Settings(data_dir=tmp_path)
    runner = ProbeRunner(settings, Event())
    with closing(sqlite3.connect(":memory:")) as connection:
        storage_paths = {}
        initial, policy = make_service(connection, storage_paths)
        service = RevisionService(initial._repository, policy_snapshot=policy,
            probe_runner=runner, clock=lambda: CREATED_AT)
        record = create_revision(service, tmp_path, storage_paths, "video", source.read_bytes())
        info = MediaProcessor(settings).probe(source)
        assert record.duration_ms == info.duration_ms == 1000
        mapping, packets = source_mapping(source, record.revision, policy, runner,
            service._repository, service)
        assert mapping.rows[-1].is_boundary
        assert mapping.rows[-1].local_ms == mapping.rows[-1].global_ms == Fraction(1000)
        assert len(packets) == 10
        outcome = service.publish_if_ready(record.revision.revision_id, None)
        assert outcome.published, outcome.readiness.failure_reasons


def test_existing_revision_is_not_reprobed_or_rewritten(tmp_path):
    with closing(sqlite3.connect(":memory:")) as connection:
        paths = {}
        initial, policy = make_service(connection, paths)
        payload = metadata()
        calls = []
        def run(*args, **kwargs):
            calls.append(args)
            return FfprobeResult(0, json.dumps(payload))
        service = RevisionService(initial._repository, policy_snapshot=policy,
            probe_runner=SimpleNamespace(run=run), clock=lambda: CREATED_AT)
        before = create_revision(service, tmp_path, paths, "old", b"same source")
        payload["streams"][0]["duration_ts"] = 963072
        after = create_revision(service, tmp_path, paths, "old", b"same source")
        assert before == after
        assert after.duration_ms == 62740
        assert len(calls) == 1
