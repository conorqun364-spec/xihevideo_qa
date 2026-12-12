import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from xihevideo_causal_qa.app.media import Frame, MediaError, MediaInfo, MediaProcessor
from xihevideo_causal_qa.app.settings import Settings


@pytest.fixture(scope="module")
def media_sample(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Real ffmpeg and ffprobe are required")
    directory = tmp_path_factory.mktemp("real-media")
    video = directory / "sample with spaces.mkv"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=8:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-map", "0:v:0", "-map", "1:a:0", "-threads", "1",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(video),
    ], check=True, capture_output=True, timeout=15)
    return video


def test_probe_reads_real_dimensions_duration_rate_and_audio(media_sample):
    info = MediaProcessor(Settings()).probe(media_sample)
    assert isinstance(info, MediaInfo)
    assert info.width == 96 and info.height == 64
    assert 1900 <= info.duration_ms <= 2100
    assert info.fps == 8
    assert info.has_audio is True


def test_frames_have_actual_source_timestamps_and_image_content(media_sample, tmp_path):
    from PIL import Image

    frames = MediaProcessor(Settings()).frames(media_sample, tmp_path / "frames", interval_seconds=0.3, max_frames=4)
    assert isinstance(frames, tuple)
    assert all(isinstance(frame, Frame) for frame in frames)
    # Select the first decoded PTS at or after each sampling boundary.
    assert [frame.timestamp_ms for frame in frames] == [0, 375, 625, 1000]
    for frame in frames:
        assert isinstance(frame.path, Path)
        with Image.open(frame.path) as image:
            assert image.size == (96, 64)
            assert image.convert("L").getextrema()[0] < image.convert("L").getextrema()[1]


def test_default_frames_sample_three_times_per_second(media_sample, tmp_path):
    frames = MediaProcessor(Settings()).frames(media_sample, tmp_path / "default-frames")

    assert [frame.timestamp_ms for frame in frames] == [0, 375, 750, 1000, 1375, 1750]


def test_vfr_and_nonzero_source_pts_are_not_replaced_by_uniform_times(media_sample, tmp_path):
    source = tmp_path / "vfr.mkv"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(media_sample), "-an", "-vf", "select='eq(n,0)+eq(n,3)+eq(n,9)',setpts=PTS+2/TB",
        "-vsync", "0", "-threads", "1", "-c:v", "ffv1", str(source),
    ], check=True, capture_output=True, timeout=15)
    raw = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(source),
    ], check=True, capture_output=True, timeout=15)
    expected = [round(float(item["best_effort_timestamp_time"]) * 1000) for item in json.loads(raw.stdout)["frames"]]
    frames = MediaProcessor(Settings()).frames(source, tmp_path / "frames", interval_seconds=0.1)
    assert [frame.timestamp_ms for frame in frames] == expected
    assert expected == [2000, 2375, 3125]


def test_extracts_real_mono_16khz_pcm_audio(media_sample, tmp_path):
    output = tmp_path / "audio" / "result.wav"
    assert MediaProcessor(Settings()).audio(media_sample, output) == output
    with wave.open(str(output)) as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 16000
        assert audio.getsampwidth() == 2
        assert 1.9 <= audio.getnframes() / audio.getframerate() <= 2.1


def test_silent_video_is_explicit_and_does_not_leave_audio_file(media_sample, tmp_path):
    source = tmp_path / "silent.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(media_sample),
                    "-an", "-c:v", "copy", str(source)], check=True, capture_output=True, timeout=15)
    processor = MediaProcessor(Settings())
    assert processor.probe(source).has_audio is False
    output = tmp_path / "absent.wav"
    with pytest.raises(MediaError) as error:
        processor.audio(source, output)
    assert error.value.code == "no_audio"
    assert not output.exists()


def test_corrupt_missing_and_oversized_files_fail(tmp_path):
    corrupt = tmp_path / "private-name.mp4"
    corrupt.write_bytes(b"not a video")
    processor = MediaProcessor(Settings())
    with pytest.raises(MediaError) as error:
        processor.probe(corrupt)
    assert error.value.code == "process_failed"
    assert "private-name" not in str(error.value)
    with pytest.raises(MediaError, match="input_unreadable"):
        processor.probe(tmp_path / "missing.mp4")
    with pytest.raises(MediaError, match="input_too_large"):
        MediaProcessor(Settings(max_upload_bytes=4)).probe(corrupt)


def test_duration_limit_rejects_whole_media_not_silent_truncation(media_sample):
    with pytest.raises(MediaError, match="duration_limit"):
        MediaProcessor(Settings(max_duration_seconds=1)).probe(media_sample)


@pytest.mark.parametrize("interval,count", [(0, 2), (-1, 2), (float("nan"), 2), (1, 0), (1, 10001)])
def test_invalid_frame_limits_fail_before_extracting(media_sample, tmp_path, interval, count):
    with pytest.raises(ValueError):
        MediaProcessor(Settings()).frames(media_sample, tmp_path, interval_seconds=interval, max_frames=count)


def test_missing_binary_and_process_timeout_are_distinct(media_sample):
    with pytest.raises(MediaError, match="binary_unavailable"):
        MediaProcessor(Settings(ffprobe="nonexistent-xihe-ffprobe")).probe(media_sample)
    with pytest.raises(MediaError, match="process_timeout"):
        MediaProcessor(Settings(timeout=0.000001)).probe(media_sample)


def test_existing_outputs_are_preserved(media_sample, tmp_path):
    target = tmp_path / "audio.wav"
    target.write_bytes(b"user-data")
    with pytest.raises(MediaError, match="output_exists"):
        MediaProcessor(Settings()).audio(media_sample, target)
    assert target.read_bytes() == b"user-data"


def test_frame_runs_do_not_mix_old_or_other_sources(media_sample, tmp_path):
    processor = MediaProcessor(Settings())
    first = processor.frames(media_sample, tmp_path, max_frames=1)
    second = processor.frames(media_sample, tmp_path, max_frames=1)
    assert first[0].path != second[0].path
    assert first[0].path.exists() and second[0].path.exists()


def test_duration_limit_also_includes_longer_audio_stream(media_sample, tmp_path):
    source = tmp_path / "long-audio.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(media_sample),
                    "-f", "lavfi", "-i", "sine=duration=4:sample_rate=16000",
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "mpeg4", "-c:a", "aac",
                    "-threads", "1", str(source)], check=True, capture_output=True, timeout=15)
    with pytest.raises(MediaError, match="duration_limit"):
        MediaProcessor(Settings(max_duration_seconds=3)).probe(source)


def test_failed_extraction_removes_partial_outputs(media_sample, tmp_path):
    processor = MediaProcessor(Settings(ffmpeg="nonexistent-xihe-ffmpeg"))
    directory = tmp_path / "frames"
    with pytest.raises(MediaError, match="binary_unavailable"):
        processor.frames(media_sample, directory)
    assert list(directory.iterdir()) == []
    with pytest.raises(MediaError, match="binary_unavailable"):
        processor.audio(media_sample, tmp_path / "audio.wav")
    assert not list(tmp_path.glob("audio*"))


def test_subprocess_output_is_bounded():
    import sys
    import time

    processor = MediaProcessor(Settings())
    with pytest.raises(MediaError, match="process_output_limit"):
        processor._run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x' * (33 * 1024 * 1024))"],
                       deadline=time.monotonic() + 10)


def test_concurrent_calls_respect_process_limit(monkeypatch):
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock

    real_popen = subprocess.Popen
    processes = []
    lock = Lock()
    barrier = Barrier(2)

    def tracked_popen(*args, **kwargs):
        with lock:
            assert not any(process.poll() is None for process in processes), "process limit exceeded"
            process = real_popen(*args, **kwargs)
            processes.append(process)
            return process

    monkeypatch.setattr(subprocess, "Popen", tracked_popen)
    processor = MediaProcessor(Settings(max_workers=1))

    def operation():
        barrier.wait(timeout=5)
        return processor._run([sys.executable, "-c", "import time; time.sleep(0.1); print('finished')"],
                              deadline=time.monotonic() + 10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(operation) for _ in range(2)]
        assert all(b"finished" in result.result() for result in results)
    assert all(process.poll() == 0 for process in processes)


def test_uploaded_playlist_cannot_reference_other_local_media(media_sample, tmp_path):
    shutil.copyfile(media_sample, tmp_path / "other.mkv")
    playlist = tmp_path / "playlist.mp4"
    playlist.write_text("ffconcat version 1.0\nfile 'other.mkv'\nduration 2\n", encoding="utf-8")
    with pytest.raises(MediaError, match="process_failed"):
        MediaProcessor(Settings()).probe(playlist)
