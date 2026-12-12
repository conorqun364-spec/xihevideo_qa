from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


PACKAGE = "xihevideo_causal_qa.model_tools"


def _module(name):
    return importlib.import_module(f"{PACKAGE}.{name}")


def _runtime():
    return _module("providers.slow_r50_ava_runtime")


def _provider(runtime):
    return _module("providers.ava_action_recognition_provider").AvaActionRecognitionProvider(
        runtime=runtime
    )


def _raw(rows):
    import numpy as np

    scores = np.zeros((len(rows), 80), dtype=np.float32)
    scores[:, 67] = [score for _, score in rows]
    return _runtime().RawAvaDetections(
        timestamps_ms=np.asarray([timestamp for timestamp, _ in rows], dtype=np.int64),
        boxes=np.asarray([[10 + i, 20, 100 + i, 200] for i in range(len(rows))], dtype=np.float32),
        scores=scores,
        window_count=len({timestamp for timestamp, _ in rows}),
        frame_source="hybrid",
        saved_frame_window_count=2,
        video_fallback_window_count=3,
        saved_frame_decode_ms=1.25,
        video_decode_ms=2.5,
    )


def _postprocess(rows, **overrides):
    settings = dict(
        raw=_raw(rows), targets=[(68, "hand shake")], frames=[], score_threshold=0.5,
        range_start_ms=20_000, range_end_ms=30_000, scan_stride_ms=1_000,
        max_segments=50, background_mad_multiplier=0.0,
    )
    settings.update(overrides)
    return _runtime().postprocess_action_detections(**settings)


@pytest.fixture
def valid_runtime(tmp_path, monkeypatch):
    artifacts = _module("providers.slow_r50_ava_artifacts")
    contents = {
        "action_model": b"test action checkpoint",
        "person_model": b"test person checkpoint",
        "label_map": b'item { name: "walk" id: 14 }\nitem { name: "hand shake" id: 68 }',
    }
    for name, content in contents.items():
        original = artifacts.SLOW_R50_AVA_ARTIFACTS[name]
        spec = artifacts.ArtifactSpec(original.url, len(content), hashlib.sha256(content).hexdigest(), original.filename)
        monkeypatch.setitem(artifacts.SLOW_R50_AVA_ARTIFACTS, name, spec)
        (tmp_path / spec.filename).write_bytes(content)
    return _runtime().SlowR50AvaRuntime(model_dir=tmp_path, cache_dir=tmp_path / "cache", device="auto")


def test_missing_bundle_is_unavailable_without_downloading(tmp_path, monkeypatch):
    runtime = _runtime().SlowR50AvaRuntime(model_dir=tmp_path / "missing", device="auto")
    artifacts = _module("providers.slow_r50_ava_artifacts")

    def forbidden(*args, **kwargs):
        pytest.fail("missing models must not trigger network or inference")

    monkeypatch.setattr(artifacts.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(runtime, "_models", forbidden)
    provider = _provider(runtime)
    for result in (provider.warmup(), provider.recognize_video_actions({"labels": ["walk"]})):
        assert result["status"] == "provider_unavailable"
        assert result["backend"] == "slow_r50_ava"
        assert "missing or invalid" in " ".join(result["warnings"])
        assert result["detections"] == []
    assert not runtime.model_dir.exists()


@pytest.mark.parametrize("action_import", [False, True])
def test_optional_dependency_import_boundaries(action_import):
    source_root = Path(__file__).resolve().parents[2] / "src"
    script = """
import importlib, importlib.abc, sys
blocked = set(sys.argv[1].split(','))
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Block())
for name in sys.argv[2:]:
    importlib.import_module(name)
assert not blocked.intersection(sys.modules)
"""
    modules = [PACKAGE, f"{PACKAGE}.runtime_environment", f"{PACKAGE}.providers.slow_r50_ava_artifacts"]
    blocked = "torch,torchvision,pytorchvideo,cv2,agent"
    if action_import:
        modules.append(f"{PACKAGE}.providers.ava_action_recognition_provider")
    else:
        blocked += ",numpy"
    result = subprocess.run(
        [sys.executable, "-c", script, blocked, *modules],
        env={**os.environ, "PYTHONPATH": str(source_root)}, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr


def test_diagnostics_use_target_root_and_report_missing_dependencies():
    environment = _module("runtime_environment")
    root = Path(__file__).resolve().parents[2]
    result = environment.dependency_diagnostics(("json", "xihevideo_nonexistent_test_dependency"))
    assert environment.project_root() == root
    assert Path(result["expected_virtual_env"]) == root / ".venv"
    assert not result["dependencies_ok"]
    assert "ModuleNotFoundError" in result["dependency_failures"]["xihevideo_nonexistent_test_dependency"]
    json.dumps(result, allow_nan=False)


def test_provider_close_releases_loaded_models(tmp_path):
    runtime = _runtime().SlowR50AvaRuntime(model_dir=tmp_path)
    runtime._action_model = object()
    runtime._person_model = object()
    runtime._torch = object()
    provider = _provider(runtime)
    provider.close()
    provider.close()
    assert runtime._action_model is None
    assert runtime._person_model is None
    assert runtime._torch is None


def test_manifest_matches_current_slow_r50_bundle():
    specs = _module("providers.slow_r50_ava_artifacts").SLOW_R50_AVA_ARTIFACTS
    assert {name: (spec.filename, spec.size_bytes, spec.sha256) for name, spec in specs.items()} == {
        "action_model": ("slow_r50_ava_v2_2.pyth", 254_776_575, "30520afe4526463684daedfd3a92c9ddf4ed477d67cccd614abe3770d8c270a3"),
        "person_model": ("ssdlite320_person.pth", 14_069_355, "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"),
        "label_map": ("ava_action_list.pbtxt", 2_649, "6759290ef3cb5b0339291f2e9dc8994ce74277123f75911fc30d53e30baa5e28"),
    }


@pytest.mark.parametrize("content,valid", [(None, False), (b"short", False), (b"broken", False), (b"bundle", True)])
def test_artifact_requires_both_size_and_sha256(tmp_path, content, valid):
    artifacts = _module("providers.slow_r50_ava_artifacts")
    spec = artifacts.ArtifactSpec("https://example.invalid/test", 6, hashlib.sha256(b"bundle").hexdigest(), "model.pth")
    path = tmp_path / spec.filename
    if content is not None:
        path.write_bytes(content)
    assert artifacts.verify_artifact(path, spec) is valid
    if valid:
        assert artifacts.verify_model_bundle(tmp_path, specs={"model": spec}) == {"model": path}
    else:
        with pytest.raises(RuntimeError, match="missing or invalid: model"):
            artifacts.verify_model_bundle(tmp_path, specs={"model": spec})


def test_failed_artifact_verification_preserves_existing_file(tmp_path):
    artifacts = _module("providers.slow_r50_ava_artifacts")
    spec = artifacts.ArtifactSpec("https://example.invalid/test", 6, hashlib.sha256(b"bundle").hexdigest(), "model.pth")
    destination = tmp_path / spec.filename
    destination.write_bytes(b"existing")

    def download(_url, path):
        path.write_bytes(b"broken")

    with pytest.raises(RuntimeError, match="artifact verification failed"):
        artifacts.ensure_artifact(destination, spec, downloader=download)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_valid_artifact_is_reused_without_downloading(tmp_path):
    artifacts = _module("providers.slow_r50_ava_artifacts")
    path = tmp_path / "model.pth"
    path.write_bytes(b"bundle")
    spec = artifacts.ArtifactSpec("https://example.invalid/test", 6, hashlib.sha256(b"bundle").hexdigest(), path.name)

    def forbidden(*args):
        pytest.fail("valid artifact must be reused")

    assert artifacts.ensure_artifact(path, spec, downloader=forbidden) == path


def test_canonical_labels_are_parsed_resolved_and_deduplicated():
    runtime = _runtime()
    supported = runtime.parse_ava_label_map('item { id: 14 name: "walk" } item { name: "hand shake" id: 68 } item { id: 70 name: "hug (a person)" }')
    resolved, unresolved = runtime.resolve_target_actions(["walking", "handshake", "hug person", "walk", "zzzzzz"], supported)
    assert resolved == [(14, "walk"), (68, "hand shake"), (70, "hug (a person)")]
    assert unresolved == ["zzzzzz"]
    with pytest.raises(ValueError, match="no actions"):
        runtime.parse_ava_label_map("invalid")


@pytest.mark.parametrize("args", [{}, {"labels": ["zzzzzz"]}])
def test_invalid_labels_report_supported_actions_before_inference(valid_runtime, monkeypatch, args):
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported labels must not reach inference")

    monkeypatch.setattr(valid_runtime, "_infer_raw", forbidden)
    result = _provider(valid_runtime).recognize_video_actions(args)
    assert result["status"] == "unsupported_action"
    assert result["target_supported"] is False
    assert result["supported_actions"] == [{"action_id": 14, "label": "walk"}, {"action_id": 68, "label": "hand shake"}]


def test_missing_video_is_reported_as_unavailable(valid_runtime):
    result = _provider(valid_runtime).recognize_video_actions({"labels": ["walk"], "video_path": str(valid_runtime.model_dir / "missing.mp4")})
    assert result["status"] == "provider_unavailable"
    assert "source video is missing" in result["warnings"][0]


def test_provider_filters_legacy_arguments_without_mutating_request(tmp_path, monkeypatch):
    runtime = _runtime().SlowR50AvaRuntime(model_dir=tmp_path)
    original_scan = runtime.scan
    calls = []

    def scan(args):
        calls.append(dict(args))
        return original_scan(args)

    monkeypatch.setattr(runtime, "scan", scan)
    legacy = dict(backend="clip_batch", cached_frame_scores=[], cached_frame_score_cache_id="old", clip_model_name="old", negative_labels=[], prompt_template="old", temporal_confirmation=False)
    args = {"video_id": "v", "labels": ["walk"], "start_ms": 20_000, **legacy}
    result = _provider(runtime).recognize_video_actions(args)
    assert calls == [{"video_id": "v", "labels": ["walk"], "start_ms": 20_000}]
    assert all(key in args for key in legacy)
    assert result["backend"] == "slow_r50_ava"


def test_scan_centers_and_samples_preserve_half_open_source_interval():
    runtime = _runtime()
    assert runtime._scan_timestamps(20_000, 23_000, 1_000) == [20_000, 21_000, 22_000]
    samples = runtime._window_sample_timestamps(center_ms=20_500, range_start_ms=20_000, range_end_ms=21_000, clip_duration_ms=2_133)
    assert len(samples) == 4
    assert samples[0] == 20_000 and samples[-1] == 20_999
    assert all(20_000 <= timestamp < 21_000 for timestamp in samples)


def test_each_person_keeps_bbox_and_model_time_separate_from_evidence_time():
    frames = [dict(frame_id="early", timestamp_ms=21_000, storage_key="early.jpg"), dict(frame_id="late", timestamp_ms=21_480, storage_key="late.jpg")]
    result = _postprocess([(21_240, 0.80), (21_240, 0.79)], dynamic_threshold_enabled=False, frames=frames)
    first, second = result["detections"]
    assert (first["person_index"], second["person_index"]) == (0, 1)
    assert first["person_bbox"] == [10, 20, 100, 200]
    assert second["person_bbox"] == [11, 20, 101, 200]
    assert first["action_id"] == 68 and first["action"] == "hand shake"
    assert first["timestamp_ms"] == 21_240
    assert first["key_frame_timestamp_ms"] == 21_000
    assert first["evidence_frames"][0]["model_timestamp_ms"] == 21_240
    assert first["key_frame_id"] == "early"


def test_saved_window_requires_unique_ordered_frames_within_tolerance():
    runtime = _runtime()
    frames = [dict(frame_id=f"f{t}", timestamp_ms=t, image_path=f"{t}.jpg") for t in (20_900, 21_000, 21_100, 21_200, 21_300)]
    index = runtime._build_saved_frame_index(reversed(frames))
    selected = runtime._select_saved_action_window(index, target_timestamps_ms=[20_910, 21_010, 21_190, 21_290], center_ms=21_100, max_time_error_ms=30)
    assert [frame["timestamp_ms"] for frame in selected["clip_frames"]] == [20_900, 21_000, 21_200, 21_300]
    assert selected["keyframe"]["timestamp_ms"] == 21_100
    assert runtime._select_saved_action_window(index, target_timestamps_ms=[20_900] * 4, center_ms=21_100, max_time_error_ms=30) is None
    assert runtime._select_saved_action_window(index, target_timestamps_ms=[20_700, 21_000, 21_200, 21_300], center_ms=21_100, max_time_error_ms=30) is None


def test_dynamic_threshold_keeps_floor_relative_anchor_and_background_boundary():
    compute = _runtime().compute_dynamic_action_threshold
    low = compute([0.12, 0.48, 0.64], requested_threshold=0.5)
    assert low["eligible"] is False and low["effective_threshold"] >= 0.65
    relative = compute([0.2, 0.66, 0.75, 0.9], requested_threshold=0.5, background_mad_multiplier=0)
    assert relative["effective_threshold"] == pytest.approx(0.765)
    background = compute([0.65, 0.7, 0.75, 0.8, 0.85], requested_threshold=0.5, relative_coefficient=0.5)
    assert background["effective_threshold"] == pytest.approx(0.75 + 3 * 1.4826 * 0.05)


def test_dynamic_threshold_normalizes_malformed_settings_and_nonfinite_scores():
    result = _runtime().compute_dynamic_action_threshold([float("nan"), float("inf"), 0.8], requested_threshold="invalid", relative_coefficient=float("nan"), absolute_floor=-1, background_mad_multiplier="invalid")
    assert result["requested_threshold"] == 0.5
    assert result["relative_coefficient"] == 0.85
    assert result["absolute_floor"] == 0
    assert result["background_mad_multiplier"] == 3
    assert result["finite_score_count"] == 1 and result["non_finite_score_count"] == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rows,expected_times,rejected", [
    ([(20_000, .1), (21_000, .80), (22_000, .79), (23_000, .1), (24_000, .1)], [21_000, 22_000], 0),
    ([(20_000, .1), (21_000, .9), (22_000, .1), (23_000, .1), (24_000, .1)], [21_000], 0),
    ([(20_000, .1), (21_000, .74), (22_000, .1), (23_000, .1), (24_000, .1)], [], 1),
    ([(20_000, .1), (21_000, .74), (21_000, .73), (22_000, .1), (23_000, .1)], [], 1),
])
def test_dynamic_temporal_support_counts_distinct_timestamps(rows, expected_times, rejected):
    result = _postprocess(rows)
    assert [item["timestamp_ms"] for item in result["detections"]] == expected_times
    assert result["threshold_policy"] == "high_precision_dynamic_v1"
    assert result["dynamic_thresholds"][0]["rejected_weak_peak_count"] == rejected
    assert len(result["segments"]) == bool(expected_times)


def test_fixed_mode_keeps_isolated_scores_and_reports_nonfinite_rows():
    result = _postprocess([(20_000, float("nan")), (21_000, .51), (25_000, .52)], dynamic_threshold_enabled=False)
    assert result["threshold_policy"] == "fixed_v1"
    assert result["dynamic_thresholds"] == []
    assert [item["timestamp_ms"] for item in result["detections"]] == [21_000, 25_000]
    assert len(result["segments"]) == 2
    assert "non-finite" in result["warnings"][0]


def test_segments_are_clamped_to_requested_source_range():
    result = _postprocess([(20_100, .8), (21_000, .79), (29_800, .9)], dynamic_threshold_enabled=False)
    assert [(segment["start_ms"], segment["end_ms"]) for segment in result["segments"]] == [(20_000, 21_500), (29_300, 30_000)]


def test_raw_cache_key_ignores_query_thresholds_but_tracks_source_and_frame_policy(tmp_path):
    runtime = _runtime()
    video = tmp_path / "video.mp4"
    video.write_bytes(b"source")
    frames = [dict(frame_id="f", timestamp_ms=21_000, image_path="f.jpg")]
    base = dict(video_path=str(video), start_ms=20_000, end_ms=30_000, frames=frames, media_fingerprint="v1")
    key = runtime.build_raw_cache_key(base)
    assert runtime.build_raw_cache_key({**base, "labels": ["walk"], "score_threshold": .99, "action_dynamic_threshold_enabled": False, "action_dynamic_absolute_floor": .9, "force_refresh": True}) == key
    for changes in [dict(start_ms=21_000), dict(scan_stride_ms=500), dict(media_fingerprint="v2"), dict(action_saved_frame_max_time_error_ms=20), dict(frames=[{**frames[0], "timestamp_ms": 21_001}])]:
        assert runtime.build_raw_cache_key({**base, **changes}) != key
    video.write_bytes(b"changed source")
    assert runtime.build_raw_cache_key(base) != key


def test_raw_cache_roundtrip_preserves_float32_scores_and_frame_provenance(tmp_path):
    import numpy as np

    runtime = _runtime()
    raw = _raw([(21_000, .50001), (22_000, .49999)])
    path = tmp_path / "cache.npz"
    runtime._save_raw_cache(path, raw)
    loaded = runtime._load_raw_cache(path)
    assert loaded is not None and loaded.cache_hit
    np.testing.assert_array_equal(loaded.scores, raw.scores)
    np.testing.assert_array_equal(loaded.timestamps_ms, raw.timestamps_ms)
    np.testing.assert_array_equal(loaded.boxes, raw.boxes)
    assert loaded.scores.dtype == np.float32
    assert (loaded.frame_source, loaded.saved_frame_window_count, loaded.video_fallback_window_count) == ("hybrid", 2, 3)
    assert (loaded.saved_frame_decode_ms, loaded.video_decode_ms) == (1.25, 2.5)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad_field", ["timestamps_ms", "boxes", "scores", "corrupt"])
def test_raw_cache_rejects_corrupt_or_misaligned_arrays(tmp_path, bad_field):
    import numpy as np

    runtime = _runtime()
    path = tmp_path / "cache.npz"
    if bad_field == "corrupt":
        path.write_bytes(b"not a numpy archive")
    else:
        arrays = dict(timestamps_ms=np.asarray([21_000]), boxes=np.zeros((1, 4)), scores=np.zeros((1, 80)))
        arrays[bad_field] = np.zeros((1, 1))
        np.savez_compressed(path, **arrays)
    assert runtime._load_raw_cache(path) is None


def test_scan_past_source_duration_returns_empty_without_inference(valid_runtime, monkeypatch):
    video = valid_runtime.model_dir / "video.mp4"
    video.touch()
    monkeypatch.setattr(_runtime(), "_source_duration_ms", lambda _path: 10_000)

    def forbidden(*args, **kwargs):
        pytest.fail("out of range scan must not infer")

    monkeypatch.setattr(valid_runtime, "_infer_raw", forbidden)
    result = _provider(valid_runtime).recognize_video_actions(dict(video_path=str(video), labels="handshake", start_ms=20_000, end_ms=30_000))
    assert result["status"] == "succeeded"
    assert result["provider_status"] == "local_slow_r50_ava_out_of_range"
    assert (result["start_ms"], result["end_ms"]) == (10_000, 10_000)
    assert result["candidate_segments"] == []


def test_scan_reuses_raw_cache_across_thresholds_and_force_refreshes(valid_runtime, monkeypatch):
    runtime = _runtime()
    video = valid_runtime.model_dir / "video.mp4"
    video.touch()
    monkeypatch.setattr(runtime, "_source_duration_ms", lambda _path: 30_000)
    calls = []

    def infer(**kwargs):
        calls.append(kwargs)
        return _raw([(20_000, .1), (21_000, .8), (22_000, .79), (23_000, .1), (24_000, .1)])

    monkeypatch.setattr(valid_runtime, "_infer_raw", infer)
    provider = _provider(valid_runtime)
    request = dict(video_id="vid", video_path=str(video), start_ms=20_000, end_ms=30_000, labels="handshake")
    fresh = provider.recognize_video_actions(request)
    cached = provider.recognize_video_actions(request)
    stricter = provider.recognize_video_actions({**request, "score_threshold": .99})
    assert len(calls) == 1
    assert fresh["status"] == cached["status"] == "succeeded"
    assert fresh["target_labels"] == ["hand shake"]
    assert not fresh["raw_score_cache_hit"] and cached["raw_score_cache_hit"]
    assert fresh["detections"] == cached["detections"]
    assert fresh["candidate_segments"] == cached["candidate_segments"]
    assert fresh["frame_source"] == cached["frame_source"] == "hybrid"
    assert fresh["raw_score_cache_key"] == stricter["raw_score_cache_key"]
    assert stricter["candidate_segments"] == []
    assert [item["timestamp_ms"] for item in fresh["detections"]] == [21_000, 22_000]
    provider.recognize_video_actions({**request, "force_refresh": True})
    assert len(calls) == 2
    other = valid_runtime.cache_dir / "other-score.npz"
    other.touch()
    assert provider.purge_video_cache("vid") == 1
    assert other.exists()


def test_scan_inference_failure_is_explicit(valid_runtime, monkeypatch):
    video = valid_runtime.model_dir / "video.mp4"
    video.touch()
    monkeypatch.setattr(_runtime(), "_source_duration_ms", lambda _path: 1_000)

    def fail(**kwargs):
        raise RuntimeError("test inference failure")

    monkeypatch.setattr(valid_runtime, "_infer_raw", fail)
    result = _provider(valid_runtime).recognize_video_actions(dict(video_path=str(video), labels=["walk"]))
    assert result["status"] == "failed"
    assert result["provider_status"] == "local_slow_r50_ava_failed"
    assert "test inference failure" in result["warnings"][0]
