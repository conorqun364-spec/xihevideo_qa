from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import subprocess
import sys

import httpx
from PIL import Image
import pytest


@pytest.fixture
def providers():
    path = Path(__file__).resolve().parents[2] / "src/xihevideo_causal_qa/model_tools/providers/model_providers.py"
    assert path.is_file(), "remote/audio provider implementation has not been migrated"
    return importlib.import_module("xihevideo_causal_qa.model_tools.providers.model_providers")


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (16, 16), "white").save(path)
    return path


def chat(payload):
    return {"model": "chat-runtime", "choices": [{"message": {"content": json.dumps(payload)}}]}


@pytest.mark.parametrize("method,model,task,result,expected", [
    ("extract_vehicle_features", "Reid-Vehicle", "extract_vehicle_features", {"embedding": [0.1, 0.2, 0.3], "confidence": 0.91}, ("embedding_dim", 3)),
    ("recognize_plate", "plate-ocr-chat", "recognize_plate", {"plates": [{"text": "A12345", "score": 0.92}]}, ("plate_text", "A12345")),
    ("classify_sensitive_content", "nsfw-classification", "classify_sensitive_content", {"scores": {"normal": 0.97}}, ("label", "normal")),
    ("detect_faces", "face-detection", "detect_faces", {"faces": [{"bbox": [1, 2, 3, 4], "score": 0.88}]}, ("faces_count", 1)),
    ("detect_traffic_accident", "yolo-v8-traffic-accident", "detect_traffic_accident", {"events": [{"label": "collision", "score": 0.86}]}, ("accidents_count", 1)),
])
def test_small_models_preserve_chat_contract_and_normalization(providers, image, method, model, task, result, expected):
    calls = []

    def transport(path, payload):
        calls.append((path, payload))
        return chat(result)

    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent, transport=transport, default_small_vision_chat_model="explicit-chat")
    output = getattr(provider, method)({"model_id": model, "image_path": str(image), "frame_id": "f1", "timestamp_ms": 12300})
    path, payload = calls[0]
    assert path == "/chat/completions"
    assert payload["model"] == "explicit-chat"
    assert payload["metadata"]["task"] == task
    assert payload["metadata"]["tool_model"] == model
    assert payload["metadata"]["model_id"] == model
    assert payload["metadata"]["frames"][0] == {"image_index": 0, "frame_id": "f1", "timestamp_ms": 12300}
    assert any(item.get("type") == "image_url" for item in payload["messages"][0]["content"])
    assert output[expected[0]] == expected[1]
    assert "secret-key" not in json.dumps(calls)


@pytest.mark.parametrize("model,endpoint", [("plate-ocr", "/api/v1/ocr/images"), ("custom-plate", "/custom/images")])
def test_direct_multipart_contract_and_list_envelope(providers, image, model, endpoint):
    calls = []

    def transport(path, payload):
        calls.append((path, payload))
        return {"data": [{"plates": [{"text": "B88888", "confidence": 0.94}]}]}

    provider = providers.RemoteModelProvider(api_key="secret", storage_root=image.parent, transport=transport, small_vision_model_endpoint_paths={model: [endpoint]})
    result = provider.recognize_plate({"image_path": "frame.jpg", "model_id": model})
    path, payload = calls[0]
    assert path == endpoint
    assert payload["headers"] == {"model": model, "Authorization": "Bearer [redacted]"}
    assert payload["files"][0]["name"] == "frame.jpg"
    assert payload["task"] == "recognize_plate"
    assert result["plate_text"] == "B88888"


def test_detection_batches_keep_frame_time_attribution_and_partial_failures(providers, image, monkeypatch):
    monkeypatch.setenv("XIHEVIDEO_SMALL_VISION_MAX_IMAGES", "2")
    frames = [{"frame_id": f"f{i}", "timestamp_ms": 10000 + i * 1000, "storage_key": image.name} for i in range(5)]
    calls = []

    def transport(path, payload):
        calls.append(payload)
        if len(calls) == 2:
            raise RuntimeError("secret-key HTTP body must stay private")
        return chat({"objects": [{"image_index": 0, "timestamp_ms": -999, "label": "smoke", "score": 0.89}]})

    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent, transport=transport)
    result = provider.detect_objects({"frames": frames}, {})
    assert result["frames_scanned"] == 5
    assert result["batches"] == 2
    assert result["provider_status"] == "remote_model_partial"
    assert [(item["frame_id"], item["timestamp_ms"]) for item in result["objects"]] == [("f0", 10000), ("f4", 14000)]
    assert result["failed_batches"][0]["frames"][0]["frame_id"] == "f2"
    assert "secret-key" not in json.dumps(result)
    assert "HTTP body" not in json.dumps(result)


def test_detection_single_frame_sampling_and_empty_input(providers, image):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=lambda *_: chat({"objects": []}))
    frames = [{"frame_id": str(i), "timestamp_ms": i, "storage_key": image.name} for i in range(3)]
    assert provider.detect_objects({"frames": frames}, {"max_frames": 1})["frames_scanned"] == 1
    with pytest.raises((providers.ModelProviderUnavailable, FileNotFoundError)):
        provider.detect_objects({"frames": []}, {})


def test_tracking_uses_text_request_with_source_intervals(providers, tmp_path):
    calls = []

    def transport(path, payload):
        calls.append(payload)
        return chat({"tracks": [{"id": "track-a", "label": "car", "positions": [1, 2], "score": 0.8}]})

    provider = providers.RemoteModelProvider(api_key="x", storage_root=tmp_path, transport=transport)
    result = provider.track_objects({"objects": [{"frame_id": "f1", "timestamp_ms": 12000}]}, {"start_ms": 12000, "end_ms": 14000})
    assert result["tracks"][0]["start_ms"] == 12000
    assert result["tracks"][0]["end_ms"] == 14000
    assert calls[0]["metadata"]["tool_model"] == "bytetrack_v1"
    assert "12000" in calls[0]["messages"][0]["content"]


def test_vlm_uses_keyframes_and_candidate_source_times(providers, image):
    calls = []

    def transport(path, payload):
        calls.append(payload)
        return chat({"event_type": "smoke", "confidence": 2, "description": "visible smoke"})

    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=transport, default_vlm_model="explicit-vlm")
    clip = {"start_ms": 9000, "end_ms": 15000, "candidate_start_ms": 10000, "candidate_end_ms": 14000}
    result = provider.analyze_clip(clip, {"media": {"keyframes": [{"image_path": image.name, "timestamp_ms": 12000}]}})
    assert calls[0]["model"] == "explicit-vlm"
    assert result["keyframe_count"] == 1
    assert result["start_ms"] == 10000
    assert result["vlm_input_start_ms"] == 9000
    assert result["confidence"] == 1
    with pytest.raises((providers.ModelProviderUnavailable, FileNotFoundError)):
        provider.analyze_clip(clip, {})


@pytest.mark.parametrize("method", ["detect_faces", "recognize_ocr", "analyze_clip", "transcribe_audio", "detect_objects"])
@pytest.mark.parametrize("path_kind", ["absolute", "traversal"])
def test_all_media_entrypoints_reject_paths_outside_root(providers, tmp_path, method, path_kind):
    root = tmp_path / "storage"
    root.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"private")
    media_path = str(outside) if path_kind == "absolute" else "../outside.jpg"
    calls = []
    provider = providers.RemoteModelProvider(api_key="x", storage_root=root, transport=lambda *args: calls.append(args))
    with pytest.raises((ValueError, providers.ModelProviderUnavailable), match="storage_root"):
        if method == "analyze_clip":
            provider.analyze_clip({}, {"media": {"keyframes": [{"image_path": media_path}]}})
        elif method == "detect_objects":
            provider.detect_objects({"frames": [{"path": media_path}]}, {})
        else:
            getattr(provider, method)({"image_path": media_path, "audio_path": media_path})
    assert not calls


@pytest.mark.parametrize("response", [{}, {"error": "secret-body"}, {"success": False, "faces": []}, {"choices": [{"message": {"content": "invalid response secret-body"}}]}, {"faces": "invalid"}])
def test_invalid_remote_responses_are_never_successful_empty_results(providers, image, response):
    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent, transport=lambda *_: response)
    with pytest.raises((RuntimeError, providers.ModelProviderUnavailable)) as exc:
        provider.detect_faces({"image_path": str(image)})
    assert "secret" not in str(exc.value)


def test_explicit_empty_detections_are_valid(providers, image):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=lambda *_: chat({"faces": []}))
    assert provider.detect_faces({"image_path": str(image)})["faces_count"] == 0


def test_httpx_protocols_tls_proxy_isolation_and_resource_closing(providers, image, monkeypatch):
    real_client = httpx.Client
    clients, settings, requests = [], [], []

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer secret-key"
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=chat({"faces": []}))
        return httpx.Response(200, json={"data": [{"text": "visible", "score": 0.9}]})

    def client(**kwargs):
        settings.append(kwargs.copy())
        result = real_client(**kwargs, transport=httpx.MockTransport(handler))
        clients.append(result)
        return result

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setattr(httpx, "Client", client)
    provider = providers.RemoteModelProvider(api_key="secret-key", base_url="https://models.invalid/v1", storage_root=image.parent, timeout_seconds=7, tls_verify=False)
    provider.detect_faces({"image_path": str(image)})
    ocr = provider.recognize_ocr({"image_path": str(image), "timestamp_ms": 12000})
    assert ocr["full_text"] == "visible"
    assert [str(r.url) for r in requests] == ["https://models.invalid/v1/chat/completions", "https://models.invalid/api/v1/ocr/images"]
    assert b'name="files"' in requests[1].content
    assert b'filename="frame.jpg"' in requests[1].content
    assert requests[1].headers["model"] == "ch-pt-ocr-v4"
    assert all(s["trust_env"] is False and s["verify"] is False for s in settings)
    assert all(s["timeout"] == 7 for s in settings)
    provider.close()
    provider.close()
    assert all(client.is_closed for client in clients)
    with pytest.raises(providers.ModelProviderUnavailable, match="closed"):
        provider.detect_faces({"image_path": str(image)})


def test_http_error_redacts_request_and_body(providers, image, monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(**kwargs, transport=httpx.MockTransport(lambda request: httpx.Response(500, text="secret-body secret-key"))))
    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent)
    with pytest.raises(RuntimeError) as exc:
        provider.recognize_ocr({"image_path": str(image)})
    assert "secret" not in str(exc.value)
    provider.close()


@pytest.mark.parametrize("timeout", [0, -1, math.inf, math.nan, 301])
def test_timeout_must_be_finite_positive_and_bounded(providers, tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        providers.RemoteModelProvider(api_key="x", storage_root=tmp_path, timeout_seconds=timeout)


def test_import_has_no_environment_discovery_or_heavy_optional_imports(providers):
    script = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
class BlockOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'vosk', 'av', 'openai', 'agent'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
m = importlib.import_module('xihevideo_causal_qa.model_tools.providers.model_providers')
assert not hasattr(m.RemoteModelProvider, 'from_env')
assert not hasattr(m, 'load_project_env')
assert not hasattr(m, 'build_default_model_providers')
"""
    target_src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run([sys.executable, "-c", script, str(target_src)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_face_time_uses_trusted_frame_reference(providers, image):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=lambda *_: chat({"faces": [{"frame_id": "f1", "timestamp_ms": -1, "bbox": [1, 2, 3, 4]}]}))
    result = provider.detect_faces({"image_path": image.name, "frame_id": "f1", "timestamp_ms": 12000})
    assert result["faces"][0]["timestamp_ms"] == 12000


def test_unknown_frame_reference_cannot_fabricate_detection_time(providers, image):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=lambda *_: chat({"objects": [{"frame_id": "invented", "timestamp_ms": 42, "class_name": "car"}]}))
    with pytest.raises(RuntimeError):
        provider.detect_objects({"frames": [{"frame_id": "f1", "timestamp_ms": 12000, "path": str(image)}]}, {})


@pytest.mark.parametrize("payload", [{"faces": [{"confidence": "private-body secret-key", "bbox": [1, 2, 3, 4]}]}, {"faces": [42]}, {"faces": {"error": "private-body secret-key"}}])
def test_malformed_results_fail_without_exposing_body(providers, image, payload):
    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent, transport=lambda *_: chat(payload))
    with pytest.raises(RuntimeError) as exc:
        provider.detect_faces({"image_path": str(image)})
    assert "private-body" not in str(exc.value)
    assert "secret-key" not in str(exc.value)


def test_response_summary_retains_only_usage_metrics(providers, image):
    response = chat({"faces": []})
    response["usage"] = {"total_tokens": 12, "body": "private-body", "authorization": "secret-key"}
    provider = providers.RemoteModelProvider(api_key="secret-key", storage_root=image.parent, transport=lambda *_: response)
    result = provider.detect_faces({"image_path": str(image)})
    assert result["raw_response"]["usage"] == {"total_tokens": 12}


def test_cancellation_closes_owned_client_and_removes_callback(providers, image, monkeypatch):
    real_client = httpx.Client
    clients = []

    class Cancelled(RuntimeError):
        pass

    class Token:
        cancelled = False

        def __init__(self):
            self.callbacks = []

        def raise_if_cancelled(self):
            if self.cancelled:
                raise Cancelled("cancelled")

        def add_cancel_callback(self, callback):
            self.callbacks.append(callback)

        def remove_cancel_callback(self, callback):
            self.callbacks.remove(callback)

    token = Token()

    def handler(request):
        token.cancelled = True
        for callback in list(token.callbacks):
            callback()
        return httpx.Response(200, json=chat({"faces": []}))

    def client(**kwargs):
        result = real_client(**kwargs, transport=httpx.MockTransport(handler))
        clients.append(result)
        return result

    monkeypatch.setattr(httpx, "Client", client)
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent)
    with pytest.raises(Cancelled):
        provider.detect_faces({"image_path": str(image), "_cancellation_token": token})
    assert not token.callbacks
    assert all(client.is_closed for client in clients)


def test_failed_multipart_closes_all_file_handles(providers, image, monkeypatch):
    opened = []
    original_open = Path.open

    def tracked_open(path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        if path == image:
            opened.append(handle)
        return handle

    def fail(*args, **kwargs):
        raise RuntimeError("private-body")

    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent)
    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(provider, "_httpx_post", fail)
    with pytest.raises(RuntimeError):
        provider._create_small_vision_direct_prediction(endpoint_path="/vision", model="face-detection", task="detect_faces", image_paths=[image], args={})
    assert opened and all(handle.closed for handle in opened)


@pytest.mark.parametrize("method,response", [
    ("recognize_ocr", {"data": [{"error": "private-body"}]}),
    ("detect_faces", {"data": [{"faces": []}, {"error": "private-body"}]}),
    ("detect_faces", {"faces": [{"bbox": [1, 2, 3, 4], "confidence": float("nan")}] }),
])
def test_nested_failures_and_nonfinite_values_never_become_success(providers, image, method, response):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=image.parent, transport=lambda *_: response)
    with pytest.raises(RuntimeError):
        getattr(provider, method)({"image_path": str(image)})


@pytest.mark.parametrize('method,detections,expected', [
    ('recognize_ocr', [{'text':'visible text','score':.9}], 'visible text'),
    ('recognize_plate', [], ''),
    ('recognize_plate', [{'text':'A12345','score':.9}], 'A12345'),
])
def test_direct_ocr_success_envelope_allows_explicit_empty_error(providers, image, method, detections, expected):
    response = {'error':None, 'data':[{'name':image.name,'error':'','detections':detections}]}
    provider = providers.RemoteModelProvider(api_key='x',storage_root=image.parent,
        transport=lambda *_:response)
    result = getattr(provider,method)({'image_path':str(image)})
    assert result['full_text' if method=='recognize_ocr' else 'plate_text']==expected


def test_live_direct_endpoint_error_can_use_existing_chat_fallback(providers, image, monkeypatch):
    real_client = httpx.Client
    calls = []
    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith('/chat/completions'):
            return httpx.Response(200,json=chat({'plates':[]}))
        return httpx.Response(200,json={'error':None,'data':[{'error':'model is unavailable','detections':[]}]})
    monkeypatch.setattr(httpx,'Client',lambda **kwargs:
        real_client(**kwargs,transport=httpx.MockTransport(handler)))
    provider = providers.RemoteModelProvider(api_key='x',base_url='https://models.invalid/v1',storage_root=image.parent)
    try:
        result = provider.recognize_plate({'image_path':str(image)})
        assert result['plates']==[]
        assert calls==['/api/v1/ocr/images','/v1/chat/completions']
        assert result['raw_response']['model']=='chat-runtime'
    finally:
        provider.close()
