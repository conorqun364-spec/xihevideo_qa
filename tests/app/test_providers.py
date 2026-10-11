import json

import httpx
import pytest

from xihevideo_causal_qa.app.providers import ModelClient, ProviderError
from xihevideo_causal_qa.app.settings import Settings


def configured(**kwargs):
    return Settings(**{"model_base_url": "https://models.invalid/v1/", "model_api_key": "test-secret", **kwargs})


def test_chat_payload_preserves_multimodal_messages_and_json_mode():
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGVsbG8="}},
    ]}]

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-secret"
        body = json.loads(request.content)
        assert body["messages"] == messages
        assert body["model"] == "chosen-model"
        assert body["response_format"] == {"type": "json_object"}
        assert body["stream"] is False
        assert body["max_tokens"] == 2048
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        assert client.chat(messages, model="chosen-model", json_mode=True) == '{"ok":true}'


def test_agent_has_separate_endpoint_key_and_model():
    def handler(request):
        assert request.url.host == "agent.invalid"
        assert request.headers["authorization"] == "Bearer agent-secret"
        assert json.loads(request.content)["model"] == "reasoning"
        assert json.loads(request.content)["enable_thinking"] is False
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    settings = configured(agent_base_url="https://agent.invalid/v1", agent_api_key="agent-secret", agent_model="reasoning")
    with ModelClient(settings, transport=httpx.MockTransport(handler)) as client:
        assert client.chat([{"role": "user", "content": "why"}], agent=True) == "answer"


def test_separate_agent_endpoint_never_inherits_model_credentials():
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with ModelClient(configured(agent_base_url="https://agent.invalid/v1"), transport=httpx.MockTransport(handler)) as client:
        assert client.chat([], agent=True) == "ok"


def test_embeddings_preserve_input_order_and_actual_dimension():
    def handler(request):
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        assert body == {"model": "Qwen3-Embedding-0.6B", "input": ["first", "second"], "encoding_format": "float"}
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.3, 0.4, 0.5]},
            {"index": 0, "embedding": [0.1, 0.2, 0.3]},
        ]})

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        assert client.embed([]) == []
        assert client.embed(["first", "second"]) == [[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]]


@pytest.mark.parametrize("data", [
    [], [{"index": 0, "embedding": []}], [{"index": 0, "embedding": [True]}],
    [{"index": 1, "embedding": [0.1]}], [{"index": 0, "embedding": ["oops"]}],
])
def test_invalid_embeddings_are_errors_not_fallback_vectors(data):
    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"data": data}))) as client:
        with pytest.raises(ProviderError) as error:
            client.embed(["one"])
    assert error.value.code == "invalid_response"


def test_asr_websocket_transport_preserves_returned_segments(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF-real-test-payload")
    payload = {"text": "words", "segments": [{"start": 0.25, "end": 0.9, "text": "words"}]}

    def handler(url, headers, pcm):
        assert url == "wss://models.invalid/v1/ws?lang=mandarin&use_speaker=false"
        assert headers["model"] == "asr-wss"
        assert headers["Authorization"] == "Bearer test-secret"
        assert pcm == b"real-pcm"
        return payload

    with ModelClient(configured(asr_protocol="websocket"), asr_transport=handler) as client:
        client._audio_to_pcm = lambda _: b"real-pcm"
        assert client.transcribe(audio) == payload
    audio.unlink()  # File handle must be closed, including on Windows.


@pytest.mark.parametrize("status,retryable", [(401, False), (429, True), (503, True)])
def test_http_errors_are_structured_and_do_not_expose_response_or_secrets(status, retryable):
    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(status, text="test-secret private body"))) as client:
        with pytest.raises(ProviderError) as error:
            client.chat([])
    assert error.value.code == "http_error"
    assert error.value.status_code == status
    assert error.value.retryable is retryable
    assert "test-secret" not in str(error.value)
    assert "private body" not in str(error.value)


def test_timeout_preserves_safe_error_identity():
    def handler(request):
        raise httpx.ReadTimeout("test-secret url", request=request)

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ProviderError) as error:
            client.chat([])
    assert error.value.code == "timeout"
    assert error.value.retryable is True
    assert "test-secret" not in str(error.value)


def test_malformed_response_is_an_explicit_error():
    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(200, text="not-json"))) as client:
        with pytest.raises(ProviderError, match="invalid_response"):
            client.chat([])


def test_health_checks_real_catalog_and_is_safe():
    requests = []

    def handler(request):
        requests.append(request)
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        assert request.extensions["timeout"]["read"] <= 5
        return httpx.Response(200, json={"data": [{"id": name} for name in ["Qwen3.6-27B-FP8", "Qwen3-Embedding-0.6B"]]})

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        states = client.health()
    assert {s["service"]: s["status"] for s in states} == {
        "vlm": "unchecked", "agent": "unchecked", "embedding": "unchecked", "asr": "unavailable",
    }
    assert len(requests) == 1
    assert "test-secret" not in json.dumps(states)
    assert "models.invalid" not in json.dumps(states)
    assert next(s for s in states if s["service"] == "asr")["error_code"] == "model_not_found"
    assert all(state["check"] == "model_catalog" for state in states)
    assert all(state["inference_status"] == "unchecked" for state in states)


def test_unconfigured_health_and_operations_never_fake_success():
    def handler(_):
        pytest.fail("Unconfigured services must not make requests")

    with ModelClient(Settings(), transport=httpx.MockTransport(handler)) as client:
        assert all(item["status"] == "not_configured" for item in client.health())
        with pytest.raises(ProviderError) as error:
            client.embed(["one"])
    assert error.value.code == "not_configured"


def test_health_failures_do_not_echo_error_body():
    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(401, text="test-secret"))) as client:
        states = client.health()
    assert all(state["status"] == "unavailable" for state in states)
    assert all(state["error_code"] == "http_error" for state in states)
    assert "test-secret" not in repr(states)


def test_cancellation_is_not_caught_as_an_unavailable_service():
    def handler(_):
        raise KeyboardInterrupt

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(KeyboardInterrupt):
            client.health()


def test_large_response_is_bounded():
    class LargeBody(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(18):
                yield b"x" * 1024 * 1024

    with ModelClient(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=LargeBody()))) as client:
        with pytest.raises(ProviderError, match="response_too_large"):
            client.chat([])


def test_redirects_do_not_forward_credentials():
    def handler(request):
        assert request.url.host == "models.invalid"
        return httpx.Response(307, headers={"location": "https://untrusted.invalid/v1/chat/completions"})

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ProviderError) as error:
            client.chat([])
    assert error.value.status_code == 307


@pytest.mark.parametrize("url", ["https://user:password@models.invalid/v1", "https://models.invalid/v1?api_key=secret", "file:///private"])
def test_credential_urls_and_non_http_schemes_are_rejected(url):
    with ModelClient(configured(model_base_url=url), transport=httpx.MockTransport(lambda _: pytest.fail("must not send"))) as client:
        with pytest.raises(ProviderError, match="invalid_configuration"):
            client.chat([])


def test_embedding_override_uses_own_endpoint_and_key():
    def handler(request):
        assert request.url.host == "embedding.invalid"
        assert request.headers["authorization"] == "Bearer embedding-secret"
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5]}]})

    with ModelClient(configured(embedding_base_url="https://embedding.invalid/v1", embedding_api_key="embedding-secret"), transport=httpx.MockTransport(handler)) as client:
        assert client.embed(["text"]) == [[0.5]]


def test_asr_validates_local_input_without_network(tmp_path):
    with ModelClient(configured(max_upload_bytes=4), asr_transport=lambda *_: pytest.fail("must not send")) as client:
        with pytest.raises(ProviderError, match="audio_unreadable"):
            client.transcribe(tmp_path / "missing.wav")
        source = tmp_path / "too-big.wav"
        source.write_bytes(b"12345")
        with pytest.raises(ProviderError, match="invalid_audio_size"):
            client.transcribe(source)


def test_asr_websocket_parser_accepts_segments_and_protocol_frames(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF-real-test-payload")
    sent = {}

    def handler(url, headers, pcm):
        sent.update(url=url, headers=headers, pcm=pcm)
        return {"text": "hello", "segments": [{"start": 0.1, "end": 0.9, "text": "hello"}]}

    with ModelClient(configured(asr_protocol="websocket", asr_language="en"), asr_transport=handler) as client:
        client._audio_to_pcm = lambda _: b"\x01\x02" * 960
        result = client.transcribe(audio)
    assert result["segments"][0]["text"] == "hello"
    assert sent["url"] == "wss://models.invalid/v1/ws?lang=en&use_speaker=false"
    assert sent["headers"]["model"] == "asr-wss"
    assert sent["pcm"] == b"\x01\x02" * 960


def test_openai_asr_remains_explicit_default_and_accepts_endpoint_override(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF-real-test-payload")
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.path == "/custom/transcribe"
        assert request.headers["authorization"] == "Bearer asr-secret"
        assert b'name="model"\r\n\r\nspeech-to-text' in request.content
        assert b'filename="voice.wav"' in request.content
        assert b"RIFF-real-test-payload" in request.content
        return httpx.Response(200, json={"text": "words"})

    settings = configured(asr_base_url="https://speech.invalid", asr_api_key="asr-secret", asr_endpoint_path="/custom/transcribe")
    with ModelClient(settings, transport=httpx.MockTransport(handler)) as client:
        assert client.transcribe(audio) == {"text": "words"}
    assert len(requests) == 1


def test_asr_failure_does_not_fallback_or_report_catalog_as_inference_success(tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFF-test-payload")
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "speech-to-text"}]})
        return httpx.Response(501, text="private provider details")

    with ModelClient(configured(), transport=httpx.MockTransport(handler), asr_transport=lambda *_: pytest.fail("no implicit fallback")) as client:
        with pytest.raises(ProviderError) as error:
            client.transcribe(audio)
        state = next(item for item in client.health() if item["service"] == "asr")
    assert error.value.status_code == 501
    assert error.value.retryable is False
    assert state["catalog_status"] == "available"
    assert state["inference_status"] == "unavailable"
    assert state["status"] == "unavailable"
    assert state["http_status"] == 501
    assert len(requests) == 2


class SpeechConnection:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.sent = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True

    def recv(self, *, timeout):
        assert 0 < timeout <= 10
        item = next(self.messages)
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)

    def send(self, data):
        self.sent.append(data)


def test_standard_websocket_protocol_preserves_terminal_text_and_omits_invented_timing(monkeypatch):
    import websockets.sync.client

    connection = SpeechConnection([
        {"action": "started", "code": "0", "data": []},
        {"error": "", "data": [{"text": "The door "}]},
        {"end": True, "data": [{"text": "is open."}]},
    ])

    def connect(url, **kwargs):
        assert url == "wss://models.invalid/v1/ws?lang=en&use_speaker=false"
        assert kwargs["additional_headers"]["model"] == "asr-wss"
        assert kwargs["additional_headers"]["Authorization"] == "Bearer test-secret"
        assert kwargs["proxy"] is None
        assert kwargs["open_timeout"] <= 10
        assert kwargs["close_timeout"] <= 1
        assert kwargs["max_size"] <= 1024 * 1024
        return connection

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    with ModelClient(configured(asr_protocol="websocket", asr_language="en", timeout=10)) as client:
        assert client._websocket_transcribe(b"pcm") == {"text": "The door is open."}
    assert connection.sent == [b"pcm", b'{"end": true}']
    assert connection.closed


@pytest.mark.parametrize("message,code", [({"action": "started", "code": "401", "desc": "secret"}, "remote_error"),
    (TimeoutError("private"), "timeout"), ({"error": "private"}, "remote_error"),
    ({"data": [{"text": 3}]}, "invalid_response")])
def test_websocket_failures_are_safe_and_close_connection(monkeypatch, message, code):
    import websockets.sync.client

    connection = SpeechConnection([message])
    monkeypatch.setattr(websockets.sync.client, "connect", lambda *_args, **_kwargs: connection)
    with ModelClient(configured(asr_protocol="websocket", timeout=10)) as client:
        with pytest.raises(ProviderError) as error:
            client._websocket_transcribe(b"pcm")
    assert error.value.code == code
    assert "private" not in str(error.value)
    assert connection.closed


def test_websocket_requires_own_key_for_different_host():
    with ModelClient(configured(asr_base_url="wss://other.invalid", asr_protocol="websocket")) as client:
        assert "Authorization" not in client._asr_headers()


def test_pcm_conversion_uses_real_ffmpeg_and_enforces_duration(tmp_path):
    import wave

    audio = tmp_path / "speech.wav"
    with wave.open(str(audio), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x01\x02" * 32000)
    with ModelClient(configured()) as client:
        pcm = client._audio_to_pcm(audio)
        assert len(pcm) == 64000
    with ModelClient(configured(max_duration_seconds=1)) as client:
        with pytest.raises(ProviderError, match="duration_limit"):
            client._audio_to_pcm(audio)


def test_model_client_closes_transport():
    class TrackingTransport(httpx.MockTransport):
        closed = False

        def close(self):
            self.closed = True

    transport = TrackingTransport(lambda _: httpx.Response(200))
    with ModelClient(configured(), transport=transport):
        assert transport.closed is False
    assert transport.closed is True


def test_agent_thinking_true_is_forwarded_when_explicitly_enabled():
    def handler(request):
        assert json.loads(request.content)["enable_thinking"] is True
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with ModelClient(configured(agent_enable_thinking=True), transport=httpx.MockTransport(handler)) as client:
        assert client.chat([], agent=True) == "ok"


def test_trickling_response_cannot_extend_total_timeout():
    import time

    class SlowBody(httpx.SyncByteStream):
        def __iter__(self):
            for chunk in (b'{"choices":', b'[{"message":', b'{"content":"ok"}}]}'):
                time.sleep(0.02)
                yield chunk

    with ModelClient(configured(timeout=0.04), transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=SlowBody()))) as client:
        with pytest.raises(ProviderError, match="timeout"):
            client.chat([])


@pytest.mark.parametrize("service", ["vlm", "agent", "embedding"])
def test_health_records_latest_failed_inference_not_just_success(service):
    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model} for model in ("Qwen3.6-27B-FP8", "Qwen3-Embedding-0.6B")]})
        return httpx.Response(503, text="secret")

    with ModelClient(configured(), transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ProviderError):
            if service == "embedding":
                client.embed(["text"])
            else:
                client.chat([], agent=service == "agent")
        state = next(item for item in client.health() if item["service"] == service)
    assert state["catalog_status"] == "available"
    assert state["status"] == state["inference_status"] == "unavailable"
    assert state["http_status"] == 503


def test_health_websocket_probe_never_sends_audio(monkeypatch):
    import websockets.sync.client

    connection = SpeechConnection([{"action": "started", "code": "0"}])
    monkeypatch.setattr(websockets.sync.client, "connect", lambda *_args, **_kwargs: connection)
    with ModelClient(configured(asr_protocol="websocket"), transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"data": []}))) as client:
        state = next(item for item in client.health() if item["service"] == "asr")
    assert state["check"] == "websocket_handshake"
    assert state["handshake_status"] == "available"
    assert state["status"] == state["inference_status"] == "unchecked"
    assert connection.sent == []


def test_real_local_websocket_connection_and_pcm_conversion(tmp_path):
    from threading import Thread
    import wave
    from websockets.sync.server import serve

    source = tmp_path / "sample.wav"
    with wave.open(str(source), "wb") as file:
        file.setnchannels(1)
        file.setframerate(16000)
        file.setsampwidth(2)
        file.writeframes(b"\x01\x02" * 1600)
    received = []

    def handler(connection):
        received.append(dict(connection.request.headers))
        connection.send(json.dumps({"action": "started", "code": "0"}))
        received.append(connection.recv(timeout=5))
        received.append(connection.recv(timeout=5))
        connection.send([b'{"data":[{"text":"Local', b' speech"}]}'])
        connection.send('{"end":true}')

    with serve(handler, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.socket.getsockname()[1]
            settings = configured(asr_protocol="websocket", asr_base_url=f"ws://127.0.0.1:{port}", asr_api_key="local-key", timeout=5)
            with ModelClient(settings) as client:
                assert client.transcribe(source) == {"text": "Local speech"}
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert received[0]["authorization"] == "Bearer local-key"
    assert received[0]["model"] == "asr-wss"
    assert received[1] == b"\x01\x02" * 1600
    assert received[2] == b'{"end": true}'
