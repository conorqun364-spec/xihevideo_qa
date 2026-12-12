from __future__ import annotations

import json
import math
import mimetypes
import ssl
import tempfile
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import Lock, Timer
from typing import Any, Callable
from urllib.parse import urlencode

import httpx

from .settings import Settings
from .model_request_context import (carry_model_diagnostics, guard_model_request, model_call_diagnostics, network_slot,
                                    record_http_status, request_deadline, shared_network_limiter)


class ProviderError(RuntimeError):
    """Stable failure identity without provider bodies, URLs, or credentials."""

    def __init__(self, code: str, *, status_code: int | None = None, retryable: bool = False):
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(f"Model provider: {code}" + (f" (HTTP {status_code})" if status_code else ""))


def _diagnosed(service):
    def decorate(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            actual_service = 'agent' if service == 'vlm' and kwargs.get('agent') else service
            with model_call_diagnostics(actual_service) as diagnostic:
                result = method(self, *args, **kwargs)
                return carry_model_diagnostics(result, diagnostic) if isinstance(result, str) else result
        return call
    return decorate


class ModelClient:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None,
                 asr_transport: Callable[[str, dict[str, str], bytes], dict[str, Any]] | None = None):
        self.settings = settings
        self._asr_transport = asr_transport
        self._inference: dict[str, dict[str, Any]] = {}
        self._inference_lock = Lock()
        self._network_limiter = shared_network_limiter(settings.max_workers)
        self._client = httpx.Client(
            timeout=settings.timeout, verify=settings.tls_verify,
            transport=transport, follow_redirects=False,
            limits=httpx.Limits(max_connections=settings.max_workers, max_keepalive_connections=settings.max_workers),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ModelClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _service(self, name: str) -> tuple[str, str, str]:
        settings = self.settings
        base, key = settings.model_base_url.rstrip("/"), settings.model_api_key
        model = {"vlm": settings.vlm_model, "asr": settings.asr_model,
                 "agent": settings.agent_model or settings.vlm_model,
                 "embedding": settings.embedding_model}[name]
        override_base = getattr(settings, f"{name}_base_url", "").rstrip("/")
        override_key = getattr(settings, f"{name}_api_key", "")
        if override_base:
            key = override_key or (key if override_base == base else "")
            base = override_base
        elif override_key:
            key = override_key
        return base, key, model

    def _request(self, service: str, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
        deadline = request_deadline(min(kwargs.pop("timeout", self.settings.timeout), self.settings.timeout))
        guard_model_request(deadline)
        base, key, _ = self._service(service)
        if not base:
            raise ProviderError("not_configured")
        try:
            url = httpx.URL(base)
            if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
                raise ValueError
        except (ValueError, httpx.InvalidURL):
            raise ProviderError("invalid_configuration") from None
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        request_url = str(url.copy_with(path=endpoint)) if endpoint.startswith("/") else f"{base}/{endpoint}"
        try:
            with network_slot(self._network_limiter, deadline):
                timeout = guard_model_request(deadline)
                with self._client.stream(method, request_url, headers=headers, timeout=timeout, **kwargs) as response:
                    record_http_status(response.status_code)
                    guard_model_request(deadline)
                    if not 200 <= response.status_code < 300:
                        status = response.status_code
                        raise ProviderError("http_error", status_code=status, retryable=status in {408, 409, 429} or (status >= 500 and status != 501))
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        guard_model_request(deadline)
                        if len(body) + len(chunk) > 16 * 1024 * 1024:
                            raise ProviderError("response_too_large")
                        body.extend(chunk)
                    guard_model_request(deadline)
                    payload = json.loads(body)
                    if not isinstance(payload, dict):
                        raise ProviderError("invalid_response")
                    guard_model_request(deadline)
                    return payload
        except httpx.TimeoutException:
            guard_model_request(deadline)
            raise ProviderError("timeout", retryable=True) from None
        except httpx.TransportError:
            guard_model_request(deadline)
            raise ProviderError("transport_error", retryable=True) from None
        except (ValueError, UnicodeError):
            raise ProviderError("invalid_response") from None

    @_diagnosed('vlm')
    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
             json_mode: bool = False, agent: bool = False) -> str:
        service = "agent" if agent else "vlm"
        try:
            chosen_model = model if model is not None else self._service(service)[2]
            if not chosen_model:
                raise ProviderError("not_configured")
            body: dict[str, Any] = {"model": chosen_model, "messages": messages, "stream": False, "max_tokens": 2048}
            if agent:
                body["enable_thinking"] = self.settings.agent_enable_thinking
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            payload = self._request(service, "POST", "chat/completions", json=body)
            try:
                content = payload["choices"][0]["message"]["content"]
            except (KeyError, TypeError, IndexError):
                raise ProviderError("invalid_response") from None
            if not isinstance(content, str) or not content.strip():
                raise ProviderError("invalid_response")
        except ProviderError as error:
            self._record_inference(service, error)
            raise
        self._record_inference(service)
        return content

    @_diagnosed('embedding')
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._embed(texts)
        except ProviderError as error:
            self._record_inference("embedding", error)
            raise
        self._record_inference("embedding")
        return vectors

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self.settings.embedding_model
        if not model:
            raise ProviderError("not_configured")
        payload = self._request("embedding", "POST", "embeddings", json={
            "model": model, "input": texts, "encoding_format": "float",
        })
        try:
            data = payload["data"]
            if not isinstance(data, list) or len(data) != len(texts):
                raise ValueError
            indexed = [(item.get("index", index), item["embedding"]) for index, item in enumerate(data)]
            if any(type(index) is not int for index, _ in indexed):
                raise ValueError
            indexed.sort(key=lambda item: item[0])
            if [index for index, _ in indexed] != list(range(len(texts))):
                raise ValueError
            vectors = []
            for _, vector in indexed:
                if not isinstance(vector, list) or not vector or any(type(value) not in {float, int} or not math.isfinite(value) for value in vector):
                    raise ValueError
                if vectors and len(vector) != len(vectors[0]):
                    raise ValueError
                vectors.append([float(value) for value in vector])
            return vectors
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            raise ProviderError("invalid_response") from None

    @_diagnosed('asr')
    def transcribe(self, path: str | Path) -> dict[str, Any]:
        path = Path(path)
        try:
            if not self.settings.asr_model:
                raise ProviderError("not_configured")
            try:
                if not path.is_file():
                    raise ProviderError("audio_unreadable")
                if not 0 < path.stat().st_size <= min(self.settings.max_upload_bytes, 64 * 1024 * 1024):
                    raise ProviderError("invalid_audio_size")
                if self.settings.asr_protocol == "websocket":
                    pcm = self._audio_to_pcm(path)
                    if self._asr_transport is not None:
                        payload = self._asr_transport(self._asr_url(), self._asr_headers(), pcm)
                    else:
                        payload = self._websocket_transcribe(pcm)
                else:
                    fields = {"model": self.settings.asr_model, "response_format": "json"}
                    if self.settings.asr_language:
                        fields["language"] = self.settings.asr_language
                    with path.open("rb") as handle:
                        payload = self._request("asr", "POST", self.settings.asr_endpoint_path or "audio/transcriptions",
                            data=fields, files={"file": (path.name, handle, mimetypes.guess_type(path.name)[0] or "application/octet-stream")})
            except OSError:
                raise ProviderError("audio_unreadable") from None
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ProviderError("invalid_response")
        except ProviderError as error:
            self._record_inference("asr", error)
            raise
        self._record_inference("asr")
        return payload

    def _record_inference(self, service: str, error: ProviderError | None = None) -> None:
        state: dict[str, Any] = {"inference_status": "available" if error is None else "unavailable"}
        if error is not None:
            state["error_code"] = error.code
            if error.status_code is not None:
                state["http_status"] = error.status_code
        with self._inference_lock:
            self._inference[service] = state

    def _audio_to_pcm(self, path: Path) -> bytes:
        from .media import MediaError, MediaProcessor

        media = MediaProcessor(self.settings)
        deadline = time.monotonic() + self.settings.timeout
        try:
            source = media._input(path)
            metadata = media._probe_json(source, ["-show_streams", "-show_format"], deadline)
            audio_streams = [stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "audio"]
            if not audio_streams:
                raise ProviderError("no_audio")
            durations = [float(item["duration"]) for item in [metadata.get("format", {}), *audio_streams]
                         if item.get("duration") not in (None, "N/A")]
            if not durations or any(not math.isfinite(value) or value <= 0 for value in durations):
                raise ProviderError("invalid_audio_duration")
            if max(durations) > self.settings.max_duration_seconds:
                raise ProviderError("duration_limit")
            with tempfile.TemporaryDirectory(prefix="xihe-pcm-") as temporary:
                folder = Path(temporary)
                output = folder / "audio.pcm"
                command = media._ffmpeg(source) + ["-map", "0:a:0", "-vn", "-sn", "-dn", "-threads", "1",
                    "-ac", "1", "-ar", "16000", "-t", str(self.settings.max_duration_seconds),
                    "-f", "s16le", str(output)]
                media._run(command, deadline=deadline, output_directory=folder, output_limit=64 * 1024 * 1024)
                if not output.is_file() or not 0 < output.stat().st_size <= 64 * 1024 * 1024:
                    raise ProviderError("audio_size_limit")
                return output.read_bytes()
        except MediaError as error:
            raise ProviderError(error.code, retryable=error.code == "process_timeout") from None
        except (KeyError, TypeError, ValueError):
            raise ProviderError("invalid_audio_duration") from None

    def _asr_url(self) -> str:
        base = self.settings.asr_base_url or self.settings.model_base_url
        if not base:
            raise ProviderError("not_configured")
        try:
            url = httpx.URL(base)
            if url.scheme not in {"http", "https", "ws", "wss"} or not url.host or url.userinfo or url.query or url.fragment:
                raise ValueError
            scheme = "wss" if url.scheme in {"https", "wss"} else "ws"
            return str(url.copy_with(scheme=scheme, path=self.settings.asr_endpoint_path or "/v1/ws",
                query=urlencode({"lang": self.settings.asr_language or "mandarin", "use_speaker": "false"}).encode("ascii")))
        except (ValueError, httpx.InvalidURL):
            raise ProviderError("invalid_configuration") from None

    def _asr_headers(self) -> dict[str, str]:
        key = self.settings.asr_api_key
        if not key:
            model_url = httpx.URL(self.settings.model_base_url)
            asr_url = httpx.URL(self._asr_url())
            model_secure = model_url.scheme in {"https", "wss"}
            asr_secure = asr_url.scheme == "wss"
            if (model_url.host, model_url.port, model_secure) == (asr_url.host, asr_url.port, asr_secure):
                key = self.settings.model_api_key
        headers = {"model": self.settings.asr_protocol_model}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @contextmanager
    def _asr_connection(self, timeout: float):
        try:
            from websockets.sync.client import connect
            from websockets.exceptions import InvalidStatus, WebSocketException
        except ImportError:
            raise ProviderError("dependency_unavailable") from None
        url = self._asr_url()
        context = None
        if url.startswith("wss:"):
            context = ssl.create_default_context()
            if not self.settings.tls_verify:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
        deadline = time.monotonic() + timeout
        try:
            with connect(url, additional_headers=self._asr_headers(), ssl=context, open_timeout=timeout,
                         close_timeout=min(1.0, timeout), proxy=None, compression=None,
                         max_size=1024 * 1024, max_queue=16) as connection:
                timer = Timer(max(0, deadline - time.monotonic()), connection.close)
                timer.daemon = True
                timer.start()
                try:
                    yield connection, deadline
                finally:
                    timer.cancel()
        except TimeoutError:
            raise ProviderError("timeout", retryable=True) from None
        except InvalidStatus as error:
            status = error.response.status_code
            raise ProviderError("http_error", status_code=status,
                retryable=status in {408, 409, 429} or (status >= 500 and status != 501)) from None
        except (OSError, WebSocketException):
            code = "timeout" if time.monotonic() >= deadline else "transport_error"
            raise ProviderError(code, retryable=True) from None
        except (ValueError, UnicodeError):
            raise ProviderError("invalid_response") from None

    @staticmethod
    def _asr_message(connection: Any, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProviderError("timeout", retryable=True)
        raw = connection.recv(timeout=remaining)
        try:
            message = json.loads(raw)
        except (ValueError, UnicodeError, TypeError):
            raise ProviderError("invalid_response") from None
        if not isinstance(message, dict):
            raise ProviderError("invalid_response")
        if message.get("error") or message.get("code") not in (None, "0", 0):
            raise ProviderError("remote_error")
        return message

    def _asr_started(self, connection: Any, deadline: float) -> None:
        message = self._asr_message(connection, deadline)
        if message.get("action") != "started" or message.get("code") not in ("0", 0):
            raise ProviderError("invalid_response")

    def _websocket_transcribe(self, pcm: bytes) -> dict[str, Any]:
        if not pcm or len(pcm) > 64 * 1024 * 1024:
            raise ProviderError("invalid_audio_size")
        with self._asr_connection(self.settings.timeout) as (connection, deadline):
            self._asr_started(connection, deadline)
            connection.send(pcm)
            connection.send(b'{"end": true}')
            text_parts: list[str] = []
            total_characters = 0
            while True:
                message = self._asr_message(connection, deadline)
                data = message.get("data", [])
                if not isinstance(data, list):
                    raise ProviderError("invalid_response")
                for item in data:
                    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                        raise ProviderError("invalid_response")
                    total_characters += len(item["text"])
                    if total_characters > 1024 * 1024:
                        raise ProviderError("response_too_large")
                    text_parts.append(item["text"])
                if message.get("end") is True:
                    # This protocol supplies text only. Omitting segments allows
                    # ingestion to record coarse timing without invented offsets.
                    return {"text": "".join(text_parts)}

    def health(self) -> list[dict[str, Any]]:
        """Probe discovery and merge this client's last real inference result.

        An unchecked service has a reachable catalog or protocol handshake, but
        inference has not been tested. No speech or other user data is sent here.
        """
        results = []
        catalogs: dict[tuple[str, str], set[str] | ProviderError] = {}
        for service in ("vlm", "agent", "embedding", "asr"):
            base, key, model = self._service(service)
            state: dict[str, Any] = {"service": service, "status": "not_configured", "check": "model_catalog",
                                     "catalog_status": "not_configured", "inference_status": "unchecked"}
            if service == "asr" and self.settings.asr_protocol == "websocket" and base:
                state.update(check="websocket_handshake", catalog_status="unchecked")
                try:
                    with self._asr_connection(min(self.settings.timeout, 5)) as (connection, deadline):
                        self._asr_started(connection, deadline)
                    state.update(status="unchecked", handshake_status="available")
                except ProviderError as error:
                    state.update(status="unavailable", handshake_status="unavailable", error_code=error.code)
                    if error.status_code is not None:
                        state["http_status"] = error.status_code
                self._merge_inference(state, service)
                results.append(state)
                continue
            if base and model:
                identity = (base, key)
                if identity not in catalogs:
                    try:
                        payload = self._request(service, "GET", "models", timeout=min(self.settings.timeout, 5.0))
                        data = payload.get("data")
                        if not isinstance(data, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in data):
                            raise ProviderError("invalid_response")
                        catalogs[identity] = {item["id"] for item in data}
                    except ProviderError as error:
                        catalogs[identity] = error
                catalog = catalogs[identity]
                if isinstance(catalog, ProviderError):
                    state.update(status="unavailable", catalog_status="unavailable", error_code=catalog.code)
                    if catalog.status_code is not None:
                        state["http_status"] = catalog.status_code
                elif model not in catalog:
                    state.update(status="unavailable", catalog_status="unavailable", error_code="model_not_found")
                else:
                    state.update(status="unchecked", catalog_status="available")
            self._merge_inference(state, service)
            results.append(state)
        return results

    def _merge_inference(self, state: dict[str, Any], service: str) -> None:
        with self._inference_lock:
            inference = self._inference.get(service)
        if inference is not None:
            state.update(inference)
            if state["status"] == "unchecked" or inference["inference_status"] == "unavailable":
                state["status"] = inference["inference_status"]
