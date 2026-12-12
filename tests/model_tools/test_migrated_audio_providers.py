from __future__ import annotations

import importlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
import wave

import httpx
import pytest


@pytest.fixture
def providers():
    path = Path(__file__).resolve().parents[2] / "src/xihevideo_causal_qa/model_tools/providers/model_providers.py"
    assert path.is_file(), "remote/audio provider implementation has not been migrated"
    return importlib.import_module("xihevideo_causal_qa.model_tools.providers.model_providers")


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "clip.wav"
    samples = [0] * 4000 + [20000] * 4000 + [0] * 8000
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_remote_asr_multipart_contract_and_source_time_offsets(providers, audio, monkeypatch):
    real_client = httpx.Client
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"language": "zh", "segments": [{"start": 0.25, "end": 0.75, "text": "hello", "confidence": 0.9}]})

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(**kwargs, transport=httpx.MockTransport(handler)))
    provider = providers.RemoteModelProvider(api_key="x", base_url="https://models.invalid/v1", storage_root=audio.parent)
    result = provider.transcribe_audio({"audio_path": audio.name, "audio_id": "audio1", "start_ms": 12000, "end_ms": 13000, "language": "zh"})
    assert result["segments"][0]["start_ms"] == 12250
    assert result["segments"][0]["end_ms"] == 12750
    assert result["text"] == "hello"
    assert requests[0].url.path == "/v1/audio/transcriptions"
    assert b'name="file"' in requests[0].content
    assert b'verbose_json' in requests[0].content
    assert b'speech-to-text' in requests[0].content
    provider.close()


@pytest.mark.parametrize("response", [{}, {"error": "secret body"}])
def test_remote_asr_invalid_response_fails(providers, audio, response):
    provider = providers.RemoteModelProvider(api_key="x", storage_root=audio.parent, transport=lambda *_: response)
    with pytest.raises(RuntimeError):
        provider.transcribe_audio({"audio_path": str(audio)})


def test_local_signal_source_time_and_nonsemantic_fallback(providers, audio):
    result = providers.LocalAudioSignalProvider(storage_root=audio.parent).detect_sound_events({"audio_path": audio.name, "audio_id": "a1", "video_id": "v1", "start_ms": 12000, "end_ms": 13000})
    assert result["status"] == "fallback"
    assert result["fallback"] is True
    assert len(result["events"]) == 1
    event = result["events"][0]
    assert event["start_ms"] == 12250
    assert event["end_ms"] == 12500
    assert event["type"] == "audio_energy_event"
    assert event["video_id"] == "v1"
    assert event["audio_track_id"] == "a1"


def test_local_signal_missing_runtime_or_invalid_wav_never_claims_empty_success(providers, audio, monkeypatch):
    signal = providers.LocalAudioSignalProvider(storage_root=audio.parent)
    bad = audio.parent / "invalid.wav"
    bad.write_bytes(b"not wav")
    with pytest.raises(providers.ModelProviderUnavailable):
        signal.detect_sound_events({"audio_path": bad.name})
    monkeypatch.setattr(providers, "audioop", None)
    with pytest.raises(providers.ModelProviderUnavailable):
        signal.detect_sound_events({"audio_path": audio.name})


@pytest.mark.parametrize("provider_name", ["LocalAudioSignalProvider", "LocalVoskAsrProvider"])
def test_local_audio_path_is_confined(providers, audio, provider_name):
    root = audio.parent / "storage"
    root.mkdir()
    provider = getattr(providers, provider_name)(storage_root=root)
    method = provider.transcribe_audio if provider_name == "LocalVoskAsrProvider" else provider.detect_sound_events
    with pytest.raises((ValueError, providers.ModelProviderUnavailable), match="storage_root"):
        method({"audio_path": str(audio)})


def test_vosk_lazy_runtime_preserves_words_offset_cache_and_close(providers, audio, monkeypatch):
    model_root = audio.parent / "models"
    model = model_root / "test-model"
    (model / "conf").mkdir(parents=True)
    loaded = []

    class Recognizer:
        def __init__(self, model, rate):
            assert rate == 16000

        def SetWords(self, enabled):
            assert enabled

        def AcceptWaveform(self, data):
            return False

        def FinalResult(self):
            return json.dumps({"text": "hello", "result": [{"start": 0.25, "end": 0.75, "conf": 0.9}]})

    monkeypatch.setitem(sys.modules, "vosk", SimpleNamespace(Model=lambda path: loaded.append(path) or object(), KaldiRecognizer=Recognizer, SetLogLevel=lambda _: None))
    provider = providers.LocalVoskAsrProvider(storage_root=audio.parent, model_store_root=model_root, model_name="test-model")
    for _ in range(2):
        result = provider.transcribe_audio({"audio_path": audio.name, "start_ms": 12000})
        assert result["segments"][0]["start_ms"] == 12250
    assert loaded == [str(model)]
    provider.close()
    assert provider._loaded_model is None
    provider.close()


def test_vosk_model_path_is_explicit_and_confined_to_model_store(providers, audio, monkeypatch):
    outside = audio.parent / "outside-model"
    (outside / "conf").mkdir(parents=True)
    model_root = audio.parent / "models"
    monkeypatch.setenv("XIHEVIDEO_VOSK_MODEL_PATH", str(outside))
    provider = providers.LocalVoskAsrProvider(storage_root=audio.parent, model_store_root=model_root)
    with pytest.raises(providers.ModelProviderUnavailable):
        provider.transcribe_audio({"audio_path": audio.name})
    with pytest.raises((ValueError, providers.ModelProviderUnavailable), match="model_store_root"):
        provider.transcribe_audio({"audio_path": audio.name, "vosk_model_path": str(outside)})


def test_conversion_timeout_and_temp_cleanup(providers, audio, monkeypatch):
    other = audio.parent / "clip.mp3"
    other.write_bytes(b"audio")
    model_root = audio.parent / "models"
    (model_root / "test-model/conf").mkdir(parents=True)
    calls = []

    def fail(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], stderr="private audio body")

    monkeypatch.setattr(subprocess, "run", fail)
    provider = providers.LocalVoskAsrProvider(storage_root=audio.parent, model_store_root=model_root, model_name="test-model", timeout_seconds=3)
    with pytest.raises(providers.ModelProviderUnavailable) as exc:
        provider.transcribe_audio({"audio_path": other.name})
    assert calls[0][1]["timeout"] == 3
    assert not list((audio.parent / "tmp/asr").glob("*.wav"))
    assert "private" not in str(exc.value)


def test_keywords_and_production_signal_policy_are_preserved(providers, audio):
    composite = providers.CompositeAudioProvider(signal=providers.LocalAudioSignalProvider(storage_root=audio.parent), runtime_mode="production")
    assert composite.detect_keywords({"text": "smoke and fire", "keywords": ["fire", "rain", "smoke"]})["keywords"] == ["fire", "smoke"]
    with pytest.raises(providers.ModelProviderUnavailable):
        composite.detect_sound_events({"audio_path": audio.name})
    with pytest.raises(providers.ModelProviderUnavailable):
        composite.transcribe_audio({"audio_path": audio.name})


def test_vosk_successful_conversion_is_cleaned_after_recognition_failure(providers, audio, monkeypatch):
    other = audio.parent / "clip.mp3"
    other.write_bytes(b"audio")
    model_root = audio.parent / "models"
    (model_root / "test-model/conf").mkdir(parents=True)
    provider = providers.LocalVoskAsrProvider(storage_root=audio.parent, model_store_root=model_root, model_name="test-model")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)

    def fail(*args):
        raise providers.ModelProviderUnavailable("runtime unavailable")

    monkeypatch.setattr(provider, "_transcribe_wav", fail)
    with pytest.raises(providers.ModelProviderUnavailable):
        provider.transcribe_audio({"audio_path": other.name})
    assert not list((audio.parent / "tmp/asr").glob("*.wav"))
