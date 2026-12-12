from dataclasses import fields
import os
from pathlib import Path

import pytest

from xihevideo_causal_qa.app.settings import Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import os

    for name in os.environ:
        if name.startswith(("XIHE", "OPENAI_", "MILVUS_", "FFMPEG", "FFPROBE")):
            monkeypatch.delenv(name)


def test_defaults_do_not_load_dotenv_from_cwd(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("XIHE_MODEL_API_KEY=not-implicit\n")
    monkeypatch.chdir(tmp_path)
    settings = Settings.from_env()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8765
    assert settings.data_dir == Path("data")
    assert settings.model_api_key == ""
    assert settings.max_upload_bytes == 512 * 1024 * 1024
    assert settings.max_duration_seconds == 1800
    assert settings.max_workers == 2
    assert settings.tls_verify is True
    assert settings.asr_protocol == "openai"
    assert settings.database_url is None
    assert settings.object_store == "filesystem"
    assert settings.s3_region == "us-east-1"
    assert settings.frame_sampling_method == "fps_change"
    assert settings.vector_backend == "sqlite"
    assert settings.vector_database_path is None
    assert settings.vector_path == Path("data/vectors.sqlite3")


def test_vector_path_follows_data_directory_independently_of_metadata():
    settings = Settings(data_dir="media", database_path="metadata/app.sqlite3")
    assert settings.vector_path == Path("media/vectors.sqlite3")


def test_vector_path_override_is_typed_expanded_and_private():
    settings = Settings.from_env(environ={
        "XIHE_DATA_DIR": "media", "XIHE_VECTOR_DATABASE_PATH": "~/private-vectors/index.sqlite3",
    })
    expected = Path("~/private-vectors/index.sqlite3").expanduser()
    assert settings.vector_database_path == expected
    assert settings.vector_path == expected
    assert "private-vectors" not in repr(settings)
    assert Settings(vector_database_path="~/private-vectors/index.sqlite3").vector_path == expected


def test_vector_settings_follow_explicit_file_and_environment_precedence(tmp_path):
    config = tmp_path / "vectors.env"
    config.write_text("XIHE_VECTOR_BACKEND=milvus\nXIHE_VECTOR_DATABASE_PATH=file-vectors.sqlite3\n")
    configured = Settings.from_env(config_files=[config], environ={})
    assert configured.vector_backend == "milvus"
    assert configured.vector_path == Path("file-vectors.sqlite3")
    overridden = Settings.from_env(config_files=[config], environ={
        "XIHE_VECTOR_BACKEND": "sqlite", "XIHE_VECTOR_DATABASE_PATH": "env-vectors.sqlite3",
    })
    assert overridden.vector_backend == "sqlite"
    assert overridden.vector_path == Path("env-vectors.sqlite3")
    for blank in ("", "   "):
        cleared = Settings.from_env(config_files=[config], environ={"XIHE_VECTOR_DATABASE_PATH": blank})
        assert cleared.vector_database_path is None
        assert cleared.vector_path == Path("data/vectors.sqlite3")


@pytest.mark.parametrize("value", ["auto", "SQLite", "https://private.invalid/token"])
def test_vector_backend_rejects_unsupported_values_without_echoing_them(value):
    with pytest.raises(ValueError, match="XIHE_VECTOR_BACKEND") as error:
        Settings.from_env(environ={"XIHE_VECTOR_BACKEND": value})
    assert value not in str(error.value)


def test_legacy_milvus_uri_does_not_select_legacy_backend():
    settings = Settings.from_env(environ={"MILVUS_URI": "https://legacy.invalid"})
    assert settings.milvus_uri == "https://legacy.invalid"
    assert settings.vector_backend == "sqlite"


def test_curvestream_is_a_selectable_frame_sampling_method(monkeypatch):
    settings = Settings.from_env(environ={"XIHE_FRAME_SAMPLING_METHOD": "curvestream"})
    assert settings.frame_sampling_method == "curvestream"
    with pytest.raises(ValueError, match="frame sampling"):
        Settings(frame_sampling_method="unknown")


def test_explicit_files_and_environment_precedence(tmp_path, monkeypatch):
    first = tmp_path / "first.env"
    second = tmp_path / "second.env"
    first.write_text("XIHE_MODEL_API_KEY=file-secret\nXIHE_PORT=8999\n")
    second.write_text("XIHE_MODEL_API_KEY=later-secret\n")
    monkeypatch.setenv("XIHE_CONFIG_FILES", os.pathsep.join([str(first), str(second)]))
    monkeypatch.setenv("XIHEVIDEO_MODEL_API_KEY", "environment-secret")
    assert Settings.from_env().model_api_key == "environment-secret"
    monkeypatch.setenv("XIHE_MODEL_API_KEY", "app-secret")
    assert Settings.from_env().model_api_key == "app-secret"
    monkeypatch.delenv("XIHE_MODEL_API_KEY")
    monkeypatch.delenv("XIHEVIDEO_MODEL_API_KEY")
    assert Settings.from_env().model_api_key == "later-secret"
    assert Settings.from_env(config_files=[first]).model_api_key == "file-secret"
    assert Settings.from_env(config_files=[]).port == 8765


def test_reference_aliases_and_typed_options(tmp_path, monkeypatch):
    config = tmp_path / "models.env"
    config.write_text(
        "XIHEVIDEO_MODEL_API_BASE_URL=https://model.invalid/v1\n"
        "XIHEVIDEO_MODEL_API_KEY=model-secret\n"
        "XIHEVIDEO_VLM_MODEL=Qwen3.6-27B-FP8\n"
        "XIHERA_MULTIMODAL_MODEL=qwen3.7-plus\n"
        "XIHEVIDEO_AGENT_BASE_URL=https://agent.invalid/v1\n"
        "XIHEVIDEO_AGENT_API_KEY=agent-secret\n"
        "XIHEVIDEO_AGENT_MODEL=agent-model\n"
        "XIHERA_TEXT_EMBEDDING_MODEL=text-model\n"
        "XIHERA_ASR_MODEL=speech-to-text\n"
        "XIHERA_MODEL_TLS_VERIFY=false\n"
        "XIHEVIDEO_MODEL_TIMEOUT_SECONDS=12.5\n"
        "XIHE_FFMPEG=custom-ffmpeg\nXIHE_FFPROBE=custom-ffprobe\n"
        "XIHE_ASR_BASE_URL=wss://asr.invalid\nXIHE_ASR_ENDPOINT_PATH=/v1/ws\n"
        "XIHE_ASR_PROTOCOL_MODEL=asr-wss\nXIHE_ASR_LANGUAGE=en\n"
        "XIHE_ASR_PROTOCOL=websocket\nXIHE_ASR_API_KEY=asr-secret\n"
        "XIHE_MAX_UPLOAD_BYTES=1048576\nXIHE_MAX_DURATION_SECONDS=60\n"
        "XIHE_MAX_WORKERS=3\nXIHE_MILVUS_URI=http://localhost:19530\n"
        "XIHE_DATABASE_URL=postgresql://db.invalid/video\nXIHE_OBJECT_STORE=s3\n"
        "XIHE_S3_ENDPOINT=https://s3.invalid\nXIHE_S3_BUCKET=video\n"
        "XIHE_S3_ACCESS_KEY_ID=access\nXIHE_S3_SECRET_ACCESS_KEY=secret\n"
        "XIHE_S3_SESSION_TOKEN=session\nXIHE_S3_REGION=cn-test-1\n"
    )
    monkeypatch.setenv("XIHE_DATA_DIR", str(tmp_path / "data"))
    settings = Settings.from_env(config_files=[config])
    assert settings.model_base_url == "https://model.invalid/v1"
    assert settings.model_api_key == "model-secret"
    assert settings.vlm_model == "Qwen3.6-27B-FP8"
    assert settings.agent_model == "agent-model"
    assert settings.agent_api_key == "agent-secret"
    assert settings.agent_base_url == "https://agent.invalid/v1"
    assert settings.embedding_model == "text-model"
    assert settings.asr_model == "speech-to-text"
    assert settings.tls_verify is False
    assert settings.timeout == 12.5
    assert settings.ffmpeg == "custom-ffmpeg"
    assert settings.ffprobe == "custom-ffprobe"
    assert settings.asr_base_url == "wss://asr.invalid"
    assert settings.asr_endpoint_path == "/v1/ws"
    assert settings.asr_protocol_model == "asr-wss"
    assert settings.asr_language == "en"
    assert settings.asr_protocol == "websocket"
    assert settings.asr_api_key == "asr-secret"
    assert settings.max_workers == 3
    assert settings.max_upload_bytes == 1048576
    assert settings.max_duration_seconds == 60
    assert settings.data_dir == tmp_path / "data"
    assert settings.milvus_uri == "http://localhost:19530"
    assert settings.database_url == "postgresql://db.invalid/video"
    assert settings.object_store == "s3"
    assert settings.s3_endpoint == "https://s3.invalid"
    assert settings.s3_bucket == "video"
    assert settings.s3_access_key_id == "access"
    assert settings.s3_secret_access_key == "secret"
    assert settings.s3_session_token == "session"
    assert settings.s3_region == "cn-test-1"


def test_secrets_and_credential_urls_are_excluded_from_repr():
    settings = Settings(api_token="api-secret", model_api_key="model-secret",
                        agent_api_key="agent-secret",
                        model_base_url="https://user:password@model.invalid/v1",
                        milvus_uri="https://user:password@milvus.invalid")
    rendered = repr(settings)
    for secret in ("api-secret", "model-secret", "agent-secret", "password"):
        assert secret not in rendered
    assert all(not item.repr for item in fields(settings) if item.name.endswith(("api_key", "token")))
    assert "postgresql://" not in repr(Settings(database_url="postgresql://user:password@db.invalid/app"))
    assert "https://s3.invalid" not in repr(Settings(s3_endpoint="https://s3.invalid", s3_bucket="bucket"))


@pytest.mark.parametrize("value", ["postgres", "S3", "local"])
def test_object_store_is_limited_to_supported_backends(value):
    with pytest.raises(ValueError, match="object_store"):
        Settings(object_store=value)


@pytest.mark.parametrize("name,value", [("asr_protocol", "auto"), ("asr_endpoint_path", "//other.invalid/ws"),
    ("asr_endpoint_path", "/ws?token=secret"), ("asr_endpoint_path", "/ws\r\nInjected: true")])
def test_asr_protocol_configuration_rejects_unsafe_or_implicit_routes(name, value):
    with pytest.raises(ValueError):
        Settings(**{name: value})


def test_s3_credentials_are_not_required_for_filesystem_and_are_not_printed():
    settings = Settings(object_store="filesystem", s3_access_key_id="access", s3_secret_access_key="secret", s3_session_token="session")
    assert settings.object_store == "filesystem"
    assert all(secret not in repr(settings) for secret in ("access", "secret", "session"))


@pytest.mark.parametrize("name,value", [
    ("XIHE_PORT", "0"), ("XIHE_PORT", "65536"), ("XIHE_TIMEOUT", "nan"),
    ("XIHE_TIMEOUT", "0"), ("XIHE_TLS_VERIFY", "perhaps"),
    ("XIHE_MAX_WORKERS", "0"), ("XIHE_MAX_UPLOAD_BYTES", "-1"),
    ("XIHE_MAX_DURATION_SECONDS", "inf"),
])
def test_invalid_options_fail_without_echoing_values(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="config"):
        Settings.from_env(config_files=[tmp_path / "missing.env"])


def test_does_not_mutate_process_environment_or_expand_secrets(tmp_path, monkeypatch):
    import os

    config = tmp_path / "literal.env"
    config.write_text('XIHE_MODEL_API_KEY="literal-${PRIVATE_TOKEN}"\n')
    monkeypatch.setenv("PRIVATE_TOKEN", "private-value")
    assert Settings.from_env(config_files=[config]).model_api_key == "literal-${PRIVATE_TOKEN}"
    assert "XIHE_MODEL_API_KEY" not in os.environ


def test_explicit_environment_isolated_from_process_and_honors_path_separator(tmp_path, monkeypatch):
    import os

    first = tmp_path / "one.env"
    second = tmp_path / "two.env"
    first.write_text("XIHE_PORT=8777\n")
    second.write_text("XIHE_PORT=8888\n")
    monkeypatch.setenv("XIHE_PORT", "9999")
    assert Settings.from_env(environ={}).port == 8765
    settings = Settings.from_env(environ={"XIHE_CONFIG_FILES": os.pathsep.join([str(first), str(second)])})
    assert settings.port == 8888
    assert Settings.from_env(config_files=[first], environ={"XIHE_PORT": "8880"}).port == 8880


def test_agent_thinking_alias_and_application_override():
    assert Settings.from_env(environ={"XIHEVIDEO_AGENT_ENABLE_THINKING": "false"}).agent_enable_thinking is False
    assert Settings.from_env(environ={"XIHEVIDEO_AGENT_ENABLE_THINKING": "true"}).agent_enable_thinking is True
    assert Settings.from_env(environ={"XIHEVIDEO_AGENT_ENABLE_THINKING": "true", "XIHE_AGENT_ENABLE_THINKING": "0"}).agent_enable_thinking is False
    with pytest.raises(ValueError):
        Settings.from_env(environ={"XIHE_AGENT_ENABLE_THINKING": "unknown"})


def test_storage_path_defaults_remain_optional():
    settings = Settings.from_env(environ={"XIHE_DATA_DIR": "media"})
    assert settings.database_path is None
    assert settings.objects_dir is None
    assert settings.data_dir == Path("media")


def test_storage_paths_are_typed_expanded_and_independent():
    settings = Settings.from_env(environ={
        "XIHE_DATA_DIR": "media",
        "XIHE_DATABASE_PATH": "~/metadata/app.sqlite3",
        "XIHE_OBJECTS_DIR": "~/audit/objects",
    })
    assert settings.database_path == Path("~/metadata/app.sqlite3").expanduser()
    assert settings.objects_dir == Path("~/audit/objects").expanduser()
    assert settings.data_dir == Path("media")
    direct = Settings(database_path="~/metadata/app.sqlite3", objects_dir="~/audit/objects")
    assert direct.database_path == settings.database_path
    assert direct.objects_dir == settings.objects_dir


def test_optional_storage_paths_follow_file_and_environment_precedence(tmp_path):
    config = tmp_path / "storage.env"
    config.write_text("XIHE_DATABASE_PATH=file.sqlite3\nXIHE_OBJECTS_DIR=file-objects\n")
    settings = Settings.from_env(config_files=[config], environ={
        "XIHE_DATABASE_PATH": "env.sqlite3", "XIHE_OBJECTS_DIR": "env-objects",
    })
    assert settings.database_path == Path("env.sqlite3")
    assert settings.objects_dir == Path("env-objects")
    cleared = Settings.from_env(config_files=[config], environ={
        "XIHE_DATABASE_PATH": "", "XIHE_OBJECTS_DIR": "   ",
    })
    assert cleared.database_path is None
    assert cleared.objects_dir is None


def test_ingestion_batch_defaults_and_typed_environment(tmp_path):
    defaults = Settings.from_env(environ={})
    assert defaults.caption_concurrency == 2
    assert defaults.embedding_batch_size == 32
    config = tmp_path / "batches.env"
    config.write_text("XIHE_CAPTION_CONCURRENCY=3\nXIHE_EMBEDDING_BATCH_SIZE=16\n")
    settings = Settings.from_env(config_files=[config], environ={
        "XIHE_CAPTION_CONCURRENCY": "8", "XIHE_EMBEDDING_BATCH_SIZE": "128",
    })
    assert type(settings.caption_concurrency) is int and settings.caption_concurrency == 8
    assert type(settings.embedding_batch_size) is int and settings.embedding_batch_size == 128
    settings = Settings.from_env(config_files=[config], environ={})
    assert (settings.caption_concurrency, settings.embedding_batch_size) == (3, 16)
    assert Settings(caption_concurrency=1, embedding_batch_size=1).caption_concurrency == 1


@pytest.mark.parametrize("name,upper", [("caption_concurrency", 8), ("embedding_batch_size", 128)])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "2", None, "over"])
def test_ingestion_batch_settings_require_bounded_integers(name, upper, value):
    if value == "over":
        value = upper + 1
    with pytest.raises(ValueError, match=f"XIHE_{name.upper()}"):
        Settings(**{name: value})


@pytest.mark.parametrize("name", ["CAPTION_CONCURRENCY", "EMBEDDING_BATCH_SIZE"])
@pytest.mark.parametrize("value", ["0", "129", "1.5", "true", "private-invalid-value"])
def test_ingestion_batch_environment_rejects_invalid_values_without_echo(name, value):
    with pytest.raises(ValueError) as failure:
        Settings.from_env(environ={f"XIHE_{name}": value})
    assert str(failure.value) == f"Invalid XIHE_{name}"
