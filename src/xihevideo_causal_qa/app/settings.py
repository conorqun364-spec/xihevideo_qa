from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Iterable, Mapping

from dotenv import dotenv_values


_ALIASES = {
    "model_base_url": ("XIHE_MODEL_API_BASE_URL", "XIHEVIDEO_MODEL_API_BASE_URL", "XIHERA_MODEL_API_BASE_URL", "OPENAI_BASE_URL"),
    "model_api_key": ("XIHEVIDEO_MODEL_API_KEY", "XIHERA_MODEL_API_KEY", "OPENAI_API_KEY"),
    "vlm_model": ("XIHEVIDEO_VLM_MODEL", "XIHERA_MULTIMODAL_MODEL", "OPENAI_MODEL"),
    "agent_base_url": ("XIHEVIDEO_AGENT_BASE_URL",),
    "agent_api_key": ("XIHEVIDEO_AGENT_API_KEY",),
    "agent_model": ("XIHEVIDEO_AGENT_MODEL",),
    "agent_enable_thinking": ("XIHEVIDEO_AGENT_ENABLE_THINKING",),
    "asr_base_url": ("XIHEVIDEO_ASR_BASE_URL", "XIHERA_ASR_API_BASE_URL"),
    "asr_api_key": ("XIHEVIDEO_ASR_API_KEY", "XIHERA_ASR_API_KEY"),
    "asr_endpoint_path": ("XIHEVIDEO_ASR_ENDPOINT_PATH",),
    "asr_protocol_model": ("XIHEVIDEO_ASR_PROTOCOL_MODEL",),
    "asr_language": ("XIHEVIDEO_ASR_LANGUAGE",),
    "embedding_model": ("XIHERA_TEXT_EMBEDDING_MODEL", "XIHEVIDEO_EMBEDDING_MODEL"),
    "embedding_base_url": ("XIHERA_EMBEDDING_API_BASE_URL",),
    "embedding_api_key": ("XIHERA_EMBEDDING_API_KEY",),
    "asr_model": ("XIHEVIDEO_ASR_MODEL", "XIHERA_ASR_MODEL"),
    "tls_verify": ("XIHEVIDEO_MODEL_TLS_VERIFY", "XIHERA_MODEL_TLS_VERIFY"),
    "timeout": ("XIHEVIDEO_MODEL_TIMEOUT_SECONDS", "XIHERA_MODEL_TIMEOUT_SECONDS"),
    "milvus_uri": ("XIHERA_MILVUS_URI", "MILVUS_URI"),
    "ffmpeg": ("FFMPEG_BINARY",),
    "ffprobe": ("FFPROBE_BINARY",),
    "model_store_dir": ("XIHEVIDEO_MODEL_STORE_ROOT",),
    "ocr_model": ("XIHEVIDEO_OCR_MODEL",),
    "ocr_base_url": ("XIHEVIDEO_OCR_BASE_URL",),
    "ocr_api_key": ("XIHEVIDEO_OCR_API_KEY",),
    "ocr_endpoint_path": ("XIHEVIDEO_OCR_ENDPOINT_PATH",),
    "vision_chat_model": ("XIHEVIDEO_SMALL_VISION_CHAT_MODEL",),
    "model_tool_endpoints": ("XIHEVIDEO_SMALL_VISION_MODEL_ENDPOINTS",),
    "action_device": ("XIHEVIDEO_SLOW_R50_AVA_DEVICE",),
}


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = 8765
    api_token: str = field(default="", repr=False)
    model_base_url: str = field(default="", repr=False)
    model_api_key: str = field(default="", repr=False)
    vlm_model: str = "Qwen3.6-27B-FP8"
    agent_base_url: str = field(default="", repr=False)
    agent_api_key: str = field(default="", repr=False)
    agent_model: str = ""
    agent_enable_thinking: bool = False
    asr_protocol: str = "openai"
    asr_base_url: str = field(default="", repr=False)
    asr_api_key: str = field(default="", repr=False)
    asr_endpoint_path: str = ""
    asr_protocol_model: str = "asr-wss"
    asr_language: str = ""
    embedding_model: str = "Qwen3-Embedding-0.6B"
    embedding_base_url: str = field(default="", repr=False)
    embedding_api_key: str = field(default="", repr=False)
    asr_model: str = "speech-to-text"
    tls_verify: bool = True
    timeout: float = 120.0
    vector_backend: str = "sqlite"
    vector_database_path: Path | None = field(default=None, repr=False)
    milvus_uri: str = field(default="http://127.0.0.1:19530", repr=False)
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    max_upload_bytes: int = 512 * 1024 * 1024
    max_duration_seconds: float = 1800.0
    max_workers: int = 2
    caption_concurrency: int = 2
    embedding_batch_size: int = 32
    query_optimization_enabled: bool = False
    query_verification_concurrency: int = 2
    query_verification_batch_size: int = 4
    query_model_timeout_seconds: float = 45.0
    query_timeout_seconds: float = 180.0
    frame_sampling_method: str = "fps_change"
    database_url: str | None = field(default=None, repr=False)
    object_store: str = "filesystem"
    s3_endpoint: str = field(default="", repr=False)
    s3_bucket: str = field(default="", repr=False)
    s3_access_key_id: str = field(default="", repr=False)
    s3_secret_access_key: str = field(default="", repr=False)
    s3_session_token: str = field(default="", repr=False)
    s3_region: str = "us-east-1"
    database_path: Path | None = field(default=None, repr=False)
    objects_dir: Path | None = field(default=None, repr=False)
    model_store_dir: Path = Path('modelstore')
    ocr_model: str = 'ch-pt-ocr-v4'
    ocr_base_url: str = field(default='', repr=False)
    ocr_api_key: str = field(default='', repr=False)
    ocr_endpoint_path: str = '/api/v1/ocr/images'
    vision_chat_model: str = ''
    model_tool_endpoints: str = '{}'
    action_device: str = 'auto'

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser())
        object.__setattr__(self, 'model_store_dir', Path(self.model_store_dir).expanduser())
        import json
        try:
            endpoints = json.loads(self.model_tool_endpoints)
            if not isinstance(endpoints, dict) or any(not isinstance(key,str) or not isinstance(value,list)
                    or any(not isinstance(path,str) or not path.startswith('/') or path.startswith('//')
                           or '?' in path or '#' in path for path in value) for key,value in endpoints.items()):
                raise ValueError
        except (ValueError,TypeError):
            raise ValueError('Invalid model tool endpoints') from None
        if (not self.ocr_endpoint_path.startswith('/') or self.ocr_endpoint_path.startswith('//')
                or any(char in self.ocr_endpoint_path for char in ('?', '#','\n','\r'))):
            raise ValueError('Invalid OCR endpoint path')
        if self.action_device not in {'auto','cpu','cuda'}:
            raise ValueError('Invalid action model device')
        for name in ("database_path", "objects_dir", "vector_database_path"):
            value = getattr(self, name)
            object.__setattr__(self, name, Path(value).expanduser() if value is not None and str(value).strip() else None)
        for name in ("port", "max_workers", "max_upload_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0 or (name == "port" and value > 65535):
                raise ValueError(f"Invalid XIHE_{name.upper()}")
        for name, maximum in (("caption_concurrency", 8), ("embedding_batch_size", 128),
                              ("query_verification_concurrency", 4), ("query_verification_batch_size", 4)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Invalid XIHE_{name.upper()}")
        for name in ("timeout", "max_duration_seconds", "query_model_timeout_seconds", "query_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid XIHE_{name.upper()}")
        for name in ("tls_verify", "agent_enable_thinking", "query_optimization_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"Invalid XIHE_{name.upper()}")
        if self.object_store not in {"filesystem", "s3"}:
            raise ValueError("Invalid object_store: expected filesystem or s3")
        if self.vector_backend not in {"sqlite", "milvus"}:
            raise ValueError("Invalid XIHE_VECTOR_BACKEND: expected sqlite or milvus")
        if self.frame_sampling_method not in {"fps_change", "curvestream"}:
            raise ValueError("Invalid frame sampling method")
        if self.asr_protocol not in {"openai", "websocket"}:
            raise ValueError("Invalid XIHE_ASR_PROTOCOL")
        if self.asr_endpoint_path and (not self.asr_endpoint_path.startswith("/")
                or self.asr_endpoint_path.startswith("//") or "?" in self.asr_endpoint_path
                or "#" in self.asr_endpoint_path or any(ord(char) < 32 for char in self.asr_endpoint_path)):
            raise ValueError("Invalid XIHE_ASR_ENDPOINT_PATH")
        if not self.asr_protocol_model.strip():
            raise ValueError("Invalid ASR protocol configuration")

    @property
    def vector_path(self) -> Path:
        return self.vector_database_path or self.data_dir / "vectors.sqlite3"

    @classmethod
    def from_env(cls, *, config_files: Iterable[str | Path] | str | Path | None = None,
                 environ: Mapping[str, str] | None = None) -> Settings:
        """Read only explicitly selected files; environment wins across all aliases.

        XIHE_CONFIG_FILES uses os.pathsep (semicolon on Windows). Later files
        replace earlier ones. XIHE_ names win over aliases within each layer.
        This never changes os.environ or interpolates secrets from it.
        """
        environment = os.environ if environ is None else environ
        if config_files is None:
            config_files = [value for value in environment.get("XIHE_CONFIG_FILES", "").split(os.pathsep) if value.strip()]
        elif isinstance(config_files, (str, Path)):
            config_files = [config_files]
        reference: dict[str, str] = {}
        for filename in config_files:
            path = Path(filename).expanduser()
            if not path.is_file():
                raise ValueError("Explicit config file is missing or unreadable")
            try:
                values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
            except (OSError, UnicodeError):
                raise ValueError("Explicit config file is missing or unreadable") from None
            reference.update({key: value for key, value in values.items() if value is not None})
        arguments = {}
        for item in fields(cls):
            names = (f"XIHE_{item.name.upper()}", *_ALIASES.get(item.name, ()))
            value = next((layer[name] for layer in (environment, reference) for name in names if name in layer), None)
            if value is None:
                continue
            try:
                if item.name in {"port", "max_workers", "max_upload_bytes",
                                 "caption_concurrency", "embedding_batch_size", "query_verification_concurrency",
                                 "query_verification_batch_size"}:
                    value = int(value)
                elif item.name in {"timeout", "max_duration_seconds", "query_model_timeout_seconds", "query_timeout_seconds"}:
                    value = float(value)
                elif item.name in {"tls_verify", "agent_enable_thinking", "query_optimization_enabled"}:
                    normalized = value.strip().lower()
                    if normalized not in {"true", "false", "yes", "no", "1", "0", "on", "off"}:
                        raise ValueError
                    value = normalized in {"true", "yes", "1", "on"}
            except ValueError:
                raise ValueError(f"Invalid XIHE_{item.name.upper()}") from None
            arguments[item.name] = value
        return cls(**arguments)
