from __future__ import annotations

import base64
import io
import json
import math
import mimetypes
import os
import re
import subprocess
import tempfile
import time
import uuid
import wave
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlsplit

try:
    import audioop
except ModuleNotFoundError:  # Python 3.13+ removed audioop.
    audioop = None


DEFAULT_MODEL_BASE_URL = "https://ai.forensix.cn:18000/v1"


class ModelProviderUnavailable(RuntimeError):
    """Raised when a configured model provider cannot be called safely."""


class _ScopedPathError(ValueError):
    """An artifact resolves outside its explicitly configured root."""


def _sanitized_remote_errors(method):
    @wraps(method)
    def invoke(self, *args, **kwargs):
        try:
            result = method(self, *args, **kwargs)
            _validate_finite_values(result)
            return result
        except (_ScopedPathError, ModelProviderUnavailable):
            raise
        except Exception as exc:
            for value in (*args, *kwargs.values()):
                if isinstance(value, dict) and value.get("_cancellation_token") is not None:
                    value["_cancellation_token"].raise_if_cancelled()
            raise RuntimeError(f"remote {method.__name__} failed ({exc.__class__.__name__})") from None
    return invoke


class RemoteModelProvider:
    """OpenAI-compatible remote provider used by VLM and ASR tools.

    Configuration is supplied explicitly by the application. Optional model
    runtimes are imported only when invoked.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_MODEL_BASE_URL,
        timeout_seconds: float = 60.0,
        default_vlm_model: str = "Qwen3.6-27B-FP8",
        default_asr_model: str = "speech-to-text",
        default_ocr_model: str = "ch-pt-ocr-v4",
        default_ocr_chat_model: str = "qwen3.7-plus",
        default_small_vision_chat_model: str = "qwen3.7-plus",
        ocr_endpoint_path: str = "/api/v1/ocr/images",
        ocr_endpoint_paths: list[str] | None = None,
        small_vision_endpoint_paths: list[str] | None = None,
        small_vision_model_endpoint_paths: dict[str, list[str]] | None = None,
        allow_ocr_vlm_fallback: bool = False,
        storage_root: str | Path = "./storage",
        transport: Any | None = None,
        tls_verify: bool = True,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = _bounded_timeout(timeout_seconds)
        self.tls_verify = tls_verify
        self.default_vlm_model = default_vlm_model
        self.default_asr_model = default_asr_model
        self.default_ocr_model = default_ocr_model
        self.default_ocr_chat_model = default_ocr_chat_model
        self.default_small_vision_chat_model = default_small_vision_chat_model
        self.ocr_endpoint_path = _normalize_endpoint_path(ocr_endpoint_path)
        self.ocr_endpoint_paths = _dedupe_endpoint_paths(
            [self.ocr_endpoint_path, *(ocr_endpoint_paths or []), *_previous_ocr_endpoint_paths(self.ocr_endpoint_path)]
        )
        self.small_vision_endpoint_paths = _dedupe_optional_endpoint_paths(small_vision_endpoint_paths or [])
        self.small_vision_model_endpoint_paths = _small_vision_model_endpoint_paths(small_vision_model_endpoint_paths)
        self.allow_ocr_vlm_fallback = allow_ocr_vlm_fallback
        self.storage_root = Path(storage_root).resolve()
        self.transport = transport
        self._clients: set[Any] = set()
        self._client_lock = RLock()
        self._closed = False

    def __del__(self) -> None:
        self.close()

    @_sanitized_remote_errors
    def analyze_clip(self, clip: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or args.get("model") or self.default_vlm_model)
        media = dict(args.get("media") or {})
        keyframes = _limit_keyframes(list(media.get("keyframes") or []), self.storage_root)
        if not keyframes:
            raise ModelProviderUnavailable("no image frames available for VLM")
        prompt = {
            "task": "video_clip_event_understanding",
            "contract": (
                "Return strict JSON with event_detected, event_type, description, "
                "start_ms, end_ms, confidence, facts, inferences, uncertainty, "
                "evidence_timestamps, subjects, objects. If the user asks a count "
                "or state question, put the direct answer in description."
            ),
            "user_question": args.get("question", ""),
            "clip_ref": {
                "clip_id": clip.get("clip_id"),
                "video_id": clip.get("video_id"),
                "storage_key": clip.get("storage_key"),
                "candidate_start_ms": clip.get("candidate_start_ms"),
                "candidate_end_ms": clip.get("candidate_end_ms"),
                "vlm_input_start_ms": clip.get("start_ms"),
                "vlm_input_end_ms": clip.get("end_ms"),
            },
            "candidate_reason": args.get("candidate_reason", ""),
            "input_mode": args.get("input_mode", "hybrid"),
            "structured_context": args.get("structured_context", {}),
            "media_summary": {
                "keyframe_count": len(keyframes),
                "keyframes": [
                    {
                        "frame_id": item.get("frame_id"),
                        "timestamp_ms": item.get("timestamp_ms"),
                        "storage_key": item.get("storage_key"),
                    }
                    for item in keyframes
                ],
            },
        }
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(prompt, ensure_ascii=False, default=str)}
        ]
        for keyframe in keyframes:
            data_url = _image_data_url(keyframe.get("image_path") or keyframe.get("path") or "", self.storage_root)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        payload = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a VLM Agent runtime for security video evidence review. "
                        "Use only the provided media references and structured evidence. "
                        "If evidence is insufficient, return event_type='uncertain'."
                    ),
                },
                {"role": "user", "content": content},
            ],
        }
        raw = self._create_chat_completion(payload, cancellation_token=args.get("_cancellation_token"))
        content = str(((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "{}")
        decoded = _parse_json_object(content, strict=True)
        _require_payload_keys(decoded, {"event_type", "event_detected", "description"})
        normalized = _normalize_vlm_result(decoded, clip)
        normalized["raw_response"] = _summarize_remote_response(raw)
        normalized["provider_status"] = "remote_model"
        normalized["keyframe_count"] = len(keyframes)
        return normalized

    @_sanitized_remote_errors
    def transcribe_audio(self, args: dict[str, Any]) -> dict[str, Any]:
        audio_path = _resolve_audio_path(self.storage_root, args)
        if audio_path is None or not audio_path.is_file():
            raise ModelProviderUnavailable("audio artifact is not available for ASR")
        model = str(args.get("model_id") or self.default_asr_model)
        fields = {
            "model": model,
            "response_format": "verbose_json",
        }
        language = str(args.get("language") or "")
        if language:
            fields["language"] = language
        raw = self._create_audio_transcription(
            fields,
            audio_path,
            cancellation_token=args.get("_cancellation_token"),
        )
        segments = _normalize_asr_segments(raw, args)
        _require_payload_keys(raw, {"text", "segments"})
        return {
            "transcript_id": f"asr_{uuid.uuid4().hex[:12]}",
            "audio_id": args.get("audio_id") or args.get("audio_track_id"),
            "segments": segments,
            "text": str(raw.get("text") or " ".join(item["text"] for item in segments)).strip(),
            "status": "succeeded" if segments or raw.get("text") else "empty_transcript",
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    def detect_keywords(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text", ""))
        keywords = [str(item) for item in args.get("keywords", []) if str(item) and str(item) in text]
        return {"keywords": keywords, "status": "succeeded"}

    def detect_sound_events(self, args: dict[str, Any]) -> dict[str, Any]:
        raise ModelProviderUnavailable("remote sound event endpoint is not configured")

    @_sanitized_remote_errors
    def recognize_ocr(self, args: dict[str, Any]) -> dict[str, Any]:
        image_path = _scoped_path(self.storage_root, args.get("image_path") or args.get("storage_key") or "")
        if not image_path.is_file():
            raise ModelProviderUnavailable("image artifact is not available for OCR")
        model = str(args.get("model_id") or self.default_ocr_model)
        request_fields = {
            "model": model,
            "response_format": "json",
            "metadata": {
                "frame_id": args.get("frame_id"),
                "storage_key": args.get("storage_key"),
                "timestamp_ms": args.get("timestamp_ms"),
            },
        }
        failures: list[dict[str, str]] = []
        for endpoint_path in self.ocr_endpoint_paths:
            try:
                raw = self._create_ocr_prediction(
                    request_fields,
                    image_path,
                    endpoint_path=endpoint_path,
                    cancellation_token=args.get("_cancellation_token"),
                )
                decoded = _normalize_ocr_response(raw)
                return {
                    "ocr_result_id": f"ocr_{uuid.uuid4().hex[:12]}",
                    "text_blocks": decoded["text_blocks"],
                    "full_text": decoded["full_text"],
                    "status": "succeeded",
                    "provider_status": "remote_ocr_model",
                    "model_id": model,
                    "model_version": str(args.get("model_version") or "remote-api-v1"),
                    "endpoint_path": endpoint_path,
                    "raw_response": _summarize_remote_response(raw),
                }
            except Exception as exc:
                failures.append({"endpoint_path": endpoint_path, "error": _safe_error_message(exc)})
        if self.allow_ocr_vlm_fallback:
            raw = self._create_vlm_ocr_fallback(model, image_path, args, failures)
            decoded = _normalize_ocr_response(raw)
            return {
                "ocr_result_id": f"ocr_{uuid.uuid4().hex[:12]}",
                "text_blocks": decoded["text_blocks"],
                "full_text": decoded["full_text"],
                "status": "succeeded",
                "provider_status": "remote_vlm_ocr_fallback",
                "model_id": model,
                "model_version": str(args.get("model_version") or "remote-api-v1"),
                "fallback_model_id": self.default_vlm_model,
                "endpoint_path": "/chat/completions",
                "raw_response": _summarize_remote_response(raw),
                "warnings": [
                    "dedicated OCR endpoint failed; used configured VLM OCR fallback",
                    *[f"{item['endpoint_path']}: {item['error']}" for item in failures],
                ],
            }
        detail = "; ".join(f"{item['endpoint_path']}: {item['error']}" for item in failures)
        raise RuntimeError(f"remote OCR request failed: {detail or 'no OCR endpoint configured'}")

    @_sanitized_remote_errors
    def detect_objects(self, frame_set: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "yolo-v8-base-object")
        image_inputs = _frame_set_image_paths(frame_set, self.storage_root, sample=False)
        if not image_inputs:
            raise ModelProviderUnavailable("no image frames available for object detection")
        max_frames = _detect_objects_max_frames(args)
        if max_frames and len(image_inputs) > max_frames:
            image_inputs = _sample_image_items_evenly(image_inputs, max_frames)
        batch_size = _small_vision_image_limit()
        objects: list[dict[str, Any]] = []
        batch_summaries: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for batch_index, batch in enumerate(_chunks(image_inputs, batch_size), start=1):
            frame_metadata = _frame_metadata_from_image_inputs(batch)
            try:
                raw = self._create_small_vision_prediction(
                    model=model,
                    task="detect_objects",
                    instruction=(
                        "Detect visible objects in these video frames. Return strict JSON with objects: "
                        "[{frame_id,timestamp_ms,class_name,bbox,confidence}]. Include people, vehicles, "
                        "fire/flame, smoke and common security-relevant objects when visible. Use the provided "
                        "frame_id and timestamp_ms for each image exactly. Do not infer unseen objects."
                    ),
                    image_paths=batch,
                    args={**args, "frame_metadata": frame_metadata},
                )
                payload = _small_vision_payload(raw)
                _require_payload_keys(payload, {"objects", "detections", "boxes"})
                batch_objects = _normalize_detection_items(
                    payload.get("objects") or payload.get("detections") or payload.get("boxes") or [],
                    {**args, "frame_metadata": frame_metadata},
                )
                objects.extend(batch_objects)
                batch_summaries.append(
                    {
                        "batch_index": batch_index,
                        "frames": frame_metadata,
                        "detections_count": len(batch_objects),
                        "raw_response": _summarize_remote_response(raw),
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "batch_index": batch_index,
                        "frames": frame_metadata,
                        "error_type": exc.__class__.__name__,
                        "error": _safe_error_message(exc),
                    }
                )
        if not batch_summaries and failures:
            detail = "; ".join(f"batch {item['batch_index']}: {item['error']}" for item in failures[:3])
            raise RuntimeError(f"remote object detection failed for all batches: {detail}")
        objects = _dedupe_and_reindex_detection_objects(objects)
        provider_status = "remote_model_partial" if failures else "remote_model"
        return {
            "detection_id": f"detection_{uuid.uuid4().hex[:12]}",
            "objects": objects,
            "detections_count": len(objects),
            "tracks": [],
            "frames_scanned": len(image_inputs),
            "batches": len(batch_summaries),
            "batch_size": batch_size,
            "failed_batches": failures,
            "class_timeline": _class_timeline_from_objects(objects),
            "provider_status": provider_status,
            "raw_response": {"batches": batch_summaries},
            "warnings": [f"{len(failures)} object-detection batches failed; result is partial"] if failures else [],
            "confidence": _mean_confidence(objects),
        }

    @_sanitized_remote_errors
    def track_objects(self, detection: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "bytetrack_v1")
        detection_summary = {
            "detection_id": detection.get("detection_id"),
            "frame_set_id": detection.get("frame_set_id"),
            "video_id": detection.get("video_id"),
            "objects": detection.get("objects", [])[:200],
        }
        raw = self._create_small_text_prediction(
            model=model,
            task="track_objects",
            instruction=(
                "Assign stable track ids to the detected objects across frames. Return strict JSON with "
                "tracks: [{track_id,class_name,start_ms,end_ms,path,confidence}]. Use only the provided "
                "detection objects and timestamps; do not invent unseen objects."
            ),
            input_data={"detection": detection_summary},
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"tracks", "objects"})
        tracks = _normalize_track_items(payload.get("tracks") or payload.get("objects") or [], args)
        return {
            "track_result_id": f"track_{uuid.uuid4().hex[:12]}",
            "tracks": tracks,
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
            "confidence": _mean_confidence(tracks),
        }

    @_sanitized_remote_errors
    def extract_vehicle_features(self, args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "Reid-Vehicle")
        raw = self._create_small_vision_prediction(
            model=model,
            task="extract_vehicle_features",
            instruction=(
                "Extract a vehicle ReID appearance embedding from the provided vehicle image/frame. "
                "Return strict JSON with embedding as an array of numbers, embedding_dim, and confidence. "
                "If no vehicle is visible, return an empty embedding and confidence 0."
            ),
            image_paths=_image_paths_from_args(args, self.storage_root),
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"embedding", "features", "vector"})
        embedding = payload.get("embedding") or payload.get("features") or payload.get("vector") or []
        if not isinstance(embedding, list):
            embedding = []
        numeric_embedding = [float(value) for value in embedding if isinstance(value, (int, float))]
        return {
            "vehicle_feature_id": f"vehicle_feature_{uuid.uuid4().hex[:12]}",
            "embedding": numeric_embedding,
            "embedding_dim": int(payload.get("embedding_dim") or len(numeric_embedding)),
            "confidence": float(payload.get("confidence", 0.0) or 0.0),
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    @_sanitized_remote_errors
    def recognize_plate(self, args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "plate-ocr")
        raw = self._create_small_vision_prediction(
            model=model,
            task="recognize_plate",
            instruction=(
                "Recognize visible vehicle license plate text from the image. Return strict JSON with "
                "plates: [{text,bbox,confidence}] and plate_text. Only output text visible on plates."
            ),
            image_paths=_image_paths_from_args(args, self.storage_root),
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"plates", "text_blocks", "blocks", "detections", "plate_text", "plate", "text"})
        plates = _normalize_plate_items(payload)
        plate_text = str(payload.get("plate_text") or payload.get("text") or (plates[0]["text"] if plates else "")).strip()
        return {
            "plate_result_id": f"plate_{uuid.uuid4().hex[:12]}",
            "plates": plates,
            "plate_text": plate_text,
            "confidence": _mean_confidence(plates),
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    @_sanitized_remote_errors
    def classify_sensitive_content(self, args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "nsfw-classification")
        raw = self._create_small_vision_prediction(
            model=model,
            task="classify_sensitive_content",
            instruction=(
                "Classify the image as normal, sexual/NSFW, bloody, violent, or other sensitive content. "
                "Return strict JSON with label, is_sensitive, confidence, and categories: [{label,confidence}]."
            ),
            image_paths=_image_paths_from_args(args, self.storage_root),
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"label", "category", "categories", "labels", "scores"})
        categories = _normalize_category_items(payload.get("categories") or payload.get("labels") or payload.get("scores") or [])
        label = str(payload.get("label") or payload.get("category") or (categories[0]["label"] if categories else "unknown"))
        return {
            "sensitive_result_id": f"sensitive_{uuid.uuid4().hex[:12]}",
            "label": label,
            "is_sensitive": bool(payload.get("is_sensitive", label.lower() not in {"normal", "safe", "unknown"})),
            "categories": categories,
            "confidence": float(payload.get("confidence", payload.get("score", _mean_confidence(categories))) or 0.0),
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    @_sanitized_remote_errors
    def detect_faces(self, args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "face-detection")
        raw = self._create_small_vision_prediction(
            model=model,
            task="detect_faces",
            instruction=(
                "Detect faces in the image. Return strict JSON with faces: "
                "[{bbox,confidence,gender,age,frame_id,timestamp_ms}]. Include gender and age only if supported."
            ),
            image_paths=_image_paths_from_args(args, self.storage_root),
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"faces", "detections"})
        faces = _normalize_face_items(payload.get("faces") or payload.get("detections") or [], args)
        return {
            "face_detection_id": f"face_{uuid.uuid4().hex[:12]}",
            "faces": faces,
            "faces_count": len(faces),
            "confidence": _mean_confidence(faces),
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    @_sanitized_remote_errors
    def detect_traffic_accident(self, args: dict[str, Any]) -> dict[str, Any]:
        model = str(args.get("model_id") or "yolo-v8-traffic-accident")
        raw = self._create_small_vision_prediction(
            model=model,
            task="detect_traffic_accident",
            instruction=(
                "Detect traffic accident evidence in the provided frame(s). Return strict JSON with accidents: "
                "[{event_type,start_ms,end_ms,bbox,confidence,description}]. Look for crashes, collisions, "
                "overturned vehicles and accident scenes. Do not infer accidents without visible evidence."
            ),
            image_paths=_image_paths_from_args(args, self.storage_root),
            args=args,
        )
        payload = _small_vision_payload(raw)
        _require_payload_keys(payload, {"accidents", "events", "detections"})
        accidents = _normalize_accident_items(
            payload.get("accidents") or payload.get("events") or payload.get("detections") or [],
            args,
        )
        return {
            "traffic_accident_result_id": f"traffic_accident_{uuid.uuid4().hex[:12]}",
            "accidents": accidents,
            "accidents_count": len(accidents),
            "confidence": _mean_confidence(accidents),
            "provider_status": "remote_model",
            "raw_response": _summarize_remote_response(raw),
        }

    def _create_small_vision_prediction(
        self,
        *,
        model: str,
        task: str,
        instruction: str,
        image_paths: list[Any],
        args: dict[str, Any],
    ) -> dict[str, Any]:
        endpoint_paths = self._small_vision_endpoint_paths_for_model(model)
        if endpoint_paths:
            failures: list[dict[str, str]] = []
            for endpoint_path in endpoint_paths:
                try:
                    direct = self._create_small_vision_direct_prediction(
                        endpoint_path=endpoint_path,
                        model=model,
                        task=task,
                        image_paths=image_paths,
                        args=args,
                    )
                    # Some gateways return HTTP 200 for a per-image model
                    # failure. Parse the envelope here so the configured chat
                    # fallback gets a chance instead of publishing a fake
                    # empty detection.
                    _small_vision_payload(direct)
                    return direct
                except Exception as exc:
                    failures.append({"endpoint_path": endpoint_path, "error": _safe_error_message(exc)})
            args = {**args, "small_vision_endpoint_failures": failures}
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"{instruction}\n"
                    "Return only a valid JSON object. Do not include markdown. "
                    f"Task: {task}. Requested small model: {model}."
                ),
            }
        ]
        encoded_count = 0
        encoded_metadata: list[dict[str, Any]] = []
        for image_item in image_paths[:_small_vision_request_image_limit(args)]:
            image_path, frame_meta = _image_item_path_and_metadata(image_item)
            data_url = _image_data_url(image_path, self.storage_root)
            if data_url:
                frame_id = str(frame_meta.get("frame_id") or args.get("frame_id") or f"image_{encoded_count}")
                timestamp_ms = int((frame_meta.get("timestamp_ms") if frame_meta.get("timestamp_ms") is not None else args.get("timestamp_ms", 0)) or 0)
                content.append(
                    {
                        "type": "text",
                        "text": f"Image {encoded_count}: frame_id={frame_id}; timestamp_ms={timestamp_ms}.",
                    }
                )
                encoded_count += 1
                encoded_metadata.append(
                    {
                        "image_index": encoded_count - 1,
                        "frame_id": frame_id,
                        "timestamp_ms": timestamp_ms,
                    }
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        if encoded_count <= 0:
            raise FileNotFoundError("no image frames available for small vision model")
        payload = {
            "model": self.default_small_vision_chat_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "stream": False,
            "response_format": {"type": "json_object"},
            "metadata": {
                "tool_model": model,
                "model_id": model,
                "small_model": model,
                **_small_vision_task_model_metadata(task, model),
                "task": task,
                "frame_id": args.get("frame_id"),
                "frame_set_id": args.get("frame_set_id"),
                "timestamp_ms": args.get("timestamp_ms"),
                "image_count": encoded_count,
                "frames": encoded_metadata,
            },
        }
        return self._create_chat_completion(payload, cancellation_token=args.get("_cancellation_token"))

    def _small_vision_endpoint_paths_for_model(self, model: str) -> list[str]:
        model_key = _normalize_model_key(model)
        return _dedupe_optional_endpoint_paths(
            [
                *self.small_vision_model_endpoint_paths.get(model_key, []),
                *self.small_vision_endpoint_paths,
            ]
        )

    def _create_small_vision_direct_prediction(
        self,
        *,
        endpoint_path: str,
        model: str,
        task: str,
        image_paths: list[Any],
        args: dict[str, Any],
    ) -> dict[str, Any]:
        path = _normalize_endpoint_path(endpoint_path)
        files_payload: list[dict[str, Any]] = []
        file_paths: list[Path] = []
        frame_metadata: list[dict[str, Any]] = []
        for index, image_item in enumerate(image_paths[:_small_vision_request_image_limit(args)]):
            image_path_value, frame_meta = _image_item_path_and_metadata(image_item)
            image_path = _scoped_path(self.storage_root, image_path_value)
            if not image_path.exists() or not image_path.is_file():
                continue
            frame_id = str(frame_meta.get("frame_id") or args.get("frame_id") or f"image_{len(file_paths)}")
            timestamp_ms = int((frame_meta.get("timestamp_ms") if frame_meta.get("timestamp_ms") is not None else args.get("timestamp_ms", 0)) or 0)
            file_paths.append(image_path)
            frame_metadata.append({"image_index": len(file_paths) - 1, "frame_id": frame_id, "timestamp_ms": timestamp_ms})
            files_payload.append(
                {
                    "name": image_path.name,
                    "path": str(image_path),
                    "frame_id": frame_id,
                    "timestamp_ms": timestamp_ms,
                }
            )
        if not file_paths:
            raise FileNotFoundError("no image frames available for small vision endpoint")
        metadata = {
            "tool_model": model,
            "model_id": model,
            "small_model": model,
            **_small_vision_task_model_metadata(task, model),
            "task": task,
            "frame_id": args.get("frame_id"),
            "frame_set_id": args.get("frame_set_id"),
            "timestamp_ms": args.get("timestamp_ms"),
            "image_count": len(file_paths),
            "frames": frame_metadata,
        }
        fields = {
            "model": model,
            "task": task,
            "metadata": json.dumps(metadata, ensure_ascii=False, default=str),
        }
        headers = {"model": model, "Authorization": "Bearer [redacted]"}
        cancellation_token = args.get("_cancellation_token")
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if self.transport is not None:
            response = self._transport_request(
                path,
                {
                    **fields,
                    "metadata": metadata,
                    "headers": headers,
                    "files": files_payload,
                },
                cancellation_token=cancellation_token,
            )
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return response

        handles = []
        try:
            files = []
            for file_path in file_paths:
                handle = file_path.open("rb")
                handles.append(handle)
                mime_type = mimetypes.guess_type(file_path.name)[0] or "image/jpeg"
                files.append(("files", (file_path.name, handle, mime_type)))
            response = self._httpx_post(
                _direct_endpoint_url(self.base_url, path),
                cancellation_token=cancellation_token,
                data=fields,
                files=files,
                headers={"model": model, "Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return _validate_remote_response(response.json())
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise RuntimeError("remote small vision endpoint request failed") from None
        finally:
            for handle in handles:
                try:
                    handle.close()
                except OSError:
                    pass

    def _create_small_text_prediction(
        self,
        *,
        model: str,
        task: str,
        instruction: str,
        input_data: dict[str, Any],
        args: dict[str, Any],
    ) -> dict[str, Any]:
        payload = {
            "model": self.default_small_vision_chat_model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{instruction}\nReturn only a valid JSON object. Do not include markdown.\n"
                        f"Task: {task}. Requested small model: {model}.\n"
                        f"Input JSON:\n{json.dumps(input_data, ensure_ascii=False, default=str)}"
                    ),
                }
            ],
            "temperature": 0,
            "stream": False,
            "response_format": {"type": "json_object"},
            "metadata": {
                "tool_model": model,
                "model_id": model,
                "task": task,
                "frame_set_id": args.get("frame_set_id"),
                "detection_id": args.get("detection_id"),
                "timestamp_ms": args.get("timestamp_ms"),
            },
        }
        return self._create_chat_completion(payload, cancellation_token=args.get("_cancellation_token"))

    def _create_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        cancellation_token: Any | None = None,
    ) -> dict[str, Any]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if self.transport is not None:
            response = self._transport_request("/chat/completions", payload, cancellation_token=cancellation_token)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return response
        try:
            response = self._httpx_post(
                f"{self.base_url}/chat/completions",
                cancellation_token=cancellation_token,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            return _validate_remote_response(response.json())
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            if isinstance(exc, ModelProviderUnavailable):
                raise
            raise RuntimeError("remote model chat completion failed") from None

    def _create_audio_transcription(
        self,
        fields: dict[str, str],
        file_path: Path,
        *,
        cancellation_token: Any | None = None,
    ) -> dict[str, Any]:
        file_path = _scoped_path(self.storage_root, file_path)
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if self.transport is not None:
            response = self._transport_request(
                "/audio/transcriptions",
                {
                    **fields,
                    "file": {
                        "name": file_path.name,
                        "path": str(file_path),
                    },
                },
                cancellation_token=cancellation_token,
            )
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return response
        try:
            with file_path.open("rb") as audio_file:
                response = self._httpx_post(
                    f"{self.base_url}/audio/transcriptions",
                    cancellation_token=cancellation_token,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=fields,
                    files={"file": (file_path.name, audio_file, mimetypes.guess_type(file_path.name)[0] or "application/octet-stream")},
                )
                return _validate_remote_response(response.json())
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            if isinstance(exc, ModelProviderUnavailable):
                raise
            raise RuntimeError("remote audio transcription failed") from None

    def _create_ocr_prediction(
        self,
        fields: dict[str, Any],
        image_path: Path,
        *,
        endpoint_path: str | None = None,
        cancellation_token: Any | None = None,
    ) -> dict[str, Any]:
        image_path = _scoped_path(self.storage_root, image_path)
        path = endpoint_path or self.ocr_endpoint_path
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if self.transport is not None:
            if path == "/chat/completions":
                response = self._transport_request(path, self._ocr_chat_payload(fields, image_path), cancellation_token=cancellation_token)
            else:
                response = self._transport_request(
                path,
                {
                    **fields,
                    "headers": {"model": str(fields.get("model") or self.default_ocr_model), "Authorization": "Bearer [redacted]"},
                    "file": {
                        "name": image_path.name,
                        "path": str(image_path),
                    },
                    "files": [
                        {
                            "name": image_path.name,
                            "path": str(image_path),
                            "field": "files",
                        }
                    ],
                },
                cancellation_token=cancellation_token,
                )
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return response
        if path == "/chat/completions":
            return self._create_chat_completion(
                self._ocr_chat_payload(fields, image_path),
                cancellation_token=cancellation_token,
            )
        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        model = str(fields.get("model") or self.default_ocr_model)
        data = {
            key: json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else str(value)
            for key, value in fields.items()
            if key != "model" and value is not None
        }
        try:
            with image_path.open("rb") as image_file:
                response = self._httpx_post(
                    _direct_endpoint_url(self.base_url, path),
                    cancellation_token=cancellation_token,
                    headers={"model": model, "Authorization": f"Bearer {self.api_key}"},
                    data=data,
                    files={"files": (image_path.name, image_file, mime_type)},
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise RuntimeError("remote OCR request failed") from None
        return _validate_remote_response(response.json())

    def _ocr_chat_payload(self, fields: dict[str, Any], image_path: Path) -> dict[str, Any]:
        data_url = _image_data_url(image_path, self.storage_root)
        if not data_url:
            raise RuntimeError("OCR image could not be encoded")
        ocr_model = str(fields.get("model") or self.default_ocr_model)
        metadata = dict(fields.get("metadata") or {})
        metadata["ocr_model"] = ocr_model
        return {
            "model": self.default_ocr_chat_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "请提取这张图片中的可见文字，只输出文字；如果没有文字，输出空字符串。",
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0,
            "stream": False,
            "metadata": metadata,
        }

    def _create_vlm_ocr_fallback(
        self,
        requested_ocr_model: str,
        image_path: Path,
        args: dict[str, Any],
        failures: list[dict[str, str]],
    ) -> dict[str, Any]:
        data_url = _image_data_url(image_path, self.storage_root)
        if not data_url:
            detail = "; ".join(f"{item['endpoint_path']}: {item['error']}" for item in failures)
            raise RuntimeError(f"remote OCR request failed and fallback image could not be encoded: {detail}")
        payload = {
            "model": self.default_vlm_model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You extract visible text from video frames for evidence review. "
                        "Return only text visible in the image. Do not infer missing text."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "请识别这张图片中的全部可见文字。只输出图片中真实可见的文字；"
                                "如果没有可见文字，输出空字符串。"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            "metadata": {
                "requested_ocr_model": requested_ocr_model,
                "frame_id": args.get("frame_id"),
                "timestamp_ms": args.get("timestamp_ms"),
                "ocr_endpoint_failures": failures,
            },
        }
        return self._create_chat_completion(payload, cancellation_token=args.get("_cancellation_token"))

    def close(self) -> None:
        if not hasattr(self, '_client_lock'):
            return
        with self._client_lock:
            self._closed = True
            clients = tuple(self._clients)
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

    def _ensure_open(self) -> None:
        if self._closed:
            raise ModelProviderUnavailable("remote model provider is closed")

    def _transport_request(self, path: str, payload: dict[str, Any], *, cancellation_token: Any | None = None) -> dict[str, Any]:
        self._ensure_open()
        try:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            response = self.transport(path, payload)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return _validate_remote_response(response)
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise RuntimeError(f"remote model transport failed ({exc.__class__.__name__})") from None

    def _httpx_post(self, url: str, *, cancellation_token: Any | None = None, **kwargs: Any):
        import httpx

        self._ensure_open()
        timeout = _bounded_timeout(kwargs.pop("timeout", self.timeout_seconds))
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
            timeout = min(timeout, getattr(cancellation_token, 'remaining_seconds', timeout))
        # Each invocation owns its client so cancellation cannot close another request.
        with self._client_lock:
            self._ensure_open()
            client = httpx.Client(timeout=timeout, trust_env=False, verify=self.tls_verify)
            self._clients.add(client)
        close_client = client.close
        try:
            if cancellation_token is not None:
                cancellation_token.add_cancel_callback(close_client)
            response = client.post(url, timeout=timeout, **kwargs)
            response.raise_for_status()
        except Exception:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise
        finally:
            if cancellation_token is not None:
                cancellation_token.remove_cancel_callback(close_client)
            with self._client_lock:
                self._clients.discard(client)
            client.close()
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        return response


class LocalVoskAsrProvider:
    """Local ASR provider backed by a Vosk model in the configured model store."""

    def __init__(
        self,
        *,
        storage_root: str | Path = "./storage",
        model_store_root: str | Path = "./modelstore",
        model_name: str = "vosk-model-small-cn-0.22",
        ffmpeg_bin: str = "ffmpeg",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.storage_root = Path(storage_root).resolve()
        self.model_store_root = Path(model_store_root).resolve()
        self.model_name = model_name
        self.ffmpeg_bin = ffmpeg_bin
        self.timeout_seconds = _bounded_timeout(timeout_seconds)
        self._loaded_model_path: Path | None = None
        self._loaded_model: Any | None = None
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self._loaded_model = None
        self._loaded_model_path = None

    def transcribe_audio(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise ModelProviderUnavailable("local Vosk provider is closed")
        audio_path = _resolve_audio_path(self.storage_root, args)
        if audio_path is None or not audio_path.is_file():
            raise ModelProviderUnavailable("audio artifact is not available for ASR")
        model_path = self._resolve_model_path(args)
        prepared_path: Path | None = None
        try:
            vosk_audio_path, prepared_path = self._prepare_audio(audio_path)
            segments = self._transcribe_wav(vosk_audio_path, model_path, args)
        finally:
            if prepared_path is not None:
                prepared_path.unlink(missing_ok=True)
        return {
            "transcript_id": f"asr_{uuid.uuid4().hex[:12]}",
            "audio_id": args.get("audio_id") or args.get("audio_track_id"),
            "segments": segments,
            "text": " ".join(item["text"] for item in segments).strip(),
            "status": "succeeded" if segments else "empty_transcript",
            "provider_status": "local_vosk",
            "model_id": str(args.get("model_id") or "speech-to-text"),
            "model_version": str(args.get("model_version") or "remote-api-v1"),
            "raw_response": {
                "local_runtime_model_id": "vosk-small-cn-asr",
                "local_runtime_model_version": "0.22",
                "model_uri": f"modelstore://{model_path.name}",
                "segments_count": len(segments),
            },
        }

    def _resolve_model_path(self, args: dict[str, Any]) -> Path:
        explicit_path = str(args.get("vosk_model_path") or "").strip()
        candidates: list[Path] = []
        if explicit_path:
            candidates.append(_scoped_path(self.model_store_root, explicit_path, label="model_store_root"))
        model_name = str(args.get("vosk_model_name") or self.model_name).strip()
        candidates.extend(
            [
                self.model_store_root / model_name,
                self.model_store_root / "asr" / model_name,
            ]
        )
        for candidate in candidates:
            path = _scoped_path(self.model_store_root, candidate, label="model_store_root")
            conf = _scoped_path(self.model_store_root, path / "conf", label="model_store_root")
            if path.is_dir() and conf.is_dir():
                return path
        raise ModelProviderUnavailable("local Vosk ASR model is not available in model_store_root")

    def _prepare_audio(self, audio_path: Path) -> tuple[Path, Path | None]:
        audio_path = _scoped_path(self.storage_root, audio_path)
        if _is_vosk_ready_wav(audio_path):
            return audio_path, None
        tmp_dir = _scoped_path(self.storage_root, "tmp/asr")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, prepared_name = tempfile.mkstemp(prefix="vosk_", suffix=".wav", dir=tmp_dir)
        os.close(fd)
        prepared_path = Path(prepared_name)
        try:
            subprocess.run(
                [
                    self.ffmpeg_bin,
                    "-y",
                    "-i",
                    str(audio_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(prepared_path),
                ],
                check=True,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            prepared_path.unlink(missing_ok=True)
            raise ModelProviderUnavailable("audio conversion for local ASR failed") from None
        return prepared_path, prepared_path

    def _transcribe_wav(self, audio_path: Path, model_path: Path, args: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            import vosk  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModelProviderUnavailable("vosk package is not installed") from exc
        try:
            vosk.SetLogLevel(-1)
        except AttributeError:
            pass
        try:
            deadline = time.monotonic() + self.timeout_seconds
            cancellation_token = args.get("_cancellation_token")
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            model = self._load_model(vosk, model_path)
            with wave.open(str(audio_path), "rb") as wav:
                recognizer = vosk.KaldiRecognizer(model, wav.getframerate())
                recognizer.SetWords(True)
                results: list[dict[str, Any]] = []
                while True:
                    if time.monotonic() >= deadline:
                        raise ModelProviderUnavailable("local Vosk ASR timed out")
                    if cancellation_token is not None:
                        cancellation_token.raise_if_cancelled()
                    data = wav.readframes(4000)
                    if not data:
                        break
                    if recognizer.AcceptWaveform(data):
                        results.append(_parse_json_object(recognizer.Result() or "{}"))
                results.append(_parse_json_object(recognizer.FinalResult() or "{}"))
        except (OSError, wave.Error, RuntimeError, ValueError) as exc:
            raise ModelProviderUnavailable("local Vosk ASR failed") from None
        return _normalize_vosk_segments(results, args)

    def _load_model(self, vosk_module: Any, model_path: Path) -> Any:
        if self._loaded_model is not None and self._loaded_model_path == model_path:
            return self._loaded_model
        self._loaded_model = vosk_module.Model(str(model_path))
        self._loaded_model_path = model_path
        return self._loaded_model


class LocalAudioSignalProvider:
    """Small deterministic signal detector for P0 non-speech sound events.

    It is not an ASR model. It only detects simple energy peaks in extracted
    WAV audio so the pipeline has a real, auditable local sound-event path.
    """

    def __init__(self, *, storage_root: str | Path = "./storage", timeout_seconds: float = 60.0) -> None:
        self.storage_root = Path(storage_root).resolve()
        self.timeout_seconds = _bounded_timeout(timeout_seconds)
        self._closed = False

    def close(self) -> None:
        self._closed = True

    def detect_sound_events(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise ModelProviderUnavailable("local signal provider is closed")
        audio_path = _resolve_audio_path(self.storage_root, args)
        if audio_path is None or not audio_path.is_file():
            return {"events": [], "sound_events": [], "status": "audio_not_found"}
        events = _detect_energy_events(
            audio_path,
            audio_track_id=str(args.get("audio_id") or args.get("audio_track_id") or ""),
            video_id=str(args.get("video_id") or ""),
            start_ms=int(args.get("start_ms", 0)),
            end_ms=int(args.get("end_ms", 0) or 0),
            threshold=float(args.get("threshold", 0.6)),
            timeout_seconds=self.timeout_seconds,
            cancellation_token=args.get("_cancellation_token"),
        )
        normalized_events = [
            {
                **{
                    key: value
                    for key, value in event.items()
                    if key not in {"type", "label", "description"}
                },
                "type": "audio_energy_event",
            }
            for event in events
        ]
        return {
            "events": normalized_events,
            "sound_events": normalized_events,
            "status": "fallback",
            "provider_status": "local_signal_fallback",
            "fallback": True,
            "warnings": ["semantic sound model unavailable; returned audio energy events only"],
        }


class CompositeAudioProvider:
    def __init__(
        self,
        *,
        remote: RemoteModelProvider | None = None,
        local_asr: LocalVoskAsrProvider | None = None,
        signal: LocalAudioSignalProvider | None = None,
        runtime_mode: str = "development",
        allow_signal_fallback: bool = True,
    ) -> None:
        self.remote = remote
        self.local_asr = local_asr
        self.signal = signal
        self.runtime_mode = str(runtime_mode or "development").strip().lower()
        self.allow_signal_fallback = bool(allow_signal_fallback)

    def close(self) -> None:
        closed: set[int] = set()
        for provider in (self.remote, self.local_asr, self.signal):
            if provider is not None and id(provider) not in closed:
                closed.add(id(provider))
                close = getattr(provider, "close", None)
                if callable(close):
                    close()

    def transcribe_audio(self, args: dict[str, Any]) -> dict[str, Any]:
        failures: list[str] = []
        if self.remote is not None:
            try:
                return self.remote.transcribe_audio(args)
            except Exception as exc:
                failures.append(f"remote ASR failed: {exc.__class__.__name__}")
        if self.local_asr is not None:
            try:
                return self.local_asr.transcribe_audio(args)
            except ModelProviderUnavailable as exc:
                failures.append(f"local ASR failed: {_safe_error_message(exc)}")
        detail = "; ".join(failures) if failures else "ASR provider is not configured"
        raise ModelProviderUnavailable(detail)

    def detect_keywords(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text", ""))
        keywords = [str(item) for item in args.get("keywords", []) if str(item) and str(item) in text]
        return {"keywords": keywords, "status": "succeeded"}

    def detect_sound_events(self, args: dict[str, Any]) -> dict[str, Any]:
        failures: list[str] = []
        try:
            if self.remote is not None:
                return self.remote.detect_sound_events(args)
        except ModelProviderUnavailable as exc:
            failures.append(str(exc))
        if self.runtime_mode == "production" or not self.allow_signal_fallback:
            detail = "; ".join(failures) if failures else "semantic sound event provider is not configured"
            raise ModelProviderUnavailable(detail)
        if self.signal is None:
            raise ModelProviderUnavailable("local signal provider is not configured")
        return self.signal.detect_sound_events(args)




def _normalize_endpoint_path(value: str) -> str:
    path = value.strip() or "/ocr"
    if path.startswith("http://") or path.startswith("https://"):
        path = "/" + path.rstrip("/").split("/", 3)[-1].lstrip("/")
        if path == "/":
            return "/ocr"
    if not path.startswith("/"):
        path = "/" + path
    return path


def _split_endpoint_paths(value: str) -> list[str]:
    paths: list[str] = []
    for item in re.split(r"[,;\s]+", value.strip()):
        if item:
            paths.append(_normalize_endpoint_path(item))
    return paths


def _parse_model_endpoint_paths(value: Any) -> dict[str, list[str]]:
    if isinstance(value, dict):
        parsed: dict[str, list[str]] = {}
        for model_id, paths in value.items():
            model_key = _normalize_model_key(model_id)
            if isinstance(paths, str):
                endpoint_paths = _split_endpoint_paths(paths.replace("|", ","))
            elif isinstance(paths, list):
                endpoint_paths = _dedupe_optional_endpoint_paths([str(item) for item in paths])
            else:
                endpoint_paths = []
            if model_key and endpoint_paths:
                parsed[model_key] = endpoint_paths
        return parsed

    raw = str(value or "").strip()
    if not raw:
        return {}
    parsed: dict[str, list[str]] = {}
    for item in re.split(r"[;\n]+", raw):
        entry = item.strip()
        if not entry:
            continue
        if "=" in entry:
            model_id, paths = entry.split("=", 1)
        elif "=>" in entry:
            model_id, paths = entry.split("=>", 1)
        else:
            continue
        model_key = _normalize_model_key(model_id)
        endpoint_paths = _split_endpoint_paths(paths.replace("|", ","))
        if model_key and endpoint_paths:
            parsed[model_key] = endpoint_paths
    return parsed


def _dedupe_endpoint_paths(paths: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in paths:
        path = _normalize_endpoint_path(item)
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped or ["/ocr"]


def _dedupe_optional_endpoint_paths(paths: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in paths:
        if not str(item or "").strip():
            continue
        path = _normalize_endpoint_path(str(item))
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def _normalize_model_key(value: Any) -> str:
    return str(value or "").strip().lower()


def _small_vision_model_endpoint_paths(configured: dict[str, list[str]] | None) -> dict[str, list[str]]:
    paths = {
        "plate-ocr": ["/api/v1/ocr/images"],
        "ch-pt-ocr-v4": ["/api/v1/ocr/images"],
    }
    for model_id, endpoint_paths in (configured or {}).items():
        model_key = _normalize_model_key(model_id)
        normalized_paths = _dedupe_optional_endpoint_paths(endpoint_paths)
        if model_key and normalized_paths:
            paths[model_key] = normalized_paths
    return paths


def _small_vision_task_model_metadata(task: str, model: str) -> dict[str, str]:
    task_key_map = {
        "detect_objects": "object_detection_model",
        "extract_vehicle_features": "reid_model",
        "recognize_plate": "plate_ocr_model",
        "classify_sensitive_content": "sensitive_classification_model",
        "detect_faces": "face_detection_model",
        "detect_traffic_accident": "traffic_accident_model",
        "recognize_video_actions": "action_recognition_model",
    }
    key = task_key_map.get(task)
    return {key: model} if key else {}


def _direct_endpoint_url(base_url: str, path: str) -> str:
    normalized_path = _normalize_endpoint_path(path)
    parsed = urlsplit(base_url)
    if not parsed.scheme or not parsed.netloc:
        return f"{base_url.rstrip('/')}{normalized_path}"
    return f"{parsed.scheme}://{parsed.netloc}{normalized_path}"


def _previous_ocr_endpoint_paths(primary_path: str) -> list[str]:
    if _normalize_endpoint_path(primary_path) == "/chat/completions":
        return ["/ocr"]
    return []


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _bounded_timeout(value: float) -> float:
    timeout = float(value)
    if not math.isfinite(timeout) or not 0 < timeout <= 300:
        raise ValueError("timeout_seconds must be finite and in (0, 300]")
    return timeout


def _scoped_path(root: Path, value: Any, *, label: str = "storage_root") -> Path:
    path = Path(str(value or ""))
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise _ScopedPathError(f"artifact must be within {label}")
    return resolved


def _validate_remote_response(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or not raw:
        raise RuntimeError("remote model returned an invalid response")
    if raw.get("error") or raw.get("success") is False or str(raw.get("status", "")).lower() in {"error", "failed", "failure"}:
        raise RuntimeError("remote model reported failure")
    for key in ("data", "result"):
        value = raw.get(key)
        if isinstance(value, dict):
            _validate_remote_response(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _validate_remote_response(item)
                elif not isinstance(item, str):
                    raise RuntimeError("remote model returned an invalid response item")
    return raw


def _validate_finite_values(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError("remote model returned a nonfinite result")
    if isinstance(value, dict):
        for item in value.values():
            _validate_finite_values(item)
    elif isinstance(value, list):
        for item in value:
            _validate_finite_values(item)


def _require_payload_keys(payload: dict[str, Any], keys: set[str]) -> None:
    _validate_remote_response(payload)
    if not keys.intersection(payload):
        raise RuntimeError("remote model response has no task result")
    collection_keys = {"objects", "detections", "boxes", "faces", "tracks", "plates", "text_blocks", "blocks", "accidents", "events", "segments", "embedding", "features", "vector", "categories", "labels", "scores"}
    for key in keys.intersection(payload):
        if key in collection_keys and not isinstance(payload[key], (list, dict)):
            raise RuntimeError("remote model response has an invalid result type")
        if key in {"objects", "detections", "boxes", "faces", "tracks", "plates", "accidents", "events", "segments"}:
            items = payload[key] if isinstance(payload[key], list) else [payload[key]]
            for item in items:
                _validate_remote_response(item)


def _limit_keyframes(keyframes: list[dict[str, Any]], storage_root: Path) -> list[dict[str, Any]]:
    existing = []
    for item in keyframes:
        path = _scoped_path(storage_root, item.get("image_path") or item.get("path") or item.get("storage_key") or "")
        if path.is_file():
            existing.append({**item, "image_path": str(path)})
    if not existing:
        return []
    limit = max(1, min(12, int(os.getenv("XIHEVIDEO_VLM_MAX_IMAGES", "4"))))
    if len(existing) <= limit:
        return existing
    if limit == 1:
        return existing[:1]
    indexes = sorted({round(index * (len(existing) - 1) / (limit - 1)) for index in range(limit)})
    return [existing[index] for index in indexes]


def _small_vision_image_limit() -> int:
    return max(1, min(12, int(os.getenv("XIHEVIDEO_SMALL_VISION_MAX_IMAGES", "4"))))


def _small_vision_request_image_limit(args: dict[str, Any]) -> int:
    configured = args.get("small_vision_max_images") or args.get("image_limit")
    if configured is None:
        return _small_vision_image_limit()
    try:
        return max(1, min(12, int(configured or 1)))
    except (TypeError, ValueError):
        return _small_vision_image_limit()


def _detect_objects_max_frames(args: dict[str, Any]) -> int:
    configured = args.get("max_frames")
    if configured is None:
        configured = os.getenv("XIHEVIDEO_DETECT_OBJECTS_MAX_FRAMES", "0")
    try:
        return max(0, int(configured or 0))
    except (TypeError, ValueError):
        return 0


def _image_data_url(path_value: Any, storage_root: Path) -> str:
    path = _scoped_path(storage_root, path_value)
    if not path.exists() or not path.is_file():
        return ""
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if not mime_type.startswith("image/"):
        return ""
    image_bytes, output_mime_type = _compressed_image_bytes(path, mime_type)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{output_mime_type};base64,{encoded}"


def _compressed_image_bytes(path: Path, mime_type: str) -> tuple[bytes, str]:
    max_edge = max(64, int(os.getenv("XIHEVIDEO_VLM_IMAGE_MAX_EDGE", "768")))
    quality = max(30, min(95, int(os.getenv("XIHEVIDEO_VLM_IMAGE_JPEG_QUALITY", "70"))))
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((max_edge, max_edge))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            return buffer.getvalue(), "image/jpeg"
    except Exception:
        return path.read_bytes(), mime_type


def _image_paths_from_args(args: dict[str, Any], storage_root: Path) -> list[Path]:
    paths: list[Path] = []
    for item in args.get("image_paths") or []:
        path = _scoped_path(storage_root, item)
        if path.exists() and path.is_file():
            paths.append(path)
    direct = str(args.get("image_path") or "")
    if direct:
        path = _scoped_path(storage_root, direct)
        if path.exists() and path.is_file():
            paths.append(path)
    storage_key = str(args.get("storage_key") or "")
    if storage_key:
        path = _scoped_path(storage_root, storage_key)
        if path.exists() and path.is_file():
            paths.append(path)
    deduped: dict[str, Path] = {}
    for path in paths:
        deduped[str(path.resolve())] = path
    return list(deduped.values())


def _frame_set_image_paths(
    frame_set: dict[str, Any],
    storage_root: Path,
    *,
    limit: int | None = None,
    sample: bool = True,
) -> list[dict[str, Any]]:
    image_items: list[dict[str, Any]] = []
    for frame in frame_set.get("frames", []):
        if not isinstance(frame, dict):
            continue
        raw_path = str(frame.get("image_path") or frame.get("path") or frame.get("source_path") or "")
        storage_key = str(frame.get("storage_key") or "")
        if not storage_key:
            image_url = str(frame.get("image_url") or "")
            storage_key = image_url.removeprefix("storage://") if image_url.startswith("storage://") else image_url
        candidate = raw_path or storage_key
        if not candidate:
            continue
        path = _scoped_path(storage_root, candidate)
        if path.exists() and path.is_file():
            image_items.append(
                {
                    "path": path,
                    "frame_id": str(frame.get("frame_id") or frame.get("id") or ""),
                    "timestamp_ms": int(frame.get("timestamp_ms", 0) or 0),
                    "frame_index": int(frame.get("frame_index", len(image_items)) or 0),
                    "storage_key": storage_key,
                }
            )
    ordered = sorted(image_items, key=lambda item: int(item.get("timestamp_ms", 0) or 0))
    if not sample:
        return ordered
    return _sample_image_items_evenly(ordered, limit or _small_vision_image_limit())


def _sample_image_items_evenly(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    limit = max(1, int(limit))
    if len(items) <= limit:
        return items
    ordered = sorted(items, key=lambda item: int(item.get("timestamp_ms", 0) or 0))
    if limit == 1:
        return ordered[:1]
    indexes = sorted({round(index * (len(ordered) - 1) / (limit - 1)) for index in range(limit)})
    return [ordered[index] for index in indexes]


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    size = max(1, int(size))
    return [items[index : index + size] for index in range(0, len(items), size)]


def _frame_metadata_from_image_inputs(image_inputs: list[Any]) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for index, image_input in enumerate(image_inputs):
        _path, frame_meta = _image_item_path_and_metadata(image_input)
        metadata.append(
            {
                "image_index": index,
                "frame_id": str(frame_meta.get("frame_id") or f"image_{index}"),
                "timestamp_ms": int(frame_meta.get("timestamp_ms", 0) or 0),
            }
        )
    return metadata


def _image_item_path_and_metadata(image_item: Any) -> tuple[Any, dict[str, Any]]:
    if isinstance(image_item, dict):
        metadata = {
            "frame_id": image_item.get("frame_id"),
            "timestamp_ms": image_item.get("timestamp_ms"),
            "image_index": image_item.get("image_index"),
        }
        return image_item.get("path") or image_item.get("image_path") or image_item.get("storage_key") or "", metadata
    return image_item, {}


def _resolve_audio_path(storage_root: Path, args: dict[str, Any]) -> Path | None:
    direct = str(args.get("audio_path") or "")
    if direct:
        return _scoped_path(storage_root, direct)
    storage_key = str(args.get("storage_key") or args.get("audio_key") or "")
    if not storage_key:
        audio = args.get("audio")
        if isinstance(audio, dict):
            storage_key = str(audio.get("storage_key") or audio.get("audio_key") or "")
    if not storage_key:
        return None
    return _scoped_path(storage_root, storage_key)


def _detect_energy_events(
    audio_path: Path,
    *,
    audio_track_id: str,
    video_id: str,
    start_ms: int,
    end_ms: int,
    threshold: float,
    timeout_seconds: float = 60.0,
    cancellation_token: Any | None = None,
) -> list[dict[str, Any]]:
    if audioop is None:
        raise ModelProviderUnavailable("audioop runtime is not installed")
    deadline = time.monotonic() + timeout_seconds
    try:
        with wave.open(str(audio_path), "rb") as wav:
            sample_rate = wav.getframerate()
            sample_width = wav.getsampwidth()
            channels = wav.getnchannels()
            total_frames = wav.getnframes()
            duration_ms = int(total_frames / max(sample_rate, 1) * 1000)
            # The artifact begins at start_ms on the source video timeline.
            from_ms = 0
            to_ms = min(duration_ms, max(0, end_ms - start_ms) if end_ms else duration_ms)
            window_ms = 250
            window_frames = max(1, int(sample_rate * window_ms / 1000))
            wav.setpos(int(from_ms / 1000 * sample_rate))
            rms_values: list[tuple[int, int]] = []
            cursor_ms = from_ms
            while cursor_ms < to_ms:
                if time.monotonic() >= deadline:
                    raise ModelProviderUnavailable("local audio signal detection timed out")
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                frame_count = min(window_frames, int((to_ms - cursor_ms) / 1000 * sample_rate) or window_frames)
                data = wav.readframes(frame_count)
                if not data:
                    break
                if channels > 1:
                    data = audioop.tomono(data, sample_width, 0.5, 0.5)
                rms_values.append((cursor_ms, audioop.rms(data, sample_width)))
                cursor_ms += window_ms
    except (wave.Error, EOFError, OSError):
        raise ModelProviderUnavailable("audio artifact is not a readable PCM WAV") from None
    if not rms_values:
        return []
    sorted_rms = sorted(value for _, value in rms_values)
    median = sorted_rms[len(sorted_rms) // 2]
    peak = max(sorted_rms)
    floor = max(120, median * 2.5, peak * min(max(threshold, 0.1), 0.95))
    hot = [(timestamp_ms, rms) for timestamp_ms, rms in rms_values if rms >= floor and rms > 0]
    merged: list[dict[str, Any]] = []
    for timestamp_ms, rms in hot:
        if merged and timestamp_ms - int(merged[-1]["end_ms"]) <= 300:
            merged[-1]["end_ms"] = min(to_ms, timestamp_ms + 250)
            merged[-1]["peak_rms"] = max(int(merged[-1]["peak_rms"]), rms)
            continue
        merged.append({"start_ms": timestamp_ms, "end_ms": min(to_ms, timestamp_ms + 250), "peak_rms": rms})
    events: list[dict[str, Any]] = []
    for index, item in enumerate(merged):
        duration = int(item["end_ms"]) - int(item["start_ms"])
        confidence = min(0.92, max(0.45, float(item["peak_rms"]) / max(peak, 1)))
        events.append(
            {
                "sound_event_id": f"snd_{uuid.uuid4().hex[:12]}",
                "video_id": video_id,
                "audio_track_id": audio_track_id,
                "type": "audio_energy_event",
                "start_ms": start_ms + int(item["start_ms"]),
                "end_ms": start_ms + int(item["end_ms"]),
                "confidence": round(confidence, 3),
                "model_id": "audio_energy_detector_v1",
                "model_version": "1.0",
                "rank": index + 1,
            }
        )
    return events


def _is_vosk_ready_wav(audio_path: Path) -> bool:
    try:
        with wave.open(str(audio_path), "rb") as wav:
            return wav.getframerate() == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
    except (wave.Error, EOFError, OSError):
        return False


def _parse_json_object(value: str, *, strict: bool = False) -> dict[str, Any]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start >= 0 and end > start:
            try:
                decoded = json.loads(value[start : end + 1])
            except json.JSONDecodeError:
                raise RuntimeError("model response is not valid JSON") from None
        else:
            if strict:
                raise RuntimeError("model response is not valid JSON") from None
            return {"event_detected": False, "event_type": "uncertain", "description": value[:500]}
    if strict and not isinstance(decoded, dict):
        raise RuntimeError("model response must be a JSON object")
    return decoded if isinstance(decoded, dict) else {"value": decoded}


def _safe_error_message(exc: Exception) -> str:
    return exc.__class__.__name__


def _small_vision_payload(raw: dict[str, Any]) -> dict[str, Any]:
    payload = _validate_remote_response(raw)
    if isinstance(payload.get("data"), dict):
        payload = payload["data"]
    elif isinstance(payload.get("data"), list):
        payload = _merge_small_vision_data_items(payload["data"])
    elif isinstance(payload.get("result"), dict):
        payload = payload["result"]
    elif isinstance(payload.get("result"), list):
        payload = _merge_small_vision_data_items(payload["result"])
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        content = str(((first.get("message") or {}).get("content")) or "")
        decoded = _parse_json_object(content, strict=True)
        if decoded:
            payload = decoded
    return payload if isinstance(payload, dict) else {}


def _merge_small_vision_data_items(items: list[Any]) -> dict[str, Any]:
    dict_items = [item for item in items if isinstance(item, dict)]
    if not dict_items:
        return {}
    if len(dict_items) == 1:
        return dict(dict_items[0])

    merged: dict[str, Any] = {"data": dict_items}
    list_keys = {
        "objects",
        "detections",
        "boxes",
        "faces",
        "plates",
        "text_blocks",
        "blocks",
        "accidents",
        "events",
        "actions",
        "activities",
        "predictions",
        "top_predictions",
        "categories",
    }
    scalar_keys = {
        "plate_text",
        "plate",
        "text",
        "full_text",
        "label",
        "confidence",
        "is_sensitive",
        "embedding",
        "embedding_dim",
    }
    for item_index, item in enumerate(dict_items):
        for key, value in item.items():
            if key in list_keys:
                values = value if isinstance(value, list) else [value]
                bucket = merged.setdefault(key, [])
                if not isinstance(bucket, list):
                    continue
                for child in values:
                    if isinstance(child, dict) and "image_index" not in child:
                        child = {**child, "image_index": item.get("image_index", item_index)}
                    bucket.append(child)
            elif key in scalar_keys and key not in merged and value not in (None, ""):
                merged[key] = value
    return merged


def _resolve_frame_reference(item: dict[str, Any], args: dict[str, Any]) -> tuple[str, int]:
    metadata = args.get("frame_metadata")
    frames = metadata if isinstance(metadata, list) else []
    by_frame_id = {str(frame.get("frame_id")): frame for frame in frames if isinstance(frame, dict) and frame.get("frame_id") is not None}
    by_index = {
        int(frame.get("image_index")): frame
        for frame in frames
        if isinstance(frame, dict) and isinstance(frame.get("image_index"), int)
    }
    raw_frame_id = item.get("frame_id", item.get("image_index", ""))
    frame_meta: dict[str, Any] | None = None
    if raw_frame_id is not None and str(raw_frame_id) in by_frame_id:
        frame_meta = by_frame_id[str(raw_frame_id)]
    elif isinstance(raw_frame_id, int):
        frame_meta = by_index.get(raw_frame_id)
    elif isinstance(raw_frame_id, str) and raw_frame_id.strip().isdigit():
        frame_meta = by_index.get(int(raw_frame_id.strip()))
    if frame_meta is None and "image_index" in item:
        try:
            frame_meta = by_index.get(int(item.get("image_index")))
        except (TypeError, ValueError):
            frame_meta = None

    if frames and frame_meta is None:
        if len(frames) == 1 and raw_frame_id in (None, "") and "image_index" not in item:
            frame_meta = frames[0]
        else:
            raise RuntimeError("remote model returned an unknown frame reference")

    if frame_meta is not None:
        return (
            str(frame_meta.get("frame_id") or raw_frame_id or args.get("frame_id") or ""),
            int(frame_meta.get("timestamp_ms", args.get("timestamp_ms", 0)) or 0),
        )
    return (
        str(raw_frame_id or args.get("frame_id") or ""),
        int(item.get("timestamp_ms", args.get("timestamp_ms", 0)) or 0),
    )


def _normalize_detection_items(items: Any, args: dict[str, Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return normalized
    for item in items:
        if not isinstance(item, dict):
            continue
        class_name = str(item.get("class_name") or item.get("label") or item.get("class") or item.get("name") or "").strip()
        if not class_name:
            continue
        frame_id, timestamp_ms = _resolve_frame_reference(item, args)
        normalized.append(
            {
                "object_id": str(item.get("object_id") or item.get("id") or f"obj_{len(normalized) + 1}"),
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "class_name": class_name,
                "bbox": item.get("bbox") or item.get("box") or item.get("points") or [],
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
            }
        )
    return normalized


def _safe_int(value: Any, fallback: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(fallback)


def _safe_float(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


def _dedupe_and_reindex_detection_objects(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        timestamp_ms = int(item.get("timestamp_ms", 0) or 0)
        frame_id = str(item.get("frame_id") or "")
        class_name = str(item.get("class_name") or "").strip()
        bbox = json.dumps(item.get("bbox") or [], sort_keys=True, ensure_ascii=False, default=str)
        if not class_name:
            continue
        key = (timestamp_ms, frame_id, class_name, bbox)
        previous = deduped.get(key)
        if previous is None or float(item.get("confidence", 0.0) or 0.0) > float(previous.get("confidence", 0.0) or 0.0):
            deduped[key] = dict(item)
    objects = sorted(deduped.values(), key=lambda value: (int(value.get("timestamp_ms", 0) or 0), str(value.get("class_name") or "")))
    for index, item in enumerate(objects, start=1):
        item["object_id"] = f"obj_{index}"
    return objects


def _class_timeline_from_objects(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        class_name = str(item.get("class_name") or "").strip().lower()
        if not class_name:
            continue
        grouped.setdefault(class_name, []).append(item)
    max_gap_ms = _detect_objects_timeline_gap_ms()
    timeline: dict[str, list[dict[str, Any]]] = {}
    for class_name, values in grouped.items():
        ordered = sorted(values, key=lambda value: int(value.get("timestamp_ms", 0) or 0))
        intervals: list[dict[str, Any]] = []
        for item in ordered:
            timestamp_ms = int(item.get("timestamp_ms", 0) or 0)
            confidence = float(item.get("confidence", 0.0) or 0.0)
            if intervals and timestamp_ms - int(intervals[-1]["end_ms"]) <= max_gap_ms:
                intervals[-1]["end_ms"] = timestamp_ms
                intervals[-1]["frames_count"] = int(intervals[-1]["frames_count"]) + 1
                intervals[-1]["max_confidence"] = max(float(intervals[-1]["max_confidence"]), confidence)
                intervals[-1]["object_ids"].append(str(item.get("object_id") or ""))
                continue
            intervals.append(
                {
                    "start_ms": timestamp_ms,
                    "end_ms": timestamp_ms,
                    "frames_count": 1,
                    "max_confidence": confidence,
                    "object_ids": [str(item.get("object_id") or "")],
                }
            )
        timeline[class_name] = intervals
    return timeline


def _detect_objects_timeline_gap_ms() -> int:
    try:
        return max(0, int(os.getenv("XIHEVIDEO_DETECT_OBJECTS_TIMELINE_GAP_MS", "1500")))
    except ValueError:
        return 1500


def _normalize_face_items(items: Any, args: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    faces: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        frame_args = dict(args)
        if not frame_args.get("frame_metadata") and (args.get("frame_id") is not None or args.get("timestamp_ms") is not None):
            frame_args["frame_metadata"] = [{"image_index": 0, "frame_id": args.get("frame_id") or "image_0", "timestamp_ms": args.get("timestamp_ms", 0)}]
        frame_id, timestamp_ms = _resolve_frame_reference(item, frame_args)
        faces.append(
            {
                "face_id": str(item.get("face_id") or item.get("id") or f"face_{len(faces) + 1}"),
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "class_name": "face",
                "bbox": item.get("bbox") or item.get("box") or item.get("points") or [],
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
                "gender": str(item.get("gender") or item.get("sex") or ""),
                "age": item.get("age"),
            }
        )
    return faces


def _normalize_plate_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_items = payload.get("plates") or payload.get("text_blocks") or payload.get("blocks") or payload.get('detections') or []
    if not raw_items:
        text = str(payload.get("plate_text") or payload.get("plate") or payload.get("text") or "").strip()
        raw_items = [{"text": text, "confidence": payload.get("confidence", 0.0)}] if text else []
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    plates: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("plate_text") or item.get("plate") or item.get("content") or "").strip()
        if not text:
            continue
        plates.append(
            {
                "text": text,
                "bbox": item.get("bbox") or item.get("box") or item.get("points") or [],
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
            }
        )
    return plates


def _normalize_category_items(items: Any) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [{"label": key, "confidence": value} for key, value in items.items()]
    if not isinstance(items, list):
        return []
    categories: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            categories.append({"label": item, "confidence": 0.0})
            continue
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("category") or item.get("name") or "").strip()
        if not label:
            continue
        categories.append({"label": label, "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0)})
    return sorted(categories, key=lambda item: float(item["confidence"]), reverse=True)


def _normalize_accident_items(items: Any, args: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    accidents: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        event_type = str(item.get("event_type") or item.get("class_name") or item.get("label") or "traffic_accident")
        start_ms = int(item.get("start_ms", args.get("start_ms", args.get("timestamp_ms", 0))) or 0)
        end_ms = int(item.get("end_ms", args.get("end_ms", start_ms)) or start_ms)
        accidents.append(
            {
                "event_type": event_type,
                "start_ms": start_ms,
                "end_ms": max(start_ms, end_ms),
                "bbox": item.get("bbox") or item.get("box") or [],
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
                "description": str(item.get("description") or item.get("summary") or ""),
            }
        )
    return accidents


def _normalize_track_items(items: Any, args: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    tracks: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        track_id = str(item.get("track_id") or item.get("id") or f"track_{len(tracks) + 1}")
        class_name = str(item.get("class_name") or item.get("label") or item.get("class") or "")
        start_ms = int(item.get("start_ms", args.get("start_ms", args.get("timestamp_ms", 0))) or 0)
        end_ms = int(item.get("end_ms", args.get("end_ms", start_ms)) or start_ms)
        path = item.get("path") or item.get("positions") or item.get("timestamps") or []
        tracks.append(
            {
                "track_id": track_id,
                "class_name": class_name,
                "start_ms": start_ms,
                "end_ms": max(start_ms, end_ms),
                "path": path if isinstance(path, list) else [],
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
            }
        )
    return tracks


def _normalize_temporal_label_items(items: Any, args: dict[str, Any], *, label_key: str) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            item = {label_key: item, "confidence": 0.0}
        if not isinstance(item, dict):
            continue
        label = str(
            item.get(label_key)
            or item.get("label")
            or item.get("event_type")
            or item.get("class_name")
            or item.get("name")
            or ""
        ).strip()
        if not label:
            continue
        start_ms = int(item.get("start_ms", args.get("start_ms", args.get("timestamp_ms", 0))) or 0)
        end_ms = int(item.get("end_ms", args.get("end_ms", start_ms)) or start_ms)
        normalized.append(
            {
                label_key: label,
                "start_ms": start_ms,
                "end_ms": max(start_ms, end_ms),
                "track_id": str(item.get("track_id") or item.get("subject_id") or ""),
                "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
                "description": str(item.get("description") or item.get("summary") or ""),
            }
        )
    return sorted(normalized, key=lambda item: float(item.get("confidence", 0.0)), reverse=True)


def _mean_confidence(items: list[dict[str, Any]]) -> float:
    if not items:
        return 0.0
    values = [float(item.get("confidence", item.get("score", 0.0)) or 0.0) for item in items]
    return round(sum(values) / len(values), 3) if values else 0.0


def _normalize_vlm_result(decoded: dict[str, Any], clip: dict[str, Any]) -> dict[str, Any]:
    event_type = str(decoded.get("event_type") or "uncertain")
    confidence = float(decoded.get("confidence") or 0.0)
    start_ms = int(decoded.get("start_ms") or clip.get("candidate_start_ms") or clip.get("start_ms") or 0)
    end_ms = int(decoded.get("end_ms") or clip.get("candidate_end_ms") or clip.get("end_ms") or start_ms)
    return {
        "event_detected": bool(decoded.get("event_detected", event_type != "uncertain")),
        "event_type": event_type,
        "description": str(decoded.get("description") or decoded.get("title") or ""),
        "candidate_start_ms": int(clip.get("candidate_start_ms", start_ms)),
        "candidate_end_ms": int(clip.get("candidate_end_ms", end_ms)),
        "vlm_input_start_ms": int(clip.get("start_ms", start_ms)),
        "vlm_input_end_ms": int(clip.get("end_ms", end_ms)),
        "start_ms": start_ms,
        "end_ms": end_ms,
        "confidence": max(0.0, min(1.0, confidence)),
        "evidence_timestamps": list(decoded.get("evidence_timestamps") or []),
        "subjects": list(decoded.get("subjects") or []),
        "objects": list(decoded.get("objects") or []),
        "facts": list(decoded.get("facts") or []),
        "inferences": list(decoded.get("inferences") or []),
        "uncertainty": str(decoded.get("uncertainty") or ""),
        "clip_summary": str(decoded.get("clip_summary") or decoded.get("description") or ""),
        "reasoning_summary": str(decoded.get("reasoning_summary") or ""),
        "status": "valid",
    }


def _normalize_asr_segments(raw: dict[str, Any], args: dict[str, Any]) -> list[dict[str, Any]]:
    items = raw.get("segments")
    base_start = int(args.get("start_ms", 0))
    if isinstance(items, list) and items:
        segments = []
        for item in items:
            if not isinstance(item, dict):
                continue
            start = base_start + int(float(item.get("start", 0)) * 1000)
            end = base_start + int(float(item.get("end", 0)) * 1000)
            segments.append(
                {
                    "start_ms": start,
                    "end_ms": max(start, end),
                    "text": str(item.get("text") or "").strip(),
                    "confidence": float(item.get("confidence", item.get("avg_logprob", 0.0)) or 0.0),
                    "language": str(raw.get("language") or args.get("language") or ""),
                }
            )
        return segments
    text = str(raw.get("text") or "").strip()
    if not text:
        return []
    return [
        {
            "start_ms": base_start,
            "end_ms": int(args.get("end_ms", base_start)),
            "text": text,
            "confidence": float(raw.get("confidence", 0.0) or 0.0),
            "language": str(raw.get("language") or args.get("language") or ""),
        }
    ]


def _normalize_ocr_response(raw: dict[str, Any]) -> dict[str, Any]:
    payload = _validate_remote_response(raw)
    if isinstance(raw.get("data"), dict):
        payload = raw["data"]
    elif isinstance(raw.get("data"), list):
        payload = _merge_ocr_data_items(raw["data"])
    elif isinstance(raw.get("result"), dict):
        payload = raw["result"]
    elif isinstance(raw.get("result"), list):
        payload = _merge_ocr_data_items(raw["result"])
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        content = str(((first.get("message") or {}).get("content")) or "")
        try:
            payload = _parse_json_object(content, strict=True)
        except (RuntimeError, ValueError):
            payload = {"full_text": content.strip()}
    _require_payload_keys(payload, {"text_blocks", "blocks", "ocr_result", "detections", "full_text", "text", "transcription"})
    blocks = payload.get("text_blocks") or payload.get("blocks") or payload.get("ocr_result") or payload.get("detections") or []
    normalized_blocks: list[dict[str, Any]] = []
    if isinstance(blocks, list):
        for item in blocks:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    normalized_blocks.append({"text": text, "bbox": [], "confidence": 0.0})
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("content") or item.get("words") or "").strip()
            if not text:
                continue
            normalized_blocks.append(
                {
                    "text": text,
                    "bbox": item.get("bbox") or item.get("box") or item.get("points") or item.get("text_box_position") or [],
                    "confidence": float(item.get("confidence", item.get("score", 0.0)) or 0.0),
                }
            )
    full_text = str(payload.get("full_text") or payload.get("text") or payload.get("transcription") or "").strip()
    if not full_text and normalized_blocks:
        full_text = "\n".join(item["text"] for item in normalized_blocks)
    if full_text and not normalized_blocks:
        normalized_blocks.append(
            {
                "text": full_text,
                "bbox": [],
                "confidence": float(payload.get("confidence", 0.0) or 0.0),
            }
        )
    return {"text_blocks": normalized_blocks, "full_text": full_text}


def _merge_ocr_data_items(items: list[Any]) -> dict[str, Any]:
    text_blocks: list[Any] = []
    full_text_parts: list[str] = []
    for item in items:
        if isinstance(item, str):
            text = item.strip()
            if text:
                text_blocks.append({"text": text, "confidence": 0.0})
                full_text_parts.append(text)
            continue
        if not isinstance(item, dict):
            continue
        blocks = item.get("text_blocks") or item.get("blocks") or item.get("ocr_result") or item.get("detections") or []
        if isinstance(blocks, dict):
            blocks = [blocks]
        if isinstance(blocks, list):
            for block in blocks:
                text_blocks.append(block)
                if isinstance(block, str) and block.strip():
                    full_text_parts.append(block.strip())
                elif isinstance(block, dict):
                    text = str(block.get("text") or block.get("content") or block.get("words") or "").strip()
                    if text:
                        full_text_parts.append(text)
        text = str(item.get("full_text") or item.get("text") or "").strip()
        if text:
            full_text_parts.append(text)
    return {"text_blocks": text_blocks, "full_text": "\n".join(full_text_parts)}


def _normalize_vosk_segments(results: list[dict[str, Any]], args: dict[str, Any]) -> list[dict[str, Any]]:
    base_start = int(args.get("start_ms", 0))
    language = str(args.get("language") or "zh")
    segments: list[dict[str, Any]] = []
    for result in results:
        text = str(result.get("text") or "").strip()
        if not text:
            continue
        words = [item for item in result.get("result", []) if isinstance(item, dict)]
        if words:
            start_ms = base_start + int(float(words[0].get("start", 0.0)) * 1000)
            end_ms = base_start + int(float(words[-1].get("end", words[0].get("start", 0.0))) * 1000)
            confidence_values = [float(item.get("conf", 0.0) or 0.0) for item in words]
            confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        else:
            start_ms = base_start
            end_ms = int(args.get("end_ms", base_start))
            confidence = 0.0
        segments.append(
            {
                "start_ms": start_ms,
                "end_ms": max(start_ms, end_ms),
                "text": text,
                "confidence": round(max(0.0, min(1.0, confidence)), 3),
                "language": language,
            }
        )
    return segments


def _summarize_remote_response(raw: dict[str, Any]) -> dict[str, Any]:
    usage = raw.get("usage")
    usage_keys = {"prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"}
    summary = {
        "id": raw.get("id"),
        "model": raw.get("model"),
        "usage": {key: value for key, value in usage.items() if key in usage_keys and isinstance(value, (int, float)) and math.isfinite(value)} if isinstance(usage, dict) else {},
    }
    if "choices" in raw:
        summary["choices_count"] = len(raw.get("choices") or [])
    if "segments" in raw:
        summary["segments_count"] = len(raw.get("segments") or [])
    return summary


def _sdk_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {"data": dumped}
    if hasattr(value, "dict"):
        dumped = value.dict()
        return dumped if isinstance(dumped, dict) else {"data": dumped}
    return json.loads(json.dumps(value, default=str))
