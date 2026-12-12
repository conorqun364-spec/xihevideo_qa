from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import threading
import time
import uuid
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from xihevideo_causal_qa.model_tools.runtime_environment import dependency_diagnostics
from .slow_r50_ava_artifacts import (
    SLOW_R50_AVA_ARTIFACTS,
    artifact_paths,
    verify_model_bundle,
)


MODEL_ID = "slow-r50-ava-v2.2"
MODEL_VERSION = SLOW_R50_AVA_ARTIFACTS["action_model"].sha256[:12]
PREPROCESSING_VERSION = "slow-r50-ava-preprocess-v3"
SAVED_FRAME_POLICY_VERSION = "saved-frame-first-v1"
DEFAULT_SCAN_STRIDE_MS = 1_000
DEFAULT_CLIP_DURATION_MS = 2_133
DEFAULT_ACTION_SCORE_THRESHOLD = 0.5
DEFAULT_PERSON_SCORE_THRESHOLD = 0.35
DEFAULT_SAVED_FRAME_MAX_TIME_ERROR_MS = 250
DEFAULT_SAVED_FRAME_DECODE_CACHE_SIZE = 256
DYNAMIC_THRESHOLD_POLICY_VERSION = "high_precision_dynamic_v1"
FIXED_THRESHOLD_POLICY_VERSION = "fixed_v1"
DEFAULT_DYNAMIC_THRESHOLD_ENABLED = True
DEFAULT_DYNAMIC_RELATIVE_COEFFICIENT = 0.85
DEFAULT_DYNAMIC_ABSOLUTE_FLOOR = 0.65
DEFAULT_DYNAMIC_BACKGROUND_MAD_MULTIPLIER = 3.0
DEFAULT_DYNAMIC_ISOLATED_PEAK_MARGIN = 0.10
MAX_DYNAMIC_BACKGROUND_MAD_MULTIPLIER = 100.0


@dataclass(slots=True)
class RawAvaDetections:
    timestamps_ms: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    window_count: int
    decode_ms: float = 0.0
    person_detection_ms: float = 0.0
    action_inference_ms: float = 0.0
    model_load_ms: float = 0.0
    cache_hit: bool = False
    cache_path: str = ""
    cache_load_ms: float = 0.0
    frame_source: str = "source_video"
    saved_frame_window_count: int = 0
    video_fallback_window_count: int = 0
    saved_frame_decode_ms: float = 0.0
    video_decode_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class SavedFrameIndex:
    timestamps_ms: tuple[int, ...]
    frames: tuple[dict[str, Any], ...]


@dataclass(slots=True)
class DecodedActionWindow:
    frames: list[np.ndarray]
    keyframe: np.ndarray
    source: str


class _SavedFrameImageCache:
    def __init__(self, max_size: int) -> None:
        self.max_size = max(1, int(max_size))
        self._images: OrderedDict[str, np.ndarray | None] = OrderedDict()

    def read(self, image_path: str) -> np.ndarray | None:
        cache_key = str(Path(image_path).expanduser().resolve())
        if cache_key in self._images:
            image = self._images.pop(cache_key)
            self._images[cache_key] = image
            return image
        image = _read_saved_rgb_frame(Path(cache_key))
        self._images[cache_key] = image
        while len(self._images) > self.max_size:
            self._images.popitem(last=False)
        return image


class _HybridActionWindowDecoder:
    def __init__(
        self,
        *,
        video_path: str | Path,
        saved_frame_index: SavedFrameIndex,
        max_time_error_ms: int,
        decode_cache_size: int,
    ) -> None:
        self.video_path = Path(video_path)
        self.saved_frame_index = saved_frame_index
        self.max_time_error_ms = max(0, int(max_time_error_ms))
        self._image_cache = _SavedFrameImageCache(decode_cache_size)
        self._capture: Any | None = None
        self.saved_frame_window_count = 0
        self.video_fallback_window_count = 0
        self.saved_frame_decode_ms = 0.0
        self.video_decode_ms = 0.0

    @property
    def frame_source(self) -> str:
        if self.saved_frame_window_count and self.video_fallback_window_count:
            return "hybrid"
        if self.saved_frame_window_count:
            return "saved_frames"
        if self.video_fallback_window_count:
            return "source_video"
        return "none"

    def decode(
        self,
        *,
        center_ms: int,
        range_start_ms: int,
        range_end_ms: int,
        clip_duration_ms: int,
    ) -> DecodedActionWindow | None:
        target_timestamps_ms = _window_sample_timestamps(
            center_ms=center_ms,
            range_start_ms=range_start_ms,
            range_end_ms=range_end_ms,
            clip_duration_ms=clip_duration_ms,
        )
        selected = _select_saved_action_window(
            self.saved_frame_index,
            target_timestamps_ms=target_timestamps_ms,
            center_ms=center_ms,
            max_time_error_ms=self.max_time_error_ms,
        )
        if selected is not None:
            started = time.perf_counter()
            saved = _decode_saved_action_window(selected, self._image_cache)
            self.saved_frame_decode_ms += (time.perf_counter() - started) * 1000.0
            if saved is not None:
                self.saved_frame_window_count += 1
                return DecodedActionWindow(saved[0], saved[1], "saved_frames")

        started = time.perf_counter()
        self.video_fallback_window_count += 1
        decoded = _decode_action_window(
            self._video_capture(),
            center_ms=center_ms,
            range_start_ms=range_start_ms,
            range_end_ms=range_end_ms,
            clip_duration_ms=clip_duration_ms,
        )
        self.video_decode_ms += (time.perf_counter() - started) * 1000.0
        if decoded is None:
            return None
        return DecodedActionWindow(decoded[0], decoded[1], "source_video")

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _video_capture(self) -> Any:
        if self._capture is not None:
            return self._capture
        import cv2

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"could not open video: {self.video_path}")
        self._capture = capture
        return capture


class SlowR50AvaRuntime:
    def __init__(
        self,
        *,
        model_dir: str | Path,
        cache_dir: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.cache_dir = Path(cache_dir or self.model_dir / "cache").expanduser().resolve()
        self.requested_device = str(device or "auto")
        self._model_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self._action_model: Any | None = None
        self._person_model: Any | None = None
        self._torch: Any | None = None
        self._device = "cpu"
        self._model_load_ms = 0.0
        self._supported_actions: dict[int, str] | None = None

    def close(self) -> None:
        with self._inference_lock, self._model_lock:
            self._action_model = None
            self._person_model = None
            self._torch = None

    def warmup(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            paths = verify_model_bundle(self.model_dir)
            supported = self._load_supported_actions(paths["label_map"])
            self._models(paths)
        except Exception as exc:
            return _unavailable(f"Slow R50 AVA warmup failed: {exc.__class__.__name__}: {exc}")
        return {
            "status": "ready",
            "provider_status": "local_slow_r50_ava_ready",
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "device": self._device,
            "supported_action_count": len(supported),
            "model_load_ms": round(self._model_load_ms, 2),
            "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    def supported_actions(self) -> dict[int, str]:
        paths = verify_model_bundle(self.model_dir)
        return dict(self._load_supported_actions(paths["label_map"]))

    def purge_video_cache(self, video_id: str) -> int:
        prefix = _cache_prefix(video_id)
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for path in self.cache_dir.glob(f"{prefix}-*.npz"):
            path.unlink(missing_ok=True)
            removed += 1
        return removed

    def scan(self, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            paths = verify_model_bundle(self.model_dir)
            supported = self._load_supported_actions(paths["label_map"])
        except Exception as exc:
            return _unavailable(f"Slow R50 AVA assets unavailable: {exc.__class__.__name__}: {exc}")

        requested_labels = _requested_labels(args)
        resolved, unresolved = resolve_target_actions(requested_labels, supported)
        supported_payload = [
            {"action_id": action_id, "label": label}
            for action_id, label in sorted(supported.items())
        ]
        if not requested_labels or unresolved:
            warning = (
                "at least one canonical AVA action label is required"
                if not requested_labels
                else "unsupported AVA action label(s): " + ", ".join(unresolved)
            )
            return {
                **_base_result(),
                "status": "unsupported_action",
                "provider_status": "unsupported_action",
                "target_supported": False,
                "requested_labels": requested_labels,
                "unsupported_labels": unresolved,
                "supported_actions": supported_payload,
                "warnings": [warning],
                "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }

        video_path = Path(str(args.get("video_path") or "")).expanduser().resolve()
        if not video_path.is_file():
            return _unavailable(f"source video is missing: {video_path}")

        source_duration_ms = _source_duration_ms(video_path)
        requested_start_ms = max(0, _safe_int(args.get("start_ms"), 0))
        requested_end_ms = _safe_int(args.get("end_ms"), source_duration_ms)
        range_start_ms = min(source_duration_ms, requested_start_ms)
        range_end_ms = min(source_duration_ms, max(0, requested_end_ms))
        scan_stride_ms = max(100, _safe_int(args.get("scan_stride_ms"), DEFAULT_SCAN_STRIDE_MS))
        max_segments = max(1, _safe_int(args.get("max_segments"), 50))
        score_threshold = _clamped_float(
            args.get("score_threshold"), DEFAULT_ACTION_SCORE_THRESHOLD, 0.0, 1.0
        )
        dynamic_threshold_enabled = _bool_with_default(
            args.get("action_dynamic_threshold_enabled"),
            DEFAULT_DYNAMIC_THRESHOLD_ENABLED,
        )
        threshold_policy = (
            DYNAMIC_THRESHOLD_POLICY_VERSION
            if dynamic_threshold_enabled
            else FIXED_THRESHOLD_POLICY_VERSION
        )
        if range_end_ms <= range_start_ms:
            return {
                **_base_result(),
                "status": "succeeded",
                "provider_status": "local_slow_r50_ava_out_of_range",
                "target_supported": True,
                "target_labels": [label for _, label in resolved],
                "supported_actions": supported_payload,
                "score_threshold": score_threshold,
                "threshold_policy": threshold_policy,
                "dynamic_thresholds": [],
                "scan_stride_ms": scan_stride_ms,
                "start_ms": range_start_ms,
                "end_ms": range_start_ms,
                "raw_score_cache_key": "",
                "raw_score_cache_path": "",
                "raw_score_cache_hit": False,
                "force_refresh": _truthy(args.get("force_refresh")),
                "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "warnings": ["requested range does not overlap the source video"],
            }
        cache_key = build_raw_cache_key(
            {
                **args,
                "video_path": str(video_path),
                "start_ms": range_start_ms,
                "end_ms": range_end_ms,
                "scan_stride_ms": scan_stride_ms,
            }
        )
        cache_path = self.cache_dir / f"{_cache_prefix(str(args.get('video_id') or 'video'))}-{cache_key}.npz"
        force_refresh = _truthy(args.get("force_refresh"))

        raw: RawAvaDetections | None = None
        if not force_refresh:
            raw = _load_raw_cache(cache_path)
        if raw is None:
            try:
                raw = self._infer_raw(
                    video_path=video_path,
                    range_start_ms=range_start_ms,
                    range_end_ms=range_end_ms,
                    scan_stride_ms=scan_stride_ms,
                    args=args,
                    paths=paths,
                )
                raw.cache_path = str(cache_path)
                _save_raw_cache(cache_path, raw)
            except Exception as exc:
                _raise_if_cancelled(args.get("_cancellation_token"))
                return {
                    **_base_result(),
                    "status": "failed",
                    "provider_status": "local_slow_r50_ava_failed",
                    "target_supported": True,
                    "target_labels": [label for _, label in resolved],
                    "supported_actions": supported_payload,
                    "warnings": [f"Slow R50 AVA inference failed: {exc.__class__.__name__}: {exc}"],
                    "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
                }

        frames = [item for item in (args.get("frames") or []) if isinstance(item, dict)]
        postprocessed = postprocess_action_detections(
            raw=raw,
            targets=resolved,
            frames=frames,
            score_threshold=score_threshold,
            range_start_ms=range_start_ms,
            range_end_ms=range_end_ms,
            scan_stride_ms=scan_stride_ms,
            max_segments=max_segments,
            dynamic_threshold_enabled=dynamic_threshold_enabled,
            relative_coefficient=args.get(
                "action_dynamic_relative_coefficient",
                DEFAULT_DYNAMIC_RELATIVE_COEFFICIENT,
            ),
            absolute_floor=args.get(
                "action_dynamic_absolute_floor",
                DEFAULT_DYNAMIC_ABSOLUTE_FLOOR,
            ),
            background_mad_multiplier=args.get(
                "action_dynamic_background_mad_multiplier",
                DEFAULT_DYNAMIC_BACKGROUND_MAD_MULTIPLIER,
            ),
            isolated_peak_margin=args.get(
                "action_dynamic_isolated_peak_margin",
                DEFAULT_DYNAMIC_ISOLATED_PEAK_MARGIN,
            ),
        )
        detections = postprocessed["detections"]
        segments = postprocessed["segments"]
        evidence_frames = _compact_evidence_frames(detections)
        top_predictions = _aggregate_top_predictions(raw.scores, supported, limit=10)
        confidence = max((float(item["confidence"]) for item in detections), default=0.0)
        warnings = list(postprocessed["warnings"])
        if raw.timestamps_ms.size == 0:
            warnings.append("no person detections were available for AVA action inference")
        elif not detections:
            if postprocessed["threshold_policy"] == DYNAMIC_THRESHOLD_POLICY_VERSION:
                warnings.append(
                    "no requested action score passed threshold and temporal confirmation"
                )
            else:
                warnings.append("no requested action score crossed the configured threshold")

        return {
            **_base_result(),
            "status": "succeeded",
            "provider_status": "local_slow_r50_ava_cache" if raw.cache_hit else "local_slow_r50_ava",
            "target_supported": True,
            "target_labels": [label for _, label in resolved],
            "supported_actions": supported_payload,
            "detections": detections,
            "actions": segments,
            "candidate_segments": segments,
            "top_predictions": top_predictions,
            "evidence_frames": evidence_frames,
            "processed_frames": raw.window_count * 4,
            "image_count": raw.window_count,
            "window_count": raw.window_count,
            "frame_source": raw.frame_source,
            "saved_frame_window_count": raw.saved_frame_window_count,
            "video_fallback_window_count": raw.video_fallback_window_count,
            "confidence": confidence,
            "score_threshold": score_threshold,
            "threshold_policy": postprocessed["threshold_policy"],
            "dynamic_thresholds": postprocessed["dynamic_thresholds"],
            "scan_stride_ms": scan_stride_ms,
            "start_ms": range_start_ms,
            "end_ms": range_end_ms,
            "raw_score_cache_key": cache_key,
            "raw_score_cache_path": raw.cache_path,
            "raw_score_cache_hit": raw.cache_hit,
            "force_refresh": force_refresh,
            "model_load_ms": round(0.0 if raw.cache_hit else raw.model_load_ms, 2),
            "decode_ms": round(0.0 if raw.cache_hit else raw.decode_ms, 2),
            "saved_frame_decode_ms": round(raw.saved_frame_decode_ms, 2),
            "video_decode_ms": round(raw.video_decode_ms, 2),
            "person_detection_ms": round(0.0 if raw.cache_hit else raw.person_detection_ms, 2),
            "action_inference_ms": round(0.0 if raw.cache_hit else raw.action_inference_ms, 2),
            "cache_load_ms": round(raw.cache_load_ms, 2),
            "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "runtime": dependency_diagnostics(("torch", "torchvision", "pytorchvideo", "cv2")),
            "warnings": warnings,
        }

    def _load_supported_actions(self, path: Path) -> dict[int, str]:
        if self._supported_actions is None:
            self._supported_actions = parse_ava_label_map(path.read_text(encoding="utf-8"))
        return self._supported_actions

    def _models(self, paths: dict[str, Path]) -> tuple[Any, Any, Any, str]:
        with self._model_lock:
            if self._action_model is not None and self._person_model is not None:
                return self._torch, self._action_model, self._person_model, self._device
            started = time.perf_counter()
            import torch
            from pytorchvideo.models.hub import slow_r50_detection
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large

            device = self.requested_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            action_model = slow_r50_detection(pretrained=False)
            action_checkpoint = torch.load(
                paths["action_model"], map_location="cpu", weights_only=False
            )
            action_model.load_state_dict(action_checkpoint["model_state"])
            person_model = ssdlite320_mobilenet_v3_large(
                weights=None,
                weights_backbone=None,
            )
            person_state = torch.load(paths["person_model"], map_location="cpu", weights_only=True)
            person_model.load_state_dict(person_state)
            self._action_model = action_model.eval().to(device)
            self._person_model = person_model.eval().to(device)
            self._torch = torch
            self._device = device
            self._model_load_ms = (time.perf_counter() - started) * 1000.0
            return torch, self._action_model, self._person_model, device

    def _infer_raw(
        self,
        *,
        video_path: Path,
        range_start_ms: int,
        range_end_ms: int,
        scan_stride_ms: int,
        args: dict[str, Any],
        paths: dict[str, Path],
    ) -> RawAvaDetections:
        torch, action_model, person_model, device = self._models(paths)
        batch_size = max(1, _safe_int(args.get("action_batch_size"), 8))
        person_threshold = _clamped_float(
            args.get("person_score_threshold"), DEFAULT_PERSON_SCORE_THRESHOLD, 0.0, 1.0
        )
        max_people = max(1, _safe_int(args.get("max_people_per_frame"), 12))
        clip_duration_ms = max(
            500, _safe_int(args.get("action_clip_duration_ms"), DEFAULT_CLIP_DURATION_MS)
        )
        centers = _scan_timestamps(range_start_ms, range_end_ms, scan_stride_ms)
        cancellation_token = args.get("_cancellation_token")
        timestamps: list[int] = []
        boxes: list[list[float]] = []
        score_rows: list[np.ndarray] = []
        person_ms = 0.0
        action_ms = 0.0
        decoder = _HybridActionWindowDecoder(
            video_path=video_path,
            saved_frame_index=_build_saved_frame_index(
                item for item in (args.get("frames") or []) if isinstance(item, dict)
            ),
            max_time_error_ms=max(
                0,
                _safe_int(
                    args.get("action_saved_frame_max_time_error_ms"),
                    DEFAULT_SAVED_FRAME_MAX_TIME_ERROR_MS,
                ),
            ),
            decode_cache_size=max(
                1,
                _safe_int(
                    args.get("action_saved_frame_decode_cache_size"),
                    DEFAULT_SAVED_FRAME_DECODE_CACHE_SIZE,
                ),
            ),
        )
        try:
            with self._inference_lock:
                for offset in range(0, len(centers), batch_size):
                    _raise_if_cancelled(cancellation_token)
                    batch_centers = centers[offset : offset + batch_size]
                    decoded = [
                        decoder.decode(
                            center_ms=center_ms,
                            range_start_ms=range_start_ms,
                            range_end_ms=range_end_ms,
                            clip_duration_ms=clip_duration_ms,
                        )
                        for center_ms in batch_centers
                    ]
                    valid = [(center, item) for center, item in zip(batch_centers, decoded) if item]
                    if not valid:
                        continue
                    clips = [_preprocess_action_clip(torch, item.frames) for _, item in valid]
                    keyframes = [
                        torch.from_numpy(item.keyframe).permute(2, 0, 1).float().div(255.0).to(device)
                        for _, item in valid
                    ]
                    person_started = time.perf_counter()
                    with torch.inference_mode():
                        person_outputs = person_model(keyframes)
                    person_ms += (time.perf_counter() - person_started) * 1000.0

                    roi_rows: list[Any] = []
                    roi_metadata: list[tuple[int, int, int, list[float]]] = []
                    for batch_index, ((center_ms, item), output, clip_tensor) in enumerate(
                        zip(valid, person_outputs, clips)
                    ):
                        keyframe = item.keyframe
                        keep = (output["labels"] == 1) & (output["scores"] >= person_threshold)
                        person_boxes = output["boxes"][keep][:max_people]
                        scale_x = float(clip_tensor.shape[3]) / max(1.0, float(keyframe.shape[1]))
                        scale_y = float(clip_tensor.shape[2]) / max(1.0, float(keyframe.shape[0]))
                        for person_index, person_box in enumerate(person_boxes):
                            original_box = person_box.detach().cpu().tolist()
                            scaled = person_box.clone()
                            scaled[[0, 2]] *= scale_x
                            scaled[[1, 3]] *= scale_y
                            roi_rows.append(
                                torch.cat(
                                    [
                                        torch.tensor([float(batch_index)], device=device),
                                        scaled.to(device),
                                    ]
                                )
                            )
                            roi_metadata.append(
                                (batch_index, person_index, int(center_ms), [float(v) for v in original_box])
                            )
                    if not roi_rows:
                        continue
                    clip_batch = torch.stack(clips).to(device)
                    rois = torch.stack(roi_rows)
                    action_started = time.perf_counter()
                    with torch.inference_mode():
                        batch_scores = action_model(clip_batch, rois)
                    action_ms += (time.perf_counter() - action_started) * 1000.0
                    for metadata, score_row in zip(roi_metadata, batch_scores.detach().cpu().numpy()):
                        _, _, center_ms, original_box = metadata
                        timestamps.append(center_ms)
                        boxes.append(original_box)
                        score_rows.append(np.asarray(score_row, dtype=np.float32))
        finally:
            decoder.close()

        return RawAvaDetections(
            timestamps_ms=np.asarray(timestamps, dtype=np.int64),
            boxes=np.asarray(boxes, dtype=np.float32).reshape((-1, 4)),
            scores=np.asarray(score_rows, dtype=np.float32).reshape((-1, 80)),
            window_count=len(centers),
            decode_ms=decoder.saved_frame_decode_ms + decoder.video_decode_ms,
            person_detection_ms=person_ms,
            action_inference_ms=action_ms,
            model_load_ms=self._model_load_ms,
            frame_source=decoder.frame_source,
            saved_frame_window_count=decoder.saved_frame_window_count,
            video_fallback_window_count=decoder.video_fallback_window_count,
            saved_frame_decode_ms=decoder.saved_frame_decode_ms,
            video_decode_ms=decoder.video_decode_ms,
        )


def parse_ava_label_map(text: str) -> dict[int, str]:
    labels: dict[int, str] = {}
    for block in re.findall(r"item\s*\{(.*?)\}", text, flags=re.DOTALL):
        name = re.search(r'name\s*:\s*"([^"]+)"', block)
        action_id = re.search(r"id\s*:\s*(\d+)", block)
        if name and action_id:
            labels[int(action_id.group(1))] = name.group(1).strip()
    if not labels:
        raise ValueError("AVA label map has no actions")
    return labels


def resolve_target_actions(
    requested: Iterable[str],
    supported: dict[int, str],
) -> tuple[list[tuple[int, str]], list[str]]:
    supported_forms = {
        action_id: _label_forms(label)
        for action_id, label in supported.items()
    }
    resolved: list[tuple[int, str]] = []
    unresolved: list[str] = []
    seen: set[int] = set()
    for raw_value in requested:
        value = str(raw_value or "").strip()
        if not value:
            continue
        query_forms = _label_forms(value)
        exact = [
            action_id
            for action_id, forms in supported_forms.items()
            if query_forms.intersection(forms)
        ]
        if len(exact) == 1:
            action_id = exact[0]
        else:
            ranked = sorted(
                (
                    (
                        max(
                            SequenceMatcher(None, query, candidate).ratio()
                            for query in query_forms
                            for candidate in forms
                        ),
                        action_id,
                    )
                    for action_id, forms in supported_forms.items()
                ),
                reverse=True,
            )
            best_score, action_id = ranked[0]
            second_score = ranked[1][0] if len(ranked) > 1 else 0.0
            if best_score < 0.72 or best_score - second_score < 0.03:
                unresolved.append(value)
                continue
        if action_id not in seen:
            resolved.append((action_id, supported[action_id]))
            seen.add(action_id)
    return resolved, unresolved


def associate_saved_frame(timestamp_ms: int, frames: list[dict[str, Any]]) -> dict[str, Any]:
    available = [
        item
        for item in frames
        if isinstance(item, dict) and item.get("timestamp_ms") is not None
    ]
    if not available:
        return {
            "frame_id": "",
            "timestamp_ms": int(timestamp_ms),
            "model_timestamp_ms": int(timestamp_ms),
            "storage_key": "",
        }
    nearest = min(
        available,
        key=lambda item: (
            abs(_safe_int(item.get("timestamp_ms"), 0) - int(timestamp_ms)),
            _safe_int(item.get("timestamp_ms"), 0),
        ),
    )
    return {
        "frame_id": str(nearest.get("frame_id") or nearest.get("id") or ""),
        "timestamp_ms": _safe_int(nearest.get("timestamp_ms"), timestamp_ms),
        "model_timestamp_ms": int(timestamp_ms),
        "storage_key": str(nearest.get("storage_key") or ""),
        "image_path": str(nearest.get("image_path") or ""),
    }


def compute_dynamic_action_threshold(
    scores: Iterable[Any],
    *,
    requested_threshold: Any,
    relative_coefficient: Any = DEFAULT_DYNAMIC_RELATIVE_COEFFICIENT,
    absolute_floor: Any = DEFAULT_DYNAMIC_ABSOLUTE_FLOOR,
    background_mad_multiplier: Any = DEFAULT_DYNAMIC_BACKGROUND_MAD_MULTIPLIER,
) -> dict[str, Any]:
    values = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    finite_values = values[np.isfinite(values)]
    finite_score_count = int(finite_values.size)
    non_finite_score_count = int(values.size - finite_values.size)
    normalized_requested_threshold = _finite_clamped_float(
        requested_threshold,
        DEFAULT_ACTION_SCORE_THRESHOLD,
        0.0,
        1.0,
    )
    normalized_absolute_floor = _finite_clamped_float(
        absolute_floor,
        DEFAULT_DYNAMIC_ABSOLUTE_FLOOR,
        0.0,
        1.0,
    )
    normalized_relative_coefficient = _finite_clamped_float(
        relative_coefficient,
        DEFAULT_DYNAMIC_RELATIVE_COEFFICIENT,
        0.0,
        1.0,
    )
    normalized_mad_multiplier = _finite_clamped_float(
        background_mad_multiplier,
        DEFAULT_DYNAMIC_BACKGROUND_MAD_MULTIPLIER,
        0.0,
        MAX_DYNAMIC_BACKGROUND_MAD_MULTIPLIER,
    )
    requested_floor = max(normalized_requested_threshold, normalized_absolute_floor)

    if finite_score_count:
        max_score = float(np.max(finite_values))
        median_score = float(np.median(finite_values))
        median_absolute_deviation = float(
            np.median(np.abs(finite_values - median_score))
        )
        relative_threshold = max_score * normalized_relative_coefficient
        background_threshold = median_score + (
            normalized_mad_multiplier * 1.4826 * median_absolute_deviation
        )
    else:
        max_score = 0.0
        median_score = 0.0
        median_absolute_deviation = 0.0
        relative_threshold = 0.0
        background_threshold = 0.0

    effective_threshold = min(
        1.0,
        max(0.0, requested_floor, relative_threshold, background_threshold),
    )
    return {
        "eligible": bool(finite_score_count and max_score >= requested_floor),
        "finite_score_count": finite_score_count,
        "non_finite_score_count": non_finite_score_count,
        "max_score": max_score,
        "median_score": median_score,
        "median_absolute_deviation": median_absolute_deviation,
        "requested_threshold": normalized_requested_threshold,
        "absolute_floor": normalized_absolute_floor,
        "relative_coefficient": normalized_relative_coefficient,
        "background_mad_multiplier": normalized_mad_multiplier,
        "requested_floor": requested_floor,
        "relative_threshold": relative_threshold,
        "background_threshold": background_threshold,
        "effective_threshold": effective_threshold,
    }


def postprocess_action_detections(
    *,
    raw: RawAvaDetections,
    targets: list[tuple[int, str]],
    frames: list[dict[str, Any]],
    score_threshold: Any,
    range_start_ms: int,
    range_end_ms: int,
    scan_stride_ms: int,
    max_segments: int,
    dynamic_threshold_enabled: Any = DEFAULT_DYNAMIC_THRESHOLD_ENABLED,
    relative_coefficient: Any = DEFAULT_DYNAMIC_RELATIVE_COEFFICIENT,
    absolute_floor: Any = DEFAULT_DYNAMIC_ABSOLUTE_FLOOR,
    background_mad_multiplier: Any = DEFAULT_DYNAMIC_BACKGROUND_MAD_MULTIPLIER,
    isolated_peak_margin: Any = DEFAULT_DYNAMIC_ISOLATED_PEAK_MARGIN,
) -> dict[str, Any]:
    normalized_score_threshold = _finite_clamped_float(
        score_threshold,
        DEFAULT_ACTION_SCORE_THRESHOLD,
        0.0,
        1.0,
    )
    dynamic_enabled = _bool_with_default(
        dynamic_threshold_enabled,
        DEFAULT_DYNAMIC_THRESHOLD_ENABLED,
    )
    if not dynamic_enabled:
        detections = _target_detections(
            raw,
            targets,
            normalized_score_threshold,
            frames,
        )
        return {
            "detections": detections,
            "segments": merge_action_detections(
                detections,
                range_start_ms=range_start_ms,
                range_end_ms=range_end_ms,
                scan_stride_ms=scan_stride_ms,
                max_segments=max_segments,
            ),
            "threshold_policy": FIXED_THRESHOLD_POLICY_VERSION,
            "dynamic_thresholds": [],
            "warnings": _non_finite_score_warnings(raw, targets),
        }

    normalized_isolated_margin = _finite_clamped_float(
        isolated_peak_margin,
        DEFAULT_DYNAMIC_ISOLATED_PEAK_MARGIN,
        0.0,
        1.0,
    )
    confirmed_detections: list[dict[str, Any]] = []
    dynamic_thresholds: list[dict[str, Any]] = []
    warnings: list[str] = []
    rejected_weak_peak_count = 0
    non_finite_score_count = 0

    for action_id, label in targets:
        score_column = _action_score_column(raw, action_id)
        threshold = compute_dynamic_action_threshold(
            score_column,
            requested_threshold=normalized_score_threshold,
            relative_coefficient=relative_coefficient,
            absolute_floor=absolute_floor,
            background_mad_multiplier=background_mad_multiplier,
        )
        action_detections: list[dict[str, Any]] = []
        rejected_for_action = 0
        isolated_threshold = min(
            1.0,
            threshold["effective_threshold"] + normalized_isolated_margin,
        )
        if threshold["eligible"]:
            action_detections = _target_detections(
                raw,
                [(action_id, label)],
                threshold["effective_threshold"],
                frames,
            )
            for group in _group_action_detections(
                action_detections,
                scan_stride_ms=scan_stride_ms,
            ):
                distinct_timestamps = {
                    _safe_int(item.get("timestamp_ms"), 0) for item in group
                }
                peak_score = max(
                    (float(item.get("confidence", 0.0) or 0.0) for item in group),
                    default=0.0,
                )
                if len(distinct_timestamps) >= 2 or peak_score >= isolated_threshold:
                    confirmed_detections.extend(group)
                else:
                    rejected_for_action += 1

        non_finite_score_count += int(threshold["non_finite_score_count"])
        rejected_weak_peak_count += rejected_for_action
        dynamic_thresholds.append(
            {
                "action_id": int(action_id),
                "action": str(label),
                **threshold,
                "isolated_peak_margin": normalized_isolated_margin,
                "isolated_peak_threshold": isolated_threshold,
                "rejected_weak_peak_count": rejected_for_action,
            }
        )

    if non_finite_score_count:
        warnings.append(
            f"ignored {non_finite_score_count} non-finite Slow R50 action score(s)"
        )
    if rejected_weak_peak_count:
        warnings.append(
            f"rejected {rejected_weak_peak_count} weak isolated action peak(s) without temporal support"
        )
    detections = sorted(
        confirmed_detections,
        key=lambda item: (
            _safe_int(item.get("timestamp_ms"), 0),
            -float(item.get("confidence", 0.0)),
        ),
    )
    return {
        "detections": detections,
        "segments": merge_action_detections(
            detections,
            range_start_ms=range_start_ms,
            range_end_ms=range_end_ms,
            scan_stride_ms=scan_stride_ms,
            max_segments=max_segments,
        ),
        "threshold_policy": DYNAMIC_THRESHOLD_POLICY_VERSION,
        "dynamic_thresholds": dynamic_thresholds,
        "warnings": warnings,
    }


def _group_action_detections(
    detections: list[dict[str, Any]],
    *,
    scan_stride_ms: int,
) -> list[list[dict[str, Any]]]:
    gap_limit_ms = max(1, int(round(scan_stride_ms * 1.5)))
    ordered = sorted(
        detections,
        key=lambda item: _safe_int(item.get("timestamp_ms"), 0),
    )
    groups: list[list[dict[str, Any]]] = []
    for item in ordered:
        timestamp_ms = _safe_int(item.get("timestamp_ms"), 0)
        if (
            groups
            and timestamp_ms - _safe_int(groups[-1][-1].get("timestamp_ms"), 0)
            <= gap_limit_ms
        ):
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def merge_action_detections(
    detections: list[dict[str, Any]],
    *,
    range_start_ms: int,
    range_end_ms: int,
    scan_stride_ms: int,
    max_segments: int,
) -> list[dict[str, Any]]:
    by_action: dict[int, list[dict[str, Any]]] = {}
    for detection in detections:
        by_action.setdefault(_safe_int(detection.get("action_id"), 0), []).append(detection)
    padding_ms = max(1, scan_stride_ms // 2)
    segments: list[dict[str, Any]] = []
    for action_id, values in by_action.items():
        for group in _group_action_detections(values, scan_stride_ms=scan_stride_ms):
            timestamps = [_safe_int(item.get("timestamp_ms"), 0) for item in group]
            evidence = _compact_evidence_frames(group)
            frame_ids = list(
                dict.fromkeys(
                    str(item.get("key_frame_id") or "")
                    for item in group
                    if str(item.get("key_frame_id") or "")
                )
            )
            segments.append(
                {
                    "action_id": action_id,
                    "action": str(group[0].get("action") or "unknown"),
                    "start_ms": max(range_start_ms, min(timestamps) - padding_ms),
                    "end_ms": min(range_end_ms, max(timestamps) + padding_ms),
                    "confidence": max(float(item.get("confidence", 0.0) or 0.0) for item in group),
                    "status": "confirmed",
                    "match_status": "confirmed",
                    "confidence_source": "slow_r50_ava",
                    "frame_ids": frame_ids,
                    "evidence_timestamps": timestamps,
                    "evidence_frames": evidence,
                    "description": "Direct Slow R50 AVA person-action detection",
                }
            )
    selected = sorted(segments, key=lambda item: float(item["confidence"]), reverse=True)[:max_segments]
    return sorted(selected, key=lambda item: (_safe_int(item.get("start_ms"), 0), str(item.get("action") or "")))


def build_raw_cache_key(args: dict[str, Any]) -> str:
    path = Path(str(args.get("video_path") or "")).expanduser()
    if path.is_file():
        stat = path.stat()
        source_identity: dict[str, Any] = {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    else:
        source_identity = {"path": str(path)}
    fingerprint = {
        "kind": "slow_r50_ava_raw_scores",
        "media_fingerprint": str(args.get("media_fingerprint") or ""),
        "source": source_identity,
        "start_ms": _safe_int(args.get("start_ms"), 0),
        "end_ms": _safe_int(args.get("end_ms"), 0),
        "scan_stride_ms": _safe_int(args.get("scan_stride_ms"), DEFAULT_SCAN_STRIDE_MS),
        "clip_duration_ms": _safe_int(args.get("action_clip_duration_ms"), DEFAULT_CLIP_DURATION_MS),
        "person_score_threshold": _clamped_float(
            args.get("person_score_threshold"), DEFAULT_PERSON_SCORE_THRESHOLD, 0.0, 1.0
        ),
        "max_people_per_frame": _safe_int(args.get("max_people_per_frame"), 12),
        "frame_set_id": str(args.get("frame_set_id") or ""),
        "saved_frame_index_fingerprint": _saved_frame_index_fingerprint(args.get("frames") or []),
        "saved_frame_max_time_error_ms": max(
            0,
            _safe_int(
                args.get("action_saved_frame_max_time_error_ms"),
                DEFAULT_SAVED_FRAME_MAX_TIME_ERROR_MS,
            ),
        ),
        "saved_frame_decode_cache_size": max(
            1,
            _safe_int(
                args.get("action_saved_frame_decode_cache_size"),
                DEFAULT_SAVED_FRAME_DECODE_CACHE_SIZE,
            ),
        ),
        "saved_frame_policy_version": SAVED_FRAME_POLICY_VERSION,
        "action_model_sha256": SLOW_R50_AVA_ARTIFACTS["action_model"].sha256,
        "person_model_sha256": SLOW_R50_AVA_ARTIFACTS["person_model"].sha256,
        "preprocessing_version": PREPROCESSING_VERSION,
    }
    payload = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _saved_frame_index_fingerprint(frames: Iterable[Any]) -> str:
    identity: list[dict[str, Any]] = []
    for item in frames:
        if not isinstance(item, dict) or item.get("timestamp_ms") is None:
            continue
        storage_key = str(item.get("storage_key") or "")
        identity.append(
            {
                "frame_id": str(item.get("frame_id") or item.get("id") or ""),
                "timestamp_ms": _safe_int(item.get("timestamp_ms"), 0),
                "storage_key": storage_key,
                "path_identity": storage_key or str(item.get("image_path") or ""),
            }
        )
    identity.sort(
        key=lambda item: (
            item["timestamp_ms"],
            item["frame_id"],
            item["path_identity"],
        )
    )
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _target_detections(
    raw: RawAvaDetections,
    targets: list[tuple[int, str]],
    score_threshold: float,
    frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    person_counts: dict[int, int] = {}
    for row_index, timestamp_value in enumerate(raw.timestamps_ms.tolist()):
        timestamp_ms = int(timestamp_value)
        person_index = person_counts.get(timestamp_ms, 0)
        person_counts[timestamp_ms] = person_index + 1
        evidence = associate_saved_frame(timestamp_ms, frames)
        for action_id, label in targets:
            if not 1 <= int(action_id) <= raw.scores.shape[1]:
                continue
            score = float(raw.scores[row_index, action_id - 1])
            if not math.isfinite(score) or score < score_threshold:
                continue
            detections.append(
                {
                    "action_id": action_id,
                    "action": label,
                    "timestamp_ms": timestamp_ms,
                    "confidence": score,
                    "person_index": person_index,
                    "person_bbox": [round(float(value), 3) for value in raw.boxes[row_index].tolist()],
                    "key_frame_id": evidence["frame_id"],
                    "key_frame_timestamp_ms": evidence["timestamp_ms"],
                    "evidence_frame_ids": [evidence["frame_id"]] if evidence["frame_id"] else [],
                    "evidence_frames": [evidence],
                    "status": "confirmed",
                }
            )
    return sorted(
        detections,
        key=lambda item: (_safe_int(item.get("timestamp_ms"), 0), -float(item.get("confidence", 0.0))),
    )


def _action_score_column(raw: RawAvaDetections, action_id: int) -> np.ndarray:
    column_index = int(action_id) - 1
    if raw.scores.ndim != 2 or not 0 <= column_index < raw.scores.shape[1]:
        return np.asarray([], dtype=np.float64)
    return np.asarray(raw.scores[:, column_index], dtype=np.float64)


def _non_finite_score_warnings(
    raw: RawAvaDetections,
    targets: list[tuple[int, str]],
) -> list[str]:
    count = sum(
        int(np.count_nonzero(~np.isfinite(_action_score_column(raw, action_id))))
        for action_id, _ in targets
    )
    if not count:
        return []
    return [f"ignored {count} non-finite Slow R50 action score(s)"]


def _aggregate_top_predictions(
    scores: np.ndarray,
    labels: dict[int, str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    if scores.size == 0:
        return []
    finite_scores = np.where(np.isfinite(scores), scores, -np.inf)
    maxima = np.max(finite_scores, axis=0)
    ranked = sorted(
        (
            (float(maxima[action_id - 1]), action_id, label)
            for action_id, label in labels.items()
            if math.isfinite(float(maxima[action_id - 1]))
        ),
        reverse=True,
    )[:limit]
    return [
        {"rank": rank, "action_id": action_id, "label": label, "action": label, "confidence": score}
        for rank, (score, action_id, label) in enumerate(ranked, start=1)
    ]


def _compact_evidence_frames(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item in items:
        nested = item.get("evidence_frames") if isinstance(item.get("evidence_frames"), list) else []
        if nested:
            candidates = nested
        else:
            candidates = [
                {
                    "frame_id": str(item.get("key_frame_id") or ""),
                    "timestamp_ms": _safe_int(item.get("timestamp_ms"), 0),
                    "model_timestamp_ms": _safe_int(item.get("timestamp_ms"), 0),
                }
            ]
        for candidate in candidates:
            frame_id = str(candidate.get("frame_id") or "")
            timestamp_ms = _safe_int(candidate.get("timestamp_ms"), 0)
            key = (frame_id, timestamp_ms)
            if key in seen:
                continue
            seen.add(key)
            result.append(
                {
                    "frame_id": frame_id,
                    "timestamp_ms": timestamp_ms,
                    "model_timestamp_ms": _safe_int(
                        candidate.get("model_timestamp_ms"), timestamp_ms
                    ),
                    "storage_key": str(candidate.get("storage_key") or ""),
                }
            )
    return sorted(result, key=lambda item: item["timestamp_ms"])


def _build_saved_frame_index(frames: Iterable[dict[str, Any]]) -> SavedFrameIndex:
    normalized: list[dict[str, Any]] = []
    for item in frames:
        if not isinstance(item, dict) or item.get("timestamp_ms") is None:
            continue
        image_path = str(item.get("image_path") or "").strip()
        if not image_path:
            continue
        normalized.append(
            {
                "frame_id": str(item.get("frame_id") or item.get("id") or ""),
                "timestamp_ms": _safe_int(item.get("timestamp_ms"), 0),
                "image_path": image_path,
                "storage_key": str(item.get("storage_key") or ""),
            }
        )
    normalized.sort(
        key=lambda item: (
            item["timestamp_ms"],
            _saved_frame_identity(item),
        )
    )
    return SavedFrameIndex(
        timestamps_ms=tuple(item["timestamp_ms"] for item in normalized),
        frames=tuple(normalized),
    )


def _select_saved_action_window(
    index: SavedFrameIndex,
    *,
    target_timestamps_ms: Iterable[int],
    center_ms: int,
    max_time_error_ms: int,
) -> dict[str, Any] | None:
    targets = [int(value) for value in target_timestamps_ms]
    tolerance = max(0, int(max_time_error_ms))
    if len(targets) != 4 or not index.frames:
        return None

    selected = [_nearest_saved_frame(index, target) for target in targets]
    if any(item is None for item in selected):
        return None
    clip_frames = [item for item in selected if item is not None]
    if any(
        abs(int(frame["timestamp_ms"]) - target) > tolerance
        for frame, target in zip(clip_frames, targets)
    ):
        return None
    identities = [_saved_frame_identity(item) for item in clip_frames]
    timestamps = [int(item["timestamp_ms"]) for item in clip_frames]
    if len(set(identities)) != len(clip_frames):
        return None
    if any(current >= following for current, following in zip(timestamps, timestamps[1:])):
        return None
    for selected_gap, target_gap in zip(
        (following - current for current, following in zip(timestamps, timestamps[1:])),
        (following - current for current, following in zip(targets, targets[1:])),
    ):
        if selected_gap > max(0, target_gap) + (2 * tolerance):
            return None

    keyframe = _nearest_saved_frame(index, int(center_ms))
    if keyframe is None or abs(int(keyframe["timestamp_ms"]) - int(center_ms)) > tolerance:
        return None
    return {
        "clip_frames": clip_frames,
        "keyframe": keyframe,
        "target_timestamps_ms": targets,
        "center_ms": int(center_ms),
    }


def _nearest_saved_frame(index: SavedFrameIndex, timestamp_ms: int) -> dict[str, Any] | None:
    if not index.frames:
        return None
    target = int(timestamp_ms)
    position = bisect_left(index.timestamps_ms, target)
    candidate_indexes = [
        candidate
        for candidate in (position - 1, position)
        if 0 <= candidate < len(index.frames)
    ]
    selected_index = min(
        candidate_indexes,
        key=lambda candidate: (
            abs(index.timestamps_ms[candidate] - target),
            index.timestamps_ms[candidate],
            candidate,
        ),
    )
    return index.frames[selected_index]


def _saved_frame_identity(frame: dict[str, Any]) -> str:
    return str(frame.get("frame_id") or frame.get("image_path") or "")


def _decode_saved_action_window(
    selected: dict[str, Any],
    image_cache: _SavedFrameImageCache,
) -> tuple[list[np.ndarray], np.ndarray] | None:
    frames: list[np.ndarray] = []
    for frame in selected["clip_frames"]:
        image = image_cache.read(str(frame["image_path"]))
        if image is None:
            return None
        frames.append(image)
    keyframe = image_cache.read(str(selected["keyframe"]["image_path"]))
    if keyframe is None:
        return None
    return frames, keyframe


def _decode_action_window(
    capture: Any,
    *,
    center_ms: int,
    range_start_ms: int,
    range_end_ms: int,
    clip_duration_ms: int,
) -> tuple[list[np.ndarray], np.ndarray] | None:
    frames: list[np.ndarray] = []
    for timestamp_ms in _window_sample_timestamps(
        center_ms=center_ms,
        range_start_ms=range_start_ms,
        range_end_ms=range_end_ms,
        clip_duration_ms=clip_duration_ms,
    ):
        frame = _read_rgb_frame(capture, timestamp_ms)
        if frame is None:
            return None
        frames.append(frame)
    last_ms = max(range_start_ms, range_end_ms - 1)
    keyframe = _read_rgb_frame(capture, min(last_ms, max(range_start_ms, int(center_ms))))
    if keyframe is None:
        return None
    return frames, keyframe


def _read_saved_rgb_frame(image_path: Path) -> np.ndarray | None:
    import cv2

    frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _window_sample_timestamps(
    *,
    center_ms: int,
    range_start_ms: int,
    range_end_ms: int,
    clip_duration_ms: int,
) -> list[int]:
    lower = max(0, int(range_start_ms))
    upper = max(lower, int(range_end_ms) - 1)
    half = max(1, int(clip_duration_ms)) / 2.0
    return [
        min(upper, max(lower, int(round(timestamp))))
        for timestamp in np.linspace(center_ms - half, center_ms + half, 4)
    ]


def _read_rgb_frame(capture: Any, timestamp_ms: int) -> np.ndarray | None:
    import cv2

    capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp_ms))
    ok, frame_bgr = capture.read()
    if not ok or frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _preprocess_action_clip(torch: Any, frames: list[np.ndarray]) -> Any:
    import cv2

    height, width = frames[0].shape[:2]
    if height <= width:
        resized_height = 256
        resized_width = max(1, int(round(width * 256.0 / max(1, height))))
    else:
        resized_width = 256
        resized_height = max(1, int(round(height * 256.0 / max(1, width))))
    resized = np.stack(
        [cv2.resize(frame, (resized_width, resized_height)) for frame in frames],
        axis=0,
    )
    tensor = torch.from_numpy(resized).permute(3, 0, 1, 2).float().div(255.0)
    mean = torch.tensor([0.45, 0.45, 0.45], dtype=tensor.dtype)[:, None, None, None]
    std = torch.tensor([0.225, 0.225, 0.225], dtype=tensor.dtype)[:, None, None, None]
    return (tensor - mean) / std


def _scan_timestamps(start_ms: int, end_ms: int, stride_ms: int) -> list[int]:
    start = max(0, int(start_ms))
    end = max(start + 1, int(end_ms))
    return list(range(start, end, max(1, int(stride_ms))))


def _source_duration_ms(video_path: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if math.isfinite(fps) and fps > 0 and math.isfinite(frame_count) and frame_count > 0:
            return max(1, int(round(frame_count * 1000.0 / fps)))
        capture.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
        position = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if math.isfinite(position) and position > 0:
            return max(1, int(round(position)))
        raise RuntimeError("video duration is unavailable")
    finally:
        capture.release()


def _save_raw_cache(path: Path, raw: RawAvaDetections) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(
                output,
                timestamps_ms=raw.timestamps_ms.astype(np.int64),
                boxes=raw.boxes.astype(np.float32),
                scores=raw.scores.astype(np.float32),
                window_count=np.asarray([raw.window_count], dtype=np.int64),
                decode_ms=np.asarray([raw.decode_ms], dtype=np.float64),
                person_detection_ms=np.asarray([raw.person_detection_ms], dtype=np.float64),
                action_inference_ms=np.asarray([raw.action_inference_ms], dtype=np.float64),
                model_load_ms=np.asarray([raw.model_load_ms], dtype=np.float64),
                frame_source=np.asarray([raw.frame_source], dtype=np.str_),
                saved_frame_window_count=np.asarray(
                    [raw.saved_frame_window_count], dtype=np.int64
                ),
                video_fallback_window_count=np.asarray(
                    [raw.video_fallback_window_count], dtype=np.int64
                ),
                saved_frame_decode_ms=np.asarray([raw.saved_frame_decode_ms], dtype=np.float64),
                video_decode_ms=np.asarray([raw.video_decode_ms], dtype=np.float64),
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_raw_cache(path: Path) -> RawAvaDetections | None:
    if not path.is_file():
        return None
    started = time.perf_counter()
    try:
        with np.load(path, allow_pickle=False) as payload:
            timestamps = np.asarray(payload["timestamps_ms"], dtype=np.int64)
            boxes = np.asarray(payload["boxes"], dtype=np.float32)
            scores = np.asarray(payload["scores"], dtype=np.float32)
            if (
                timestamps.ndim != 1
                or boxes.shape != (timestamps.shape[0], 4)
                or scores.shape != (timestamps.shape[0], 80)
            ):
                return None
            return RawAvaDetections(
                timestamps_ms=timestamps,
                boxes=boxes,
                scores=scores,
                window_count=int(np.asarray(payload["window_count"]).reshape(-1)[0]),
                decode_ms=float(np.asarray(payload["decode_ms"]).reshape(-1)[0]),
                person_detection_ms=float(
                    np.asarray(payload["person_detection_ms"]).reshape(-1)[0]
                ),
                action_inference_ms=float(
                    np.asarray(payload["action_inference_ms"]).reshape(-1)[0]
                ),
                model_load_ms=float(np.asarray(payload["model_load_ms"]).reshape(-1)[0]),
                cache_hit=True,
                cache_path=str(path),
                cache_load_ms=(time.perf_counter() - started) * 1000.0,
                frame_source=str(np.asarray(payload["frame_source"]).reshape(-1)[0]),
                saved_frame_window_count=int(
                    np.asarray(payload["saved_frame_window_count"]).reshape(-1)[0]
                ),
                video_fallback_window_count=int(
                    np.asarray(payload["video_fallback_window_count"]).reshape(-1)[0]
                ),
                saved_frame_decode_ms=float(
                    np.asarray(payload["saved_frame_decode_ms"]).reshape(-1)[0]
                ),
                video_decode_ms=float(np.asarray(payload["video_decode_ms"]).reshape(-1)[0]),
            )
    except (OSError, ValueError, KeyError):
        return None


def _requested_labels(args: dict[str, Any]) -> list[str]:
    raw = args.get("labels") or args.get("target_labels") or args.get("classes")
    if isinstance(raw, str):
        values = [item.strip() for item in raw.split(",")]
    elif isinstance(raw, (list, tuple, set)):
        values = [str(item).strip() for item in raw]
    else:
        text = str(args.get("text") or args.get("query") or "").strip()
        values = [text] if text else []
    return list(dict.fromkeys(item for item in values if item))


def _label_forms(value: str) -> set[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    tokens = [token for token in normalized.split() if token not in {"a", "an", "the", "another", "person"}]
    compact = "".join(tokens)
    stems = [_stem_token(token) for token in tokens]
    forms = {compact, "".join(stems), " ".join(tokens), " ".join(stems)}
    return {form for form in forms if form}


def _stem_token(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token


def _cache_prefix(video_id: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(video_id or "video"))
    return normalized[:80] or "video"


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _safe_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(fallback)


def _clamped_float(value: Any, fallback: float, minimum: float, maximum: float) -> float:
    return _finite_clamped_float(value, fallback, minimum, maximum)


def _finite_clamped_float(
    value: Any,
    fallback: float,
    minimum: float,
    maximum: float,
) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(fallback)
    if not math.isfinite(parsed):
        parsed = float(fallback)
    return min(maximum, max(minimum, parsed))


def _bool_with_default(value: Any, default: bool) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def _raise_if_cancelled(token: Any | None) -> None:
    if token is None:
        return
    callback = getattr(token, "raise_if_cancelled", None)
    if callable(callback):
        callback()


def _base_result() -> dict[str, Any]:
    return {
        "backend": "slow_r50_ava",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "result_scope": "person_action_temporal_segments",
        "localization_supported": True,
        "actions": [],
        "candidate_segments": [],
        "detections": [],
        "top_predictions": [],
        "evidence_frames": [],
        "processed_frames": 0,
        "image_count": 0,
        "window_count": 0,
        "frame_source": "none",
        "saved_frame_window_count": 0,
        "video_fallback_window_count": 0,
        "confidence": 0.0,
        "warnings": [],
    }


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        **_base_result(),
        "status": "provider_unavailable",
        "provider_status": "provider_unavailable",
        "warnings": [reason],
    }
