"""Model-tool identities and media requirements, independent of heavyweight SDKs."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelToolSpec:
    name: str
    description: str
    capability: str
    model_id: str
    input_kind: str
    provider: str
    semantics: str = 'model_observation'


MODEL_TOOLS = (
    ModelToolSpec('detect_objects', 'Detect visible objects in source video frames.', 'object', 'yolo-v8-base-object', 'frames', 'vision'),
    ModelToolSpec('extract_vehicle_features', 'Extract vehicle appearance features.', 'vehicle', 'Reid-Vehicle', 'frames', 'vision'),
    ModelToolSpec('recognize_plate', 'Read visible license plate text.', 'ocr', 'plate-ocr', 'frames', 'vision'),
    ModelToolSpec('classify_sensitive_content', 'Classify sensitive visual content.', 'state', 'nsfw-classification', 'frames', 'vision'),
    ModelToolSpec('detect_faces', 'Detect faces in source frames.', 'face', 'face-detection', 'frames', 'vision'),
    ModelToolSpec('detect_traffic_accident', 'Inspect source frames for traffic accidents.', 'event', 'yolo-v8-traffic-accident', 'frames', 'vision'),
    ModelToolSpec('recognize_ocr', 'Read visible text with the configured OCR endpoint.', 'ocr', 'ch-pt-ocr-v4', 'frames', 'ocr'),
    ModelToolSpec('track_objects', 'Associate detected objects across source timestamps.', 'track', 'bytetrack_v1', 'frames', 'vision'),
    ModelToolSpec('recognize_video_actions', 'Recognize supported person actions with Slow R50 AVA.', 'action', 'slow-r50-ava-v2.2', 'video', 'action'),
    ModelToolSpec('vlm_analyze_clip', 'Analyze a bounded clip using its sampled source frames.', 'vlm', 'configured-vlm', 'frames', 'vlm'),
    ModelToolSpec('transcribe_audio', 'Transcribe source audio using configured ASR or local Vosk.', 'asr', 'configured-asr', 'audio', 'asr', 'reported_speech'),
    ModelToolSpec('detect_keywords', 'Find keywords in the registered source transcript.', 'keyword', 'keyword_rules_v1', 'transcript', 'rules', 'text_matching_only'),
    ModelToolSpec('detect_sound_events', 'Detect audio energy peaks; does not identify sound classes.', 'sound', 'audio_energy_v1', 'audio', 'signal', 'audio_energy_only'),
    ModelToolSpec('audio_visual_fusion', 'Find temporal overlap between prior audio and visual observations.', 'fusion', 'audio_visual_overlap_v1', 'results', 'rules', 'temporal_cooccurrence_only'),
)
MODEL_TOOL_INDEX = {spec.name: spec for spec in MODEL_TOOLS}
