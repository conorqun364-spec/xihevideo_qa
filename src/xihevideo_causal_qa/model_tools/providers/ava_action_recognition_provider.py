from __future__ import annotations

from typing import Any

from .slow_r50_ava_runtime import SlowR50AvaRuntime


class AvaActionRecognitionProvider:
    def __init__(self, *, runtime: SlowR50AvaRuntime) -> None:
        self.runtime = runtime

    def warmup(self, _args: dict[str, Any] | None = None) -> dict[str, Any]:
        return dict(self.runtime.warmup())

    def close(self) -> None:
        self.runtime.close()

    def purge_video_cache(self, video_id: str) -> int:
        return int(self.runtime.purge_video_cache(video_id))

    def recognize_video_actions(self, args: dict[str, Any]) -> dict[str, Any]:
        direct_args = dict(args)
        for key in (
            "backend",
            "cached_frame_scores",
            "cached_frame_score_cache_id",
            "clip_model_name",
            "negative_labels",
            "prompt_template",
            "temporal_confirmation",
        ):
            direct_args.pop(key, None)
        return dict(self.runtime.scan(direct_args))

