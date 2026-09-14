"""Provider-facing adapters used by the standalone processing pipeline."""


def __getattr__(name: str) -> object:
    if name in {
        "CurveDecision",
        "CurveState",
        "CurveStreamProfile",
        "CurveStreamSampler",
    }:
        from xihevideo_causal_qa.providers import curvestream_sampler

        return getattr(curvestream_sampler, name)
    if name in {"EffectiveStrategy", "dispatch_frame_strategy"}:
        from xihevideo_causal_qa.providers import video_providers

        return getattr(video_providers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CurveDecision",
    "CurveState",
    "CurveStreamProfile",
    "CurveStreamSampler",
    "EffectiveStrategy",
    "dispatch_frame_strategy",
]
