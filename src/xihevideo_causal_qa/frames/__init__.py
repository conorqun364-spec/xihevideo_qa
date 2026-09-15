"""Production frame extraction strategies."""

from xihevideo_causal_qa.frames.contracts import (
    DecodedFrame,
    DiscardedFrame,
    FrameSelection,
    FrameSelectionBatch,
    FrameSource,
    FrameStrategy,
    SegmentFrameDecoder,
    SyntheticFrameDecoder,
)
from xihevideo_causal_qa.frames.curvestream_strategy import CurveStreamStrategy
from xihevideo_causal_qa.frames.fps_change_strategy import FpsChangeStrategy
from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry

__all__ = [
    "DecodedFrame",
    "DiscardedFrame",
    "CurveStreamStrategy",
    "FpsChangeStrategy",
    "FrameSelection",
    "FrameSelectionBatch",
    "FrameSource",
    "FrameStrategy",
    "FrameStrategyRegistry",
    "SegmentFrameDecoder",
    "SyntheticFrameDecoder",
]
