from __future__ import annotations

import pytest

from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.providers.video_providers import dispatch_frame_strategy
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from tests.preprocessing.test_scan_manifest import make_policy


class StubStrategy:
    def __init__(self, name: str) -> None:
        self.name = name

    def extract(self, segment, snapshot, scan_manifest):  # pragma: no cover - dispatch only
        raise AssertionError("not called")


def registry() -> tuple[FrameStrategyRegistry, StubStrategy, StubStrategy]:
    fps_change = StubStrategy("fps_change")
    curvestream = StubStrategy("curvestream")
    return (
        FrameStrategyRegistry(
            {"fps_change": fps_change, "curvestream": curvestream}
        ),
        fps_change,
        curvestream,
    )


def test_explicit_fps_change_is_not_rewritten_to_curvestream() -> None:
    strategies, fps_change, _ = registry()
    snapshot = make_policy(frame_sampling_method="fps_change")

    strategy, effective = dispatch_frame_strategy(
        "fps_change",
        snapshot,
        registry=strategies,
        curvestream_available=True,
    )

    assert strategy is fps_change
    assert effective.requested_strategy_name == "fps_change"
    assert effective.effective_strategy_name == "fps_change"
    assert effective.fallback_reason is None
    assert effective.attempt_reusable


def test_unavailable_curvestream_requires_explicit_fallback() -> None:
    strategies, _, _ = registry()
    snapshot = make_policy(frame_sampling_method="curvestream")

    with pytest.raises(ContractError) as exc_info:
        dispatch_frame_strategy(
            "curvestream",
            snapshot,
            registry=strategies,
            curvestream_available=False,
        )

    assert exc_info.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert exc_info.value.details["reason_code"] == "curvestream_unavailable"


def test_fallback_changes_effective_profile_and_checkpoint_identity() -> None:
    strategies, fps_change, _ = registry()
    fallback_snapshot = make_policy(
        frame_sampling_method="curvestream",
        frame_strategy_fallback="explicit_fps_change",
    )
    direct_snapshot = make_policy(frame_sampling_method="fps_change")

    fallback_strategy, fallback = dispatch_frame_strategy(
        "curvestream",
        fallback_snapshot,
        registry=strategies,
        curvestream_available=False,
    )
    direct_strategy, direct = dispatch_frame_strategy(
        "fps_change",
        direct_snapshot,
        registry=strategies,
        curvestream_available=False,
    )

    assert fallback_strategy is fps_change
    assert direct_strategy is fps_change
    assert fallback.effective_strategy_name == "fps_change"
    assert fallback.fallback_reason == "curvestream_unavailable"
    assert not fallback.attempt_reusable
    assert fallback.effective_profile_hash != direct.effective_profile_hash
    assert fallback.checkpoint_identity != direct.checkpoint_identity

