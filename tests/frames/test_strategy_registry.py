from __future__ import annotations

import pytest

from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class StubStrategy:
    def extract(self, segment, snapshot, scan_manifest):  # pragma: no cover - registry only
        raise AssertionError("not called")


def test_registry_accepts_only_fps_change_and_curvestream() -> None:
    fps_change = StubStrategy()
    curvestream = StubStrategy()
    registry = FrameStrategyRegistry(
        {"fps_change": fps_change, "curvestream": curvestream}
    )

    assert registry.resolve("fps_change") is fps_change
    assert registry.resolve("curvestream") is curvestream
    assert registry.names == ("curvestream", "fps_change")


@pytest.mark.parametrize("name", ("xiherag", "auto", "hybrid", "uniform", "unknown"))
def test_registry_rejects_project_name_and_auto_aliases(name: str) -> None:
    registry = FrameStrategyRegistry(
        {"fps_change": StubStrategy(), "curvestream": StubStrategy()}
    )

    with pytest.raises(ContractError) as exc_info:
        registry.resolve(name)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["reason_code"] == "frame_strategy_unknown"


def test_registry_rejects_illegal_registration_name() -> None:
    with pytest.raises(ContractError) as exc_info:
        FrameStrategyRegistry({"xiherag": StubStrategy()})

    assert exc_info.value.details["reason_code"] == "frame_strategy_registration_invalid"

