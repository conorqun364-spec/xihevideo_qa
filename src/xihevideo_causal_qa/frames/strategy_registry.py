from __future__ import annotations

from collections.abc import Mapping

from xihevideo_causal_qa.frames.contracts import FrameStrategy
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


_PRODUCTION_FRAME_STRATEGIES = frozenset({"fps_change", "curvestream"})


class FrameStrategyRegistry:
    def __init__(self, strategies: Mapping[str, FrameStrategy]) -> None:
        resolved = dict(strategies)
        invalid = tuple(sorted(set(resolved).difference(_PRODUCTION_FRAME_STRATEGIES)))
        if invalid:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame strategy registry contains a non-production strategy name",
                details={
                    "reason_code": "frame_strategy_registration_invalid",
                    "strategy_names": invalid,
                },
            )
        for name, strategy in resolved.items():
            if not callable(getattr(strategy, "extract", None)):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "registered frame strategies must implement extract",
                    details={
                        "reason_code": "frame_strategy_registration_invalid",
                        "strategy_name": name,
                    },
                )
        self._strategies = resolved

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._strategies))

    def resolve(self, name: str) -> FrameStrategy:
        if name not in _PRODUCTION_FRAME_STRATEGIES or name not in self._strategies:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame strategy is not available in the production registry",
                details={
                    "reason_code": "frame_strategy_unknown",
                    "strategy_name": name,
                },
            )
        return self._strategies[name]


__all__ = ["FrameStrategyRegistry"]
