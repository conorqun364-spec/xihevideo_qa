from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.frames.contracts import DecodedFrame
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot


CURVESTREAM_PROFILE_VERSION = "curvestream-profile-v2"


class CurveState(str, Enum):
    CLEAR = "clear"
    BLURRED = "blurred"
    DISCARD = "discard"


def _positive_int(name: str, value: object, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be an integer greater than or equal to {minimum}",
            details={"reason_code": "curvestream_profile_invalid", "field": name},
        )
    return value


def _finite(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a finite number",
            details={"reason_code": "curvestream_profile_invalid", "field": name},
        )
    resolved = float(value)
    if (
        not math.isfinite(resolved)
        or (minimum is not None and resolved < minimum)
        or (maximum is not None and resolved > maximum)
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} is outside its valid range",
            details={"reason_code": "curvestream_profile_invalid", "field": name},
        )
    return resolved


@dataclass(frozen=True, slots=True)
class CurveStreamProfile:
    queue_size: int
    max_frames: int
    lambda_curvature: float
    gamma: float
    k_transition: float
    k_key: float
    min_interval_ms: int
    epsilon: float = 1e-8
    version: str = CURVESTREAM_PROFILE_VERSION

    @classmethod
    def from_snapshot(
        cls,
        snapshot: ProcessingPolicySnapshot,
    ) -> "CurveStreamProfile":
        if not isinstance(snapshot, ProcessingPolicySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream requires a processing policy snapshot",
            )
        settings = snapshot.settings
        return cls(
            queue_size=settings.get("curvestream_queue_size", 20),
            max_frames=settings.get(
                "curvestream_max_frames",
                settings.get("max_frames", 120),
            ),
            lambda_curvature=settings.get("curvestream_lambda_curvature", 0.2),
            gamma=settings.get("curvestream_gamma", 0.95),
            k_transition=settings.get("curvestream_k_transition", 0.0),
            k_key=settings.get("curvestream_k_key", 1.0),
            min_interval_ms=settings.get("min_interval_ms", 0),
            epsilon=settings.get("curvestream_epsilon", 1e-8),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "queue_size", _positive_int("queue_size", self.queue_size))
        object.__setattr__(self, "max_frames", _positive_int("max_frames", self.max_frames))
        object.__setattr__(
            self,
            "min_interval_ms",
            _positive_int("min_interval_ms", self.min_interval_ms, minimum=0),
        )
        object.__setattr__(
            self,
            "lambda_curvature",
            _finite("lambda_curvature", self.lambda_curvature, minimum=0.0),
        )
        object.__setattr__(self, "gamma", _finite("gamma", self.gamma, minimum=0.0, maximum=1.0))
        object.__setattr__(self, "k_transition", _finite("k_transition", self.k_transition))
        object.__setattr__(self, "k_key", _finite("k_key", self.k_key))
        object.__setattr__(self, "epsilon", _finite("epsilon", self.epsilon, minimum=1e-15))
        if not 0.0 < self.gamma < 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "gamma must be strictly between zero and one",
                details={"reason_code": "curvestream_profile_invalid", "field": "gamma"},
            )
        if self.k_transition >= self.k_key:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "k_transition must be smaller than k_key",
                details={
                    "reason_code": "curvestream_profile_invalid",
                    "field": "k_transition",
                },
            )
        if not isinstance(self.version, str) or not self.version.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream profile version is required",
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class CurveDecision:
    frame: DecodedFrame
    state: CurveState
    motion_score: float
    curvature_score: float
    score: float
    mean: float
    sigma: float
    threshold_low: float
    threshold_high: float
    queue_depth: int
    retained: bool
    discard_reason: str | None


def _temporal_budget(indexes: list[int], decisions: list[CurveDecision], limit: int) -> list[int]:
    """Bound accepted frames across time, keeping endpoints when the budget allows."""
    if len(indexes) <= limit:
        return indexes
    if limit == 1:
        return indexes[:1]
    scale = limit - 1
    timestamps = [decisions[index].frame.timestamp_ms * scale for index in indexes]
    positions = [0]
    for ordinal in range(1, limit - 1):
        # Integer targets avoid rounding long source timestamps. Reserve room
        # for later choices so nearby targets cannot select the same frame.
        target = (timestamps[0] * (scale - ordinal) + timestamps[-1] * ordinal) // scale
        lower = positions[-1] + 1
        upper = len(indexes) - (limit - ordinal)
        right = bisect_left(timestamps, target, lower, upper + 1)
        choices = (max(lower, right - 1), min(upper, right))
        positions.append(min(choices, key=lambda pos: (abs(timestamps[pos] - target), pos)))
    positions.append(len(indexes) - 1)
    return [indexes[pos] for pos in positions]


class CurveStreamSampler:
    """Stateful CurveStream selector over already-decoded frame features."""

    def sample(
        self,
        frames: Iterable[DecodedFrame],
        profile: CurveStreamProfile,
    ) -> tuple[CurveDecision, ...]:
        if not isinstance(profile, CurveStreamProfile):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream sampler requires a validated profile",
            )
        ordered = tuple(sorted(frames, key=lambda item: (item.timestamp_ms, item.pts)))
        if any(not isinstance(frame, DecodedFrame) for frame in ordered):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "CurveStream sampler requires decoded frames",
            )
        decisions: list[CurveDecision] = []
        memory: deque[int] = deque()
        mean = 0.0
        variance = 0.0

        for index, frame in enumerate(ordered):
            motion = frame.frame_motion_score
            curvature = frame.curvature_score
            score = motion + profile.lambda_curvature * curvature
            if not math.isfinite(score) or score < 0:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "CurveStream produced an invalid score",
                    details={"reason_code": "curvestream_score_invalid"},
                )

            if index < 2:
                state = CurveState.CLEAR
                low = 0.0
                high = 0.0
                sigma = math.sqrt(max(variance, 0.0))
            else:
                mean = profile.gamma * mean + (1.0 - profile.gamma) * score
                variance = profile.gamma * variance + (1.0 - profile.gamma) * (
                    (score - mean) ** 2
                )
                sigma = math.sqrt(max(variance, 0.0))
                low = mean + profile.k_transition * sigma
                high = mean + profile.k_key * sigma
                if score <= profile.epsilon:
                    state = CurveState.DISCARD
                elif score >= high:
                    state = CurveState.CLEAR
                elif score >= low:
                    state = CurveState.BLURRED
                else:
                    state = CurveState.DISCARD

            retained = state is not CurveState.DISCARD
            decision = CurveDecision(
                frame=frame,
                state=state,
                motion_score=motion,
                curvature_score=curvature,
                score=score,
                mean=mean,
                sigma=sigma,
                threshold_low=low,
                threshold_high=high,
                queue_depth=min(len(memory) + int(retained), profile.queue_size),
                retained=retained,
                discard_reason=None if retained else "state_discard",
            )
            decisions.append(decision)
            if retained:
                if len(memory) >= profile.queue_size:
                    # History eviction must not retract an earlier accepted
                    # frame from the video's persistent selection result.
                    memory.popleft()
                memory.append(len(decisions) - 1)

        retained_indexes = [index for index, decision in enumerate(decisions) if decision.retained]
        if profile.min_interval_ms:
            interval_filtered: list[int] = []
            for decision_index in retained_indexes:
                if (
                    interval_filtered
                    and decisions[decision_index].frame.timestamp_ms
                    - decisions[interval_filtered[-1]].frame.timestamp_ms
                    < profile.min_interval_ms
                ):
                    decisions[decision_index] = replace(
                        decisions[decision_index],
                        retained=False,
                        discard_reason="min_interval",
                    )
                    continue
                interval_filtered.append(decision_index)
            retained_indexes = interval_filtered

        budgeted = set(_temporal_budget(retained_indexes, decisions, profile.max_frames))
        for decision_index in retained_indexes:
            if decision_index in budgeted:
                continue
            decisions[decision_index] = replace(
                decisions[decision_index],
                retained=False,
                discard_reason="max_frames",
            )
        return tuple(decisions)


__all__ = [
    "CURVESTREAM_PROFILE_VERSION",
    "CurveDecision",
    "CurveState",
    "CurveStreamProfile",
    "CurveStreamSampler",
]

