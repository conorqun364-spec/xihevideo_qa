from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.frames.contracts import FrameStrategy
from xihevideo_causal_qa.frames.curvestream_strategy import curvestream_profile_hash
from xihevideo_causal_qa.frames.fps_change_strategy import fps_change_profile_hash
from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot


@dataclass(frozen=True, slots=True)
class EffectiveStrategy:
    requested_strategy_name: str
    effective_strategy_name: str
    effective_profile_hash: str
    checkpoint_identity: str
    fallback_reason: str | None
    attempt_reusable: bool


def dispatch_frame_strategy(
    requested_method: str,
    snapshot: ProcessingPolicySnapshot,
    *,
    registry: FrameStrategyRegistry,
    curvestream_available: bool = True,
) -> tuple[FrameStrategy, EffectiveStrategy]:
    if not isinstance(snapshot, ProcessingPolicySnapshot) or not isinstance(
        registry, FrameStrategyRegistry
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "frame strategy dispatch requires typed policy and registry contracts",
        )
    if requested_method not in {"fps_change", "curvestream"}:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "requested frame strategy is not a production strategy",
            details={"reason_code": "frame_strategy_unknown"},
        )
    frozen_method = snapshot.settings.get("frame_sampling_method")
    if frozen_method != requested_method:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "requested frame strategy does not match the frozen policy snapshot",
            details={
                "reason_code": "frame_strategy_mismatch",
                "requested_strategy_name": requested_method,
                "snapshot_strategy_name": frozen_method,
            },
        )

    fallback = snapshot.settings.get("frame_strategy_fallback")
    if fallback not in {None, "explicit_fps_change"}:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "frame strategy fallback is not recognized",
            details={"reason_code": "frame_strategy_fallback_invalid"},
        )
    effective_name = requested_method
    fallback_reason: str | None = None
    reusable = True
    if requested_method == "curvestream" and not curvestream_available:
        if fallback != "explicit_fps_change":
            raise ContractError(
                ErrorCode.PROVIDER_UNAVAILABLE,
                "CurveStream is unavailable and no explicit fallback is enabled",
                details={"reason_code": "curvestream_unavailable"},
            )
        effective_name = "fps_change"
        fallback_reason = "curvestream_unavailable"
        reusable = False

    strategy = registry.resolve(effective_name)
    base_profile_hash = (
        fps_change_profile_hash(snapshot)
        if effective_name == "fps_change"
        else curvestream_profile_hash(snapshot)
    )
    effective_profile_hash = (
        base_profile_hash
        if fallback_reason is None
        else sha256_digest(
            {
                "requested_strategy_name": requested_method,
                "effective_strategy_name": effective_name,
                "base_profile_hash": base_profile_hash,
                "fallback_reason": fallback_reason,
            }
        )
    )
    checkpoint_identity = sha256_digest(
        {
            "policy_snapshot_id": snapshot.policy_snapshot_id,
            "effective_profile_hash": effective_profile_hash,
            "attempt_reusable": reusable,
        }
    )
    return strategy, EffectiveStrategy(
        requested_strategy_name=requested_method,
        effective_strategy_name=effective_name,
        effective_profile_hash=effective_profile_hash,
        checkpoint_identity=checkpoint_identity,
        fallback_reason=fallback_reason,
        attempt_reusable=reusable,
    )


__all__ = ["EffectiveStrategy", "dispatch_frame_strategy"]
