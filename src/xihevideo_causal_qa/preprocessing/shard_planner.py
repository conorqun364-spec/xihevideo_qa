from __future__ import annotations

from typing import Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    ProcessingShard,
    SegmentPlan,
    ShardStatus,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def materialize_shards(
    plan: SegmentPlan,
    shard_duration_ms: int,
) -> tuple[ProcessingShard, ...]:
    if not isinstance(plan, SegmentPlan):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "shard materialization requires a typed segment plan",
        )
    if (
        isinstance(shard_duration_ms, bool)
        or not isinstance(shard_duration_ms, int)
        or shard_duration_ms <= 0
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "shard duration must be a positive integer",
        )
    shards: list[ProcessingShard] = []
    ordinal = 0
    for segment in plan.segments:
        start_ms = segment.span.start_ms
        while start_ms < segment.span.end_ms:
            end_ms = min(segment.span.end_ms, start_ms + shard_duration_ms)
            identity = {
                "revision_id": plan.revision_id,
                "segment_plan_id": plan.segment_plan_id,
                "segment_id": segment.segment_id,
                "ordinal": ordinal,
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
            digest = sha256_digest(identity).split(":", 1)[1][:24]
            shards.append(
                ProcessingShard(
                    processing_shard_id=f"processing-shard-{digest}",
                    segment_id=segment.segment_id,
                    ordinal=ordinal,
                    span=GlobalTimeSpan(start_ms, end_ms),
                    status=ShardStatus.PENDING,
                    checkpoint_ref=None,
                    idempotency_key=(
                        f"{plan.revision_id}:{plan.plan_version}:"
                        f"{plan.segment_plan_id}:{ordinal}"
                    ),
                )
            )
            ordinal += 1
            start_ms = end_ms
    if not shards:
        raise ContractError(
            ErrorCode.MANIFEST_INVALID,
            "segment plan produced no processing shards",
            details={"reason_code": "shard_plan_empty"},
        )
    for left, right in zip(shards, shards[1:]):
        if left.span.end_ms != right.span.start_ms:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "processing shards must be contiguous and non-overlapping",
                details={"reason_code": "shard_coverage_invalid"},
            )
    return tuple(shards)


def build_analysis_windows(
    shards: Sequence[ProcessingShard],
    context_before_ms: int,
    context_after_ms: int,
    duration_ms: int,
) -> tuple[AnalysisWindow, ...]:
    ordered = tuple(sorted(shards, key=lambda shard: shard.ordinal))
    if not ordered:
        return ()
    return tuple(
        AnalysisWindow.from_shard(
            shard,
            context_before_ms,
            context_after_ms,
            duration_ms,
        )
        for shard in ordered
    )


__all__ = ["build_analysis_windows", "materialize_shards"]
