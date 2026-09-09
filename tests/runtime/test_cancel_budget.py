from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.runtime.cancellation import (
    CancellationPhase,
    CancellationToken,
    make_child_token,
    release_resources,
    request_cancel,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


NOW = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)


def make_root(
    *,
    deadline: datetime | None = None,
    budget: dict[str, int | float] | None = None,
) -> CancellationToken:
    return CancellationToken.root(
        run_id="run-cancel-1",
        deadline=deadline or (NOW + timedelta(minutes=30)),
        budget=budget or {"tool_calls": 8, "tokens": 1_000, "provider_cost": 4.0},
        created_at=NOW,
    )


def test_cancellation_propagates_through_batch_video_shard_stage_tool_tree() -> None:
    batch = make_root()
    video = make_child_token(batch, NOW + timedelta(minutes=20), {"tool_calls": 6, "tokens": 800, "provider_cost": 3.0}, name="video", created_at=NOW)
    shard = make_child_token(video, NOW + timedelta(minutes=15), {"tool_calls": 4, "tokens": 600, "provider_cost": 2.0}, name="shard", created_at=NOW)
    stage = make_child_token(shard, NOW + timedelta(minutes=10), {"tool_calls": 2, "tokens": 300, "provider_cost": 1.0}, name="stage", created_at=NOW)
    tool = make_child_token(stage, NOW + timedelta(minutes=5), {"tool_calls": 1, "tokens": 100, "provider_cost": 0.5}, name="tool", created_at=NOW)

    state = request_cancel(batch.run_id, "user_requested", token=batch)

    assert state.phase is CancellationPhase.CANCEL_REQUESTED
    assert {item.phase for item in (batch, video, shard, stage, tool)} == {
        CancellationPhase.CANCEL_REQUESTED
    }
    assert tool.cancel_reason == "user_requested"


def test_child_cancellation_has_an_independent_terminal_state() -> None:
    parent = make_root()
    first = make_child_token(parent, NOW + timedelta(minutes=10), {"tool_calls": 2}, name="first", created_at=NOW)
    second = make_child_token(parent, NOW + timedelta(minutes=10), {"tool_calls": 2}, name="second", created_at=NOW)

    first.request_cancel("child_failed")
    first_report = release_resources(first)

    assert first_report.complete
    assert first.phase is CancellationPhase.CANCELLED
    assert parent.phase is CancellationPhase.ACTIVE
    assert second.phase is CancellationPhase.ACTIVE


def test_child_deadline_and_budget_cannot_expand_parent_limits() -> None:
    parent = make_root(
        deadline=NOW + timedelta(minutes=10),
        budget={"tool_calls": 4, "tokens": 100},
    )

    with pytest.raises(ContractError) as deadline_error:
        make_child_token(parent, NOW + timedelta(minutes=11), {"tool_calls": 1, "tokens": 10}, created_at=NOW)
    assert deadline_error.value.code is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ContractError) as budget_error:
        make_child_token(parent, NOW + timedelta(minutes=5), {"tool_calls": 5, "tokens": 10}, created_at=NOW)
    assert budget_error.value.code is ErrorCode.CONTRACT_INVALID


def test_budget_consumption_is_monotonic_and_exhaustion_requests_cancellation() -> None:
    token = make_root(budget={"tool_calls": 3, "tokens": 10})

    token.consume_budget({"tool_calls": 2, "tokens": 4}, now=NOW)
    assert token.budget_remaining == {"tool_calls": 1, "tokens": 6}

    with pytest.raises(ContractError) as exhausted:
        token.consume_budget({"tool_calls": 2, "tokens": 1}, now=NOW)

    assert exhausted.value.code is ErrorCode.BUDGET_EXHAUSTED
    assert token.phase is CancellationPhase.CANCEL_REQUESTED
    assert token.cancel_reason == ErrorCode.BUDGET_EXHAUSTED.value


def test_deadline_expiry_requests_cancellation_without_changing_original_deadline() -> None:
    deadline = NOW + timedelta(minutes=1)
    token = make_root(deadline=deadline)

    state = token.check_deadline(deadline + timedelta(microseconds=1))

    assert state.phase is CancellationPhase.CANCEL_REQUESTED
    assert state.reason_code is ErrorCode.DEADLINE_EXCEEDED
    assert token.deadline == deadline


def test_new_work_is_rejected_after_cancellation_request() -> None:
    token = make_root()
    request_cancel(token.run_id, "operator_cancelled", token=token)

    with pytest.raises(ContractError) as rejected:
        token.guard_new_work()

    assert rejected.value.code is ErrorCode.CANCELLED


def test_release_resources_keeps_cancelling_until_provider_and_leases_are_confirmed() -> None:
    token = make_root()
    calls: list[str] = []
    token.register_provider_abort(
        "provider-call-1",
        lambda: calls.append("abort") or False,
    )
    token.register_resource(
        "gpu-lease-1",
        lambda: calls.append("release") or False,
        lease_id="lease-1",
    )
    token.request_cancel("operator_cancelled")

    report = release_resources(token)

    assert calls == ["abort", "release"]
    assert token.phase is CancellationPhase.CANCELLING
    assert not report.complete
    assert report.unreleased_lease_ids == ("lease-1",)
    assert report.failed_resources["provider-call-1"] == ErrorCode.RESOURCE_RELEASE_INCOMPLETE.value


def test_successful_cleanup_transitions_to_cancelled_and_is_idempotent() -> None:
    token = make_root()
    token.register_provider_abort("provider-call-2", lambda: True)
    token.register_resource("gpu-lease-2", lambda: True, lease_id="lease-2")
    token.request_cancel("operator_cancelled")

    first = release_resources(token)
    second = release_resources(token)

    assert first.complete
    assert token.phase is CancellationPhase.CANCELLED
    assert first.released_resource_ids == ("gpu-lease-2",)
    assert second == first
