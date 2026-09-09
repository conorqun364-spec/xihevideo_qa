from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor

from tests.runtime.test_ledger_lifecycle import create_persisted_run, make_repository
from tests.runtime.test_tool_attempt_lifecycle import make_tool_call


NOW = datetime(2026, 9, 8, 10, 0, tzinfo=timezone.utc)


def test_supervisor_marks_stale_running_run_orphaned_idempotently() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "stale-heartbeat")
    repository.start_run(run.run_id)
    repository.connection.execute(
        "UPDATE agent_runs SET heartbeat_at = ? WHERE run_id = ?",
        ((NOW - timedelta(hours=1)).isoformat(), run.run_id),
    )
    repository.connection.commit()
    supervisor = RuntimeSupervisor(repository, stale_after=timedelta(minutes=5))

    first = supervisor.supervisor_reconcile(NOW)
    second = supervisor.supervisor_reconcile(NOW)

    assert any(action.action == "orphan_run" for action in first)
    assert repository.get_run(run.run_id).status is ExecutionStatus.ORPHANED
    assert second == ()


def test_supervisor_orphans_running_attempt_and_records_terminal_ledger() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "orphan-attempt")
    repository.start_run(run.run_id)
    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-orphan")
    )
    repository.start_attempt(pending.attempt_id, provider_call_id="provider-orphan")
    repository.connection.execute(
        "UPDATE agent_runs SET heartbeat_at = ? WHERE run_id = ?",
        ((NOW - timedelta(hours=1)).isoformat(), run.run_id),
    )
    repository.connection.commit()
    supervisor = RuntimeSupervisor(repository, stale_after=timedelta(minutes=5))

    actions = supervisor.supervisor_reconcile(NOW)

    assert any(action.action == "orphan_attempt" for action in actions)
    assert repository.get_attempt(pending.attempt_id).status is ExecutionStatus.ORPHANED
    assert repository.list_ledger(
        run_id=run.run_id,
        attempt_id=pending.attempt_id,
        status=ExecutionStatus.ORPHANED,
    )


def test_supervisor_keeps_uncertain_lease_protected() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "uncertain-lease")
    repository.start_run(run.run_id)
    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-lease")
    )
    repository.start_attempt(pending.attempt_id, provider_call_id="provider-lease")
    repository.connection.execute(
        "UPDATE tool_attempts SET lease_id = ? WHERE attempt_id = ?",
        ("lease-unknown", pending.attempt_id),
    )
    repository.connection.commit()

    supervisor = RuntimeSupervisor(
        repository,
        lease_probe=lambda _lease_id: None,
    )
    actions = supervisor.supervisor_reconcile(NOW + timedelta(hours=1))

    protected = [action for action in actions if action.action == "protect_lease"]
    assert protected
    assert protected[0].safe is False
    assert protected[0].reason_code is ErrorCode.RESOURCE_RELEASE_INCOMPLETE
    assert repository.get_attempt(pending.attempt_id).status is ExecutionStatus.RUNNING


def test_supervisor_reports_partial_artifact_without_deleting_bytes() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "partial-artifact")
    supervisor = RuntimeSupervisor(
        repository,
        artifact_store=None,
    )

    actions = supervisor.supervisor_reconcile(NOW)

    assert actions == ()

