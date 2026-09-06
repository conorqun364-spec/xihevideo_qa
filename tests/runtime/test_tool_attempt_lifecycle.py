from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.attempts import (
    ToolAttempt,
    ToolAttemptTerminal,
    ToolCall,
    begin_attempt,
    finish_attempt,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository

from tests.runtime.test_ledger_lifecycle import (
    NOW,
    SequenceFactory,
    create_persisted_run,
    make_repository,
    ticking_clock,
)


def make_tool_call(
    run_id: str,
    *,
    tool_call_id: str = "tool-call-1",
    input_digest: str = "sha256:tool-input",
    idempotent: bool = False,
    idempotency_key: str | None = None,
) -> ToolCall:
    return ToolCall.create(
        tool_call_id=tool_call_id,
        run_id=run_id,
        phase=CausalPhase.ANCHOR_CONFIRM,
        phase_id="phase-confirm-1",
        tool_name="verify_video_candidate",
        provider_name="provider-a",
        resource_class="gpu",
        resource_id="gpu-0",
        input_digest=input_digest,
        schema_version="tool-schema-v1",
        budget_before={"tool_calls": 4, "provider_cost": 1.0},
        lease_id="lease-gpu-1",
        idempotent=idempotent,
        idempotency_key=idempotency_key,
        created_at=NOW,
    )


def terminal_for(
    status: ExecutionStatus,
    *,
    provider_call_id: str | None = "provider-call-1",
) -> ToolAttemptTerminal:
    error_code = {
        ExecutionStatus.FAILED_RETRYABLE: ErrorCode.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_TERMINAL: ErrorCode.CONTRACT_INVALID,
        ExecutionStatus.CANCELLED: ErrorCode.CANCELLED,
        ExecutionStatus.ORPHANED: ErrorCode.ORPHANED,
    }.get(status)
    return ToolAttemptTerminal(
        status=status,
        output_digest=(
            "sha256:tool-output" if status is ExecutionStatus.SUCCEEDED else None
        ),
        budget_after={"tool_calls": 3, "provider_cost": 0.5},
        reason_code=None if status is ExecutionStatus.SUCCEEDED else status.value,
        error_code=error_code,
        provider_call_id=provider_call_id,
        resource_id="gpu-0",
        lease_id="lease-gpu-1",
        finished_at=NOW + timedelta(seconds=2),
    )


def test_pure_attempt_contract_preserves_lifecycle_metadata() -> None:
    tool_call = make_tool_call("run-1")
    pending = begin_attempt(
        tool_call,
        attempt_id="attempt-1",
        retry_count=0,
        created_at=NOW + timedelta(seconds=1),
    )
    terminal = finish_attempt(pending, terminal_for(ExecutionStatus.SUCCEEDED))

    assert pending.status is ExecutionStatus.PENDING
    assert terminal.status is ExecutionStatus.SUCCEEDED
    assert terminal.run_id == tool_call.run_id
    assert terminal.phase is tool_call.phase
    assert terminal.phase_id == tool_call.phase_id
    assert terminal.tool_name == tool_call.tool_name
    assert terminal.input_digest == tool_call.input_digest
    assert terminal.output_digest == "sha256:tool-output"
    assert terminal.schema_version == "tool-schema-v1"
    assert terminal.budget_before == {"tool_calls": 4, "provider_cost": 1.0}
    assert terminal.budget_after == {"tool_calls": 3, "provider_cost": 0.5}
    assert terminal.retry_count == 0
    assert terminal.lease_id == "lease-gpu-1"
    assert terminal.succeeded


@pytest.mark.parametrize(
    "terminal_status",
    [
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.ORPHANED,
    ],
)
def test_attempt_lifecycle_records_pending_running_and_one_terminal(
    terminal_status: ExecutionStatus,
) -> None:
    repository = make_repository()
    run = create_persisted_run(repository, f"attempt-{terminal_status.value}")
    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id=f"call-{terminal_status.value}")
    )
    running = repository.start_attempt(
        pending.attempt_id,
        provider_call_id=f"provider-{terminal_status.value}",
    )
    provider_call_id = f"provider-{terminal_status.value}"
    terminal = repository.finish_attempt(
        pending.attempt_id,
        terminal_for(terminal_status, provider_call_id=provider_call_id),
    )

    assert pending.status is ExecutionStatus.PENDING
    assert running.status is ExecutionStatus.RUNNING
    assert terminal.status is terminal_status
    assert terminal.succeeded is (terminal_status is ExecutionStatus.SUCCEEDED)
    assert terminal.is_terminal
    assert repository.get_attempt(pending.attempt_id) == terminal

    with pytest.raises(ValueError) as duplicate:
        repository.finish_attempt(
            pending.attempt_id,
            terminal_for(terminal_status, provider_call_id=provider_call_id),
        )
    assert duplicate.value.code is ErrorCode.DUPLICATE_TERMINAL

    history = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
        subject_id=pending.attempt_id,
    )
    assert [entry.status for entry in history] == [
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
        terminal_status,
    ]
    assert sum(entry.is_terminal for entry in history) == 1


@pytest.mark.parametrize(
    "rejection",
    ["permission_denied", "phase_denied", "schema_denied"],
)
def test_early_rejection_still_records_pending_then_terminal(rejection: str) -> None:
    repository = make_repository()
    run = create_persisted_run(repository, rejection)
    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id=f"call-{rejection}")
    )

    terminal = repository.finish_attempt(
        pending.attempt_id,
        ToolAttemptTerminal(
            status=ExecutionStatus.FAILED_TERMINAL,
            output_digest=None,
            budget_after=pending.budget_before,
            reason_code=rejection,
            error_code=ErrorCode.CONTRACT_INVALID,
            provider_call_id=None,
            resource_id=pending.resource_id,
            lease_id=pending.lease_id,
            finished_at=NOW + timedelta(seconds=1),
        ),
    )

    assert terminal.started_at is None
    assert terminal.reason_code == rejection
    history = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
        subject_id=pending.attempt_id,
    )
    assert [entry.status for entry in history] == [
        ExecutionStatus.PENDING,
        ExecutionStatus.FAILED_TERMINAL,
    ]


def test_concurrent_attempt_finish_has_one_winner(tmp_path: Path) -> None:
    database_path = str(tmp_path / "runtime.sqlite")
    setup_connection = sqlite3.connect(
        database_path,
        check_same_thread=False,
        timeout=5,
    )
    setup_repository = make_repository(setup_connection)
    run = create_persisted_run(setup_repository, "concurrent")
    pending = setup_repository.begin_attempt(make_tool_call(run.run_id))
    setup_repository.start_attempt(pending.attempt_id)

    first_connection = sqlite3.connect(
        database_path,
        check_same_thread=False,
        timeout=5,
    )
    second_connection = sqlite3.connect(
        database_path,
        check_same_thread=False,
        timeout=5,
    )
    first = SQLiteRuntimeRepository(
        first_connection,
        clock=ticking_clock(),
        id_factory=SequenceFactory(),
    )
    second = SQLiteRuntimeRepository(
        second_connection,
        clock=ticking_clock(),
        id_factory=SequenceFactory(),
    )

    def finish(repository: SQLiteRuntimeRepository) -> ToolAttempt | ContractError:
        try:
            return repository.finish_attempt(
                pending.attempt_id,
                terminal_for(ExecutionStatus.SUCCEEDED),
            )
        except ContractError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = tuple(executor.map(finish, (first, second)))

    successes = tuple(item for item in outcomes if isinstance(item, ToolAttempt))
    failures = tuple(item for item in outcomes if isinstance(item, ContractError))
    assert len(successes) == 1
    assert len(failures) == 1
    assert failures[0].code is ErrorCode.DUPLICATE_TERMINAL

    stored = setup_repository.get_attempt(pending.attempt_id)
    assert stored.status is ExecutionStatus.SUCCEEDED
    history = setup_repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
        subject_id=pending.attempt_id,
    )
    assert sum(entry.is_terminal for entry in history) == 1


def test_idempotent_retry_reuses_tool_call_and_preserves_attempt_history() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "retry")
    first_call = make_tool_call(
        run.run_id,
        tool_call_id="tool-call-first",
        idempotent=True,
        idempotency_key="tool-key-1",
    )
    first = repository.begin_attempt(first_call)
    first_terminal = repository.finish_attempt(
        first.attempt_id,
        terminal_for(ExecutionStatus.FAILED_RETRYABLE),
    )
    retry_call = make_tool_call(
        run.run_id,
        tool_call_id="tool-call-retry-request",
        idempotent=True,
        idempotency_key="tool-key-1",
    )

    retry = repository.begin_attempt(retry_call)
    retry_terminal = repository.finish_attempt(
        retry.attempt_id,
        terminal_for(
            ExecutionStatus.SUCCEEDED,
            provider_call_id="provider-call-2",
        ),
    )
    repeated = repository.begin_attempt(retry_call)

    assert retry.tool_call_id == first.tool_call_id == "tool-call-first"
    assert retry.attempt_id != first.attempt_id
    assert retry.retry_count == 1
    assert repository.get_attempt(first.attempt_id) == first_terminal
    assert repeated == retry_terminal
    assert len(repository.list_attempts(tool_call_id=first.tool_call_id)) == 2


def test_retry_start_never_precedes_the_prior_terminal_timestamp() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "retry-clock")
    tool_call = make_tool_call(
        run.run_id,
        idempotent=True,
        idempotency_key="tool-key-retry-clock",
    )
    first = repository.begin_attempt(tool_call)
    first_terminal = repository.finish_attempt(
        first.attempt_id,
        terminal_for(ExecutionStatus.FAILED_RETRYABLE),
    )

    retry = repository.begin_attempt(tool_call)
    running = repository.start_attempt(retry.attempt_id)

    assert retry.created_at >= first_terminal.finished_at
    assert running.started_at is not None
    assert running.started_at >= retry.created_at


def test_retry_without_explicit_idempotency_key_fails_closed() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "non-idempotent")
    tool_call = make_tool_call(run.run_id)
    first = repository.begin_attempt(tool_call)
    repository.finish_attempt(
        first.attempt_id,
        terminal_for(ExecutionStatus.FAILED_RETRYABLE),
    )

    with pytest.raises(ValueError) as denied:
        repository.begin_attempt(tool_call)
    assert denied.value.code is ErrorCode.CAS_CONFLICT


def test_idempotency_key_cannot_alias_different_tool_input() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "idempotency-conflict")
    repository.begin_attempt(
        make_tool_call(
            run.run_id,
            tool_call_id="tool-call-original",
            idempotent=True,
            idempotency_key="tool-key-1",
        )
    )

    with pytest.raises(ValueError) as conflict:
        repository.begin_attempt(
            make_tool_call(
                run.run_id,
                tool_call_id="tool-call-conflict",
                input_digest="sha256:different-input",
                idempotent=True,
                idempotency_key="tool-key-1",
            )
        )
    assert conflict.value.code is ErrorCode.CAS_CONFLICT


def test_active_idempotent_duplicate_reuses_pending_attempt_identity() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "active-idempotency")
    first_call = make_tool_call(
        run.run_id,
        tool_call_id="tool-call-original",
        idempotent=True,
        idempotency_key="tool-key-1",
    )
    duplicate_call = make_tool_call(
        run.run_id,
        tool_call_id="tool-call-duplicate",
        idempotent=True,
        idempotency_key="tool-key-1",
    )

    first = repository.begin_attempt(first_call)
    duplicate = repository.begin_attempt(duplicate_call)

    assert duplicate == first
    assert len(repository.list_attempts(tool_call_id=first.tool_call_id)) == 1
