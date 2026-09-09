from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
)
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerEntry, LedgerSubjectKind
from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository
from xihevideo_causal_qa.runtime.run import (
    AgentRun,
    RunIdentity,
    create_run,
    reserve_run_identity,
)
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.media.test_revision_scope_contract import make_scope
from tests.runtime.test_agent_definition import definitions_module, make_definition


NOW = datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc)


class SequenceFactory:
    def __init__(self) -> None:
        self._value = 0

    def __call__(self, prefix: str) -> str:
        self._value += 1
        return f"{prefix}-{self._value}"


def ticking_clock() -> Callable[[], datetime]:
    value = 0

    def now() -> datetime:
        nonlocal value
        value += 1
        return NOW + timedelta(microseconds=value)

    return now


def make_repository(
    connection: sqlite3.Connection | None = None,
) -> SQLiteRuntimeRepository:
    resolved = connection or sqlite3.connect(":memory:", check_same_thread=False)
    MigrationRunner().apply(resolved)
    return SQLiteRuntimeRepository(
        resolved,
        clock=ticking_clock(),
        id_factory=SequenceFactory(),
    )


def make_snapshot(run_id: str) -> object:
    request = QueryRequest(
        run_id=run_id,
        original_user_query_text="Why did the vehicle stop?",
        optional_query_rewrites=("vehicle braking reason",),
        scope=make_scope(),
        search_span=GlobalTimeSpan(0, 60_000),
        media_fingerprint="sha256:media-a",
        base_index_revision="base-7",
        index_generations=("generation-7",),
        created_at=NOW,
    )
    policy = PolicySnapshot(
        policy_version="policy-v1",
        retrieval_profile_version="retrieval-v1",
        adaptive_candidate_policy_id="adaptive-v1",
        adaptive_candidate_policy_version="1",
        sufficiency_policy_version="sufficiency-v1",
        main_model_id="model-main",
        main_model_version="1",
        allowed_tools_digest="sha256:tools",
        deadline=NOW + timedelta(hours=1),
        budget={"provider_cost": 1.0, "tool_calls": 4, "tokens": 4_096},
    )
    return build_query_snapshot(request, policy)


def create_persisted_run(
    repository: SQLiteRuntimeRepository,
    suffix: str,
) -> AgentRun:
    identity = repository.reserve_run_identity(
        f"request-{suffix}",
        idempotency_key=f"run-key-{suffix}",
    )
    definition = make_definition(definitions_module())
    return repository.create_run(
        make_snapshot(identity.run_id),
        definition,
        identity,
        trace_id=f"trace-{suffix}",
    )


def test_pure_run_creation_requires_one_reserved_identity() -> None:
    definition = make_definition(definitions_module())
    identity = reserve_run_identity(
        "request-1",
        run_id="run-1",
        idempotency_key="run-key-1",
        reserved_at=NOW,
    )

    run = create_run(
        make_snapshot("run-1"),
        definition,
        identity,
        trace_id="trace-1",
        created_at=NOW + timedelta(seconds=1),
    )

    assert isinstance(identity, RunIdentity)
    assert run.run_id == identity.run_id == "run-1"
    assert run.request_id == identity.request_id == "request-1"
    assert run.query_snapshot_id == make_snapshot("run-1").query_snapshot_id
    assert run.definition_hash == definition.definition_hash
    assert run.status is ExecutionStatus.PENDING
    assert run.input_digest == make_snapshot("run-1").digest()
    assert not run.is_terminal

    with pytest.raises(ValueError) as mismatch:
        create_run(
            make_snapshot("run-2"),
            definition,
            identity,
            trace_id="trace-2",
            created_at=NOW + timedelta(seconds=1),
        )
    assert mismatch.value.code is ErrorCode.CONTRACT_INVALID


def test_run_identity_reuse_requires_an_explicit_idempotency_key() -> None:
    repository = make_repository()

    first = repository.reserve_run_identity("request-1")
    second = repository.reserve_run_identity("request-1")
    keyed = repository.reserve_run_identity(
        "request-1",
        idempotency_key="run-key-1",
    )
    repeated = repository.reserve_run_identity(
        "request-1",
        idempotency_key="run-key-1",
    )

    assert first.run_id != second.run_id
    assert keyed == repeated

    with pytest.raises(ValueError) as conflict:
        repository.reserve_run_identity(
            "request-2",
            idempotency_key="run-key-1",
        )
    assert conflict.value.code is ErrorCode.CAS_CONFLICT


def test_repository_consumes_only_the_matching_reservation_once() -> None:
    repository = make_repository()
    definition = make_definition(definitions_module())
    identity = repository.reserve_run_identity(
        "request-1",
        idempotency_key="run-key-1",
    )

    run = repository.create_run(
        make_snapshot(identity.run_id),
        definition,
        identity,
        trace_id="trace-1",
    )

    assert repository.get_run(run.run_id) == run
    assert repository.get_run_identity(run.run_id) == identity
    assert repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.RUN,
        subject_id=run.run_id,
    )[0].status is ExecutionStatus.PENDING

    with pytest.raises(ValueError) as duplicate:
        repository.create_run(
            make_snapshot(identity.run_id),
            definition,
            identity,
            trace_id="trace-1",
        )
    assert duplicate.value.code is ErrorCode.CAS_CONFLICT

    unreserved = reserve_run_identity(
        "request-unreserved",
        run_id="run-unreserved",
        reserved_at=NOW,
    )
    with pytest.raises(ValueError) as missing:
        repository.create_run(
            make_snapshot(unreserved.run_id),
            definition,
            unreserved,
            trace_id="trace-unreserved",
        )
    assert missing.value.code is ErrorCode.CONTRACT_INVALID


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
def test_run_lifecycle_has_exactly_one_terminal_state(
    terminal_status: ExecutionStatus,
) -> None:
    repository = make_repository()
    run = create_persisted_run(repository, terminal_status.value)

    running = repository.start_run(run.run_id)
    terminal = repository.finish_run(
        run.run_id,
        terminal_status,
        output_digest=(
            "sha256:output" if terminal_status is ExecutionStatus.SUCCEEDED else None
        ),
        budget_after={"tool_calls": 3, "tokens": 3_000},
        reason_code=(
            None if terminal_status is ExecutionStatus.SUCCEEDED else terminal_status.value
        ),
    )

    assert running.status is ExecutionStatus.RUNNING
    assert terminal.status is terminal_status
    assert terminal.is_terminal
    assert terminal.succeeded is (terminal_status is ExecutionStatus.SUCCEEDED)
    assert terminal.finished_at is not None
    assert terminal.budget_after == {"tool_calls": 3, "tokens": 3_000}

    with pytest.raises(ValueError) as duplicate:
        repository.finish_run(run.run_id, terminal_status)
    assert duplicate.value.code is ErrorCode.DUPLICATE_TERMINAL

    history = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.RUN,
        subject_id=run.run_id,
    )
    assert [entry.status for entry in history] == [
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
        terminal_status,
    ]
    assert sum(entry.is_terminal for entry in history) == 1


def test_ledger_is_append_only_digest_chained_and_terminal_unique() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "ledger")
    pending = LedgerEntry.create(
        entry_id="ledger-phase-pending",
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.PHASE,
        subject_id="phase-1",
        event_type="phase_pending",
        status=ExecutionStatus.PENDING,
        phase=CausalPhase.ANCHOR_LOCALIZE,
        phase_id="phase-1",
        input_digest="sha256:phase-input",
        output_digest=None,
        schema_version="phase-schema-v1",
        budget_before={"tool_calls": 4},
        budget_after={"tool_calls": 4},
        retry_count=0,
        lease_id="lease-phase-1",
        metadata={"permission_policy_id": "causal-read-only-v1"},
        created_at=NOW + timedelta(minutes=1),
    )
    terminal_draft = LedgerEntry.create(
        entry_id="ledger-phase-succeeded",
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.PHASE,
        subject_id="phase-1",
        event_type="phase_succeeded",
        status=ExecutionStatus.SUCCEEDED,
        phase=CausalPhase.ANCHOR_LOCALIZE,
        phase_id="phase-1",
        input_digest="sha256:phase-input",
        output_digest="sha256:phase-output",
        schema_version="phase-schema-v1",
        budget_before={"tool_calls": 4},
        budget_after={"tool_calls": 3},
        retry_count=0,
        lease_id="lease-phase-1",
        created_at=NOW + timedelta(minutes=2),
    )

    persisted_pending = repository.append_ledger(pending)
    persisted_terminal = repository.append_ledger(terminal_draft)

    assert persisted_pending.sequence_no > 0
    assert persisted_terminal.sequence_no == persisted_pending.sequence_no + 1
    assert persisted_terminal.previous_entry_digest == persisted_pending.entry_digest
    assert persisted_pending.entry_digest.startswith("sha256:")
    assert persisted_terminal.entry_digest.startswith("sha256:")
    assert persisted_terminal.input_digest == "sha256:phase-input"
    assert persisted_terminal.output_digest == "sha256:phase-output"
    assert persisted_terminal.schema_version == "phase-schema-v1"
    assert persisted_terminal.budget_before == {"tool_calls": 4}
    assert persisted_terminal.budget_after == {"tool_calls": 3}
    assert persisted_terminal.retry_count == 0
    assert persisted_terminal.lease_id == "lease-phase-1"

    with pytest.raises(ValueError) as duplicate:
        repository.append_ledger(
            LedgerEntry.create(
                entry_id="ledger-phase-terminal-duplicate",
                run_id=run.run_id,
                subject_kind=LedgerSubjectKind.PHASE,
                subject_id="phase-1",
                event_type="phase_failed",
                status=ExecutionStatus.FAILED_TERMINAL,
                phase=CausalPhase.ANCHOR_LOCALIZE,
                phase_id="phase-1",
                input_digest="sha256:phase-input",
                output_digest=None,
                schema_version="phase-schema-v1",
                budget_before={"tool_calls": 4},
                budget_after={"tool_calls": 3},
                retry_count=0,
                lease_id="lease-phase-1",
                reason_code="duplicate",
                created_at=NOW + timedelta(minutes=3),
            )
        )
    assert duplicate.value.code is ErrorCode.DUPLICATE_TERMINAL

    connection = repository.connection
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE agent_ledger SET event_type = 'tampered' WHERE entry_id = ?",
            (persisted_pending.entry_id,),
        )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "DELETE FROM agent_ledger WHERE entry_id = ?",
            (persisted_pending.entry_id,),
        )


def make_phase_lifecycle_entry(
    run_id: str,
    *,
    subject_id: str,
    status: ExecutionStatus,
    offset_minutes: int,
) -> LedgerEntry:
    terminal = status not in {ExecutionStatus.PENDING, ExecutionStatus.RUNNING}
    return LedgerEntry.create(
        entry_id=f"ledger-{subject_id}-{status.value}-{offset_minutes}",
        run_id=run_id,
        subject_kind=LedgerSubjectKind.PHASE,
        subject_id=subject_id,
        event_type=f"phase_{status.value}",
        status=status,
        phase=CausalPhase.ANCHOR_LOCALIZE,
        phase_id=subject_id,
        input_digest="sha256:phase-input",
        output_digest=(
            "sha256:phase-output" if status is ExecutionStatus.SUCCEEDED else None
        ),
        schema_version="phase-schema-v1",
        budget_before={"tool_calls": 4},
        budget_after={"tool_calls": 3 if terminal else 4},
        reason_code=(
            status.value
            if terminal and status is not ExecutionStatus.SUCCEEDED
            else None
        ),
        created_at=NOW + timedelta(minutes=offset_minutes),
    )


@pytest.mark.parametrize(
    "first_status",
    [ExecutionStatus.RUNNING, ExecutionStatus.FAILED_TERMINAL],
)
def test_ledger_first_lifecycle_event_must_be_pending(
    first_status: ExecutionStatus,
) -> None:
    repository = make_repository()
    run = create_persisted_run(repository, f"first-{first_status.value}")

    with pytest.raises(ValueError) as rejected:
        repository.append_ledger(
            make_phase_lifecycle_entry(
                run.run_id,
                subject_id="phase-first",
                status=first_status,
                offset_minutes=1,
            )
        )

    assert rejected.value.code is ErrorCode.INVALID_PHASE_TRANSITION


def test_ledger_rejects_duplicate_backward_and_post_terminal_events() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "invalid-ledger-transitions")
    subject_id = "phase-transition-1"

    repository.append_ledger(
        make_phase_lifecycle_entry(
            run.run_id,
            subject_id=subject_id,
            status=ExecutionStatus.PENDING,
            offset_minutes=1,
        )
    )
    with pytest.raises(ValueError) as duplicate_pending:
        repository.append_ledger(
            make_phase_lifecycle_entry(
                run.run_id,
                subject_id=subject_id,
                status=ExecutionStatus.PENDING,
                offset_minutes=2,
            )
        )
    assert duplicate_pending.value.code is ErrorCode.INVALID_PHASE_TRANSITION

    repository.append_ledger(
        make_phase_lifecycle_entry(
            run.run_id,
            subject_id=subject_id,
            status=ExecutionStatus.RUNNING,
            offset_minutes=3,
        )
    )
    for status in (ExecutionStatus.RUNNING, ExecutionStatus.PENDING):
        with pytest.raises(ValueError) as invalid_running:
            repository.append_ledger(
                make_phase_lifecycle_entry(
                    run.run_id,
                    subject_id=subject_id,
                    status=status,
                    offset_minutes=4,
                )
            )
        assert invalid_running.value.code is ErrorCode.INVALID_PHASE_TRANSITION

    repository.append_ledger(
        make_phase_lifecycle_entry(
            run.run_id,
            subject_id=subject_id,
            status=ExecutionStatus.SUCCEEDED,
            offset_minutes=5,
        )
    )
    for status in (ExecutionStatus.PENDING, ExecutionStatus.RUNNING):
        with pytest.raises(ValueError) as after_terminal:
            repository.append_ledger(
                make_phase_lifecycle_entry(
                    run.run_id,
                    subject_id=subject_id,
                    status=status,
                    offset_minutes=6,
                )
            )
        assert after_terminal.value.code is ErrorCode.INVALID_PHASE_TRANSITION

    with pytest.raises(ValueError) as duplicate_terminal:
        repository.append_ledger(
            make_phase_lifecycle_entry(
                run.run_id,
                subject_id=subject_id,
                status=ExecutionStatus.FAILED_TERMINAL,
                offset_minutes=7,
            )
        )
    assert duplicate_terminal.value.code is ErrorCode.DUPLICATE_TERMINAL


@pytest.mark.parametrize(
    ("subject_kind", "subject_id", "dimensions"),
    [
        (LedgerSubjectKind.RUN, "not-the-run", {}),
        (
            LedgerSubjectKind.PHASE,
            "phase-subject",
            {"phase_id": "phase-different", "phase": CausalPhase.ANCHOR_LOCALIZE},
        ),
        (
            LedgerSubjectKind.TOOL_CALL,
            "tool-call-subject",
            {
                "phase": CausalPhase.ANCHOR_LOCALIZE,
                "phase_id": "phase-1",
                "tool_name": "tool-a",
                "tool_call_id": "tool-call-different",
            },
        ),
        (
            LedgerSubjectKind.ATTEMPT,
            "attempt-subject",
            {
                "phase": CausalPhase.ANCHOR_LOCALIZE,
                "phase_id": "phase-1",
                "tool_name": "tool-a",
                "tool_call_id": "tool-call-1",
                "attempt_id": "attempt-different",
            },
        ),
        (
            LedgerSubjectKind.PROVIDER_CALL,
            "provider-subject",
            {
                "tool_call_id": "tool-call-1",
                "attempt_id": "attempt-1",
                "phase": CausalPhase.ANCHOR_LOCALIZE,
                "phase_id": "phase-1",
                "tool_name": "tool-a",
                "provider_name": "provider-a",
                "provider_call_id": "provider-different",
            },
        ),
        (
            LedgerSubjectKind.RESOURCE,
            "resource-subject",
            {"resource_class": "gpu", "resource_id": "resource-different"},
        ),
    ],
)
def test_ledger_subject_kind_requires_its_matching_identity_dimension(
    subject_kind: LedgerSubjectKind,
    subject_id: str,
    dimensions: dict[str, object],
) -> None:
    with pytest.raises(ValueError) as rejected:
        LedgerEntry.create(
            run_id="run-1",
            subject_kind=subject_kind,
            subject_id=subject_id,
            event_type=f"{subject_kind.value}_pending",
            status=ExecutionStatus.PENDING,
            input_digest="sha256:input",
            budget_before={},
            budget_after={},
            created_at=NOW,
            **dimensions,
        )

    assert rejected.value.code is ErrorCode.CONTRACT_INVALID


def test_ledger_subject_rejects_unrelated_identity_dimensions() -> None:
    with pytest.raises(ValueError) as rejected:
        LedgerEntry.create(
            run_id="run-1",
            subject_kind=LedgerSubjectKind.TOOL_CALL,
            subject_id="tool-call-1",
            event_type="tool_call_pending",
            status=ExecutionStatus.PENDING,
            tool_call_id="tool-call-1",
            attempt_id="attempt-unrelated",
            input_digest="sha256:input",
            created_at=NOW,
        )

    assert rejected.value.code is ErrorCode.CONTRACT_INVALID


def test_repository_rejects_ledger_dimensions_owned_by_another_run() -> None:
    repository = make_repository()
    run_a = create_persisted_run(repository, "ledger-owner-a")
    run_b = create_persisted_run(repository, "ledger-owner-b")
    from tests.runtime.test_tool_attempt_lifecycle import make_tool_call

    attempt = repository.begin_attempt(
        make_tool_call(run_a.run_id, tool_call_id="tool-call-owner-a")
    )

    with pytest.raises(ValueError) as tool_mismatch:
        repository.append_ledger(
            LedgerEntry.create(
                run_id=run_b.run_id,
                subject_kind=LedgerSubjectKind.TOOL_CALL,
                subject_id=attempt.tool_call_id,
                event_type="tool_call_pending",
                status=ExecutionStatus.PENDING,
                phase=CausalPhase.ANCHOR_CONFIRM,
                phase_id=attempt.phase_id,
                tool_name=attempt.tool_name,
                tool_call_id=attempt.tool_call_id,
                input_digest=attempt.input_digest,
                created_at=NOW + timedelta(minutes=1),
            )
        )
    assert tool_mismatch.value.code is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ValueError) as attempt_mismatch:
        repository.append_ledger(
            LedgerEntry.create(
                run_id=run_b.run_id,
                subject_kind=LedgerSubjectKind.ATTEMPT,
                subject_id=attempt.attempt_id,
                event_type="attempt_pending",
                status=ExecutionStatus.PENDING,
                phase=CausalPhase.ANCHOR_CONFIRM,
                phase_id=attempt.phase_id,
                tool_name=attempt.tool_name,
                tool_call_id=attempt.tool_call_id,
                attempt_id=attempt.attempt_id,
                input_digest=attempt.input_digest,
                created_at=NOW + timedelta(minutes=1),
            )
        )
    assert attempt_mismatch.value.code is ErrorCode.CONTRACT_INVALID


def test_repository_enables_foreign_keys_on_a_default_connection() -> None:
    connection = sqlite3.connect(":memory:")
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 0
    MigrationRunner().apply(connection)

    SQLiteRuntimeRepository(connection)

    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_repository_rejects_foreign_keys_off_inside_an_existing_transaction() -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    connection.execute("BEGIN")
    connection.execute("SELECT 1")

    with pytest.raises(ValueError) as rejected:
        SQLiteRuntimeRepository(connection)

    assert rejected.value.code is ErrorCode.CONTRACT_INVALID
    assert connection.in_transaction
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 0
    connection.rollback()


def test_repository_preserves_an_existing_transaction_when_foreign_keys_are_on() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)
    connection.execute("BEGIN")
    connection.execute("SELECT 1")

    SQLiteRuntimeRepository(connection)

    assert connection.in_transaction
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    connection.rollback()


def test_ledger_lookup_filters_run_phase_tool_provider_and_resource_dimensions() -> None:
    repository = make_repository()
    run = create_persisted_run(repository, "dimensions")
    from tests.runtime.test_tool_attempt_lifecycle import make_tool_call

    pending = repository.begin_attempt(
        make_tool_call(run.run_id, tool_call_id="tool-call-1")
    )
    repository.start_attempt(
        pending.attempt_id,
        provider_call_id="provider-call-1",
    )
    entry = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.PROVIDER_CALL,
        subject_id="provider-call-1",
        status=ExecutionStatus.RUNNING,
    )[0]

    filters = {
        "run_id": run.run_id,
        "subject_kind": LedgerSubjectKind.PROVIDER_CALL,
        "phase_id": "phase-confirm-1",
        "tool_call_id": "tool-call-1",
        "attempt_id": pending.attempt_id,
        "provider_call_id": "provider-call-1",
        "resource_id": "gpu-0",
        "lease_id": "lease-gpu-1",
        "status": ExecutionStatus.RUNNING,
    }
    assert repository.list_ledger(**filters) == (entry,)
    assert repository.list_ledger(run_id=run.run_id, phase=CausalPhase.ANCHOR_CONFIRM)
    assert repository.list_ledger(run_id=run.run_id, tool_name="verify_video_candidate")
    assert repository.list_ledger(run_id=run.run_id, provider_name="provider-a")
    assert repository.list_ledger(run_id=run.run_id, resource_class="gpu")
    assert repository.list_ledger(run_id=run.run_id, resource_id="gpu-missing") == ()
