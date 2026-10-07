import asyncio
from dataclasses import replace

from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit
from tests.runtime.test_batch_scheduler import scheduler
from tests.runtime.test_ledger_lifecycle import make_repository, create_persisted_run, make_snapshot


def test_durable_outbox_replays_into_existing_runtime_ledger_without_duplicate_terminals():
    async def scenario():
        repo = repository()
        runtime = make_repository(repo.connection)
        run = create_persisted_run(runtime, "scheduler")
        work = item(runtime_run_id=run.run_id, scope=make_snapshot(run.run_id).scope)
        submit(repo, work)
        hook = api("runtime_hooks").RuntimeLedgerHook(runtime)
        async def handler(context):
            return api("checkpoint").StageResult(output_digest="done")
        runner = scheduler(repo, handler, event_hook=hook)
        result = await runner.run_batch("batch")
        assert result.status is ExecutionStatus.SUCCEEDED
        rows = runtime.list_ledger(run_id=run.run_id)
        resources = [row for row in rows if row.subject_kind is LedgerSubjectKind.RESOURCE]
        assert [row.status for row in resources] == [ExecutionStatus.PENDING, ExecutionStatus.RUNNING, ExecutionStatus.SUCCEEDED]
        assert all(row.lease_id for row in resources)
        assert len({row.lease_id for row in resources}) == 1
        repo.connection.execute("UPDATE scheduler_events SET delivered=0")
        repo.connection.commit()
        runner.flush_events()
        assert len(runtime.list_ledger(run_id=run.run_id)) == len(rows)
        assert runner.metrics().counters["scheduler.succeeded"] == 1
    asyncio.run(scenario())


def test_partial_and_crashed_pending_ledger_events_are_not_lost():
    repo = repository()
    runtime = make_repository(repo.connection)
    run = create_persisted_run(runtime, "partial")
    submit(repo, item(runtime_run_id=run.run_id, scope=make_snapshot(run.run_id).scope))
    claim = repo.claim_next("owner", now=NOW)
    hook = api("runtime_hooks").RuntimeLedgerHook(runtime)
    append = runtime.append_ledger
    count = 0
    def fail_second(entry):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("crashed after pending")
        return append(entry)
    runtime.append_ledger = fail_second
    import pytest
    with pytest.raises(OSError):
        hook(repo.pending_events()[0])
    runtime.append_ledger = append
    hook(repo.pending_events()[0])
    repo.complete(claim, api("checkpoint").StageResult(output_digest="partial", coverage=.5), now=NOW)
    hook(repo.pending_events()[-1])
    rows = runtime.list_ledger(run_id=run.run_id, subject_kind=LedgerSubjectKind.RESOURCE)
    assert [row.status for row in rows] == [ExecutionStatus.PENDING, ExecutionStatus.RUNNING, ExecutionStatus.FAILED_TERMINAL]


def test_ledger_rejects_work_bound_to_another_runs_scope():
    import pytest
    from xihevideo_causal_qa.runtime.errors import ContractError
    repo = repository()
    runtime = make_repository(repo.connection)
    run = create_persisted_run(runtime, "wrong-scope")
    submit(repo, item(runtime_run_id=run.run_id))
    repo.claim_next("worker", now=NOW)
    hook = api("runtime_hooks").RuntimeLedgerHook(runtime)
    with pytest.raises(ContractError):
        hook(repo.pending_events()[0])
    assert not runtime.list_ledger(run_id=run.run_id, subject_kind=LedgerSubjectKind.RESOURCE)
