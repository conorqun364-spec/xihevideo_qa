from __future__ import annotations

import importlib
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot, ScopeContext


NOW = datetime(2026, 10, 7, tzinfo=timezone.utc)


def api(name="contracts"):
    return importlib.import_module(f"xihevideo_causal_qa.batch.{name}")


def item(*, batch="batch", tenant="tenant", video="video", revision="revision",
         shard="shard", stage="scan", **values):
    scope = values.pop("scope", ScopeContext(
        tenant, "org", video, "sha256:source", revision, "timeline", ("source",),
    ))
    policy = ProcessingPolicySnapshot.freeze({"frame_sampling_method": "fps_change"})
    defaults = dict(batch_id=batch, scope=scope, policy=policy, shard_id=shard,
                    stage=stage, stage_version="1", input_digest="sha256:input",
                    deadline=NOW + timedelta(hours=1), resources={"cpu": 1},
                    retry_safe=True)
    defaults.update(values)
    return api().WorkItem(**defaults)


def repository(path=":memory:", **limits):
    connection = sqlite3.connect(path, check_same_thread=False, timeout=10)
    MigrationRunner().apply(connection)
    defaults = dict(max_running=4, max_per_tenant=4, max_per_video=2,
                    max_per_shard=1, queue_capacity=200, capacities={"cpu": 4})
    defaults.update(limits)
    return api("repository").BatchRepository(connection, api().SchedulerLimits(**defaults))


def submit(repo, *items, publications=()):
    return repo.submit_batch(api().BatchRequest(items[0].batch_id, items, publications), now=NOW)


def test_work_identity_binds_all_scopes_but_not_attempt_or_batch():
    original = item()
    assert original.idempotency_key == item(batch="another").idempotency_key
    for update in (dict(stage_version="2"), dict(input_digest="different"),
                   dict(shard_id="other"), dict(scope=replace(original.scope, tenant_id="other")),
                   dict(policy=ProcessingPolicySnapshot.freeze({"frame_sampling_method": "curvestream"}))):
        assert replace(original, **update).idempotency_key != original.idempotency_key
    with pytest.raises(ContractError):
        api().validate_work_scope(original, replace(original.scope, organization_id="other"))


def test_terminal_replay_is_durable_and_changed_request_conflicts(tmp_path):
    repo = repository(tmp_path / "queue.db")
    work = item()
    submit(repo, work)
    claim = repo.claim_next("worker", now=NOW)
    repo.complete(claim, api("checkpoint").StageResult(output_digest="sha256:done"), now=NOW)
    assert submit(repo, work).status is ExecutionStatus.SUCCEEDED
    assert repo.claim_next("worker", now=NOW) is None
    with pytest.raises(ContractError) as error:
        submit(repo, replace(work, input_digest="changed"))
    assert error.value.code is ErrorCode.CAS_CONFLICT
    repo.connection.close()
    resumed = repository(tmp_path / "queue.db")
    assert resumed.resume_batch("batch", now=NOW).status is ExecutionStatus.SUCCEEDED
    assert resumed.get_work(work.work_id).attempt == 1


def test_dependency_scope_and_cycles_are_rejected_atomically():
    repo = repository()
    a = item(shard="a")
    b = item(shard="b", tenant="other", dependencies=(a.work_id,))
    with pytest.raises(ContractError):
        submit(repo, a, b)
    assert repo.queue_depth() == 0
    a = replace(a, dependencies=(item(shard="b").work_id,))
    b = item(shard="b", dependencies=(a.work_id,))
    with pytest.raises(ContractError):
        submit(repo, a, b)
    assert repo.queue_depth() == 0


@pytest.mark.parametrize("values", [dict(resources={"cpu": 0}), dict(max_attempts=0),
                                      dict(deadline=NOW.replace(tzinfo=None)),
                                      dict(priority=True), dict(resources={"unknown": 1})])
def test_invalid_contracts_fail_closed(values):
    with pytest.raises(ContractError):
        item(**values)


def test_state_transitions_reject_terminal_mutation():
    api().validate_transition(ExecutionStatus.PENDING, ExecutionStatus.RUNNING)
    with pytest.raises(ContractError):
        api().validate_transition(ExecutionStatus.SUCCEEDED, ExecutionStatus.RUNNING)
