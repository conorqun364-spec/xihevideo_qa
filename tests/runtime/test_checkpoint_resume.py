from dataclasses import replace
from datetime import timedelta

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ExecutionStatus
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit
from tests.runtime.test_resource_leases import confirm_stopped_resources


@pytest.mark.parametrize("stage", ["scan", "segment", "frame", "provider", "index_projection"])
def test_durable_checkpoint_survives_crash_without_resetting_budget(tmp_path, stage):
    path = tmp_path / "queue.db"
    repo = repository(path, lease_seconds=1)
    work = item(stage=stage, max_attempts=2)
    submit(repo, work)
    old = repo.claim_next("old", now=NOW)
    checkpoint = repo.checkpoint_stage(old, {"cursor": 7}, coverage=0.5, now=NOW)
    repo.connection.close()
    repo = repository(path, lease_seconds=1)
    repo.resume_batch(work.batch_id, now=NOW + timedelta(seconds=2))
    confirm_stopped_resources(repo, now=NOW + timedelta(seconds=2))
    fresh = repo.claim_next("new", now=NOW + timedelta(seconds=2))
    restored = repo.load_checkpoint(fresh)
    assert restored.state["cursor"] == 7
    assert restored.attempt_id == checkpoint.attempt_id
    assert fresh.item.deadline == work.deadline
    repo.reclaim_expired_leases(now=NOW + timedelta(seconds=4))
    confirm_stopped_resources(repo, now=NOW + timedelta(seconds=4))
    assert repo.get_work(work.work_id).status is ExecutionStatus.FAILED_TERMINAL
    assert repo.claim_next("new", now=NOW + timedelta(seconds=4)) is None


def test_checkpoint_scope_corruption_falls_back_to_last_safe_snapshot():
    repo = repository()
    work = item()
    submit(repo, work)
    claim = repo.claim_next("worker", now=NOW)
    safe = repo.checkpoint_stage(claim, {"cursor": 1}, now=NOW)
    corrupt = repo.checkpoint_stage(claim, {"cursor": 2}, now=NOW)
    repo.connection.execute("UPDATE scheduler_checkpoints SET payload = '{}' WHERE checkpoint_id = ?", (corrupt.checkpoint_id,))
    repo.connection.commit()
    assert repo.load_checkpoint(claim).checkpoint_id == safe.checkpoint_id
    with pytest.raises(ContractError):
        api("checkpoint").resume_stage(safe, replace(work, input_digest="changed"))


def test_corrupt_only_checkpoint_fails_closed():
    repo = repository()
    submit(repo, item())
    claim = repo.claim_next("worker", now=NOW)
    repo.checkpoint_stage(claim, {"cursor": 1}, now=NOW)
    repo.connection.execute("UPDATE scheduler_checkpoints SET digest = 'corrupt'")
    repo.connection.commit()
    with pytest.raises(ContractError):
        repo.load_checkpoint(claim)


def test_partial_results_and_nonretryable_failures_are_not_success():
    repo = repository()
    work = item()
    submit(repo, work)
    claim = repo.claim_next("worker", now=NOW)
    repo.complete(claim, api("checkpoint").StageResult(output_digest="partial", coverage=0.5), now=NOW)
    assert repo.get_work(work.work_id).status is ExecutionStatus.PARTIAL
    assert repo.get_batch("batch").status is ExecutionStatus.FAILED_TERMINAL


def test_retry_delay_preserves_key_budget_and_deadline():
    repo = repository()
    work = item(max_attempts=2)
    submit(repo, work)
    claim = repo.claim_next("worker", now=NOW)
    failure = api("retry").WorkFailure("rate_limited", retryable=True, retry_after=5)
    repo.fail(claim, failure, now=NOW)
    assert repo.claim_next("worker", now=NOW + timedelta(seconds=4)) is None
    retried = repo.claim_next("worker", now=NOW + timedelta(seconds=5))
    assert retried.item.idempotency_key == claim.item.idempotency_key
    repo.fail(retried, failure, now=NOW + timedelta(seconds=5))
    assert repo.get_work(work.work_id).status is ExecutionStatus.FAILED_TERMINAL


def frame_ref(claim, name="frame.jpg", **changes):
    from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
    values = dict(kind=ArtifactKind.FRAME, scope=claim.item.scope,
                  storage_key=api("artifact_scope").artifact_scope_for(claim.item, claim.attempt_id).key(name),
                  content_digest="sha256:frame", size_bytes=10, media_type="image/jpeg",
                  source_refs=("source",), provenance=("worker",), created_at=NOW)
    values.update(changes)
    return ArtifactRef.create(**values)


def test_retry_reuses_exact_checkpoint_artifacts_without_copying_or_rewriting(tmp_path):
    path = tmp_path / "artifacts.db"
    repo = repository(path)
    work = item(max_attempts=3)
    submit(repo, work)
    first = repo.claim_next("one", now=NOW)
    ref = frame_ref(first)
    repo.checkpoint_stage(first, {"cursor": 1}, (ref,), coverage=.5, now=NOW)
    repo.fail(first, api("retry").WorkFailure("retryable", retryable=True), now=NOW)
    repo.connection.close()
    repo = repository(path)
    second = repo.claim_next("two", now=NOW + timedelta(seconds=1))
    restored = repo.load_checkpoint(second)
    assert restored.artifacts == (ref,)
    new = frame_ref(second, "next.jpg")
    repo.checkpoint_stage(second, {"cursor": 2}, (*restored.artifacts, new), coverage=.9,
                          now=NOW + timedelta(seconds=1))
    repo.complete(second, api("checkpoint").StageResult(output_digest="done", artifacts=(ref, new)),
                  now=NOW + timedelta(seconds=1))
    assert repo.load_checkpoint(second).artifacts == (ref, new)
    assert repo.get_batch("batch").status is ExecutionStatus.SUCCEEDED


def test_resume_rejects_unrecorded_other_attempt_and_mutated_inherited_reference():
    repo = repository()
    submit(repo, item())
    first = repo.claim_next("one", now=NOW)
    ref = frame_ref(first)
    repo.checkpoint_stage(first, {}, (ref,), now=NOW)
    repo.fail(first, api("retry").WorkFailure("retryable", retryable=True), now=NOW)
    second = repo.claim_next("two", now=NOW + timedelta(seconds=1))
    for bad in (frame_ref(first, "never-checkpointed.jpg"), frame_ref(first, content_digest="sha256:modified")):
        with pytest.raises(ContractError):
            repo.complete(second, api("checkpoint").StageResult(output_digest="bad", artifacts=(bad,)),
                          now=NOW + timedelta(seconds=1))
    assert repo.load_checkpoint(second).artifacts == (ref,)


def test_nonempty_checkpoint_recovery_after_expiry_and_confirmed_revocation(tmp_path):
    path = tmp_path / "crashed-artifact.db"
    repo = repository(path, lease_seconds=1)
    submit(repo, item())
    first = repo.claim_next("crashed", now=NOW)
    ref = frame_ref(first)
    repo.checkpoint_stage(first, {"frame": 1}, (ref,), coverage=.5, now=NOW)
    repo.connection.close()
    repo = repository(path, lease_seconds=1)
    later = NOW + timedelta(seconds=2)
    repo.resume_batch("batch", now=later)
    assert repo.claim_next("restarted", now=later) is None
    confirm_stopped_resources(repo, now=later)
    second = repo.claim_next("restarted", now=later)
    restored = repo.load_checkpoint(second)
    repo.complete(second, api("checkpoint").StageResult(output_digest="done", artifacts=restored.artifacts), now=later)
    assert repo.load_checkpoint(second).artifacts == (ref,)


def test_checkpoint_with_valid_digest_cannot_import_arbitrary_attempt_artifact():
    from xihevideo_causal_qa.contracts import canonical_json
    repo = repository()
    submit(repo, item())
    first = repo.claim_next("one", now=NOW)
    legitimate = frame_ref(first)
    safe = repo.checkpoint_stage(first, {}, (legitimate,), now=NOW)
    foreign = frame_ref(replace(first, attempt_id=first.attempt_id + "-foreign"))
    forged = replace(safe, checkpoint_id="forged", artifacts=(foreign,))
    repo.connection.execute("INSERT INTO scheduler_checkpoints(checkpoint_id,work_id,payload,digest) VALUES(?,?,?,?)",
                            (forged.checkpoint_id, first.item.work_id, canonical_json(forged), forged.digest()))
    repo.connection.commit()
    assert repo.load_checkpoint(first).checkpoint_id == safe.checkpoint_id
