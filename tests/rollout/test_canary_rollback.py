import sqlite3

import pytest

from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.rollout.rollback import RollbackController
from xihevideo_causal_qa.services.migrations import MigrationRunner
from tests.media.test_revision_scope_contract import make_scope


def repository():
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    return RolloutRepository(connection)


class Publisher:
    def __init__(self, repo, fail=False):
        self.active = "new"
        self.fail = fail
        self.repo = repo
        self.calls = 0

    def restore(self, scope, *, expected_active, previous_active):
        self.calls += 1
        assert self.repo.is_paused(scope)
        assert self.repo.generation_frozen(scope, expected_active)
        if self.fail or self.active != expected_active:
            raise ValueError("cas_conflict")
        self.active = previous_active
        return self.active


def test_rollback_pauses_freezes_restores_and_is_durable_idempotent():
    repo = repository()
    publisher = Publisher(repo)
    controller = RollbackController(repo, publisher)
    kwargs = dict(scope=make_scope(), expected_active="new", previous_active="old",
                  reason="pts_regression", operator="operator-1", operation_id="rollback-1")
    result = controller.rollback_active_revision(**kwargs)
    assert result.status == "restored"
    assert controller.rollback_active_revision(**kwargs) == result
    assert publisher.calls == 1
    assert publisher.active == "old"
    assert repo.is_paused(make_scope())
    assert len(repo.audit_events(make_scope())) >= 2
    with pytest.raises(ValueError):
        controller.rollback_active_revision(**dict(kwargs, previous_active="another"))


def test_failed_rollback_stays_paused_for_manual_reconciliation():
    repo = repository()
    publisher = Publisher(repo, fail=True)
    result = RollbackController(repo, publisher).rollback_active_revision(
        make_scope(), expected_active="new", previous_active="old", reason="failure",
        operator="operator-1", operation_id="rollback-2")
    assert result.status == "manual_reconcile"
    assert publisher.active == "new"
    assert repo.is_paused(make_scope())


def test_audit_history_cannot_be_rewritten():
    repo = repository()
    repo.append_audit(make_scope(), "test", {"reason": "checked"}, event_id="audit-1")
    with pytest.raises(sqlite3.IntegrityError):
        repo.connection.execute("DELETE FROM rollout_audit")


def rollback_args(operation_id="first"):
    return dict(scope=make_scope(), expected_active="new", previous_active="old",
                reason="regression", operator="operator-1", operation_id=operation_id)


def test_different_rollback_ids_cannot_race_the_same_pointer():
    repo = repository()
    outcomes = []
    class RacingPublisher(Publisher):
        def restore(self, scope, **kwargs):
            if self.calls == 0:
                self.calls += 1
                outcomes.append(controller.rollback_active_revision(**rollback_args("competitor")))
                self.calls -= 1
            return super().restore(scope, **kwargs)
    publisher = RacingPublisher(repo)
    controller = RollbackController(repo, publisher)
    result = controller.rollback_active_revision(**rollback_args())
    assert publisher.calls == 1
    assert result.status == "restored"
    assert outcomes[0].status == "manual_reconcile"


def test_interrupted_rollback_blocks_another_operation_after_reopen(tmp_path):
    path = tmp_path / "rollout.db"
    connection = sqlite3.connect(path)
    MigrationRunner().apply(connection)
    repo = RolloutRepository(connection)
    class CrashPublisher:
        def restore(self, *args, **kwargs):
            raise KeyboardInterrupt("process exited before result")
    with pytest.raises(KeyboardInterrupt):
        RollbackController(repo, CrashPublisher()).rollback_active_revision(**rollback_args())
    connection.close()
    reopened = RolloutRepository(sqlite3.connect(path))
    publisher = Publisher(reopened)
    result = RollbackController(reopened, publisher).rollback_active_revision(**rollback_args("after-restart"))
    assert result.status == "manual_reconcile"
    assert publisher.calls == 0
    assert reopened.is_paused(make_scope())
    reopened.connection.close()


def test_pointer_side_effect_requires_a_durable_top_level_intent():
    repo = repository()
    publisher = Publisher(repo)
    with repo.transaction():
        with pytest.raises(ValueError, match="transaction"):
            RollbackController(repo, publisher).rollback_active_revision(**rollback_args())
    assert publisher.calls == 0


@pytest.mark.parametrize("table", ["rollout_audit", "release_checkpoints"])
def test_insert_or_replace_cannot_rewrite_append_only_history(table):
    repo = repository()
    repo.append_audit(make_scope(), "test", {"original": True}, event_id="audit-1")
    repo.checkpoint(make_scope(), "checkpoint-1", "test", {"original": True})
    row = list(repo.connection.execute("SELECT * FROM " + table).fetchone())
    row[3] = '{"original":false}'
    with pytest.raises(sqlite3.IntegrityError):
        repo.connection.execute("INSERT OR REPLACE INTO " + table + " VALUES(?,?,?,?,?,?)", row)


def test_audit_reads_reject_corrupted_payload_digest():
    repo = repository()
    repo.append_audit(make_scope(), "test", {"original": True}, event_id="audit-1")
    repo.connection.execute("DROP TRIGGER rollout_audit_no_update")
    repo.connection.execute("UPDATE rollout_audit SET payload_json='{}'")
    with pytest.raises(ValueError, match="digest"):
        repo.audit_events(make_scope())


def test_shared_sqlite_row_factory_preserves_audit_and_checkpoint_idempotency():
    from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository
    from xihevideo_causal_qa.storage.index_repository import IndexRepository

    repo = repository()
    SQLiteRuntimeRepository(repo.connection)
    IndexRepository(repo.connection)
    assert repo.connection.row_factory is sqlite3.Row
    assert repo.checkpoint(make_scope(), "shared", "test", {"ok": True})
    assert not repo.checkpoint(make_scope(), "shared", "test", {"ok": True})
    assert repo.append_audit(make_scope(), "test", {"ok": True}, event_id="shared") == "shared"
    assert repo.append_audit(make_scope(), "test", {"ok": True}, event_id="shared") == "shared"
    publisher = Publisher(repo)
    controller = RollbackController(repo, publisher)
    result = controller.rollback_active_revision(**rollback_args())
    assert controller.rollback_active_revision(**rollback_args()) == result
    assert publisher.calls == 1


def test_rollback_fence_serializes_separate_sqlite_connections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "shared.db"
    connection = sqlite3.connect(path)
    MigrationRunner().apply(connection)
    connection.close()
    entered, release = Event(), Event()
    calls = []
    class BlockingPublisher:
        def restore(self, scope, **kwargs):
            calls.append(kwargs)
            entered.set()
            assert release.wait(5)
            return kwargs["previous_active"]
    def attempt(operation_id):
        connection = sqlite3.connect(path)
        try:
            return RollbackController(RolloutRepository(connection), BlockingPublisher()).rollback_active_revision(
                **rollback_args(operation_id))
        finally:
            connection.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(attempt, "first")
        try:
            assert entered.wait(5)
            second = pool.submit(attempt, "second").result(timeout=5)
            assert second.status == "manual_reconcile"
        finally:
            release.set()
        assert first.result(timeout=5).status == "restored"
    assert len(calls) == 1
