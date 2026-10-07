import sqlite3
from dataclasses import replace

import pytest

from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.rollout.shadow_runner import ShadowRunner
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore
from tests.media.test_revision_scope_contract import make_scope


def runner():
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    store = InMemoryObjectStore({"production/answer": b"old"})
    return ShadowRunner(RolloutRepository(connection), store), store, connection


def test_shadow_has_separate_database_and_namespace_and_replays_without_provider():
    shadow, store, connection = runner()
    calls = []
    def execute(workspace):
        calls.append(workspace.namespace)
        workspace.connection.execute("CREATE TABLE private_test (id INTEGER)")
        workspace.objects.put("evidence.json", b"shadow")
        return {"stages": ["locate", "verify", "sufficiency"], "original_user_query_text": "private",
                "token": "secret", "generation": "g1"}
    trace = shadow.run_shadow_query(make_scope(), "q1", "snapshot-digest", execute)
    assert trace.status == "succeeded"
    assert len(calls) == 1
    replay = shadow.replay(make_scope(), "q1")
    assert replay["stages"] == ["locate", "verify", "sufficiency"]
    assert "private" not in str(replay) and "secret" not in str(replay)
    assert store.read("production/answer") == b"old"
    assert connection.execute("SELECT name FROM sqlite_master WHERE name='private_test'").fetchone() is None
    assert shadow.run_shadow_query(make_scope(), "q1", "snapshot-digest", execute) == trace
    with pytest.raises(ValueError):
        shadow.run_shadow_query(make_scope(), "q1", "different-input", execute)


def test_shadow_exception_is_isolated_and_unsafe_artifact_keys_rejected():
    shadow, store, _ = runner()
    def execute(workspace):
        workspace.objects.put("../../production/answer", b"invalid")
    trace = shadow.run_shadow_query(make_scope(), "q1", "digest", execute)
    assert trace.status == "failed"
    assert store.read("production/answer") == b"old"
    assert shadow.replay(make_scope(), "q1")["reason"] == "ValueError"


def test_replay_detects_artifact_tampering():
    shadow, store, _ = runner()
    trace = shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {"ok": True})
    store.put(trace.artifact_key, b"{}")
    with pytest.raises(ValueError, match="digest"):
        shadow.replay(make_scope(), "q1")


def test_replay_rejects_a_different_revision_in_the_same_video():
    shadow, _, _ = runner()
    shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {"generation": "g1"})
    with pytest.raises(ValueError, match="scope"):
        shadow.replay(replace(make_scope(), revision_id="other-revision"), "q1")


def test_idempotent_shadow_run_revalidates_persisted_artifact():
    shadow, store, _ = runner()
    trace = shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {"ok": True})
    store.put(trace.artifact_key, b"{}")
    with pytest.raises(ValueError, match="digest"):
        shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {"ok": True})


def test_query_and_preprocess_cannot_reuse_the_same_attempt_identity():
    shadow, _, _ = runner()
    shadow.run_shadow_query(make_scope(), "same", "digest", lambda w: {"kind": "query"})
    with pytest.raises(ValueError, match="identity"):
        shadow.run_shadow_preprocess(make_scope(), "same", "digest", lambda w: {"kind": "preprocess"})


def test_shadow_artifact_store_outage_is_a_failed_isolated_outcome(monkeypatch):
    shadow, store, _ = runner()
    def unavailable(*args):
        raise OSError("private storage address")
    monkeypatch.setattr(store, "put", unavailable)
    result = shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {"ok": True})
    assert result.status == "failed"
    assert shadow.replay(make_scope(), "q1")["status"] == "unresolved"
    assert "private" not in str(result)
    assert store.read("production/answer") == b"old"


@pytest.mark.parametrize("reason", ["milvus_unavailable", "projection_pending", "provider_failure", "coverage_gap"])
def test_shadow_technical_failure_is_never_an_absence_claim(reason):
    shadow, store, _ = runner()
    def fail(workspace):
        raise RuntimeError(reason)
    result = shadow.run_shadow_query(make_scope(), reason, "digest", fail)
    payload = shadow.replay(make_scope(), reason)
    assert result.status == "failed"
    assert payload.get("status") == "unresolved"
    assert not {"answer", "event_absent", "confirmed", "causal_edge"}.intersection(payload)
    assert store.read("production/answer") == b"old"


def test_replay_redacts_nested_provider_credentials():
    shadow, _, _ = runner()
    shadow.run_shadow_query(make_scope(), "q1", "digest", lambda w: {
        "provider": {"api_key": "sensitive-key", "cookie": "sensitive-cookie"},
        "stages": ["localization", "verification"],
    })
    payload = shadow.replay(make_scope(), "q1")
    assert "sensitive" not in str(payload)
    assert payload["stages"] == ["localization", "verification"]
