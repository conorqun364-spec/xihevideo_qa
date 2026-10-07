"""Run the frozen Phase 3C matrix inside the real Phase 5 shadow workspace."""

from __future__ import annotations

import json
import sqlite3

import pytest

from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.rollout.shadow_runner import ShadowRunner
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore
from tests.events import matrix_support
from tests.events.repository_support import make_cluster, make_repository, make_verification
from tests.media.test_revision_scope_contract import make_scope


OCCURRENCE_TABLES = (
    "action_observations", "occurrence_cluster_decisions", "canonical_events",
    "event_occurrences", "occurrence_members", "evidence_spans",
    "action_merge_profiles", "observation_dedupe_decisions",
    "observation_duplicate_members", "verification_aggregates",
    "boundary_refinement_results",
)


def occurrence_rows(connection):
    return {
        table: tuple(connection.execute(f"SELECT * FROM {table} ORDER BY rowid"))
        for table in OCCURRENCE_TABLES
    }


@pytest.fixture
def production():
    connection, repository = make_repository()
    try:
        cluster = make_cluster(("production-observation",))
        repository.append_observations(cluster.observations)
        occurrence = repository.publish_occurrence(cluster, make_verification(cluster))
        store = InMemoryObjectStore({"production/occurrence.json": canonical_json(occurrence).encode()})
        scope = make_scope(source_checksum=occurrence.source_checksum)
        yield connection, store, scope
    finally:
        connection.close()


@pytest.mark.parametrize(
    "case", matrix_support.FIXTURE["cases"],
    ids=lambda case: case["id"] + "-" + case["name"],
)
def test_shadow_occurrence_matrix_publishes_in_workspace_and_replays_without_provider(
    case, production, monkeypatch,
):
    connection, store, scope = production
    before_rows = occurrence_rows(connection)
    assert before_rows["event_occurrences"] and before_rows["occurrence_members"]
    before_objects = {key: store.read(key) for key in store.keys()}
    saved_path = (
        matrix_support.FIXTURE_PATH.parent / "occurrence_matrix_v1"
        / f"case_{case['id']:0>2}.json"
    )
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["fixture_version"] == matrix_support.FIXTURE["fixture_version"]
    shadow_id = "occurrence-matrix-" + case["id"]
    input_digest = sha256_digest((
        matrix_support.FIXTURE["fixture_version"], case, matrix_support.profile_for(case),
    ))
    workspaces = []

    def execute(workspace):
        workspaces.append(workspace)
        assert workspace.connection is not connection
        assert workspace.connection.execute("SELECT COUNT(*) FROM event_occurrences").fetchone() == (0,)
        result = matrix_support.execute_case(case, connection=workspace.connection)
        artifacts = matrix_support.stable_artifact(result.artifacts)
        assert artifacts == saved["artifacts"]
        assert result.answer == case["expected_answer"]

        # These reads prove the helper used the borrowed connection and left it open.
        revisions = [json.loads(row[0]) for row in workspace.connection.execute(
            "SELECT payload_json FROM event_occurrences ORDER BY occurrence_id, occurrence_revision"
        )]
        assert matrix_support.stable_artifact(revisions) == saved["artifacts"]["occurrence_revisions"]
        members = tuple(workspace.connection.execute(
            "SELECT occurrence_revision_id, observation_id FROM occurrence_members "
            "ORDER BY occurrence_revision_id, observation_id"
        ))
        assert members == tuple(sorted(
            (revision["occurrence_revision_id"], observation_id)
            for revision in saved["artifacts"]["occurrence_revisions"]
            for observation_id in revision["member_observation_ids"]
        ))
        assert tuple(workspace.connection.execute(
            "SELECT observation_id FROM action_observations ORDER BY observation_id"
        )) == tuple((row["observation_id"],) for row in artifacts["raw_observations"])
        assert workspace.connection.execute(
            "SELECT profile_id, version FROM action_merge_profiles"
        ).fetchall() == [(result.profile.profile_id, result.profile.version)]
        assert workspace.connection.execute("PRAGMA foreign_key_check").fetchall() == []

        workspace.objects.put("matrix.json", canonical_json(artifacts).encode())
        return {
            "fixture_version": saved["fixture_version"], "case_id": case["id"],
            "matrix_digest": result.matrix.digest(), "artifacts": artifacts,
        }

    shadow = ShadowRunner(RolloutRepository(connection), store)
    trace = shadow.run_shadow_query(scope, shadow_id, input_digest, execute)
    assert trace.status == "succeeded", shadow.replay(scope, shadow_id)
    assert len(workspaces) == 1
    workspace = workspaces[0]
    assert trace.artifact_key == workspace.namespace + "/trace.json"
    assert set(store.keys()) - set(before_objects) == {
        workspace.namespace + "/matrix.json", workspace.namespace + "/trace.json",
    }
    assert workspace.namespace.startswith("shadow/")
    assert json.loads(store.read(workspace.namespace + "/matrix.json")) == saved["artifacts"]
    assert occurrence_rows(connection) == before_rows
    assert {key: store.read(key) for key in before_objects} == before_objects
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        workspace.connection.execute("SELECT 1")

    after_objects = {key: store.read(key) for key in store.keys()}
    expected_trace = json.loads(store.read(trace.artifact_key))
    assert expected_trace["artifacts"] == saved["artifacts"]
    assert sha256_digest(expected_trace) == trace.payload_digest
    metadata_changes = connection.total_changes

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not execute providers, recreate a workspace, or write artifacts")

    with monkeypatch.context() as replay_guard:
        replay_guard.setattr(matrix_support, "execute_case", forbidden)
        replay_guard.setattr(matrix_support, "verification_for", forbidden)
        replay_guard.setattr(matrix_support, "boundary_for", forbidden)
        replay_guard.setattr(MigrationRunner, "apply", forbidden)
        replay_guard.setattr(sqlite3, "connect", forbidden)
        replay_guard.setattr(store, "put", forbidden)
        replay_guard.setattr(store, "delete", forbidden)
        restored = ShadowRunner(RolloutRepository(connection), store)
        assert restored.replay(scope, shadow_id) == expected_trace
        assert restored.run_shadow_query(scope, shadow_id, input_digest, execute) == trace

    assert len(workspaces) == 1
    assert connection.total_changes == metadata_changes
    assert occurrence_rows(connection) == before_rows
    assert {key: store.read(key) for key in store.keys()} == after_objects
