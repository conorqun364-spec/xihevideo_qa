from dataclasses import replace

import pytest

from tests.storage.test_artifact_gc import make_repository, make_scope, NOW
from tests.storage.test_filesystem_store import reference
from xihevideo_causal_qa.app.query_providers import StoredEvidence
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore


def setup_artifacts(count=3):
    repository, connection = make_repository()
    artifacts = FileSystemArtifactStore(InMemoryObjectStore(), repository)
    refs = tuple(reference(storage_key=f'inputs/{index}.json', created_at=NOW) for index in range(count))
    for ref in refs:
        artifacts.put(b'observation', ref)
    return repository, connection, artifacts, refs


def bulk_method(repository):
    method = getattr(repository, 'add_active_artifact_references', None)
    assert callable(method), 'bulk reference registration is required'
    return method


def refcounts(connection):
    return dict(connection.execute('SELECT artifact_id,ref_count FROM physical_artifacts'))


def test_bulk_reference_registration_owns_one_transaction_and_matches_scalar_ids():
    repository, connection, artifacts, refs = setup_artifacts(12)
    sql = []
    connection.set_trace_callback(sql.append)
    result = bulk_method(repository)(tuple(ref.artifact_id for ref in refs),
        reference_type='query_evidence', owner_id='query-1', created_at=NOW)
    connection.set_trace_callback(None)
    assert sum(statement.upper() == 'COMMIT' for statement in sql) == 1
    assert sum(statement.upper() == 'BEGIN IMMEDIATE' for statement in sql) == 1
    assert len(result) == len(refs)
    assert set(refcounts(connection).values()) == {1}
    assert result == tuple(repository.add_active_artifact_reference(ref.artifact_id,
        reference_type='query_evidence', owner_id='query-1', created_at=NOW) for ref in refs)
    assert set(refcounts(connection).values()) == {1}
    for ref in refs:
        with pytest.raises(ValueError, match='protected'):
            artifacts.delete(ref)


def test_missing_artifact_in_middle_rolls_back_entire_reference_batch():
    repository, connection, _, refs = setup_artifacts()
    existing = repository.add_active_artifact_reference(refs[0].artifact_id,
        reference_type='query_evidence', owner_id='existing-query', created_at=NOW)
    before = refcounts(connection)
    sql = []
    connection.set_trace_callback(sql.append)
    with pytest.raises(ContractError) as caught:
        bulk_method(repository)((refs[1].artifact_id, 'artifact-does-not-exist', refs[2].artifact_id),
            reference_type='query_evidence', owner_id='new-query', created_at=NOW)
    connection.set_trace_callback(None)
    assert caught.value.code is ErrorCode.CONTRACT_INVALID
    assert refcounts(connection) == before
    assert list(connection.execute('SELECT reference_id FROM active_artifact_references')) == [(existing,)]
    assert not connection.in_transaction
    assert not any(statement.upper() == 'COMMIT' for statement in sql)
    assert sum(statement.upper() == 'ROLLBACK' for statement in sql) == 1


def test_duplicate_and_repeated_bulk_calls_are_idempotent():
    repository, connection, _, refs = setup_artifacts(1)
    ids = (refs[0].artifact_id, refs[0].artifact_id)
    method = bulk_method(repository)
    first = method(ids, reference_type='query_evidence', owner_id='query-1', created_at=NOW)
    assert first[0] == first[1]
    assert method(ids, reference_type='query_evidence', owner_id='query-1', created_at=NOW) == first
    assert set(refcounts(connection).values()) == {1}
    repository.release_active_artifact_reference(first[0], released_at=NOW)
    assert set(refcounts(connection).values()) == {0}
    # Match the existing scalar API: a released reference identity stays released.
    assert method(ids, reference_type='query_evidence', owner_id='query-1', created_at=NOW) == first
    assert set(refcounts(connection).values()) == {0}


def test_empty_batch_performs_no_database_writes():
    repository, connection, _, _ = setup_artifacts(1)
    sql = []
    connection.set_trace_callback(sql.append)
    assert bulk_method(repository)((), reference_type='query_evidence', owner_id='query-1', created_at=NOW) == ()
    connection.set_trace_callback(None)
    assert sql == []


def test_manifest_protects_all_validated_dependencies_in_one_commit():
    repository, connection, artifacts, refs = setup_artifacts(12)
    evidence = StoredEvidence.__new__(StoredEvidence)
    evidence.references = {ref.artifact_id: ref for ref in refs}
    evidence.rows = {}
    sql = []
    connection.set_trace_callback(sql.append)
    result = evidence.manifest(artifacts, make_scope(), 'query-1')
    connection.set_trace_callback(None)
    assert len(result['dependencies']) == len(refs)
    assert set(refcounts(connection).values()) == {1}
    assert sum(statement.upper() == 'COMMIT' for statement in sql) == 1


def test_manifest_scope_failure_precedes_any_reference_registration():
    repository, connection, artifacts, refs = setup_artifacts(1)
    evidence = StoredEvidence.__new__(StoredEvidence)
    evidence.references = {refs[0].artifact_id: refs[0]}
    evidence.rows = {}
    with pytest.raises(ContractError) as caught:
        evidence.manifest(artifacts, replace(make_scope(), video_id='other-video'), 'query-1')
    assert caught.value.code is ErrorCode.REVISION_MISMATCH
    assert connection.execute('SELECT COUNT(*) FROM active_artifact_references').fetchone()[0] == 0
    assert set(refcounts(connection).values()) == {0}
