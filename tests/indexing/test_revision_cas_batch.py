from dataclasses import replace
import sqlite3

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef, ArtifactRetentionSnapshot
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit
from tests.storage.test_revision_cas import active_pointer
from tests.media.test_integration_revision_timeline import make_service, create_revision, full_mapping
from xihevideo_causal_qa.services.revision_service import PublishResult


def test_artifact_scope_separates_tenant_revision_shard_attempt_and_input():
    work = item()
    scope = api("artifact_scope").artifact_scope_for
    original = scope(work, "attempt-1").key("frame.jpg")
    alternatives = (item(tenant="other"), item(revision="other"), item(shard="other"),
                    item(input_digest="changed"))
    assert all(scope(other, "attempt-1").key("frame.jpg") != original for other in alternatives)
    assert scope(work, "attempt-2").key("frame.jpg") != original
    with pytest.raises(ContractError):
        scope(work, "attempt-1").key("../frame.jpg")


def test_checkpoint_rejects_cross_scope_and_previous_attempt_artifacts():
    repo = repository()
    submit(repo, item())
    claim = repo.claim_next("worker", now=NOW)
    ref = ArtifactRef.create(kind=ArtifactKind.FRAME, scope=claim.item.scope,
                            storage_key=api("artifact_scope").artifact_scope_for(claim.item, claim.attempt_id).key("frame.jpg"),
                            content_digest="sha256:frame", size_bytes=1, media_type="image/jpeg",
                            source_refs=("source",), provenance=("worker",), created_at=NOW)
    repo.checkpoint_stage(claim, {}, (ref,), now=NOW)
    values = {name: getattr(ref, name) for name in ref.__dataclass_fields__ if name != "artifact_id"}
    for bad in (ArtifactRef.create(**{**values, "scope": replace(ref.scope, tenant_id="other")}),
                ArtifactRef.create(**{**values, "storage_key": "old-revision/frame.jpg"})):
        with pytest.raises(ContractError):
            repo.complete(claim, api("checkpoint").StageResult(output_digest="bad", artifacts=(bad,)), now=NOW)


def test_real_revision_cas_only_after_all_required_stages_and_shards(tmp_path):
    path = tmp_path / "publication.db"
    repo = repository(path)
    media_connection = sqlite3.connect(path)
    paths = {}
    service, policy = make_service(media_connection, paths)
    new = create_revision(service, tmp_path, paths, "new", b"new")
    service.commit_mapping(new.revision.revision_id, full_mapping(new, policy))
    revision = new.revision
    scope = ScopeContext("tenant-1", "org-1", "video-1", revision.source_checksum,
                         revision.revision_id, revision.timeline_version, revision.provenance)
    works = tuple(item(scope=scope, stage=stage, shard=shard) for stage, shard in
                  (("source_checksum", "all"), ("media_probe", "all"), ("timeline", "all"),
                   ("frame", "one"), ("frame", "two")))
    request = api().PublicationRequest(scope, None, ("source_checksum", "media_probe", "timeline", "frame"),
                                       tuple(work.work_id for work in works))
    submit(repo, *works, publications=(request,))
    port = api("publication").RevisionPublicationPort(service)
    assert api("publication").publish_ready(repo, "batch", port) == ()
    for _ in range(4):
        claim = repo.claim_next("worker", now=NOW)
        repo.complete(claim, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    assert api("publication").publish_ready(repo, "batch", port) == ()
    assert active_pointer(repo.connection) is None
    last = repo.claim_next("worker", now=NOW)
    repo.complete(last, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    results = api("publication").publish_ready(repo, "batch", port)
    assert results[0].published
    assert active_pointer(repo.connection) == revision.revision_id
    assert repo.get_batch("batch").status is ExecutionStatus.SUCCEEDED
    assert api("publication").publish_ready(repo, "batch", port) == ()


def test_partial_stage_and_generation_mismatch_keep_staging():
    repo = repository()
    work = item(generation="g1")
    publication = api().PublicationRequest(work.scope, None, (work.stage,), (work.work_id,), "g1")
    submit(repo, work, publications=(publication,))
    claim = repo.claim_next("worker", now=NOW)
    with pytest.raises(ContractError):
        repo.complete(claim, api("checkpoint").StageResult(output_digest="wrong", generation="g2"), now=NOW)
    repo.complete(claim, api("checkpoint").StageResult(output_digest="partial", generation="g1", coverage=.5), now=NOW)
    class ForbiddenPort:
        def publish_revision_cas(self, *args, **kwargs):
            pytest.fail("partial revision must not reach CAS")
    assert api("publication").publish_ready(repo, "batch", ForbiddenPort()) == ()
    assert repo.get_batch("batch").publication_states == ("staging",)


def test_cas_conflict_is_terminal_and_preserves_active_pointer(tmp_path):
    path = tmp_path / "publication.db"
    repo = repository(path)
    media_connection = sqlite3.connect(path)
    paths = {}
    service, policy = make_service(media_connection, paths)
    record = create_revision(service, tmp_path, paths, "candidate", b"candidate")
    service.commit_mapping(record.revision.revision_id, full_mapping(record, policy))
    revision = record.revision
    scope = ScopeContext("tenant-1", "org-1", "video-1", revision.source_checksum,
                         revision.revision_id, revision.timeline_version, revision.provenance)
    works = tuple(item(scope=scope, stage=stage) for stage in ("source_checksum", "media_probe", "timeline"))
    publication = api().PublicationRequest(scope, "not-active", tuple(w.stage for w in works), tuple(w.work_id for w in works))
    submit(repo, *works, publications=(publication,))
    for _ in works:
        claim = repo.claim_next("worker", now=NOW)
        repo.complete(claim, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    outcome = api("publication").publish_ready(repo, "batch", api("publication").RevisionPublicationPort(service))[0]
    assert outcome.error_code is ErrorCode.CAS_CONFLICT
    assert active_pointer(repo.connection) is None
    assert repo.get_batch("batch").status is ExecutionStatus.FAILED_TERMINAL


def test_required_shard_cannot_be_omitted_from_publication_gate():
    one, two = item(shard="one"), item(shard="two")
    publication = api().PublicationRequest(one.scope, None, ("scan",), (one.work_id,))
    with pytest.raises(ContractError, match="missing required shard"):
        api().BatchRequest("batch", (one, two), (publication,))


def test_gc_dry_run_and_atomic_retention_guard_protect_lineage_and_active_generation():
    module = api("artifact_scope")
    scope = item().scope
    candidates = (module.OrphanCandidate("derived", scope, "g1"),
                  module.OrphanCandidate("canonical", scope, "g1", canonical=True),
                  module.OrphanCandidate("active-vector", scope, "g-active", kind="vector"),
                  module.OrphanCandidate("answer", scope, "g1"))
    deleted = []
    class Port:
        def active_generations(self, scope):
            return {"g-active"}
        def read_retention(self, artifact_id, *, observed_at):
            return ArtifactRetentionSnapshot(artifact_id, scope, 0, (),
                ("answer",) if artifact_id == "answer" else (), (), None, observed_at, ("authority",))
        def delete_if_unreferenced(self, candidate):
            # This port must recheck retention + active generation atomically.
            deleted.append(candidate.artifact_id)
            return True
    port = Port()
    report = module.reconcile_orphans(candidates, port, now=NOW)
    assert report.eligible == ("derived",) and not deleted
    report = module.reconcile_orphans(candidates, port, now=NOW, dry_run=False, approved=True)
    assert report.deleted == ("derived",) and deleted == ["derived"]
    with pytest.raises(ContractError):
        module.reconcile_orphans(candidates, port, now=NOW, dry_run=False)


def ready_publication(repo):
    work = item()
    request = api().PublicationRequest(work.scope, None, (work.stage,), (work.work_id,))
    submit(repo, work, publications=(request,))
    claim = repo.claim_next("worker", now=NOW)
    repo.complete(claim, api("checkpoint").StageResult(output_digest="done"), now=NOW)
    return request


def test_publication_response_lost_requires_authority_reconciliation():
    repo = repository()
    request = ready_publication(repo)
    class Port:
        calls = 0
        def publish_revision_cas(self, request, readiness, *, idempotency_key):
            self.calls += 1
            raise TimeoutError("response lost after remote commit")
        def resolve_publication(self, request, *, idempotency_key):
            return PublishResult(True, request.scope.revision_id, None)
    port = Port()
    api("publication").publish_ready(repo, "batch", port)
    assert repo.get_batch("batch").publication_states == ("manual_reconcile",)
    api("publication").publish_ready(repo, "batch", port)
    assert port.calls == 1
    api("publication").reconcile_publications(repo, "batch", port)
    assert repo.get_batch("batch").status is ExecutionStatus.SUCCEEDED


def test_publication_missing_port_and_cancelled_batch_fail_closed():
    repo = repository()
    ready_publication(repo)
    api("publication").publish_ready(repo, "batch", None)
    assert repo.get_batch("batch").publication_states == ("blocked",)
    class Port:
        def publish_revision_cas(self, *args, **kwargs):
            pytest.fail("cancelled batch cannot publish")
    repo.request_cancel("batch")
    api("publication").publish_ready(repo, "batch", Port())
    assert repo.get_batch("batch").status is ExecutionStatus.CANCELLED


def test_gc_failed_delete_is_reported_and_retention_scope_is_validated():
    module = api("artifact_scope")
    scope = item().scope
    candidates = (module.OrphanCandidate("orphan", scope, "g1"),)
    class Port:
        def active_generations(self, scope):
            return ()
        def read_retention(self, artifact_id, *, observed_at):
            return ArtifactRetentionSnapshot(artifact_id, scope, 0, (), (), (), None, observed_at, ("authority",))
        def delete_if_unreferenced(self, candidate):
            raise OSError("object store unavailable")
    report = module.reconcile_orphans(candidates, Port(), now=NOW, dry_run=False, approved=True)
    assert report.failed == {"orphan": "OSError"}


def test_two_publication_dispatchers_make_only_one_cas(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    path = tmp_path / "publication.db"
    first, second = repository(path), repository(path)
    request = ready_publication(first)
    entered, release = Event(), Event()
    class Port:
        calls = 0
        def publish_revision_cas(self, request, readiness, *, idempotency_key):
            self.calls += 1
            entered.set()
            assert release.wait(3)
            return PublishResult(True, request.scope.revision_id, None)
    port = Port()
    with ThreadPoolExecutor(1) as executor:
        pending = executor.submit(api("publication").publish_ready, first, "batch", port)
        assert entered.wait(3)
        assert api("publication").publish_ready(second, "batch", port) == ()
        release.set()
        assert pending.result()[0].published
    assert port.calls == 1
