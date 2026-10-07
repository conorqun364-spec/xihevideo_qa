from __future__ import annotations

import asyncio
from dataclasses import replace
import importlib
import sqlite3

import pytest

from xihevideo_causal_qa.batch.checkpoint import StageResult
from xihevideo_causal_qa.batch.contracts import BatchRequest, PublicationRequest
from xihevideo_causal_qa.batch.publication import publish_ready, reconcile_publications
from xihevideo_causal_qa.batch.scheduler import VideoBatchScheduler
from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy, resolve_rollout_context
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_service import PublishResult, RevisionReadiness, RevisionStageStatus
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.workers.video_worker import StageHandler, VideoWorker
from tests.indexing.vector_support import setup_index, build
from tests.runtime.test_batch_contracts import NOW, item, repository


def bridge():
    return importlib.import_module("xihevideo_causal_qa.services.batch_service")


def context(scope, *, batch_id="batch", scheduler=True, indexing=True, selected=True):
    return resolve_rollout_context(
        RolloutPolicy("flags-v1", FeatureFlags(new_scheduler_enabled=scheduler,
                      progressive_indexing_enabled=indexing), (scope.tenant_id,), 100 if selected else 0),
        request_id=batch_id, scope=scope, base_index_revision="base-old", index_generations=("generation-old",),
    )


def request_for(scope, *, expected="base-old", generation="generation-new", batch_id="batch"):
    scan = item(batch=batch_id, scope=scope, stage="scan", generation=generation)
    index = item(batch=batch_id, scope=scope, stage="index_projection", generation=generation,
                 dependencies=(scan.work_id,))
    publication = PublicationRequest(scope, expected, ("scan", "index_projection"),
                                     (scan.work_id, index.work_id), generation)
    return BatchRequest(batch_id, (scan, index), (publication,))


def readiness(request, **statuses):
    publication = request.publications[0]
    values = {stage: RevisionStageStatus.READY for stage in publication.required_stages}
    values.update(statuses)
    return RevisionReadiness(publication.scope.revision_id, values)


def stage(fixture, generation="generation-new", base="base-new"):
    result = fixture.runtime.index_evidence_revision(
        fixture.scope, tuple(e.evidence_id for e in fixture.evidence), fixture.contract,
        generation=generation, base_index_revision=base,
    )
    assert result.status == "ready", result


def pipeline(fixture, repo, *, coverage=1):
    calls = []
    async def execute(work):
        calls.append(work.item.stage)
        if work.item.stage == "index_projection":
            assert fixture.repository.get_active(fixture.scope).base_index_revision == "base-old"
            stage(fixture)
        return StageResult(output_digest="done", generation=work.item.generation,
                           coverage=coverage if work.item.stage == "index_projection" else 1)
    port = bridge().IndexPublicationPort(fixture.runtime)
    scheduler = VideoBatchScheduler(repo, VideoWorker({s: StageHandler(execute, retry_safe=True)
                                    for s in ("scan", "index_projection")}), publication_port=port,
                                    clock=lambda: NOW, poll_interval=.001)
    return scheduler, calls


def test_real_scheduler_required_stages_publish_vector_index_and_return_media_identity(tmp_path):
    async def scenario():
        path = tmp_path / "batch-index.db"
        fixture = setup_index(path)
        build(fixture, "generation-old", "base-old")
        repo = repository(path)
        scheduler, calls = pipeline(fixture, repo)
        request = request_for(fixture.scope)
        service = bridge().BatchService(scheduler, legacy_handler=lambda *_: pytest.fail("enabled route"))
        assert service.submit_batch(request, context(fixture.scope)).status is ExecutionStatus.PENDING
        assert publish_ready(repo, "batch", scheduler.publication_port) == ()
        result = await service.run_batch(request, context(fixture.scope))
        assert result.status is ExecutionStatus.SUCCEEDED
        assert calls == ["scan", "index_projection"]
        active = fixture.repository.get_active(fixture.scope)
        assert active.base_index_revision == "base-new"
        assert active.predecessor == "base-old"
        assert active.scope == fixture.scope and active.index_generations == ("generation-new",)
        assert fixture.connection.execute("SELECT count(*) FROM index_publication_history").fetchone()[0] == 2
        assert repo.get_batch("batch").publication_states == ("published",)
        receipt = scheduler.publication_port.publish_revision_cas(request.publications[0], readiness(request), idempotency_key="check-existing")
        assert isinstance(receipt, PublishResult) and not receipt.published
        assert receipt.error_code is ErrorCode.CAS_CONFLICT
        assert receipt.active_revision_id == fixture.scope.revision_id
        assert receipt.active_revision_id != active.base_index_revision
    asyncio.run(scenario())


@pytest.mark.parametrize("selected,scheduler,indexing", [(False, True, True), (True, False, True), (True, True, False)])
def test_disabled_flags_preserve_legacy_return_and_make_zero_scheduler_or_index_work(tmp_path, selected, scheduler, indexing):
    fixture = setup_index(tmp_path / "disabled.db")
    repo = repository(tmp_path / "disabled.db")
    runner, calls = pipeline(fixture, repo)
    sentinel = object()
    legacy_calls = []
    def legacy(request, frozen_context):
        legacy_calls.append((request, frozen_context))
        return sentinel
    service = bridge().BatchService(runner, legacy_handler=legacy)
    request = request_for(fixture.scope)
    frozen = context(fixture.scope, selected=selected, scheduler=scheduler, indexing=indexing)
    assert service.submit_batch(request, frozen) is sentinel
    assert legacy_calls == [(request, frozen)]
    assert repo.queue_depth() == 0 and not calls
    assert fixture.connection.execute("SELECT count(*) FROM scheduler_batches").fetchone()[0] == 0
    assert fixture.connection.execute("SELECT count(*) FROM index_generations").fetchone()[0] == 0
    assert fixture.client.calls == []


def test_flags_freeze_across_service_recreation_and_async_legacy_result_is_preserved(tmp_path):
    async def scenario():
        path = tmp_path / "flags.db"
        fixture = setup_index(path)
        runner, _ = pipeline(fixture, repository(path))
        sentinel = object()
        seen = []
        def legacy(request, frozen):
            seen.append(frozen)
            return sentinel
        request = request_for(fixture.scope)
        disabled = context(fixture.scope, scheduler=False)
        assert bridge().BatchService(runner, legacy_handler=legacy).submit_batch(request, disabled) is sentinel
        async def async_legacy(request, frozen):
            return legacy(request, frozen)
        other, _ = pipeline(fixture, repository(path))
        service = bridge().BatchService(other, legacy_handler=async_legacy)
        assert await service.run_batch(request, context(fixture.scope)) is sentinel
        assert seen == [disabled, disabled]
        assert other.repository.queue_depth() == 0
    asyncio.run(scenario())


def test_enabled_batch_keeps_frozen_flags_when_policy_is_disabled_after_submit(tmp_path):
    async def scenario():
        path = tmp_path / "enabled.db"
        fixture = setup_index(path)
        build(fixture, "generation-old", "base-old")
        runner, _ = pipeline(fixture, repository(path))
        service = bridge().BatchService(runner, legacy_handler=lambda *_: pytest.fail("frozen enabled batch"))
        request = request_for(fixture.scope)
        service.submit_batch(request, context(fixture.scope))
        replacement = bridge().BatchService(runner, legacy_handler=lambda *_: pytest.fail("frozen enabled batch"))
        result = await replacement.run_batch(request, context(fixture.scope, scheduler=False))
        assert result.status is ExecutionStatus.SUCCEEDED
    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["scope", "request_id", "frozen_base", "request_digest"])
def test_context_and_batch_identity_mismatches_are_rejected_before_work(tmp_path, change):
    fixture = setup_index(tmp_path / "identity.db")
    repo = repository(tmp_path / "identity.db")
    runner, _ = pipeline(fixture, repo)
    legacy_calls = []
    service = bridge().BatchService(runner, legacy_handler=lambda *_: legacy_calls.append(True))
    request = request_for(fixture.scope)
    frozen = context(fixture.scope, scheduler=False)
    service.submit_batch(request, frozen)
    if change == "scope":
        supplied = replace(frozen, scope=replace(fixture.scope, tenant_id="other"))
    elif change == "request_id":
        supplied = replace(frozen, request_id="another")
    elif change == "frozen_base":
        supplied = replace(frozen, base_index_revision="another-base")
    else:
        supplied = frozen
        request = BatchRequest("batch", (replace(request.items[0], input_digest="changed"),))
    with pytest.raises((ContractError, ValueError)):
        service.submit_batch(request, supplied)
    assert len(legacy_calls) == 1 and repo.queue_depth() == 0


def test_nonindex_work_only_requires_scheduler_flag_and_partial_never_publishes(tmp_path):
    async def scenario():
        fixture = setup_index(tmp_path / "partial.db")
        build(fixture, "generation-old", "base-old")
        repo = repository(tmp_path / "partial.db")
        runner, calls = pipeline(fixture, repo, coverage=.5)
        service = bridge().BatchService(runner, legacy_handler=lambda *_: pytest.fail("enabled"))
        plain = BatchRequest("plain", (item(batch="plain", scope=fixture.scope),))
        result = await service.run_batch(plain, context(fixture.scope, batch_id="plain", indexing=False))
        assert result.status is ExecutionStatus.SUCCEEDED
        result = await service.run_batch(request_for(fixture.scope), context(fixture.scope))
        assert result.status is ExecutionStatus.FAILED_TERMINAL
        assert repo.get_batch("batch").publication_states == ("staging",)
        assert fixture.repository.get_active(fixture.scope).base_index_revision == "base-old"
    asyncio.run(scenario())


@pytest.mark.parametrize("bad", ["scope", "readiness_scope", "stage_missing", "stage_partial", "missing_generation", "unready_generation"])
def test_index_port_rejects_invalid_scope_generation_or_readiness_without_cas(tmp_path, bad):
    fixture = setup_index(tmp_path / "invalid.db")
    build(fixture, "generation-old", "base-old")
    stage(fixture)
    request = request_for(fixture.scope)
    publication, ready = request.publications[0], readiness(request)
    if bad == "scope":
        publication = replace(publication, scope=replace(fixture.scope, organization_id="other"))
        ready = RevisionReadiness(publication.scope.revision_id, ready.required_stage_status)
    elif bad == "readiness_scope":
        ready = RevisionReadiness("wrong-media-revision", ready.required_stage_status)
    elif bad == "stage_missing":
        ready = RevisionReadiness(fixture.scope.revision_id, {"scan": RevisionStageStatus.READY})
    elif bad == "stage_partial":
        ready = readiness(request, index_projection=RevisionStageStatus.PENDING)
    elif bad == "missing_generation":
        publication = replace(publication, generation="missing")
    else:
        fixture.runtime.indexer.stage(fixture.scope, ("evidence-0",), fixture.contract, "building", "not-ready")
        publication = replace(publication, generation="building")
    with pytest.raises((ContractError, ValueError, KeyError)):
        bridge().IndexPublicationPort(fixture.runtime).publish_revision_cas(publication, ready, idempotency_key="invalid")
    assert fixture.repository.get_active(fixture.scope).base_index_revision == "base-old"
    assert fixture.connection.execute("SELECT count(*) FROM index_publication_history").fetchone()[0] == 1


def test_adapter_success_receipt_is_durable_and_request_key_cannot_be_rebound(tmp_path):
    path = tmp_path / "receipt.db"
    fixture = setup_index(path)
    build(fixture, "generation-old", "base-old")
    stage(fixture)
    request = request_for(fixture.scope)
    port = bridge().IndexPublicationPort(fixture.runtime)
    outcome = port.publish_revision_cas(request.publications[0], readiness(request), idempotency_key="publish-once")
    assert outcome == PublishResult(True, fixture.scope.revision_id, fixture.scope.revision_id)
    fixture.connection.close()
    connection = sqlite3.connect(path)
    runtime = VectorIndexRuntime(IndexRepository(connection), fixture.store, fixture.encoders,
                                 fixture.objects, fixture.artifacts.__getitem__, fixture.root)
    rebuilt = bridge().IndexPublicationPort(runtime)
    assert rebuilt.resolve_publication(request.publications[0], idempotency_key="publish-once") == outcome
    assert rebuilt.publish_revision_cas(request.publications[0], readiness(request), idempotency_key="publish-once") == outcome
    with pytest.raises((ContractError, ValueError)):
        rebuilt.resolve_publication(replace(request.publications[0], expected_active="wrong"), idempotency_key="publish-once")
    assert connection.execute("SELECT count(*) FROM index_publication_history").fetchone()[0] == 2


@pytest.mark.parametrize("committed", [False, True])
def test_lost_publication_reply_resolves_only_from_authoritative_history(tmp_path, committed):
    async def scenario():
        path = tmp_path / "lost.db"
        fixture = setup_index(path)
        build(fixture, "generation-old", "base-old")
        repo = repository(path)
        runner, _ = pipeline(fixture, repo)
        real_publish = fixture.runtime.publish_base_index_revision
        calls = []
        def lost(generations, expected):
            calls.append((generations, expected))
            if committed:
                assert real_publish(generations, expected).published
            raise TimeoutError("reply lost")
        fixture.runtime.publish_base_index_revision = lost
        request = request_for(fixture.scope)
        service = bridge().BatchService(runner, legacy_handler=lambda *_: pytest.fail("enabled"))
        result = await service.run_batch(request, context(fixture.scope))
        assert result.publication_states == ("manual_reconcile",)
        fixture.runtime.publish_base_index_revision = lambda *_: pytest.fail("recovery cannot republish")
        recovered = reconcile_publications(repo, "batch", bridge().IndexPublicationPort(fixture.runtime))
        assert recovered.publication_states == (("published",) if committed else ("manual_reconcile",))
        assert len(calls) == 1 and calls[0] == (("generation-new",), "base-old")
        if not committed:
            assert fixture.repository.get_active(fixture.scope).base_index_revision == "base-old"
    asyncio.run(scenario())


def test_resolver_outage_keeps_manual_reconcile_instead_of_raising(tmp_path):
    async def scenario():
        fixture = setup_index(tmp_path / "outage.db")
        build(fixture, "generation-old", "base-old")
        repo = repository(tmp_path / "outage.db")
        runner, _ = pipeline(fixture, repo)
        fixture.runtime.publish_base_index_revision = lambda *_: (_ for _ in ()).throw(TimeoutError("offline"))
        await bridge().BatchService(runner, legacy_handler=lambda *_: None).run_batch(request_for(fixture.scope), context(fixture.scope))
        class Offline:
            def resolve_publication(self, *args, **kwargs):
                raise ConnectionError("authority offline")
        assert reconcile_publications(repo, "batch", Offline()).publication_states == ("manual_reconcile",)
    asyncio.run(scenario())


@pytest.mark.parametrize("blocker", ["paused", "publish_intent", "rollback_intent"])
def test_scheduler_index_publication_respects_shared_rollout_fence(tmp_path, blocker):
    from xihevideo_causal_qa.rollout.repository import RolloutRepository
    fixture = setup_index(tmp_path / "fenced.db")
    build(fixture, "generation-old", "base-old")
    stage(fixture)
    request = request_for(fixture.scope)
    rollout = RolloutRepository(fixture.connection)
    if blocker == "paused":
        rollout.pause(fixture.scope, operation_id="pause", reason="metrics", generation="generation-new")
    else:
        rollout.checkpoint(fixture.scope, "other:intent", blocker, {"target": "other"})
    fixture.runtime.publish_base_index_revision = lambda *_: pytest.fail("blocked publication dispatched")
    with pytest.raises((ContractError, ValueError)):
        bridge().IndexPublicationPort(fixture.runtime).publish_revision_cas(
            request.publications[0], readiness(request), idempotency_key="fenced")
    assert fixture.repository.get_active(fixture.scope).base_index_revision == "base-old"


def test_uncertain_scheduler_publication_holds_shared_rollout_fence_until_receipt_resolution(tmp_path):
    from xihevideo_causal_qa.rollout.repository import RolloutRepository
    fixture = setup_index(tmp_path / "uncertain.db")
    build(fixture, "generation-old", "base-old")
    stage(fixture)
    request = request_for(fixture.scope)
    real_publish = fixture.runtime.publish_base_index_revision
    def lost(*args):
        real_publish(*args)
        raise TimeoutError("response lost")
    fixture.runtime.publish_base_index_revision = lost
    port = bridge().IndexPublicationPort(fixture.runtime)
    with pytest.raises(TimeoutError):
        port.publish_revision_cas(request.publications[0], readiness(request), idempotency_key="lost")
    rollout = RolloutRepository(fixture.connection)
    assert rollout.is_paused(fixture.scope)
    assert port.resolve_publication(request.publications[0], idempotency_key="lost").published
    assert not rollout.is_paused(fixture.scope)


def test_batch_service_supports_explicit_frozen_context_for_each_video(tmp_path):
    async def scenario():
        fixture = setup_index(tmp_path / "multivideo.db")
        other_scope = replace(fixture.scope, video_id="second-video")
        request = BatchRequest("multi", (item(batch="multi", scope=fixture.scope),
                                          item(batch="multi", scope=other_scope)))
        calls = []
        async def handler(work):
            calls.append(work.item.video_id)
            return StageResult(output_digest=work.item.input_digest)
        runner = VideoBatchScheduler(repository(tmp_path / "multivideo.db"),
            VideoWorker({"scan": StageHandler(handler, retry_safe=True)}), clock=lambda: NOW,
            poll_interval=.001)
        service = bridge().BatchService(runner)
        contexts = {scope.digest(): context(scope, batch_id="multi", indexing=False)
                    for scope in (fixture.scope, other_scope)}
        result = await service.run_batch(request, contexts)
        assert result.status is ExecutionStatus.SUCCEEDED
        assert sorted(calls) == ["second-video", fixture.scope.video_id]
    asyncio.run(scenario())
