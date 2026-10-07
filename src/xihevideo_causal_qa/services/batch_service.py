"""Frozen batch admission and the existing Milvus publication authority."""
from __future__ import annotations

from dataclasses import replace
from inspect import isawaitable

from xihevideo_causal_qa.contracts import sha256_digest, to_canonical_data
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutContext
from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, validate_revision_scope
from xihevideo_causal_qa.services.revision_service import PublishResult, RevisionStageStatus


def _context(values):
    return RolloutContext(**dict(values, scope=ScopeContext(**values["scope"]),
                                 flags=FeatureFlags(**values["flags"]),
                                 index_generations=tuple(values["index_generations"])))


class BatchService:
    def __init__(self, scheduler, *, legacy_handler=None):
        self.scheduler = scheduler
        self.legacy_handler = legacy_handler
        self.rollout = RolloutRepository(scheduler.repository.connection)

    def _freeze(self, request, context):
        scopes = {item.scope.digest(): item.scope for item in request.items}
        single = isinstance(context, RolloutContext)
        contexts = {context.scope.digest(): context} if single else dict(context)
        if set(contexts) != set(scopes) or any(
            not isinstance(value, RolloutContext) or value.scope != scopes[key]
            or value.request_id != request.batch_id for key, value in contexts.items()
        ):
            raise ContractError(ErrorCode.REVISION_MISMATCH, "batch rollout scope or identity mismatch")
        key = "batch-flags:" + request.batch_id
        first_scope = scopes[sorted(scopes)[0]]
        with self.rollout.transaction():
            saved = self.rollout.read_checkpoint(first_scope, key)
            if saved is None:
                frozen = {key: replace(value, selected=False, flags=FeatureFlags())
                          if self.rollout.is_paused(value.scope) else value
                          for key, value in contexts.items()}
                saved = {"request_digest": sha256_digest(request), "single": single,
                         "contexts": {key: to_canonical_data(value) for key, value in frozen.items()}}
                self.rollout.checkpoint(first_scope, key, "batch_flags", saved)
            if saved["request_digest"] != sha256_digest(request) or saved["single"] != single:
                raise ContractError(ErrorCode.CAS_CONFLICT, "batch identity already freezes other work")
            frozen = {key: _context(value) for key, value in saved["contexts"].items()}
            for key, value in contexts.items():
                previous = frozen[key]
                if (previous.scope != value.scope or previous.base_index_revision != value.base_index_revision
                        or previous.index_generations != value.index_generations):
                    raise ContractError(ErrorCode.REVISION_MISMATCH, "frozen batch revision changed")
        enabled = all(value.selected and value.flags.new_scheduler_enabled for value in frozen.values())
        enabled = enabled and all(
            frozen[item.scope.digest()].flags.progressive_indexing_enabled
            for item in request.items if item.generation is not None or item.stage == "index_projection"
        )
        return enabled, next(iter(frozen.values())) if single else frozen

    def _legacy(self, request, context):
        if not callable(self.legacy_handler):
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "legacy batch handler is required")
        return self.legacy_handler(request, context)

    def submit_batch(self, request, context):
        enabled, frozen = self._freeze(request, context)
        return self.scheduler.submit_batch(request) if enabled else self._legacy(request, frozen)

    async def run_batch(self, request, context):
        enabled, frozen = self._freeze(request, context)
        if not enabled:
            result = self._legacy(request, frozen)
            return await result if isawaitable(result) else result
        self.scheduler.submit_batch(request)
        return await self.scheduler.run_batch(request.batch_id)


class IndexPublicationPort:
    """Publish a ready index generation; journal outcomes without repeating CAS."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.rollout = RolloutRepository(runtime.repository.connection)

    def _binding(self, request, idempotency_key):
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("publication idempotency key required")
        generation = self.runtime.repository.get_generation(request.generation)
        validate_revision_scope(request.scope, generation.scope)
        identity = {"request_digest": sha256_digest(request), "target": generation.base_index_revision,
                    "generation": generation.generation_id, "expected_active": request.expected_active}
        return generation, "batch-index:" + sha256_digest(idempotency_key).split(":")[1], identity

    @staticmethod
    def _receipt(payload):
        return PublishResult(**dict(payload, error_code=ErrorCode(payload["error_code"])
                                    if payload["error_code"] else None))

    def publish_revision_cas(self, request, readiness, *, idempotency_key):
        generation, key, identity = self._binding(request, idempotency_key)
        if (readiness.revision_id != request.scope.revision_id
                or set(readiness.required_stage_status) != set(request.required_stages)
                or any(value is not RevisionStageStatus.READY for value in readiness.required_stage_status.values())
                or generation.status != "ready"):
            raise ContractError(ErrorCode.INDEX_NOT_READY, "all scoped index stages must be ready")
        if self.rollout.connection.in_transaction:
            raise ValueError("index publication requires a durable top-level intent")
        with self.rollout.transaction():
            saved = self.rollout.read_checkpoint(request.scope, key + ":intent")
            if saved is not None:
                if saved["identity"] != identity:
                    raise ContractError(ErrorCode.CAS_CONFLICT, "publication key cannot be rebound")
            else:
                if self.rollout.is_paused(request.scope):
                    raise ContractError(ErrorCode.CAS_CONFLICT, "rollout paused or another publication is unresolved")
                watermark = self.rollout.connection.execute(
                    "SELECT COALESCE(MAX(publication_id),0) FROM index_publication_history").fetchone()[0]
                self.rollout.checkpoint(request.scope, key + ":intent", "batch_index_intent",
                                        {"identity": identity, "watermark": watermark})
        if saved is not None:
            result = self.resolve_publication(request, idempotency_key=idempotency_key)
            if result is None:
                raise ContractError(ErrorCode.CAS_CONFLICT, "publication outcome requires reconciliation")
            return result
        outcome = self.runtime.publish_base_index_revision((generation.generation_id,), request.expected_active)
        result = PublishResult(outcome.published,
            outcome.active_revision.scope.revision_id if outcome.active_revision else None,
            outcome.previous_revision.scope.revision_id if outcome.previous_revision else None,
            outcome.error_code)
        self.rollout.checkpoint(request.scope, key + ":result", "batch_index_result", to_canonical_data(result))
        return result

    def resolve_publication(self, request, *, idempotency_key):
        generation, key, identity = self._binding(request, idempotency_key)
        saved = self.rollout.read_checkpoint(request.scope, key + ":intent")
        if saved is None:
            return None
        if saved["identity"] != identity:
            raise ContractError(ErrorCode.CAS_CONFLICT, "publication key cannot be rebound")
        result = self.rollout.read_checkpoint(request.scope, key + ":result")
        if result is not None:
            return self._receipt(result)
        # Only a later durable publication with the exact target and predecessor
        # can settle a lost response. Recovery never calls the publisher.
        row = self.rollout.connection.execute(
            "SELECT 1 FROM index_publication_history WHERE publication_id>? AND scope_digest=? "
            "AND base_index_revision=? AND predecessor IS ?",
            (saved["watermark"], request.scope.digest(), generation.base_index_revision,
             request.expected_active)).fetchone()
        if row is None:
            return None
        target = self.runtime.repository.get_published_revision(generation.base_index_revision)
        validate_revision_scope(request.scope, target.scope)
        if target.index_generations != (generation.generation_id,):
            raise ContractError(ErrorCode.REVISION_MISMATCH, "publication receipt generation mismatch")
        previous = (self.runtime.repository.get_published_revision(request.expected_active)
                    if request.expected_active is not None else None)
        result = PublishResult(True, target.scope.revision_id, previous.scope.revision_id if previous else None)
        self.rollout.checkpoint(request.scope, key + ":result", "batch_index_result", to_canonical_data(result))
        return result
