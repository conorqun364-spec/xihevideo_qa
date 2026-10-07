"""Connect rollout decisions to index publication and the single query runtime."""
from dataclasses import replace

from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutContext, resolve_rollout_context
from xihevideo_causal_qa.rollout.repository import RolloutRepository
from xihevideo_causal_qa.storage.query_repository import QueryRepository
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope


def query_config_for_rollout(config: QueryConfig, context: RolloutContext) -> QueryConfig:
    if not isinstance(config, QueryConfig) or not isinstance(context, RolloutContext):
        raise ValueError("query rollout requires frozen server configuration")
    return replace(config,
                   progressive_causal_qa_enabled=context.selected and context.flags.progressive_causal_qa_enabled,
                   embedding_enabled=context.selected and context.flags.hybrid_video_retrieval_enabled,
                   media_enrichment_enabled=context.selected and context.flags.causal_media_enrichment_enabled,
                   rollout_context_digest=context.digest())


def freeze_query_rollout(connection, run, snapshot, config, policy_provider=None):
    """Persist once at run creation; restart and flag updates retain this decision."""
    repository = RolloutRepository(connection)
    key = f"query-rollout:{run.run_id}"
    with repository.transaction():
        saved = repository.read_checkpoint(snapshot.scope, key)
        if saved is None:
            try:
                policy = policy_provider() if policy_provider is not None else None
            except Exception:
                policy = None
            context = resolve_rollout_context(
                policy, request_id=run.request_id, scope=snapshot.scope,
                base_index_revision=snapshot.base_index_revision,
                index_generations=snapshot.index_generations,
                paused=repository.is_paused(snapshot.scope),
            )
            config = query_config_for_rollout(config, context)
            repository.checkpoint(snapshot.scope, key, "query_frozen", {
                "snapshot_digest": snapshot.digest(), "config": config, "context": context,
            })
        else:
            if saved["snapshot_digest"] != snapshot.digest():
                raise ContractError(ErrorCode.REVISION_MISMATCH, "rollout snapshot identity changed")
            values = dict(saved["context"])
            values["scope"] = ScopeContext(**values["scope"])
            values["flags"] = FeatureFlags(**values["flags"])
            values["index_generations"] = tuple(values["index_generations"])
            context = RolloutContext(**values)
            config = QueryConfig(**saved["config"])
    QueryRepository(connection).freeze(snapshot, config)
    return config, context


class IndexReleasePort:
    def __init__(self, index_runtime, generations_by_revision):
        self.runtime = index_runtime
        self.generations = {key: tuple(value) for key, value in generations_by_revision.items()}

    def publish(self, scope, expected_active, target):
        generations = self.generations.get(target, ())
        if not generations:
            raise ValueError("release has no registered generation set")
        for generation_id in generations:
            generation = self.runtime.repository.get_generation(generation_id)
            validate_revision_scope(scope, generation.scope)
            if generation.base_index_revision != target:
                raise ValueError("release target generation mismatch")
        result = self.runtime.publish_base_index_revision(generations, expected_active)
        if not result.published or result.active_revision is None:
            raise ValueError("index publication rejected")
        return result.active_revision.base_index_revision

    def restore(self, scope, *, expected_active, previous_active):
        previous = self.runtime.repository.get_published_revision(previous_active)
        validate_revision_scope(scope, previous.scope)
        result = self.runtime.restore_base_index_revision(previous_active, expected_active)
        if not result.published or result.active_revision is None:
            raise ValueError("index restoration rejected")
        return result.active_revision.base_index_revision
