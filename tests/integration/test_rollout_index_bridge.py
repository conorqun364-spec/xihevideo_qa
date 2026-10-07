from dataclasses import replace
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.services.rollout_service import IndexReleasePort, query_config_for_rollout
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy, resolve_rollout_context
from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from tests.media.test_revision_scope_contract import make_scope


class Index:
    def __init__(self, scope):
        self.scope = scope
        self.repository = self
        self.calls = []
    def get_generation(self, generation):
        return SimpleNamespace(scope=self.scope, base_index_revision="new")
    def get_published_revision(self, revision):
        return SimpleNamespace(scope=self.scope, base_index_revision=revision)
    def publish_base_index_revision(self, generations, expected_active):
        self.calls.append((generations, expected_active))
        return SimpleNamespace(published=True, active_revision=SimpleNamespace(base_index_revision="new"))
    def restore_base_index_revision(self, previous_active, expected_active):
        self.calls.append((previous_active, expected_active))
        return SimpleNamespace(published=True, active_revision=SimpleNamespace(base_index_revision=previous_active))


def test_release_adapter_validates_scope_before_index_publish_or_restore():
    scope = make_scope()
    index = Index(scope)
    port = IndexReleasePort(index, {"new": ("generation-1",)})
    assert port.publish(scope, "old", "new") == "new"
    assert port.restore(scope, expected_active="new", previous_active="old") == "old"
    before = len(index.calls)
    with pytest.raises(ValueError):
        port.publish(replace(scope, tenant_id="other"), "old", "new")
    with pytest.raises(ValueError):
        port.restore(replace(scope, tenant_id="other"), expected_active="new", previous_active="old")
    assert len(index.calls) == before


def test_query_flags_derive_from_frozen_context_without_enabling_missing_readiness():
    context = resolve_rollout_context(RolloutPolicy("v1", FeatureFlags(progressive_causal_qa_enabled=True),
                                      (make_scope().tenant_id,), 100), request_id="q1", scope=make_scope(),
                                      base_index_revision="base1", index_generations=("g1",))
    config = query_config_for_rollout(QueryConfig(), context)
    assert config.progressive_causal_qa_enabled
    assert not config.embedding_enabled
    assert not config.media_enrichment_enabled
    assert not config.phase3c_ready and not config.phase3d_ready
    assert config.rollout_context_digest == context.digest()
