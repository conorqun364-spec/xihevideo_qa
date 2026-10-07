from dataclasses import replace

import pytest

from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy, resolve_rollout_context
from tests.media.test_revision_scope_contract import make_scope


def resolve(policy):
    return resolve_rollout_context(policy, request_id="request-1", scope=make_scope(),
                                   base_index_revision="base-1", index_generations=("g-1",))


def test_flags_fail_closed_and_do_not_mutate_inflight_context():
    flags = FeatureFlags(progressive_causal_qa_enabled=True)
    policy = RolloutPolicy("policy-1", flags, (make_scope().tenant_id,), 100)
    frozen = resolve(policy)
    stopped = resolve(replace(policy, emergency_off=True))
    assert frozen.flags.progressive_causal_qa_enabled
    assert not frozen.flags.hybrid_video_retrieval_enabled
    assert not any(stopped.flags.to_mapping().values())
    assert not any(resolve(None).flags.to_mapping().values())
    assert frozen.digest() != stopped.digest()
    assert frozen.base_index_revision == "base-1"


@pytest.mark.parametrize("field", tuple(FeatureFlags.__dataclass_fields__))
def test_flags_are_independently_enabled(field):
    context = resolve(RolloutPolicy("v1", FeatureFlags(**{field: True}),
                                    (make_scope().tenant_id,), 100))
    assert context.flags.to_mapping()[field] is True
    assert sum(context.flags.to_mapping().values()) == 1


def test_canary_is_stable_scoped_and_requires_allowlist():
    policy = RolloutPolicy("v1", FeatureFlags(new_scheduler_enabled=True),
                           (make_scope().tenant_id,), 40)
    assert resolve(policy) == resolve(policy)
    assert not resolve(replace(policy, tenant_allowlist=("other",))).selected
    assert not resolve(replace(policy, percentage=0)).selected
    assert resolve(replace(policy, percentage=100)).selected


@pytest.mark.parametrize("invalid", ["true", 1, None])
def test_invalid_flag_values_rejected(invalid):
    with pytest.raises(ValueError):
        FeatureFlags(progressive_causal_qa_enabled=invalid)


def test_query_config_bridge_respects_selection_and_frozen_flags():
    from xihevideo_causal_qa.query.query_snapshot import QueryConfig
    from xihevideo_causal_qa.services.rollout_service import query_config_for_rollout

    flags = FeatureFlags(progressive_causal_qa_enabled=True,
                         hybrid_video_retrieval_enabled=True, causal_media_enrichment_enabled=True)
    selected = resolve(RolloutPolicy("v1", flags, (make_scope().tenant_id,), 100))
    enabled = query_config_for_rollout(QueryConfig(), selected)
    assert enabled.progressive_causal_qa_enabled and enabled.embedding_enabled and enabled.media_enrichment_enabled
    assert enabled.rollout_context_digest == selected.digest()
    unselected = replace(selected, selected=False)
    disabled = query_config_for_rollout(QueryConfig(), unselected)
    assert not any((disabled.progressive_causal_qa_enabled, disabled.embedding_enabled, disabled.media_enrichment_enabled))
    assert enabled.rollout_context_digest != disabled.rollout_context_digest
