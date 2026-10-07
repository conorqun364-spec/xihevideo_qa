from dataclasses import replace

from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy
from xihevideo_causal_qa.services.agent_service import AgentService
from xihevideo_causal_qa.tools.causal.contracts import TrustedQueryContext
from tests.causal.test_react_workflow import setup


def service_fixture(*, enabled=True, unavailable=False):
    fixture = setup(text="When did the vehicle stop?")
    policy = [RolloutPolicy("release-1", FeatureFlags(progressive_causal_qa_enabled=enabled),
                            (fixture.context.scope.tenant_id,), 100)]

    def policy_provider():
        if unavailable:
            raise ConnectionError("flag service unavailable")
        return policy[0]

    service = AgentService(
        fixture.repo, facade_invoker=fixture.invoker,
        artifact_store=fixture.engine.tool_executor.artifact_store,
        runtime_enabled=True, legacy_handler=lambda request: {"legacy": request.original_user_query_text},
        rollout_policy_provider=policy_provider,
        query_config=QueryConfig(phase3c_ready=True),
        definition=fixture.engine.definition,
        max_retries=0,
    )
    run = service.start_run(request=fixture.request, request_id="service-query", idempotency_key="service-query",
                            budget=dict(fixture.engine.definition.resource_budget))
    snapshot = service.query_engine(run.run_id).snapshot
    root = fixture.context.authority_root
    obs = root.create_localization_observation_authority(snapshot, authority_id="service-obs", provenance=("test",))
    seeds = root.create_localization_seed_authority(snapshot, observation_authority=obs,
                                                   authority_id="service-seeds", provenance=("test",))
    context = TrustedQueryContext(snapshot, root, obs, seeds, fixture.context.allowed_tool_names,
                                  fixture.context.allowed_locator_roles, fixture.context.provider_versions,
                                  fixture.context.created_at)
    fixture.invoker.context = context
    return service, run, context, fixture, policy


def test_service_executes_full_query_and_preserves_snapshot_across_flag_change():
    service, run, context, fixture, policy = service_fixture()
    engine = service.query_engine(run.run_id)
    policy[0] = replace(policy[0], emergency_off=True)
    answer = service.run_query(run.run_id, context)
    assert answer.answer_status.value == "answered_with_limitations"
    assert fixture.invoker.calls == ["locate_video_candidates", "verify_video_candidate"]
    assert service.query_engine(run.run_id) is engine
    assert service.run_query(run.run_id, context) is answer
    assert fixture.invoker.calls == ["locate_video_candidates", "verify_video_candidate"]


def test_service_flag_off_keeps_legacy_protocol_and_does_not_call_facades():
    service, run, context, fixture, _ = service_fixture(enabled=False)
    assert service.run_query(run.run_id, context) == {"legacy": "When did the vehicle stop?"}
    assert fixture.invoker.calls == []


def test_flag_provider_failure_is_closed_even_when_local_config_enables_causal():
    service, run, context, fixture, _ = service_fixture(unavailable=True)
    assert service.run_query(run.run_id, context) == {"legacy": "When did the vehicle stop?"}
    assert fixture.invoker.calls == []


def test_idempotent_service_reconstruction_keeps_original_flag_snapshot():
    service, run, context, fixture, policy = service_fixture()
    policy[0] = replace(policy[0], emergency_off=True)
    second = AgentService(fixture.repo, facade_invoker=fixture.invoker,
                          artifact_store=fixture.engine.tool_executor.artifact_store,
                          runtime_enabled=True, rollout_policy_provider=lambda: policy[0],
                          query_config=QueryConfig(phase3c_ready=False), max_retries=0,
                          definition=fixture.engine.definition)
    restored = second.start_run(request=fixture.request, request_id="service-query", idempotency_key="service-query",
                                budget=dict(fixture.engine.definition.resource_budget))
    assert restored.run_id == run.run_id
    new_snapshot = second.query_engine(restored.run_id).snapshot
    root = context.authority_root
    obs = root.create_localization_observation_authority(new_snapshot, authority_id="restored-obs", provenance=("test",))
    seeds = root.create_localization_seed_authority(new_snapshot, observation_authority=obs,
                                                   authority_id="restored-seeds", provenance=("test",))
    restored_context = replace(context, snapshot=new_snapshot, localization_observation_authority=obs,
                               localization_seed_authority=seeds)
    fixture.invoker.context = restored_context
    answer = second.run_query(restored.run_id, restored_context)
    assert answer.answer_status.value == "answered_with_limitations"
