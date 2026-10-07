from dataclasses import replace

import pytest

from xihevideo_causal_qa.rollout.canary import CanaryController
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy
from xihevideo_causal_qa.rollout.release import Signoff, REQUIRED_ROLES
from tests.rollout.test_release_checklist import candidate, NOW
from tests.rollout.test_release_checklist import approved_candidate
from tests.rollout.test_rollout_gates import healthy_metrics
from tests.rollout.test_canary_rollback import repository
from tests.media.test_revision_scope_contract import make_scope
from xihevideo_causal_qa.rollout.rollback import RollbackController
from tests.rollout.test_canary_rollback import Publisher, rollback_args


def scoped_metrics():
    metrics = healthy_metrics()
    return replace(metrics, scope=dict(metrics.scope, tenant_id=make_scope().tenant_id,
                                       video_id=make_scope().video_id, revision_id=make_scope().revision_id))


def publish(controller, c=None):
    return controller.publish(c or approved_candidate(), make_scope(), scoped_metrics(),
                              expected_active="old", target="new", now=NOW,
                              artifact_verifier=lambda *args: True)


def test_publish_requires_verified_artifacts_signoffs_metrics_and_cas():
    repo = repository()
    calls = []
    controller = CanaryController(repo, lambda scope, expected, target: calls.append((expected, target)) or target)
    c = replace(candidate(), target_scope_digest=make_scope().digest(), target_generation="new")
    metrics = replace(healthy_metrics(), scope=dict(healthy_metrics().scope,
                      tenant_id=make_scope().tenant_id, video_id=make_scope().video_id,
                      revision_id=make_scope().revision_id))
    with pytest.raises(ValueError, match="blocked"):
        controller.publish(c, make_scope(), metrics, expected_active="old", target="new", now=NOW,
                           artifact_verifier=lambda ref, digest: True)
    assert not calls
    c = replace(c, signoffs=tuple(Signoff(role, "owner", c.content_digest(), NOW) for role in REQUIRED_ROLES))
    with pytest.raises(ValueError, match="blocked"):
        controller.publish(c, make_scope(), metrics, expected_active="old", target="new", now=NOW,
                           artifact_verifier=lambda ref, digest: False)
    assert not calls
    assert controller.publish(c, make_scope(), metrics, expected_active="old", target="new", now=NOW,
                              artifact_verifier=lambda ref, digest: True) == "new"
    assert calls == [("old", "new")]
    assert controller.publish(c, make_scope(), metrics, expected_active="old", target="new", now=NOW,
                              artifact_verifier=lambda ref, digest: True) == "new"
    assert len(calls) == 1


def test_canary_context_is_immutable_audited_and_pause_blocks_new_request():
    repo = repository()
    controller = CanaryController(repo, lambda *a: None)
    policy = RolloutPolicy("v1", FeatureFlags(progressive_causal_qa_enabled=True), (make_scope().tenant_id,), 100)
    kwargs = dict(scope=make_scope(), base_index_revision="b1", index_generations=("g1",))
    context = controller.resolve_rollout_context(policy, request_id="q1", **kwargs)
    repo.pause(make_scope(), operation_id="pause", reason="regression", generation="g1")
    repeated = controller.resolve_rollout_context(replace(policy, emergency_off=True), request_id="q1", **kwargs)
    assert repeated == context
    assert not controller.resolve_rollout_context(policy, request_id="q2", **kwargs).selected


def test_rollback_during_publish_blocks_competing_cas_and_requires_reconcile():
    repo = repository()
    publisher = Publisher(repo)
    outcomes = []
    def publish_cas(scope, expected, target):
        outcomes.append(RollbackController(repo, publisher).rollback_active_revision(**rollback_args()))
        return target
    with pytest.raises(ValueError, match="reconcile"):
        publish(CanaryController(repo, publish_cas))
    assert publisher.calls == 0
    assert outcomes[0].status == "manual_reconcile"
    assert repo.is_paused(make_scope())
    assert not any(e["event_type"] == "published" for e in repo.audit_events(make_scope()))


def test_interrupted_publication_retry_pauses_new_traffic():
    repo = repository()
    calls = []
    def crash(*args):
        calls.append(args)
        raise KeyboardInterrupt()
    controller = CanaryController(repo, crash)
    with pytest.raises(KeyboardInterrupt):
        publish(controller)
    policy = RolloutPolicy("v1", FeatureFlags(progressive_causal_qa_enabled=True), (make_scope().tenant_id,), 100)
    context = controller.resolve_rollout_context(policy, request_id="after-crash", scope=make_scope(),
                                                 base_index_revision="old", index_generations=("g1",))
    assert not context.selected
    with pytest.raises(ValueError, match="interrupted|reconcile"):
        publish(controller)
    assert len(calls) == 1
    assert repo.is_paused(make_scope())


def test_gate_window_for_another_scope_cannot_pause_or_rollback_this_video():
    repo = repository()
    controller = CanaryController(repo, lambda *a: None)
    wrong = replace(scoped_metrics(), scope=dict(scoped_metrics().scope, video_id="another"))
    wrong = replace(wrong, values=dict(wrong.values, claim_provenance_rate=0.5))
    with pytest.raises(ValueError, match="scope"):
        controller.evaluate_window(make_scope(), wrong, now=NOW)
    assert not repo.is_paused(make_scope())
