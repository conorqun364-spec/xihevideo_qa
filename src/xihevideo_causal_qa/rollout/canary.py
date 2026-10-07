from __future__ import annotations

from xihevideo_causal_qa.contracts import sha256_digest, to_canonical_data
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutContext, resolve_rollout_context
from xihevideo_causal_qa.rollout.gates import check_release_gates
from xihevideo_causal_qa.rollout.release import validate_release_candidate
from xihevideo_causal_qa.rollout.repository import RolloutRepository, scope_key
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


def should_use_new_path(context: RolloutContext, flag="progressive_causal_qa_enabled"):
    if flag not in FeatureFlags.__dataclass_fields__:
        raise ValueError("unknown feature flag")
    return context.selected and getattr(context.flags, flag)


def _check_metric_scope(scope, metrics):
    if any(metrics.scope[name] != getattr(scope, name) for name in ("tenant_id", "video_id", "revision_id")):
        raise ValueError("release blocked: metric scope mismatch")


class CanaryController:
    def __init__(self, repository: RolloutRepository, publish_cas):
        self.repository, self.publish_cas = repository, publish_cas

    def resolve_rollout_context(self, policy, *, request_id, scope, base_index_revision, index_generations):
        key = "flags:" + sha256_digest((scope_key(scope), request_id)).split(":")[1]
        with self.repository.transaction():
            existing = self.repository.read_checkpoint(scope, key)
            if existing:
                stored_scope = ScopeContext(**existing["scope"])
                if (stored_scope != scope or existing["base_index_revision"] != base_index_revision
                        or tuple(existing["index_generations"]) != tuple(index_generations)):
                    raise ValueError("frozen rollout request scope changed")
                return RolloutContext(**dict(existing, scope=stored_scope,
                                             flags=FeatureFlags(**existing["flags"]),
                                             index_generations=tuple(existing["index_generations"])))
            context = resolve_rollout_context(policy, request_id=request_id, scope=scope,
                                              base_index_revision=base_index_revision,
                                              index_generations=index_generations,
                                              paused=self.repository.is_paused(scope))
            self.repository.checkpoint(scope, key, "flag_snapshot", to_canonical_data(context))
            self.repository.append_audit(scope, "flag_snapshot", to_canonical_data(context), event_id=key + ":audit")
            return context

    def publish(self, candidate, scope, metrics, *, expected_active, target,
                artifact_verifier, now=None):
        if self.repository.connection.in_transaction:
            raise ValueError("publication requires a top-level transaction for durable intent")
        if not callable(artifact_verifier):
            raise ValueError("release blocked: artifact verifier required")
        decision = validate_release_candidate(candidate, now=now, artifact_verifier=artifact_verifier)
        gates = check_release_gates(metrics, now=now)
        _check_metric_scope(scope, metrics)
        if candidate.target_scope_digest != scope.digest() or candidate.target_generation != target:
            raise ValueError("release blocked: scope or generation mismatch")
        key = "publish:" + candidate.release_id
        identity = {"candidate_digest": decision.candidate_digest, "expected_active": expected_active, "target": target}
        with self.repository.transaction():
            if self.repository.is_paused(scope, include_pending=False) or not decision.publishable or gates.action != "pass":
                raise ValueError("release blocked: " + ",".join((*decision.reasons, *gates.reasons)))
            existing = self.repository.read_checkpoint(scope, key + ":intent")
            if existing is not None and existing != identity:
                raise ValueError("publication intent identity conflict")
            prior = self.repository.read_checkpoint(scope, key + ":result")
            if prior:
                if prior["status"] != "published":
                    raise ValueError("release blocked: manual_reconcile")
                return prior["target"]
            unresolved = self.repository.pointer_operation_unresolved(scope)
            if unresolved:
                self.repository.pause(scope, operation_id=key + ":blocked", reason="pointer_operation_unresolved", generation=target)
            else:
                self.repository.checkpoint(scope, key + ":intent", "publish_intent", identity)
        if unresolved:
            raise ValueError("release blocked: pointer operation in progress or interrupted; manual_reconcile")
        try:
            active = self.publish_cas(scope, expected_active, target)
            if active != target:
                raise ValueError("publication CAS did not confirm target")
        except Exception:
            self.repository.pause(scope, operation_id=key, reason="publish_failed", generation=target)
            self.repository.checkpoint(scope, key + ":result", "publish_result", {"status": "manual_reconcile", "target": target})
            raise
        with self.repository.transaction():
            interrupted = self.repository.is_paused(scope, include_pending=False)
            status = "manual_reconcile" if interrupted else "published"
            self.repository.checkpoint(scope, key + ":result", "publish_result", {"status": status, "target": target})
            self.repository.append_audit(scope, status, identity, event_id=key + ":audit")
        if interrupted:
            raise ValueError("release blocked: paused during publication; manual_reconcile")
        return active

    def evaluate_window(self, scope, metrics, *, baseline=None, rollback=None, rollback_request=None, now=None):
        _check_metric_scope(scope, metrics)
        report = check_release_gates(metrics, baseline, now=now)
        self.repository.append_audit(scope, "release_gate", to_canonical_data(report))
        if report.action != "pass":
            self.repository.pause(scope, operation_id="gate:" + report.digest(),
                                  reason=report.action, generation=(rollback_request or {}).get("expected_active", "unknown"))
        if report.action == "rollback" and rollback is not None and rollback_request is not None:
            rollback.rollback_active_revision(scope, **rollback_request)
        return report
