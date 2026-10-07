from xihevideo_causal_qa.contracts import sha256_digest, to_canonical_data
from xihevideo_causal_qa.rollout.reconciliation import RevisionSummary, compare_revisions
from xihevideo_causal_qa.rollout.shadow_runner import ShadowRunner


def build_shadow_revision(runner: ShadowRunner, old: RevisionSummary, build_id: str,
                          policy_digest: str, build):
    def execute(workspace):
        new = build(workspace)
        if not isinstance(new, RevisionSummary) or new.scope.revision_id == old.scope.revision_id:
            raise ValueError("shadow build must produce an independent revision")
        report = compare_revisions(old, new)
        return {"new_revision": to_canonical_data(new), "reconciliation": to_canonical_data(report),
                "namespace": workspace.namespace, "policy_digest": policy_digest}
    return runner.run_shadow_preprocess(old.scope, build_id, sha256_digest((old, policy_digest)), execute)
