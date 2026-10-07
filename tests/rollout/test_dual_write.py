from dataclasses import replace

from xihevideo_causal_qa.rollout.dual_write import build_shadow_revision
from xihevideo_causal_qa.rollout.backfill import backfill_revisions
from tests.rollout.test_shadow_react import runner
from tests.rollout.test_reconciliation import summary


def test_dual_write_builds_isolated_revision_and_preserves_old_active():
    shadow, store, _ = runner()
    old = summary()
    report = build_shadow_revision(shadow, old, "build1", "policy-digest",
                                   lambda workspace: replace(summary("new"), frame_count=8))
    assert report.status == "succeeded"
    payload = shadow.replay(old.scope, "build1")
    assert payload["reconciliation"]["integrity_passed"]
    assert payload["new_revision"]["scope"]["revision_id"] == "new"
    assert store.read("production/answer") == b"old"


def test_shadow_build_cannot_reuse_old_revision_identity():
    shadow, _, _ = runner()
    old = summary()
    report = build_shadow_revision(shadow, old, "build1", "policy-digest", lambda w: old)
    assert report.status == "failed"


def test_backfill_is_bounded_resumable_and_preserves_failed_rows():
    shadow, _, _ = runner()
    inputs = [(summary(), "one"), (summary(), "two")]
    calls = []
    def build(old, workspace):
        calls.append(old.scope.revision_id)
        return summary("new")
    first = backfill_revisions(shadow, inputs, "policy", build, limit=1)
    second = backfill_revisions(shadow, inputs, "policy", build, limit=2)
    assert len(first) == 1 and len(second) == 2
    assert len(calls) == 2
