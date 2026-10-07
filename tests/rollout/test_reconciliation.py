from dataclasses import replace

import pytest

from xihevideo_causal_qa.rollout.reconciliation import (
    RevisionSummary, compare_revisions, repair_orphan_artifacts,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from tests.media.test_revision_scope_contract import make_scope


def summary(revision="r1"):
    return RevisionSummary(replace(make_scope(), revision_id=revision), 1000, (0, 500, 999),
                           (GlobalTimeSpan(0, 1000),), (), 3, 1, ("e1",), 0, "ready")


@pytest.mark.parametrize("media_case", ["cfr", "vfr", "b_frame", "long", "cross_shard"])
def test_revision_comparison_distinguishes_algorithm_changes_from_integrity(media_case):
    old = summary()
    new = replace(summary("r2"), frame_count=4, occurrence_count=2)
    report = compare_revisions(old, new)
    assert report.integrity_passed
    assert "frame_count_changed" in report.algorithm_differences
    partial = replace(new, coverage_ranges=(GlobalTimeSpan(0, 500),), gap_ranges=(GlobalTimeSpan(500, 1000),))
    assert "coverage_gap" in compare_revisions(old, partial).blocking_reasons


def test_checksum_timeline_and_missing_lineage_fail_closed():
    old = summary()
    for new in (replace(summary("r2"), scope=replace(old.scope, source_checksum="different")),
                replace(summary("r2"), pts_ms=(0, 900, 800)),
                replace(summary("r2"), evidence_ids=())):
        assert not compare_revisions(old, new).integrity_passed


class Cleanup:
    def __init__(self):
        self.deleted = []
    def candidates(self, scope):
        return ("orphan", "active", "history", "leased")
    def delete_if_unreferenced(self, scope, artifact_id):
        if artifact_id != "orphan":
            return False
        self.deleted.append(artifact_id)
        return True


def test_cleanup_defaults_to_dry_run_and_rechecks_references_at_delete():
    port = Cleanup()
    report = repair_orphan_artifacts(make_scope(), port)
    assert not report.deleted and not port.deleted
    report = repair_orphan_artifacts(make_scope(), port, dry_run=False)
    assert report.deleted == ("orphan",)
    assert set(report.protected) == {"active", "history", "leased"}


@pytest.mark.parametrize("changes", [
    {"maximum_pts_error_ms": float("nan")}, {"maximum_pts_error_ms": float("inf")},
    {"maximum_pts_error_ms": -1}, {"pts_ms": (0, float("nan"), 999)},
    {"frame_count": -1}, {"occurrence_count": True}, {"duration_ms": float("nan")},
    {"evidence_ids": ("",)},
])
def test_invalid_revision_summary_cannot_become_integrity_evidence(changes):
    with pytest.raises(ValueError):
        replace(summary("r2"), **changes)


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), -1, True])
def test_invalid_pts_tolerance_cannot_disable_reconciliation(limit):
    with pytest.raises(ValueError):
        compare_revisions(summary(), summary("new"), maximum_pts_error_ms=limit)
