from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.causal_capability_health import (
    CapabilityHealthSnapshot,
    CapabilityPreflightContext,
    preflight_causal_capabilities,
)
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS
from xihevideo_causal_qa.tools.registry import ToolHealth


NOW = datetime(2026, 9, 6, 9, 0, tzinfo=UTC)


def healthy_tool_health() -> dict[str, ToolHealth]:
    return {
        spec.canonical_name: ToolHealth.healthy(f"{spec.canonical_name}-v1")
        for spec in CAUSAL_TOOL_SPECS
    }


def make_snapshot(
    *,
    tool_health: dict[str, ToolHealth] | None = None,
    index_ready: bool = True,
    observed_at: datetime = NOW,
) -> CapabilityHealthSnapshot:
    return CapabilityHealthSnapshot.create(
        tool_health=healthy_tool_health() if tool_health is None else tool_health,
        index_ready=index_ready,
        observed_at=observed_at,
        ttl_seconds=30,
        provenance=("health-probe:v1",),
    )


def make_preflight(snapshot: CapabilityHealthSnapshot, *, now: datetime = NOW):
    return CapabilityPreflightContext(
        health_snapshot=snapshot,
        expected_snapshot_id=snapshot.snapshot_id,
        allowed_tool_names=frozenset(spec.canonical_name for spec in CAUSAL_TOOL_SPECS),
        denied_tool_names=frozenset(),
        now=now,
    )


def test_health_snapshot_records_provider_versions_roles_and_trace_payload() -> None:
    report = preflight_causal_capabilities(make_preflight(make_snapshot()))

    assert report.available is True
    assert report.fresh is True
    assert report.error_code is None
    assert report.available_roles >= {
        CausalRole.LOCALIZATION,
        CausalRole.VERIFICATION,
        CausalRole.CAUSAL_EVIDENCE,
        CausalRole.SUFFICIENCY,
    }
    assert report.provider_identities["verify_video_candidate"] == (
        "verify_video_candidate-v1"
    )
    assert report.provider_versions["verify_video_candidate"] == "verify_video_candidate-v1"
    trace_payload = report.to_trace_payload()
    assert trace_payload["health_snapshot_id"] == report.snapshot_id
    assert trace_payload["provider_identities"] == report.provider_identities


def test_expired_health_snapshot_requires_a_new_preflight() -> None:
    snapshot = make_snapshot(observed_at=NOW - timedelta(minutes=2))
    report = preflight_causal_capabilities(make_preflight(snapshot))

    assert report.available is False
    assert report.fresh is False
    assert report.refresh_required is True
    assert report.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert report.reason_code == "health_snapshot_expired"


def test_health_snapshot_identity_mismatch_requires_refresh() -> None:
    context = replace(make_preflight(make_snapshot()), expected_snapshot_id="health-other")
    report = preflight_causal_capabilities(context)

    assert report.available is False
    assert report.refresh_required is True
    assert report.reason_code == "health_snapshot_mismatch"


def test_single_verifier_failure_reports_missing_verification_role() -> None:
    health = healthy_tool_health()
    health["verify_video_candidate"] = ToolHealth.failed(
        provider_version="verifier-v2",
        reason_code="provider_probe_failed",
    )
    context = make_preflight(make_snapshot(tool_health=health))
    # A legacy caller has only granted the single tool, so the new batch tool cannot rescue it.
    context = replace(context, allowed_tool_names=context.allowed_tool_names - {"verify_video_candidates"})
    report = preflight_causal_capabilities(context)

    assert report.available is False
    assert report.missing_roles == (CausalRole.VERIFICATION,)
    assert report.failed_tools["verify_video_candidate"] == "provider_probe_failed"
    assert report.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE


def test_explicitly_granted_healthy_batch_preserves_verification_role() -> None:
    health = healthy_tool_health()
    health["verify_video_candidate"] = ToolHealth.failed(
        provider_version="verifier-v2", reason_code="provider_probe_failed",
    )
    report = preflight_causal_capabilities(make_preflight(make_snapshot(tool_health=health)))
    assert report.available is True
    assert CausalRole.VERIFICATION in report.available_roles
    assert report.failed_tools["verify_video_candidate"] == "provider_probe_failed"
    assert "verify_video_candidates" in report.provider_versions


def test_index_not_ready_degrades_embedding_without_disabling_locator_path() -> None:
    report = preflight_causal_capabilities(
        make_preflight(make_snapshot(index_ready=False))
    )

    assert report.available is True
    assert report.index_ready is False
    assert report.failed_tools["search_video_embeddings"] == "index_not_ready"
    assert report.failed_tools["expand_similar_occurrences"] == "index_not_ready"
    assert CausalRole.LOCALIZATION in report.available_roles
