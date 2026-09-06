from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS
from xihevideo_causal_qa.tools.registry import (
    PRODUCTION_CAUSAL_HANDLERS,
    ToolHealth,
    ToolHealthStatus,
    ToolUseContext,
    assemble_causal_tool_pool,
)


def healthy_context(
    *,
    allowed_tool_names: frozenset[str] | None = None,
    denied_tool_names: frozenset[str] = frozenset(),
) -> ToolUseContext:
    names = frozenset(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    return ToolUseContext(
        allowed_tool_names=names if allowed_tool_names is None else allowed_tool_names,
        denied_tool_names=denied_tool_names,
        health_by_tool={name: ToolHealth.healthy(f"{name}-v1") for name in names},
    )


def test_production_registry_assembles_all_canonical_facade_handlers() -> None:
    pool = assemble_causal_tool_pool(healthy_context())

    assert pool.canonical_names == tuple(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    assert set(PRODUCTION_CAUSAL_HANDLERS) == set(pool.canonical_names)
    for registration in pool.registrations:
        assert registration.handler is PRODUCTION_CAUSAL_HANDLERS[registration.spec.canonical_name]
        assert registration.handler.__module__.startswith("xihevideo_causal_qa.tools.causal")
        assert registration.available is True


def test_registry_snapshot_audits_role_phase_schema_and_health() -> None:
    snapshot = assemble_causal_tool_pool(healthy_context()).audit_snapshot()
    verification = next(
        row for row in snapshot["tools"] if row["canonical_name"] == "verify_video_candidate"
    )

    assert verification["role"] == CausalRole.VERIFICATION.value
    assert verification["allowed_phases"] == (CausalPhase.ANCHOR_CONFIRM.value,)
    assert verification["input_schema_version"] == "candidate-verification-request-v1"
    assert verification["output_schema_version"] == "verification-aggregate-v1"
    assert verification["health_status"] == ToolHealthStatus.HEALTHY.value
    assert verification["provider_version"] == "verify_video_candidate-v1"
    assert snapshot["digest"].startswith("sha256:")


def test_alias_uses_the_canonical_acl_and_deny_rule() -> None:
    context = healthy_context(
        allowed_tool_names=frozenset({"verify_candidate"}),
        denied_tool_names=frozenset({"verify_video_candidate"}),
    )
    pool = assemble_causal_tool_pool(context)

    alias = pool.resolve("verify_candidate")
    canonical = pool.resolve("verify_video_candidate")

    assert alias is canonical
    assert alias.acl_allowed is True
    assert alias.denied is True
    assert alias.available is False


def test_provider_health_failure_is_preserved_in_registry_entry() -> None:
    context = healthy_context()
    health = dict(context.health_by_tool)
    health.pop("verify_video_candidate")
    health["verify_candidate"] = ToolHealth.failed(
        provider_version="verifier-v2",
        reason_code="provider_probe_failed",
    )
    pool = assemble_causal_tool_pool(replace(context, health_by_tool=health))

    registration = pool.resolve("verify_video_candidate")

    assert registration.available is False
    assert registration.health.status is ToolHealthStatus.FAILED
    assert registration.health.reason_code == "provider_probe_failed"


def test_conflicting_alias_health_records_fail_closed() -> None:
    context = healthy_context()
    health = dict(context.health_by_tool)
    health["verify_candidate"] = ToolHealth.failed(
        provider_version="verifier-v2",
        reason_code="provider_probe_failed",
    )

    with pytest.raises(ContractError) as exc_info:
        assemble_causal_tool_pool(replace(context, health_by_tool=health))

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
