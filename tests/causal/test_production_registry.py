from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from importlib import import_module
from inspect import signature
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ContractError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.services.causal_capability_health import (
    CapabilityHealthSnapshot,
    CapabilityPreflightContext,
    preflight_causal_capabilities,
)
from xihevideo_causal_qa.tools.causal.contracts import CausalEvidencePacket
from xihevideo_causal_qa.tools.causal.composition import (
    CausalToolComposition,
    PRODUCTION_CAUSAL_COMPOSITION,
)
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.invocation_contracts import FacadeInvocationRequest
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    resolve_canonical_tool,
)
from xihevideo_causal_qa.tools.registry import (
    PRODUCTION_CAUSAL_HANDLERS,
    ToolHealth,
    ToolHealthStatus,
    ToolUseContext,
    assemble_causal_tool_pool,
)

from tests.causal.test_localization_facade import make_context


NOW = datetime(2026, 9, 6, 9, 0, tzinfo=UTC)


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


def health_report(
    context: ToolUseContext,
    *,
    observed_at: datetime = NOW,
    now: datetime = NOW,
    expected_snapshot_id: str | None = None,
):
    snapshot = CapabilityHealthSnapshot.create(
        tool_health=context.health_by_tool,
        index_ready=True,
        observed_at=observed_at,
        ttl_seconds=30,
        provenance=("health-probe:v1",),
    )
    return preflight_causal_capabilities(
        CapabilityPreflightContext(
            health_snapshot=snapshot,
            expected_snapshot_id=expected_snapshot_id or snapshot.snapshot_id,
            allowed_tool_names=context.allowed_tool_names,
            denied_tool_names=context.denied_tool_names,
            now=now,
        )
    )


def assemble(context: ToolUseContext, *, composition=None):
    return assemble_causal_tool_pool(
        context,
        health_report=health_report(context),
        composition=composition or configured_composition(),
        now=NOW,
    )


def trusted_context_with_all_tools():
    versions = {
        spec.canonical_name: f"{spec.canonical_name}-v1"
        for spec in CAUSAL_TOOL_SPECS
    }
    return replace(
        make_context(),
        allowed_tool_names=frozenset(versions),
        provider_versions=versions,
    )


def complete_packet(context) -> CausalEvidencePacket:
    return CausalEvidencePacket(
        target_occurrence_id="occurrence-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=ExecutionStatus.SUCCEEDED,
        before=({"event": "before"},),
        target=({"event": "target"},),
        after=({"event": "after"},),
        coverage_complete=True,
        gaps=(),
        evidence_refs=("artifact:frame-1",),
        provenance=("fixture:packet",),
    )


def invocation_for(name: str, context) -> FacadeInvocationRequest:
    spec = resolve_canonical_tool(name).spec
    payloads = {
        "locate_video_candidates": {
            "request_id": "locate-1",
            "locator_roles": ("action",),
        },
        "search_video_embeddings": {"request_id": "search-1"},
        "expand_similar_occurrences": {
            "request_id": "expand-1",
            "retrieval_seed_ids": (),
        },
        "verify_video_candidate": {
            "request_id": "verify-1",
            "candidate_id": "candidate-1",
        },
        "verify_video_candidates": {
            "request_id": "verify-batch-1",
            "candidate_ids": ("candidate-1",),
        },
        "refine_span_boundary": {
            "request_id": "boundary-1",
            "candidate_id": "candidate-1",
        },
        "retrieve_causal_evidence": {
            "request_id": "evidence-1",
            "target_occurrence_id": "occurrence-1",
        },
        "search_temporal_evidence": {
            "request_id": "temporal-1",
            "anchor_occurrence_id": "occurrence-1",
        },
        "check_causal_sufficiency": {"packet": complete_packet(context)},
    }
    return FacadeInvocationRequest.create(
        run_id=context.snapshot.run_id,
        trace_id="trace-1",
        attempt_id=f"attempt-{name}",
        canonical_tool_name=name,
        phase=spec.allowed_phases[0],
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        input_payload=payloads[name],
        input_schema_version=spec.input_schema_version,
        output_schema_version=spec.output_schema_version,
        provenance=("runtime:attempt",),
    )


class RecordingFacadeSet:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def _result(self, name: str, context):
        self.calls.append(name)
        common = {
            "status": "succeeded",
            "query_snapshot_id": context.snapshot.query_snapshot_id,
            "scope": context.scope,
        }
        if name == "locate_video_candidates":
            return {
                **common,
                "localization_observations": ({"source_observation_id": "obs-1"},),
                "retrieval_seeds": ("seed-1",),
                "coverage": {"complete": True, "gaps": ()},
                "provenance": ("fixture:localization",),
                "source_refs": ("receipt-1",),
            }
        if name in {"search_video_embeddings", "expand_similar_occurrences"}:
            snapshot = context.snapshot
            return {
                **common,
                "original_query_digest": snapshot.original_user_query_digest,
                "span": snapshot.search_span,
                "base_index_revision": snapshot.base_index_revision,
                "index_generations": snapshot.index_generations,
                "adaptive_candidate_policy_id": snapshot.adaptive_candidate_policy_id,
                "candidates": (
                    {
                        "candidate_id": "candidate-1",
                        "scope": context.scope,
                        "base_index_revision": snapshot.base_index_revision,
                        "index_generations": snapshot.index_generations,
                        "adaptive_candidate_policy_id": snapshot.adaptive_candidate_policy_id,
                        "start_ms": snapshot.search_span.start_ms,
                        "end_ms": snapshot.search_span.end_ms,
                        "retrieval_score": 0.9,
                        "coverage_complete": True,
                        "truncation_status": "complete",
                    },
                ),
                "coverage": {"complete": True, "gaps": ()},
                "provenance": ("fixture:retrieval",),
                "source_refs": ("embedding-contract-1",),
            }
        if name == "verify_video_candidate":
            return {
                **common,
                "verification_aggregate": {
                    "candidate_id": "candidate-1",
                    "event_status": "confirmed",
                    "event_fields": {"event_type": "stop"},
                    "conflicts": (),
                },
                "coverage": {"complete": True, "gaps": ()},
                "provenance": ("fixture:verification",),
                "source_refs": ("artifact:frame-1",),
            }
        if name == "refine_span_boundary":
            return {
                **common,
                "boundary_refinement": {
                    "candidate_id": "candidate-1",
                    "start_ms": 1_000,
                    "end_ms": 2_000,
                    "precision": "coarse",
                },
                "provenance": ("fixture:boundary",),
                "source_refs": ("artifact:frame-1",),
            }
        if name in {"retrieve_causal_evidence", "search_temporal_evidence"}:
            return {
                **common,
                "before": ({"event": "before"},),
                "target": ({"event": "target"},),
                "after": ({"event": "after"},),
                "coverage": {"complete": True, "gaps": ()},
                "provenance": ("fixture:evidence",),
                "source_refs": ("artifact:frame-1",),
            }
        return {
            **common,
            "sufficient": True,
            "reason_code": "causal_evidence_sufficient",
            "evidence_refs": ("artifact:frame-1",),
        }

    def locate_video_candidates(self, _request, context):
        return self._result("locate_video_candidates", context)

    def search_video_embeddings(self, _request, context):
        return self._result("search_video_embeddings", context)

    def expand_similar_occurrences(self, _request, context):
        return self._result("expand_similar_occurrences", context)

    def verify_video_candidate(self, _request, context):
        return self._result("verify_video_candidate", context)

    def verify_video_candidates(self, request, context):
        observation = self._result("verify_video_candidate", context)
        self.calls[-1] = "verify_video_candidates"
        return {
            "status": "succeeded",
            "query_snapshot_id": context.snapshot.query_snapshot_id,
            "scope": context.scope,
            "candidate_ids": request.candidate_ids,
            "results": (observation,),
            "coverage": {"complete": True, "gaps": ()},
            "source_refs": observation["source_refs"],
            "provenance": ("fixture:verification-batch",),
        }

    def refine_span_boundary(self, _request, context):
        return self._result("refine_span_boundary", context)

    def retrieve_causal_evidence(self, _request, context):
        return self._result("retrieve_causal_evidence", context)

    def search_temporal_evidence(self, _request, context):
        return self._result("search_temporal_evidence", context)

    def check_causal_sufficiency(self, _request, context):
        return self._result("check_causal_sufficiency", context)


def configured_composition(*, facades=None) -> CausalToolComposition:
    resolved = facades or RecordingFacadeSet()
    return CausalToolComposition.create(
        localization_facade=resolved,
        embedding_facade=resolved,
        verification_facade=resolved,
        evidence_facade=resolved,
    )


def _zero_parameter_handler():
    return None


def _one_parameter_handler(request):
    return request


def _three_parameter_handler(request, context, extra):
    return request, context, extra


def _optional_third_parameter_handler(request, context, extra=None):
    return request, context, extra


def _keyword_only_handler(*, request, context):
    return request, context


def _varargs_handler(*args):
    return args


def _kwargs_handler(**kwargs):
    return kwargs


def _extra_varargs_handler(request, context, *args):
    return request, context, args


def _extra_kwargs_handler(request, context, **kwargs):
    return request, context, kwargs


def _default_context_handler(request, context=None):
    return request, context


def test_production_registry_marks_default_unconfigured_handlers_unavailable() -> None:
    context = healthy_context()
    report = health_report(context)
    pool = assemble_causal_tool_pool(
        context,
        health_report=report,
        now=NOW,
    )

    assert pool.canonical_names == tuple(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    assert set(PRODUCTION_CAUSAL_HANDLERS) == set(pool.canonical_names)
    for registration in pool.registrations:
        assert registration.handler is PRODUCTION_CAUSAL_HANDLERS[registration.spec.canonical_name]
        assert registration.handler.__module__.startswith("xihevideo_causal_qa.tools.causal")
        if registration.spec.canonical_name == "check_causal_sufficiency":
            assert registration.available is True
        else:
            assert registration.available is False
            assert registration.health.status is ToolHealthStatus.FAILED
            assert registration.health.reason_code == "provider_not_configured"


def test_causal_tool_composition_cannot_be_constructed_with_raw_handlers() -> None:
    with pytest.raises(ContractError) as exc_info:
        CausalToolComposition(handlers=PRODUCTION_CAUSAL_HANDLERS)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize(
    "handler",
    (
        _zero_parameter_handler,
        _one_parameter_handler,
        _three_parameter_handler,
        _optional_third_parameter_handler,
        _keyword_only_handler,
        _varargs_handler,
        _kwargs_handler,
        _extra_varargs_handler,
        _extra_kwargs_handler,
        _default_context_handler,
    ),
    ids=(
        "zero-parameters",
        "one-parameter",
        "three-parameters",
        "optional-third-parameter",
        "keyword-only",
        "varargs-only",
        "kwargs-only",
        "extra-varargs",
        "extra-kwargs",
        "default-context",
    ),
)
def test_composition_rejects_handlers_without_exact_two_positional_parameters(
    handler,
) -> None:
    facade = SimpleNamespace(locate_video_candidates=handler)

    with pytest.raises(ContractError) as exc_info:
        CausalToolComposition.create(localization_facade=facade)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


def test_composition_carries_provider_identity_and_version_from_bound_facade() -> None:
    facades = RecordingFacadeSet()
    facades.provider_identity = "fixture:causal-provider"
    facades.provider_version = "fixture-provider-v2"
    composition = configured_composition(facades=facades)

    assert set(composition.provider_identities) == {
        spec.canonical_name for spec in CAUSAL_TOOL_SPECS
    }
    assert set(composition.provider_versions) == set(composition.provider_identities)
    assert set(composition.provider_identities.values()) == {
        "fixture:causal-provider"
    }
    assert set(composition.provider_versions.values()) == {"fixture-provider-v2"}


@pytest.mark.parametrize(
    ("metadata_field", "expected_reason"),
    (
        ("provider_identity", "handler_provider_identity_mismatch"),
        ("provider_version", "handler_provider_version_mismatch"),
    ),
)
def test_registry_rejects_health_metadata_not_bound_to_actual_handlers(
    metadata_field: str,
    expected_reason: str,
) -> None:
    facades = RecordingFacadeSet()
    setattr(facades, metadata_field, f"fixture:mismatched-{metadata_field}")
    composition = configured_composition(facades=facades)
    context = healthy_context()

    with pytest.raises(ContractError) as exc_info:
        assemble_causal_tool_pool(
            context,
            health_report=health_report(context),
            composition=composition,
            now=NOW,
        )

    assert exc_info.value.code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert exc_info.value.details["reason_code"] == expected_reason


def test_registry_accepts_health_metadata_issued_for_the_bound_handlers() -> None:
    facades = RecordingFacadeSet()
    facades.provider_identity = "fixture:causal-provider"
    facades.provider_version = "fixture-provider-v2"
    composition = configured_composition(facades=facades)
    names = frozenset(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    context = ToolUseContext(
        allowed_tool_names=names,
        denied_tool_names=frozenset(),
        health_by_tool={
            name: ToolHealth.healthy(
                composition.provider_versions[name],
                provider_identity=composition.provider_identities[name],
            )
            for name in names
        },
    )

    pool = assemble_causal_tool_pool(
        context,
        health_report=health_report(context),
        composition=composition,
        now=NOW,
    )

    assert all(registration.available for registration in pool.registrations)
    assert dict(pool.provider_identities) == dict(composition.provider_identities)
    assert dict(pool.provider_versions) == dict(composition.provider_versions)


def test_registry_snapshot_audits_role_phase_schema_and_health() -> None:
    context = healthy_context()
    report = health_report(context)
    snapshot = assemble_causal_tool_pool(
        context,
        health_report=report,
        now=NOW,
    ).audit_snapshot()
    verification = next(
        row for row in snapshot["tools"] if row["canonical_name"] == "verify_video_candidate"
    )

    assert verification["role"] == CausalRole.VERIFICATION.value
    assert verification["allowed_phases"] == (CausalPhase.ANCHOR_CONFIRM.value,)
    assert verification["input_schema_version"] == "candidate-verification-request-v1"
    assert verification["output_schema_version"] == "verification-aggregate-v1"
    assert verification["health_status"] == ToolHealthStatus.FAILED.value
    assert verification["health_reason_code"] == "provider_not_configured"
    assert verification["provider_version"] == "verify_video_candidate-v1"
    assert snapshot["health"]["health_snapshot_id"] == report.snapshot_id
    assert snapshot["digest"].startswith("sha256:")


def test_alias_uses_the_canonical_acl_and_deny_rule() -> None:
    context = healthy_context(
        allowed_tool_names=frozenset({"verify_candidate"}),
        denied_tool_names=frozenset({"verify_video_candidate"}),
    )
    pool = assemble(context)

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
        provider_version="verify_video_candidate-v1",
        reason_code="provider_probe_failed",
    )
    pool = assemble(replace(context, health_by_tool=health))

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
        assemble(replace(context, health_by_tool=health))

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


def test_production_composition_invokes_all_bound_handlers_through_executor() -> None:
    composition_type = import_module(
        "xihevideo_causal_qa.tools.causal.composition"
    ).CausalToolComposition
    facades = RecordingFacadeSet()
    composition = composition_type.create(
        localization_facade=facades,
        embedding_facade=facades,
        verification_facade=facades,
        evidence_facade=facades,
    )
    use_context = healthy_context()
    report = health_report(use_context)
    pool = assemble_causal_tool_pool(
        use_context,
        health_report=report,
        composition=composition,
        now=NOW,
    )
    trusted_context = trusted_context_with_all_tools()
    executor = CausalFacadeExecutor(
        pool=pool,
        trusted_context=trusted_context,
        clock=lambda: NOW,
    )

    outcomes = tuple(
        executor.invoke(invocation_for(name, trusted_context))
        for name in pool.canonical_names
    )

    assert all(outcome.status is ExecutionStatus.SUCCEEDED for outcome in outcomes)
    assert facades.calls == list(pool.canonical_names)
    assert all(
        f"health-snapshot:{report.snapshot_id}" in outcome.provenance
        for outcome in outcomes
    )


@pytest.mark.parametrize(
    "name",
    tuple(
        spec.canonical_name
        for spec in CAUSAL_TOOL_SPECS
        if spec.canonical_name != "check_causal_sufficiency"
    ),
)
def test_unconfigured_production_handlers_fail_closed_without_type_error(name: str) -> None:
    context = trusted_context_with_all_tools()
    handler_input = invocation_for(name, context).input_payload

    with pytest.raises(CausalQAError) as exc_info:
        PRODUCTION_CAUSAL_HANDLERS[name](handler_input, context)

    assert exc_info.value.code is ErrorCode.PROVIDER_UNAVAILABLE


def test_default_production_sufficiency_handler_is_callable_without_provider() -> None:
    use_context = healthy_context()
    report = health_report(use_context)
    trusted_context = trusted_context_with_all_tools()
    executor = CausalFacadeExecutor(
        pool=assemble_causal_tool_pool(
            use_context,
            health_report=report,
            now=NOW,
        ),
        trusted_context=trusted_context,
        clock=lambda: NOW,
    )

    outcome = executor.invoke(
        invocation_for("check_causal_sufficiency", trusted_context)
    )

    assert outcome.status is ExecutionStatus.SUCCEEDED
    assert outcome.observation["sufficient"] is True
    assert f"health-snapshot:{report.snapshot_id}" in outcome.provenance


def test_production_assembler_does_not_accept_replacement_specs() -> None:
    assert "specs" not in signature(assemble_causal_tool_pool).parameters
    assert "handlers" not in signature(assemble_causal_tool_pool).parameters


@pytest.mark.parametrize("report_kind", ("expired", "identity_mismatch"))
def test_registry_refuses_expired_or_identity_mismatched_health_report(
    report_kind: str,
) -> None:
    context = healthy_context()
    if report_kind == "expired":
        report = health_report(
            context,
            observed_at=NOW - timedelta(minutes=2),
            now=NOW,
        )
    else:
        report = health_report(context, expected_snapshot_id="health-other")

    with pytest.raises(ContractError) as exc_info:
        assemble_causal_tool_pool(
            context,
            health_report=report,
            now=NOW,
        )

    assert exc_info.value.code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE


def test_registry_rejects_health_report_from_another_acl_policy() -> None:
    context = healthy_context()
    report = health_report(context)
    constrained = replace(
        context,
        denied_tool_names=frozenset({"verify_video_candidate"}),
    )

    with pytest.raises(ContractError) as exc_info:
        assemble_causal_tool_pool(
            constrained,
            health_report=report,
            now=NOW,
        )

    assert exc_info.value.code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert exc_info.value.details["reason_code"] == "health_policy_mismatch"


def test_registry_rejects_health_report_with_other_provider_versions() -> None:
    context = healthy_context()
    report = health_report(context)
    changed_health = dict(context.health_by_tool)
    changed_health["verify_video_candidate"] = ToolHealth.healthy("verifier-v2")

    with pytest.raises(ContractError) as exc_info:
        assemble_causal_tool_pool(
            replace(context, health_by_tool=changed_health),
            health_report=report,
            now=NOW,
        )

    assert exc_info.value.code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert exc_info.value.details["reason_code"] == (
        "health_provider_version_mismatch"
    )
