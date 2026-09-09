from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from xihevideo_causal_qa.query.causal.capability_filter import filter_tools_for_intent
from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.query.intent_router import Intent, QuestionKind, route_intent
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.causal_capability_health import (
    CapabilityHealthSnapshot,
    CapabilityPreflightContext,
    preflight_causal_capabilities,
)
from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS
from xihevideo_causal_qa.tools.registry import (
    ToolHealth,
    ToolUseContext,
    assemble_causal_tool_pool,
)


NOW = datetime(2026, 9, 6, 9, 0, tzinfo=UTC)


class _ConfiguredFacadeSet:
    def locate_video_candidates(self, request, context):
        return request, context

    def search_video_embeddings(self, request, context):
        return request, context

    def expand_similar_occurrences(self, request, context):
        return request, context

    def verify_video_candidate(self, request, context):
        return request, context

    def refine_span_boundary(self, request, context):
        return request, context

    def retrieve_causal_evidence(self, request, context):
        return request, context

    def search_temporal_evidence(self, request, context):
        return request, context

    def check_causal_sufficiency(self, request, context):
        return request, context


_CONFIGURED_FACADES = _ConfiguredFacadeSet()
_CONFIGURED_COMPOSITION = CausalToolComposition.create(
    localization_facade=_CONFIGURED_FACADES,
    embedding_facade=_CONFIGURED_FACADES,
    verification_facade=_CONFIGURED_FACADES,
    evidence_facade=_CONFIGURED_FACADES,
)


def context_with_all_tools() -> ToolUseContext:
    names = frozenset(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    return ToolUseContext(
        allowed_tool_names=names,
        denied_tool_names=frozenset(),
        health_by_tool={name: ToolHealth.healthy(f"{name}-v1") for name in names},
    )


def assemble(context: ToolUseContext):
    snapshot = CapabilityHealthSnapshot.create(
        tool_health=context.health_by_tool,
        index_ready=True,
        observed_at=NOW,
        ttl_seconds=30,
        provenance=("health-probe:v1",),
    )
    report = preflight_causal_capabilities(
        CapabilityPreflightContext(
            health_snapshot=snapshot,
            expected_snapshot_id=snapshot.snapshot_id,
            allowed_tool_names=context.allowed_tool_names,
            denied_tool_names=context.denied_tool_names,
            now=NOW,
        )
    )
    return assemble_causal_tool_pool(
        context,
        health_report=report,
        composition=_CONFIGURED_COMPOSITION,
        now=NOW,
    )


def test_causal_intent_requires_hard_roles_and_keeps_sufficiency_internal() -> None:
    report = filter_tools_for_intent(
        Intent.CAUSAL,
        assemble(context_with_all_tools()),
    )

    assert report.available is True
    assert report.error_code is None
    assert report.missing_roles == ()
    assert report.missing_internal_tools == ()
    assert "locate_video_candidates" in report.model_tool_names
    assert "verify_video_candidate" in report.model_tool_names
    assert "retrieve_causal_evidence" in report.model_tool_names
    assert "check_causal_sufficiency" not in report.model_tool_names
    assert "check_causal_sufficiency" in report.internal_tool_names


def test_missing_causal_evidence_role_reports_exact_capability_gap() -> None:
    context = context_with_all_tools()
    allowed = frozenset(
        name
        for name in context.allowed_tool_names
        if name not in {"retrieve_causal_evidence", "search_temporal_evidence"}
    )
    report = filter_tools_for_intent(
        Intent.CAUSAL,
        assemble(replace(context, allowed_tool_names=allowed)),
    )

    assert report.available is False
    assert report.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert report.missing_roles == (CausalRole.CAUSAL_EVIDENCE,)
    assert report.unavailable_tools["retrieve_causal_evidence"] == ("acl_denied",)


def test_failed_verification_health_and_acl_denied_localization_are_not_backfilled() -> None:
    context = context_with_all_tools()
    health = dict(context.health_by_tool)
    health["verify_video_candidate"] = ToolHealth.failed(
        provider_version="verify_video_candidate-v1",
        reason_code="provider_probe_failed",
    )
    constrained = replace(
        context,
        denied_tool_names=frozenset({"locate_with_small_model"}),
        health_by_tool=health,
    )
    report = filter_tools_for_intent(
        Intent.CAUSAL,
        assemble(constrained),
    )

    assert report.available is False
    assert report.missing_roles == (
        CausalRole.LOCALIZATION,
        CausalRole.VERIFICATION,
    )
    assert report.unavailable_tools["locate_video_candidates"] == ("deny_rule",)
    assert report.unavailable_tools["verify_video_candidate"] == (
        "health:provider_probe_failed",
    )
    assert "get_evidence" not in report.available_tool_names


def test_missing_sufficiency_code_path_fails_without_claiming_a_missing_hard_role() -> None:
    context = context_with_all_tools()
    report = filter_tools_for_intent(
        Intent.CAUSAL,
        assemble(
            replace(
                context,
                denied_tool_names=frozenset({"check_causal_sufficiency"}),
            )
        ),
    )

    assert report.available is False
    assert report.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert report.missing_roles == ()
    assert report.missing_internal_tools == ("check_causal_sufficiency",)


def test_general_intent_never_exposes_causal_tools() -> None:
    report = filter_tools_for_intent(
        Intent.GENERAL,
        assemble(context_with_all_tools()),
    )

    assert report.available is True
    assert report.available_tool_names == ()
    assert report.model_tool_names == ()
    assert report.internal_tool_names == ()


def test_intent_router_sends_all_causal_question_kinds_to_one_route() -> None:
    assert route_intent(QuestionKind.GENERAL) is Intent.GENERAL
    for kind in (
        QuestionKind.CAUSE,
        QuestionKind.RESULT,
        QuestionKind.PURPOSE,
        QuestionKind.IDENTITY,
        QuestionKind.COUNTERFACTUAL,
        QuestionKind.HIDDEN_INTENT,
    ):
        assert route_intent(kind) is Intent.CAUSAL
