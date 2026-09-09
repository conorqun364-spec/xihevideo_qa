from __future__ import annotations

from dataclasses import replace
from importlib import import_module

import pytest

from xihevideo_causal_qa.query.causal.contracts import (
    BoundaryPrecision,
    CausalPhase,
    CausalRole,
    OccurrenceVerificationStatus,
)
from xihevideo_causal_qa.query.causal.observation_validator import (
    coerce_causal_observation,
    validate_causal_observation,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRefinementResult,
    CausalEvidencePacket,
    EmbeddingSearchRequest,
    LocalizationRequest,
    VerificationAggregate,
)
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.invocation_contracts import FacadeInvocationRequest
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    resolve_canonical_tool,
)
from xihevideo_causal_qa.tools.registry import (
    ToolHealth,
    ToolUseContext,
    assemble_causal_tool_pool,
)

from tests.causal.test_localization_facade import make_context
from tests.retrieval.test_embedding_tool_contract import (
    make_facade as make_embedding_facade,
)
from tests.retrieval.test_query_seed_contract import RecordingPort


_NON_SUCCESS_STATUSES = (
    ExecutionStatus.PARTIAL,
    ExecutionStatus.NOT_INDEXED,
    ExecutionStatus.PROVIDER_UNAVAILABLE,
    ExecutionStatus.FAILED_RETRYABLE,
    ExecutionStatus.FAILED_TERMINAL,
)

_PROMOTED_SEMANTICS = (
    pytest.param({"claim": "confirmed"}, "confirmed", id="confirmed-value"),
    pytest.param({"event_status": "excluded"}, "excluded", id="excluded-value"),
    pytest.param({"event_absent": True}, "event_absent", id="event-absent-key"),
    pytest.param({"coverage_mode": "exhaustive"}, "exhaustive", id="exhaustive-value"),
    pytest.param(
        {"searched_complete": True},
        "searched_complete",
        id="searched-complete-key",
    ),
    pytest.param(
        {"explicitly_excluded": True},
        "explicitly_excluded",
        id="explicitly-excluded-key",
    ),
    pytest.param(
        {"event_absence_proof": "absence-proof-1"},
        "event_absence_proof",
        id="absence-proof-key",
    ),
)


class ObjectObservation:
    def __init__(self, payload, context) -> None:
        self.query_snapshot_id = context.snapshot.query_snapshot_id
        self.scope = context.scope
        self._payload = payload

    def to_observation(self):
        return self._payload


class StatefulObservation:
    def __init__(self, first, second, context) -> None:
        self._payloads = iter((first, second))
        self.calls = 0
        self.query_snapshot_id = context.snapshot.query_snapshot_id
        self.scope = context.scope

    def to_observation(self):
        self.calls += 1
        return next(self._payloads)


def valid_localization_observation() -> dict[str, object]:
    context = make_context()
    return {
        "status": "succeeded",
        "query_snapshot_id": context.snapshot.query_snapshot_id,
        "scope": context.scope,
        "localization_observations": (
            {"source_observation_id": "observation-1", "start_ms": 100, "end_ms": 200},
        ),
        "retrieval_seeds": ("seed-1",),
        "coverage": {"complete": True, "gaps": ()},
        "provenance": ("handler:localization-v1",),
        "source_refs": ("receipt-1",),
    }


@pytest.mark.parametrize(
    ("payload_update", "missing_field"),
    (
        ({"retrieval_seeds": ()}, "retrieval_seeds"),
        ({"coverage": {}}, "coverage.complete"),
        ({"source_refs": ()}, "source_refs"),
    ),
)
def test_succeeded_localization_rejects_missing_seed_coverage_or_source_ref(
    payload_update: dict[str, object],
    missing_field: str,
) -> None:
    payload = valid_localization_observation()
    payload.update(payload_update)

    validation = validate_causal_observation(
        resolve_canonical_tool("locate_video_candidates").spec,
        payload,
        make_context(),
    )

    assert validation.valid is False
    assert validation.error_code is ErrorCode.OBSERVATION_INVALID
    assert missing_field in validation.missing_fields


def test_succeeded_verification_requires_anchor_and_rejects_nested_answer() -> None:
    payload = {
        "status": "succeeded",
        "verification_aggregate": {
            "event_status": "confirmed",
            "event_fields": {"answer": "forbidden"},
            "conflicts": (),
        },
        "coverage": {"complete": True, "gaps": ()},
        "provenance": ("verifier:v1",),
        "source_refs": ("artifact-1",),
    }

    validation = validate_causal_observation(
        resolve_canonical_tool("verify_video_candidate").spec,
        payload,
        make_context(),
    )

    assert validation.valid is False
    assert "verification_aggregate.candidate_id" in validation.missing_fields
    assert "answer" in validation.forbidden_fields


def test_succeeded_causal_evidence_requires_selected_anchor_packet_sections() -> None:
    payload = {
        "status": "succeeded",
        "before": ({"event": "warning"},),
        "target": (),
        "after": ({"event": "inspection"},),
        "coverage": {"complete": True, "gaps": ()},
        "provenance": ("evidence:v1",),
        "source_refs": ("artifact-1",),
    }

    validation = validate_causal_observation(
        resolve_canonical_tool("retrieve_causal_evidence").spec,
        payload,
        make_context(),
    )

    assert validation.valid is False
    assert "target" in validation.missing_fields


def healthy_registry_context() -> ToolUseContext:
    names = frozenset(spec.canonical_name for spec in CAUSAL_TOOL_SPECS)
    return ToolUseContext(
        allowed_tool_names=names,
        denied_tool_names=frozenset(),
        health_by_tool={name: ToolHealth.healthy(f"{name}-v1") for name in names},
    )


def make_invocation(**overrides: object) -> FacadeInvocationRequest:
    context = make_context()
    spec = resolve_canonical_tool("locate_video_candidates").spec
    values: dict[str, object] = {
        "run_id": context.snapshot.run_id,
        "trace_id": "trace-1",
        "attempt_id": "attempt-1",
        "canonical_tool_name": "locate_with_small_model",
        "phase": CausalPhase.ANCHOR_LOCALIZE,
        "query_snapshot_id": context.snapshot.query_snapshot_id,
        "scope": context.scope,
        "input_payload": {"request_id": "localize-1", "locator_roles": ("action",)},
        "input_schema_version": spec.input_schema_version,
        "output_schema_version": spec.output_schema_version,
        "provenance": ("runtime:attempt-1",),
    }
    values.update(overrides)
    return FacadeInvocationRequest.create(**values)


def executor_with(handler, *, provider_versions=None) -> CausalFacadeExecutor:
    class LocalizationFacade:
        def locate_video_candidates(self, request, context):
            return handler(request, context)

    from tests.causal.test_production_registry import NOW, health_report

    use_context = healthy_registry_context()
    report = health_report(use_context)
    composition_type = import_module(
        "xihevideo_causal_qa.tools.causal.composition"
    ).CausalToolComposition
    pool = assemble_causal_tool_pool(
        use_context,
        health_report=report,
        composition=composition_type.create(
            localization_facade=LocalizationFacade(),
        ),
        now=NOW,
    )
    trusted = replace(
        make_context(),
        provider_versions=(
            report.provider_versions
            if provider_versions is None
            else provider_versions
        ),
    )
    return CausalFacadeExecutor(
        pool=pool,
        trusted_context=trusted,
        clock=lambda: NOW,
    )


def test_facade_executor_resolves_alias_injects_context_and_calls_handler_once() -> None:
    calls: list[tuple[LocalizationRequest, object]] = []

    def handler(request, context):
        calls.append((request, context))
        return valid_localization_observation()

    outcome = executor_with(handler).invoke(make_invocation())

    assert outcome.status is ExecutionStatus.SUCCEEDED
    assert outcome.error_code is None
    assert len(calls) == 1
    assert isinstance(calls[0][0], LocalizationRequest)
    assert calls[0][1].snapshot.query_snapshot_id == make_context().snapshot.query_snapshot_id
    assert outcome.observation["retrieval_seeds"] == ("seed-1",)


def test_facade_executor_rejects_input_schema_before_calling_handler() -> None:
    calls = 0

    def handler(*_args):
        nonlocal calls
        calls += 1
        return valid_localization_observation()

    outcome = executor_with(handler).invoke(
        make_invocation(input_schema_version="localization-request-v999")
    )

    assert calls == 0
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.CONTRACT_INVALID


def test_facade_executor_rejects_invalid_output_without_a_second_handler_call() -> None:
    calls = 0

    def handler(*_args):
        nonlocal calls
        calls += 1
        return {**valid_localization_observation(), "retrieval_seeds": ()}

    outcome = executor_with(handler).invoke(make_invocation())

    assert calls == 1
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.OBSERVATION_INVALID


def test_facade_executor_converts_handler_exception_to_retryable_typed_outcome() -> None:
    calls = 0

    def handler(*_args):
        nonlocal calls
        calls += 1
        raise RuntimeError("provider transport failed")

    outcome = executor_with(handler).invoke(make_invocation())

    assert calls == 1
    assert outcome.status is ExecutionStatus.FAILED_RETRYABLE
    assert outcome.error_code is ErrorCode.PROVIDER_UNAVAILABLE
    assert not hasattr(executor_with(handler), "ledger")


@pytest.mark.parametrize(
    "status",
    (
        ExecutionStatus.PARTIAL,
        ExecutionStatus.NOT_INDEXED,
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
    ),
)
def test_non_success_mapping_requires_minimum_auditable_structure(status) -> None:
    validation = validate_causal_observation(
        resolve_canonical_tool("locate_video_candidates").spec,
        {"status": status.value},
        make_context(),
    )

    assert validation.valid is False
    assert {
        "coverage.complete",
        "coverage.gaps",
        "provenance",
        "source_refs",
    }.issubset(validation.missing_fields)


def auditable_failure_observation(context, **overrides):
    payload = {
        "status": ExecutionStatus.FAILED_RETRYABLE.value,
        "query_snapshot_id": context.snapshot.query_snapshot_id,
        "scope": context.scope,
        "coverage": {"complete": False, "gaps": ("provider_transport_failed",)},
        "provenance": ("handler:localization-v1",),
        "source_refs": ("provider:action",),
        "technical_error": {
            "error_code": ErrorCode.PROVIDER_UNAVAILABLE.value,
            "reason_code": "provider_transport_failed",
            "retryable": True,
        },
    }
    payload.update(overrides)
    return payload


def auditable_non_success_observation(context, status, **overrides):
    payload = auditable_failure_observation(context, status=status.value)
    if status in {
        ExecutionStatus.PARTIAL,
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
    }:
        payload.pop("technical_error")
    elif status is ExecutionStatus.NOT_INDEXED:
        payload["technical_error"] = {
            "error_code": ErrorCode.INDEX_NOT_READY.value,
            "reason_code": "index_not_ready",
            "retryable": True,
        }
    elif status is ExecutionStatus.FAILED_TERMINAL:
        payload["technical_error"] = {
            "error_code": ErrorCode.OBSERVATION_INVALID.value,
            "reason_code": "provider_contract_invalid",
            "retryable": False,
        }
    payload.update(overrides)
    return payload


def verification_non_success_object(context, status, event_status):
    return VerificationAggregate(
        candidate_id="candidate-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=status,
        event_status=event_status,
        event_fields={"event_type": "machine_stop"},
        conflicts=(),
        evidence_refs=("artifact:frame-1",),
        coverage_complete=False,
        gaps=("verification_incomplete",),
        provenance=("verification:test-v1",),
    )


def causal_non_success_object(context, status, evidence_row=None):
    return CausalEvidencePacket(
        target_occurrence_id="occurrence-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=status,
        before=(evidence_row or {"event": "warning_light"},),
        target=({"event": "machine_stop"},),
        after=({"event": "operator_inspection"},),
        coverage_complete=False,
        gaps=("causal_evidence_incomplete",),
        evidence_refs=("artifact:frame-1",),
        provenance=("evidence:test-v1",),
    )


def test_complete_auditable_non_success_mapping_is_valid() -> None:
    context = make_context()

    validation = validate_causal_observation(
        resolve_canonical_tool("locate_video_candidates").spec,
        auditable_failure_observation(context),
        context,
    )

    assert validation.valid is True


@pytest.mark.parametrize("status", (ExecutionStatus.PENDING, ExecutionStatus.RUNNING))
def test_nonterminal_mapping_observations_are_rejected(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(context, status)

    validation = validate_causal_observation(
        resolve_canonical_tool("locate_video_candidates").spec,
        payload,
        context,
    )

    assert validation.valid is False
    assert "status.terminal" in validation.missing_fields


@pytest.mark.parametrize("status", (ExecutionStatus.PENDING, ExecutionStatus.RUNNING))
def test_nonterminal_object_observations_are_rejected(status) -> None:
    context = make_context()

    validation = validate_causal_observation(
        resolve_canonical_tool("retrieve_causal_evidence").spec,
        causal_non_success_object(context, status),
        context,
    )

    assert validation.valid is False
    assert "status.terminal" in validation.missing_fields


@pytest.mark.parametrize("event_status", ("confirmed", "excluded"))
@pytest.mark.parametrize("status", _NON_SUCCESS_STATUSES)
def test_non_success_verification_mapping_requires_unresolved(
    status,
    event_status,
) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        verification_aggregate={
            "candidate_id": "candidate-1",
            "event_status": event_status,
            "event_fields": {"event_type": "machine_stop"},
            "conflicts": (),
        },
    )

    validation = validate_causal_observation(
        resolve_canonical_tool("verify_video_candidate").spec,
        payload,
        context,
    )

    assert validation.valid is False
    assert "verification_aggregate.event_status" in validation.missing_fields


@pytest.mark.parametrize("event_status", ("confirmed", "excluded"))
@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_verification_object_requires_unresolved(
    status,
    event_status,
) -> None:
    context = make_context()

    validation = validate_causal_observation(
        resolve_canonical_tool("verify_video_candidate").spec,
        verification_non_success_object(context, status, event_status),
        context,
    )

    assert validation.valid is False
    assert "verification_aggregate.event_status" in validation.missing_fields


@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_verification_unresolved_mapping_is_valid(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        verification_aggregate={
            "candidate_id": "candidate-1",
            "event_status": "unresolved",
            "event_fields": {},
            "conflicts": (),
        },
    )

    validation = validate_causal_observation(
        resolve_canonical_tool("verify_video_candidate").spec,
        payload,
        context,
    )

    assert validation.valid is True


def test_partial_verification_unresolved_object_is_valid() -> None:
    context = make_context()

    validation = validate_causal_observation(
        resolve_canonical_tool("verify_video_candidate").spec,
        verification_non_success_object(
            context,
            ExecutionStatus.PARTIAL,
            "unresolved",
        ),
        context,
    )

    assert validation.valid is True


@pytest.mark.parametrize("status", _NON_SUCCESS_STATUSES)
def test_non_success_sufficiency_mapping_requires_false(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        sufficient=True,
        reason_code="causal_evidence_sufficient",
        evidence_refs=("artifact:frame-1",),
    )
    payload.pop("source_refs")

    validation = validate_causal_observation(
        resolve_canonical_tool("check_causal_sufficiency").spec,
        payload,
        context,
    )

    assert validation.valid is False
    assert "sufficient" in validation.missing_fields


@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_sufficiency_object_requires_false(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        sufficient=True,
        reason_code="causal_evidence_sufficient",
        evidence_refs=("artifact:frame-1",),
    )
    payload.pop("source_refs")

    validation = validate_causal_observation(
        resolve_canonical_tool("check_causal_sufficiency").spec,
        ObjectObservation(payload, context),
        context,
    )

    assert validation.valid is False
    assert "sufficient" in validation.missing_fields


@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_sufficiency_false_mapping_is_valid(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        sufficient=False,
        reason_code=ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value,
        evidence_refs=("artifact:frame-1",),
    )
    payload.pop("source_refs")

    validation = validate_causal_observation(
        resolve_canonical_tool("check_causal_sufficiency").spec,
        payload,
        context,
    )

    assert validation.valid is True


@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_sufficiency_false_object_is_valid(status) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        sufficient=False,
        reason_code=ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value,
        evidence_refs=("artifact:frame-1",),
    )
    payload.pop("source_refs")

    validation = validate_causal_observation(
        resolve_canonical_tool("check_causal_sufficiency").spec,
        ObjectObservation(payload, context),
        context,
    )

    assert validation.valid is True


@pytest.mark.parametrize("semantic_payload,semantic", _PROMOTED_SEMANTICS)
@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_mapping_rejects_semantic_promotion(
    status,
    semantic_payload,
    semantic,
) -> None:
    context = make_context()
    payload = auditable_non_success_observation(
        context,
        status,
        provider_semantics=semantic_payload,
    )

    validation = validate_causal_observation(
        resolve_canonical_tool("retrieve_causal_evidence").spec,
        payload,
        context,
    )

    assert validation.valid is False
    assert f"semantic:{semantic}" in validation.forbidden_fields


@pytest.mark.parametrize("semantic_payload,semantic", _PROMOTED_SEMANTICS)
@pytest.mark.parametrize(
    "status",
    (ExecutionStatus.PARTIAL, ExecutionStatus.FAILED_RETRYABLE),
)
def test_non_success_object_rejects_semantic_promotion(
    status,
    semantic_payload,
    semantic,
) -> None:
    context = make_context()

    validation = validate_causal_observation(
        resolve_canonical_tool("retrieve_causal_evidence").spec,
        causal_non_success_object(context, status, semantic_payload),
        context,
    )

    assert validation.valid is False
    assert f"semantic:{semantic}" in validation.forbidden_fields


@pytest.mark.parametrize("identity_field", ("query_snapshot_id", "scope"))
def test_mapping_observation_identity_must_match_trusted_snapshot_and_scope(
    identity_field,
) -> None:
    context = make_context()
    identity_update = (
        {"query_snapshot_id": "snapshot-other"}
        if identity_field == "query_snapshot_id"
        else {"scope": replace(context.scope, revision_id="revision-other")}
    )
    payload = auditable_failure_observation(context, **identity_update)

    validation = validate_causal_observation(
        resolve_canonical_tool("locate_video_candidates").spec,
        payload,
        context,
    )

    assert validation.valid is False
    assert f"identity.{identity_field}" in validation.missing_fields


def test_executor_refuses_expired_pool_and_audits_health_snapshot_without_calling_handler() -> None:
    calls = 0

    class LocalizationFacade:
        def locate_video_candidates(self, request, context):
            nonlocal calls
            calls += 1
            return valid_localization_observation()

    context = healthy_registry_context()
    from tests.causal.test_production_registry import NOW, health_report

    report = health_report(context)
    composition_type = import_module(
        "xihevideo_causal_qa.tools.causal.composition"
    ).CausalToolComposition
    pool = assemble_causal_tool_pool(
        context,
        health_report=report,
        composition=composition_type.create(
            localization_facade=LocalizationFacade(),
        ),
        now=NOW,
    )
    trusted = replace(
        make_context(),
        provider_versions=report.provider_versions,
    )
    executor = CausalFacadeExecutor(
        pool=pool,
        trusted_context=trusted,
        clock=lambda: report.expires_at,
    )

    outcome = executor.invoke(make_invocation())

    assert calls == 0
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert f"health-snapshot:{report.snapshot_id}" in outcome.provenance


def test_executor_rejects_trusted_provider_version_mismatch_before_handler() -> None:
    calls = 0

    def handler(*_args):
        nonlocal calls
        calls += 1
        return valid_localization_observation()

    executor = executor_with(
        handler,
        provider_versions={"locate_video_candidates": "unexpected-v2"},
    )

    outcome = executor.invoke(make_invocation())

    assert calls == 0
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE
    assert outcome.observation["technical_error"]["reason_code"] == (
        "provider_version_mismatch"
    )
