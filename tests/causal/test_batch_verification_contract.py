from __future__ import annotations

from dataclasses import replace

import pytest

from tests.causal.test_localization_facade import make_context
from tests.causal.test_production_registry import NOW, assemble, healthy_context
from tests.causal.test_verification_evidence_facades import boundary_payload, verification_payload
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.query.causal.observation_validator import validate_causal_observation
from xihevideo_causal_qa.runtime.errors import CausalQAError, ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.tools.causal import contracts
from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.invocation_contracts import FacadeInvocationRequest
from xihevideo_causal_qa.tools.causal.tool_specs import resolve_canonical_tool
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade


def batch_request(ids=("candidate-1", "candidate-2")):
    request_type = getattr(contracts, "CandidateVerificationBatchRequest", None)
    assert request_type is not None, "batch request contract is required"
    return request_type("batch-1", ids)


def context():
    names = frozenset({"verify_video_candidate", "verify_video_candidates", "refine_span_boundary"})
    return replace(make_context(), allowed_tool_names=names,
                   provider_versions={name: f"{name}-v1" for name in names})


def facade(payloads):
    return VerificationFacade(
        verification_providers=(lambda request, _context: verification_payload(),),
        boundary_provider=lambda request, _context: boundary_payload(),
        batch_provider=lambda request, _context: payloads,
    )


def successful_payloads():
    return {candidate: verification_payload(evidence_refs=(f"artifact:{candidate}",))
            for candidate in ("candidate-1", "candidate-2")}


def execute(payloads, *, ids=("candidate-1", "candidate-2"), invocation_payload=None):
    trusted = context()
    composition = CausalToolComposition.create(verification_facade=facade(payloads))
    pool = assemble(healthy_context(), composition=composition)
    spec = resolve_canonical_tool("verify_video_candidates").spec
    request = FacadeInvocationRequest.create(
        run_id=trusted.snapshot.run_id, trace_id="trace-batch", attempt_id="attempt-batch",
        canonical_tool_name=spec.canonical_name, phase=CausalPhase.ANCHOR_CONFIRM,
        query_snapshot_id=trusted.snapshot.query_snapshot_id, scope=trusted.scope,
        input_payload=invocation_payload or {"request_id": "batch-1", "candidate_ids": ids},
        input_schema_version=spec.input_schema_version, output_schema_version=spec.output_schema_version,
        provenance=("test:batch-attempt",),
    )
    return CausalFacadeExecutor(pool=pool, trusted_context=trusted, clock=lambda: NOW).invoke(request)


def test_batch_request_freezes_candidate_sequence():
    request = batch_request(["candidate-1", "candidate-2"])
    assert request.candidate_ids == ("candidate-1", "candidate-2")


@pytest.mark.parametrize("ids", [(), ("x", "x"), ("",), (" ",), (1,), (["x"],),
                                    "candidate-1", None, {"x": 1}, tuple(map(str, range(9)))])
def test_batch_request_rejects_invalid_or_oversized_ids(ids):
    request_type = getattr(contracts, "CandidateVerificationBatchRequest", None)
    assert request_type is not None, "batch request contract is required"
    with pytest.raises(ContractError):
        request_type("batch-1", ids)


def test_batch_keeps_requested_order_and_standard_independent_observations():
    result = facade(dict(reversed(list(successful_payloads().items())))).verify_video_candidates(
        batch_request(), context())
    assert result["status"] == "succeeded"
    assert result["candidate_ids"] == ("candidate-1", "candidate-2")
    assert [row["verification_aggregate"]["candidate_id"] for row in result["results"]] == list(result["candidate_ids"])
    assert result["coverage"] == {"complete": True, "gaps": ()}
    assert set(result["source_refs"]) == {"artifact:candidate-1", "artifact:candidate-2"}
    assert all(validate_causal_observation(resolve_canonical_tool("verify_video_candidate").spec, row, context()).valid
               for row in result["results"])
    assert validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, result, context()).valid


@pytest.mark.parametrize("bad_payload", [
    ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "offline"),
    verification_payload(coverage_complete=False),
    verification_payload(answer="forged"),
    verification_payload(event_fields={"answer": "forged"}),
    verification_payload(scope="different-video"),
])
def test_partial_or_invalid_candidate_does_not_discard_valid_sibling(bad_payload):
    payloads = successful_payloads()
    payloads["candidate-2"] = bad_payload
    result = facade(payloads).verify_video_candidates(batch_request(), context())
    assert result["status"] == "succeeded"
    first, second = result["results"]
    assert first["verification_aggregate"]["event_status"] == "confirmed"
    assert second["verification_aggregate"]["candidate_id"] == "candidate-2"
    assert second["verification_aggregate"]["event_status"] == "unresolved"
    assert second["coverage"]["complete"] is False
    assert result["coverage"]["complete"] is False
    assert result["coverage"]["gaps"]
    assert validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, result, context()).valid


def test_missing_provider_candidate_has_auditable_failure():
    result = facade({"candidate-1": verification_payload()}).verify_video_candidates(batch_request(), context())
    failed = result["results"][1]
    assert failed["status"] == "failed_terminal"
    assert failed["technical_error"]["error_code"] == "observation_invalid"
    assert result["coverage"]["complete"] is False


@pytest.mark.parametrize("reason, expected", [
    ("verification_images_missing", "verification_images_missing"),
    ("confirmed", "causal_evidence_incomplete"),
])
def test_candidate_failure_preserves_only_closed_preflight_reason_codes(reason, expected):
    failure = ContractError(ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE, "source missing",
                            details={"reason_code": reason})
    result = facade({"candidate-1": failure}).verify_video_candidates(batch_request(("candidate-1",)), context())
    child = result["results"][0]
    assert child["coverage"]["gaps"] == (expected,)
    assert child["technical_error"]["reason_code"] == expected
    assert validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, result, context()).valid


@pytest.mark.parametrize("gap", ["verification_sampling_gap", "verification_context_truncated"])
def test_uninspected_preflight_gap_uses_only_snapshot_diagnostics(gap):
    payloads = successful_payloads()
    payloads["candidate-2"] = verification_payload(status="partial", event_status="unresolved",
        event_fields={}, evidence_refs=(), coverage_complete=False,
        conflicts=(gap, "verification_evidence_truncated"))
    result = facade(payloads).verify_video_candidates(batch_request(), context())
    child = result["results"][1]
    assert child["status"] == "partial"
    assert child["verification_aggregate"]["event_status"] == "unresolved"
    assert child["verification_aggregate"]["event_fields"] == {}
    assert child["source_refs"] == (f"query-snapshot:{context().snapshot.query_snapshot_id}",)
    assert "preflight:no-inspected-evidence" in child["provenance"]
    assert set(child["coverage"]["gaps"]) >= {gap, "verification_evidence_truncated"}
    assert not result["coverage"]["complete"]
    assert validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, result, context()).valid
    promoted = dict(result)
    promoted["results"] = [dict(row) for row in result["results"]]
    promoted["results"][1].update(status="succeeded", coverage={"complete": True, "gaps": ()})
    promoted["coverage"] = {"complete": True, "gaps": ()}
    assert not validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, promoted, context()).valid


@pytest.mark.parametrize("overrides", [
    {"status": "succeeded", "event_status": "confirmed", "coverage_complete": True},
    {"event_status": "confirmed"},
    {"event_fields": {"action": "claimed without inspection"}},
    {"conflicts": ("confirmed",)},
])
def test_no_inspected_sources_never_authorize_event_fields_or_confirmation(overrides):
    payload = verification_payload(status="partial", event_status="unresolved", event_fields={},
        evidence_refs=(), coverage_complete=False, conflicts=("verification_sampling_gap",))
    payload.update(overrides)
    result = facade({"candidate-1": payload}).verify_video_candidates(batch_request(("candidate-1",)), context())
    assert result["results"][0]["status"] == "failed_terminal"
    assert result["results"][0]["verification_aggregate"]["event_status"] == "unresolved"
    assert result["coverage"]["complete"] is False


@pytest.mark.parametrize("code", [ErrorCode.CANCELLED, ErrorCode.DEADLINE_EXCEEDED, ErrorCode.BUDGET_EXHAUSTED])
def test_batch_control_errors_propagate_instead_of_becoming_candidate_evidence(code):
    payloads = successful_payloads()
    payloads["candidate-2"] = ContractError(code, "stop")
    with pytest.raises(CausalQAError) as caught:
        facade(payloads).verify_video_candidates(batch_request(), context())
    assert caught.value.code is code
    with pytest.raises(CausalQAError) as caught:
        execute(payloads)
    assert caught.value.code is code


@pytest.mark.parametrize("mutation", [
    "outer_scope", "child_scope", "outer_snapshot", "child_snapshot", "duplicate_id",
    "missing_result", "forged_source", "forged_summary", "forged_child", "promoted_partial",
])
def test_batch_validation_rejects_forged_identity_and_semantics(mutation):
    trusted = context()
    result = facade(successful_payloads()).verify_video_candidates(batch_request(), trusted)
    result = dict(result)
    result["results"] = [dict(row) for row in result["results"]]
    if mutation == "outer_scope":
        result["scope"] = replace(trusted.scope, video_id="other-video")
    elif mutation == "child_scope":
        result["results"][1]["scope"] = replace(trusted.scope, source_checksum="other-source")
    elif mutation == "outer_snapshot":
        result["query_snapshot_id"] = "other-snapshot"
    elif mutation == "child_snapshot":
        result["results"][1]["query_snapshot_id"] = "other-snapshot"
    elif mutation == "duplicate_id":
        result["results"][1]["verification_aggregate"] = result["results"][0]["verification_aggregate"]
    elif mutation == "missing_result":
        result["results"].pop()
    elif mutation == "forged_source":
        result["source_refs"] += ("forged:evidence",)
    elif mutation == "forged_summary":
        result["event_status"] = "confirmed"
    elif mutation == "forged_child":
        result["results"][1]["verification_aggregate"] = {"candidate_id": "candidate-2",
            "event_status": "confirmed", "event_fields": {"answer": "forged"}}
    elif mutation == "promoted_partial":
        result["results"][1]["status"] = "partial"
    assert not validate_causal_observation(resolve_canonical_tool("verify_video_candidates").spec, result, trusted).valid


def test_batch_spec_and_runtime_composition_execute_audited_partial_siblings():
    spec = resolve_canonical_tool("verify_video_candidates").spec
    assert spec.role is CausalRole.VERIFICATION
    assert spec.allowed_phases == (CausalPhase.ANCHOR_CONFIRM,)
    payloads = successful_payloads()
    payloads["candidate-2"] = ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "offline")
    outcome = execute(payloads)
    assert outcome.status is ExecutionStatus.SUCCEEDED
    assert outcome.error_code is None
    assert outcome.observation["health_snapshot_id"]
    assert outcome.observation["results"][0]["verification_aggregate"]["event_status"] == "confirmed"
    assert outcome.observation["coverage"]["complete"] is False


def test_executor_rejects_scalar_candidate_ids_before_provider_dispatch():
    outcome = execute(successful_payloads(), invocation_payload={"request_id": "batch-1", "candidate_ids": "candidate-1"})
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.CONTRACT_INVALID


def test_batch_without_provider_is_explicitly_unavailable():
    value = VerificationFacade(verification_providers=(lambda req, ctx: verification_payload(),),
                               boundary_provider=lambda req, ctx: boundary_payload())
    with pytest.raises(ContractError) as caught:
        value.verify_video_candidates(batch_request(), context())
    assert caught.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    composition = CausalToolComposition.create(verification_facade=value)
    assert "verify_video_candidates" not in composition.configured_tool_names
    assert "verify_video_candidate" in composition.configured_tool_names
    assert not assemble(healthy_context(), composition=composition).resolve("verify_video_candidates").available


def test_batch_requires_its_own_permission():
    trusted = replace(context(), allowed_tool_names=frozenset({"verify_video_candidate"}))
    with pytest.raises(ContractError) as caught:
        facade(successful_payloads()).verify_video_candidates(batch_request(), trusted)
    assert caught.value.code is ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE


def test_executor_binds_batch_result_ids_to_original_input():
    class ForgedBatchFacade:
        def verify_video_candidate(self, request, trusted):
            return facade(successful_payloads()).verify_video_candidate(request, trusted)

        def refine_span_boundary(self, request, trusted):
            return facade(successful_payloads()).refine_span_boundary(request, trusted)

        def verify_video_candidates(self, request, trusted):
            return facade({"unrequested": verification_payload()}).verify_video_candidates(
                batch_request(("unrequested",)), trusted)

    trusted = context()
    composition = CausalToolComposition.create(verification_facade=ForgedBatchFacade())
    pool = assemble(healthy_context(), composition=composition)
    spec = resolve_canonical_tool("verify_video_candidates").spec
    request = FacadeInvocationRequest.create(
        run_id=trusted.snapshot.run_id, trace_id="trace-forged", attempt_id="attempt-forged",
        canonical_tool_name=spec.canonical_name, phase=CausalPhase.ANCHOR_CONFIRM,
        query_snapshot_id=trusted.snapshot.query_snapshot_id, scope=trusted.scope,
        input_payload={"request_id": "batch-1", "candidate_ids": ("candidate-1",)},
        input_schema_version=spec.input_schema_version, output_schema_version=spec.output_schema_version,
        provenance=("test:batch-attempt",),
    )
    outcome = CausalFacadeExecutor(pool=pool, trusted_context=trusted, clock=lambda: NOW).invoke(request)
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert outcome.error_code is ErrorCode.OBSERVATION_INVALID
