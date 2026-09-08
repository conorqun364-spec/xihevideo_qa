from dataclasses import replace

import pytest

from xihevideo_causal_qa.query.causal.contracts import BoundaryPrecision
from xihevideo_causal_qa.query.causal.observation_validator import (
    coerce_causal_observation,
    validate_causal_observation,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRequest, CandidateVerificationRequest, EmbeddingSearchRequest, LocalizationRequest,
)
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade
from xihevideo_causal_qa.tools.causal.tool_specs import resolve_canonical_tool

from tests.causal.test_localization_facade import (
    ActionLocalizationAdapter, AsrLocalizationAdapter, make_context, observation,
)
from tests.causal.test_observation_validation import (
    StatefulObservation, auditable_failure_observation, executor_with, make_invocation,
    valid_localization_observation,
)
from tests.causal.test_verification_evidence_facades import (
    boundary_payload, make_facade_context, verification_payload, verification_aggregate,
    evidence_payload, EvidenceFacade, CausalEvidenceRequest,
)
from tests.retrieval.test_embedding_tool_contract import make_facade, RecordingPort


@pytest.mark.parametrize("change", ({"answer": "forbidden"}, {"confirmed": True},
                                  {"query_snapshot_id": "wrong"}, {"status": "pending"}))
def test_executor_validates_the_single_converted_value(change):
    valid = valid_localization_observation()
    result = StatefulObservation({**valid, **change}, valid, make_context())
    outcome = executor_with(lambda *_: result).invoke(make_invocation())
    assert result.calls == 1
    assert outcome.error_code is ErrorCode.OBSERVATION_INVALID
    assert outcome.status is ExecutionStatus.FAILED_TERMINAL
    assert "answer" not in outcome.observation


def test_coercion_freezes_nested_provider_payload():
    payload = valid_localization_observation()
    frozen = coerce_causal_observation(payload)
    payload["coverage"]["complete"] = False
    assert frozen["coverage"]["complete"] is True
    with pytest.raises(TypeError):
        frozen["coverage"]["complete"] = False


@pytest.mark.parametrize("part,field,value", (
    ("decision", "original_query_digest", "wrong"),
    ("decision", "base_index_revision", "wrong"),
    ("decision", "index_generations", ("wrong",)),
    ("decision", "span", GlobalTimeSpan(0, 1)),
    ("decision", "adaptive_candidate_policy_id", "wrong"),
    ("candidate", "base_index_revision", "wrong"),
    ("candidate", "index_generations", ("wrong",)),
    ("candidate", "coverage_complete", "false"),
    ("candidate", "coverage_complete", 1),
    ("candidate", "span", GlobalTimeSpan(0, 999999)),
    ("candidate", "adaptive_candidate_policy_id", "wrong"),
))
def test_retrieval_validation_checks_full_identity(part, field, value):
    facade, context, _ = make_facade(RecordingPort())
    result = facade.search_video_embeddings(EmbeddingSearchRequest("q"), context)
    if part == "decision":
        result = replace(result, decision=replace(result.decision, **{field: value}))
    else:
        candidate = replace(result.candidates[0], **{field: value})
        result = replace(result, candidates=(candidate,))
    assert not validate_causal_observation(
        resolve_canonical_tool("search_video_embeddings").spec, result, context
    ).valid


def test_retrieval_audit_retains_decision_and_candidate_identity():
    facade, context, _ = make_facade(RecordingPort())
    result = facade.search_video_embeddings(EmbeddingSearchRequest("q"), context)
    audit = coerce_causal_observation(result)
    assert audit["original_query_digest"] == context.snapshot.original_user_query_digest
    assert audit["base_index_revision"] == context.snapshot.base_index_revision
    assert audit["index_generations"] == context.snapshot.index_generations
    assert audit["candidates"][0]["scope"] == result.candidates[0].scope


def test_provider_exception_cannot_smuggle_semantics_into_failure():
    def handler(*_):
        raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "failed", details={
            "answer": "forbidden", "event_absent": True,
            "reasons": ("confirmed",), "reason_code": "event_absent",
            "nested": {"answer": "secret"},
        })
    outcome = executor_with(handler).invoke(make_invocation())
    text = repr(outcome.observation)
    assert all(token not in text for token in ("event_absent", "confirmed", "answer", "secret"))
    assert validate_causal_observation(resolve_canonical_tool("locate_video_candidates").spec,
                                       outcome.observation, make_context()).valid


@pytest.mark.parametrize("code", tuple(ErrorCode))
def test_structured_provider_error_always_has_auditable_failed_outcome(code):
    def handler(*_):
        raise ContractError(code, "provider diagnostic")
    outcome = executor_with(handler).invoke(make_invocation())
    assert outcome.status is not ExecutionStatus.SUCCEEDED
    assert outcome.error_code is code
    assert outcome.observation["coverage"]["complete"] is False


@pytest.mark.parametrize("event_status", ("event_absent", "searched_complete", "invented"))
def test_verification_rejects_out_of_enum_event_status(event_status):
    with pytest.raises(ContractError):
        replace(verification_aggregate(), event_status=event_status)
    facade = VerificationFacade(
        verification_providers=(lambda *_: verification_payload(event_status=event_status),),
        boundary_provider=lambda *_: boundary_payload(),
    )
    with pytest.raises(ContractError):
        facade.verify_video_candidate(CandidateVerificationRequest("v", "c"), make_facade_context())


@pytest.mark.parametrize("precision", (BoundaryPrecision.REFINED, BoundaryPrecision.EXACT))
@pytest.mark.parametrize("status", ("partial", "failed_retryable", "failed_terminal"))
def test_non_success_boundary_cannot_claim_precision(status, precision):
    facade = VerificationFacade(
        verification_providers=(lambda *_: verification_payload(),),
        boundary_provider=lambda *_: boundary_payload(status=status, precision=precision.value),
    )
    with pytest.raises(ContractError):
        facade.refine_span_boundary(BoundaryRequest("b", "c"), make_facade_context())


def test_localization_namespaces_provider_local_ids_and_pairs_seeds():
    def provider(role):
        return lambda *_: ({**observation(role, 1000), "source_observation_id": "local-1"},)
    facade = LocalizationFacade((
        ActionLocalizationAdapter("one", provider("action")),
        AsrLocalizationAdapter("two", provider("asr")),
    ))
    result = facade.locate_video_candidates(LocalizationRequest("l", ("action", "asr")), make_context())
    assert result.status is ExecutionStatus.SUCCEEDED
    assert len({seed.retrieval_seed_id for seed in result.retrieval_seeds}) == 2
    assert len({item.source_observation_id for item in result.localization_observations}) == 2
    assert all(item.source_observation_id == seed.source_observation_id
               for item, seed in zip(result.localization_observations, result.retrieval_seeds))


def test_provider_cannot_reuse_one_source_id_for_different_observations():
    rows = tuple({**observation("action", start), "source_observation_id": "reused"}
                 for start in (1000, 5000))
    facade = LocalizationFacade((ActionLocalizationAdapter("one", lambda *_: rows),))
    with pytest.raises(ContractError):
        facade.locate_video_candidates(LocalizationRequest("l", ("action",)), make_context())


@pytest.mark.parametrize("status", tuple(ExecutionStatus))
def test_handler_status_vocabulary_is_explicit(status):
    allowed = {ExecutionStatus.SUCCEEDED, ExecutionStatus.PARTIAL, ExecutionStatus.NOT_INDEXED,
               ExecutionStatus.PROVIDER_UNAVAILABLE, ExecutionStatus.FAILED_RETRYABLE,
               ExecutionStatus.FAILED_TERMINAL}
    payload = auditable_failure_observation(make_context(), status=status.value)
    if status is ExecutionStatus.SUCCEEDED:
        payload = valid_localization_observation()
    elif status is ExecutionStatus.FAILED_TERMINAL:
        payload["technical_error"].update(error_code="observation_invalid", retryable=False)
    elif status is ExecutionStatus.NOT_INDEXED:
        payload["technical_error"]["error_code"] = "index_not_ready"
    validation = validate_causal_observation(resolve_canonical_tool("locate_video_candidates").spec,
                                             payload, make_context())
    assert validation.valid is (status in allowed)


@pytest.mark.parametrize("field,value", (("retryable", False), ("error_code", "cancelled")))
def test_technical_diagnostics_must_match_status(field, value):
    payload = auditable_failure_observation(make_context())
    payload["technical_error"][field] = value
    assert not validate_causal_observation(resolve_canonical_tool("locate_video_candidates").spec,
                                          payload, make_context()).valid


def test_executor_does_not_promote_partial_observation_to_success():
    payload = auditable_failure_observation(make_context(), status="partial")
    payload.pop("technical_error")
    outcome = executor_with(lambda *_: payload).invoke(make_invocation())
    assert outcome.status is ExecutionStatus.PARTIAL
    assert outcome.error_code is not None


def test_failed_retrieval_branch_cannot_report_complete_coverage():
    facade, context, _ = make_facade(RecordingPort())
    result = facade.search_video_embeddings(EmbeddingSearchRequest("q"), context)
    result = replace(result, query_branch_status="failed", gap_reasons=())
    audit = coerce_causal_observation(result)
    assert audit["status"] != "succeeded"
    assert audit["coverage"]["complete"] is False
    assert audit["coverage"]["gaps"]


@pytest.mark.parametrize("status", tuple(status for status in ExecutionStatus if status.value not in {
    "succeeded", "partial", "not_indexed", "provider_unavailable", "failed_retryable", "failed_terminal",
}))
def test_provider_cannot_submit_runtime_lifecycle_status(status):
    facade = EvidenceFacade(causal_provider=lambda *_: evidence_payload(status=status.value),
                            temporal_provider=lambda *_: evidence_payload())
    with pytest.raises(ContractError):
        facade.retrieve_causal_evidence(CausalEvidenceRequest("e", "o"), make_facade_context())


@pytest.mark.parametrize("tool,section", (("verify_video_candidate", "verification_aggregate"),
                                         ("refine_span_boundary", "boundary_refinement")))
def test_raw_mapping_cannot_bypass_verification_or_boundary_status(tool, section):
    payload = valid_localization_observation()
    payload[section] = {"candidate_id": "c", "event_status": "event_absent", "precision": "exact",
                        "start_ms": 100, "end_ms": 200}
    if tool == "verify_video_candidate":
        payload[section].pop("start_ms")
        payload[section].pop("end_ms")
    else:
        payload[section].pop("event_status")
        payload.update(status="partial", coverage={"complete": False, "gaps": ("boundary_gap",)})
    assert not validate_causal_observation(resolve_canonical_tool(tool).spec, payload, make_context()).valid
