from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.query.causal.contracts import BoundaryPrecision
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRequest,
    CandidateVerificationRequest,
    CausalEvidencePacket,
    CausalEvidenceRequest,
    LocalizationObservation,
    ProviderLocalizationObservation,
    TemporalEvidenceRequest,
    TemporalEvidenceResult,
    VerificationAggregate,
)
from xihevideo_causal_qa.tools.causal.evidence_facade import EvidenceFacade
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade

from tests.causal.test_localization_facade import make_context


_FACADE_TOOL_NAMES = frozenset(
    {
        "verify_video_candidate",
        "refine_span_boundary",
        "retrieve_causal_evidence",
        "search_temporal_evidence",
        "check_causal_sufficiency",
    }
)

_INVALID_COVERAGE_VALUES = (
    pytest.param("false", id="string-false"),
    pytest.param(1, id="integer-one"),
    pytest.param(None, id="none"),
    pytest.param((), id="empty-tuple"),
    pytest.param((False,), id="nonempty-tuple"),
    pytest.param([], id="empty-list"),
    pytest.param([False], id="nonempty-list"),
    pytest.param({}, id="empty-mapping"),
    pytest.param({"complete": False}, id="nonempty-mapping"),
)


def make_facade_context():
    return replace(make_context(), allowed_tool_names=_FACADE_TOOL_NAMES)


def verification_payload(**overrides):
    payload = {
        "status": "succeeded",
        "event_status": "confirmed",
        "event_fields": {"event_type": "machine_stop", "subject": "operator"},
        "conflicts": (),
        "evidence_refs": ("artifact:frame-1",),
        "coverage_complete": True,
        "provenance": ("verifier:vlm-v1",),
    }
    payload.update(overrides)
    return payload


def boundary_payload(**overrides):
    payload = {
        "status": "succeeded",
        "start_ms": 1_100,
        "end_ms": 1_900,
        "precision": "coarse",
        "evidence_refs": ("artifact:frame-1",),
        "provenance": ("refiner:track-v1",),
    }
    payload.update(overrides)
    return payload


def evidence_payload(**overrides):
    payload = {
        "status": "succeeded",
        "before": ({"event": "warning_light", "span": (500, 900)},),
        "target": ({"event": "machine_stop", "span": (1_100, 1_900)},),
        "after": ({"event": "operator_inspection", "span": (2_000, 2_800)},),
        "coverage_complete": True,
        "gaps": (),
        "evidence_refs": ("artifact:frame-1", "artifact:audio-1"),
        "provenance": ("evidence:multimodal-v1",),
    }
    payload.update(overrides)
    return payload


def causal_packet(*, coverage_complete=True):
    context = make_facade_context()
    return CausalEvidencePacket(
        target_occurrence_id="occurrence-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=ExecutionStatus.SUCCEEDED,
        before=({"event": "warning_light"},),
        target=({"event": "machine_stop"},),
        after=({"event": "operator_inspection"},),
        coverage_complete=coverage_complete,
        gaps=(),
        evidence_refs=("artifact:frame-1",),
        provenance=("evidence:test-v1",),
    )


def verification_aggregate(*, coverage_complete=True):
    context = make_facade_context()
    return VerificationAggregate(
        candidate_id="candidate-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=ExecutionStatus.SUCCEEDED,
        event_status="confirmed",
        event_fields={"event_type": "machine_stop"},
        conflicts=(),
        evidence_refs=("artifact:frame-1",),
        coverage_complete=coverage_complete,
        gaps=(),
        provenance=("verification:test-v1",),
    )


def temporal_result(*, coverage_complete=True):
    context = make_facade_context()
    return TemporalEvidenceResult(
        anchor_occurrence_id="occurrence-1",
        query_snapshot_id=context.snapshot.query_snapshot_id,
        scope=context.scope,
        status=ExecutionStatus.SUCCEEDED,
        before=({"event": "warning_light"},),
        after=({"event": "operator_inspection"},),
        coverage_complete=coverage_complete,
        gaps=(),
        evidence_refs=("artifact:frame-1",),
        provenance=("temporal:test-v1",),
    )


def provider_localization_observation(*, coverage_complete=True):
    return ProviderLocalizationObservation(
        provider_id="action-provider",
        locator_role="action",
        source_observation_id="action-1000",
        span=GlobalTimeSpan(1_000, 2_000),
        subject="operator",
        object_ref="machine",
        raw_score=0.8,
        channel="action",
        model_id="action-model",
        model_version="1",
        dimension=768,
        normalization="l2",
        metric="cosine",
        similarity_contract_id="similarity-v1",
        index_generation="generation-1",
        coverage_complete=coverage_complete,
        source_checksum="sha256:source-1",
        provenance=("provider:action",),
    )


def localization_observation(*, coverage_complete=True):
    context = make_facade_context()
    return LocalizationObservation(
        source_observation_id="action-1000",
        locator_role="action",
        scope=context.scope,
        span=GlobalTimeSpan(1_000, 2_000),
        subject="operator",
        object_ref="machine",
        raw_score=0.8,
        normalized_score=0.8,
        coverage_complete=coverage_complete,
        source_checksum="sha256:source-1",
        receipt_id="localization-receipt-1",
        provenance=("localization:test-v1",),
    )


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_causal_evidence_provider_rejects_non_boolean_coverage_complete(
    coverage_complete,
) -> None:
    facade = EvidenceFacade(
        causal_provider=lambda *_: evidence_payload(
            coverage_complete=coverage_complete,
        ),
        temporal_provider=lambda *_: evidence_payload(),
    )

    with pytest.raises(ContractError) as exc_info:
        facade.retrieve_causal_evidence(
            CausalEvidenceRequest("evidence-invalid-coverage", "occurrence-1"),
            make_facade_context(),
        )

    assert exc_info.value.code is ErrorCode.OBSERVATION_INVALID


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_causal_evidence_packet_rejects_non_boolean_coverage_complete(
    coverage_complete,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        causal_packet(coverage_complete=coverage_complete)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_sufficiency_requires_literal_true_coverage(coverage_complete) -> None:
    packet = causal_packet()
    object.__setattr__(packet, "coverage_complete", coverage_complete)
    facade = EvidenceFacade(
        causal_provider=lambda *_: evidence_payload(),
        temporal_provider=lambda *_: evidence_payload(),
    )

    decision = facade.check_causal_sufficiency(packet, make_facade_context())

    assert decision.sufficient is False
    assert "coverage_incomplete" in decision.missing_requirements


@pytest.mark.parametrize("event_status", ("confirmed", "excluded"))
@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_verification_provider_rejects_non_boolean_coverage_before_promotion(
    coverage_complete,
    event_status,
) -> None:
    facade = VerificationFacade(
        verification_providers=(
            lambda *_: verification_payload(
                event_status=event_status,
                coverage_complete=coverage_complete,
            ),
        ),
        boundary_provider=lambda *_: boundary_payload(),
    )

    with pytest.raises(ContractError) as exc_info:
        facade.verify_video_candidate(
            CandidateVerificationRequest("verify-invalid-coverage", "candidate-1"),
            make_facade_context(),
        )

    assert exc_info.value.code is ErrorCode.OBSERVATION_INVALID


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_verification_aggregate_rejects_non_boolean_coverage_complete(
    coverage_complete,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        verification_aggregate(coverage_complete=coverage_complete)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_temporal_evidence_provider_rejects_non_boolean_coverage_complete(
    coverage_complete,
) -> None:
    facade = EvidenceFacade(
        causal_provider=lambda *_: evidence_payload(),
        temporal_provider=lambda *_: {
            "status": "succeeded",
            "before": ({"event": "warning_light"},),
            "after": ({"event": "operator_inspection"},),
            "coverage_complete": coverage_complete,
            "gaps": (),
            "evidence_refs": ("artifact:frame-1",),
            "provenance": ("temporal:test-v1",),
        },
    )

    with pytest.raises(ContractError) as exc_info:
        facade.search_temporal_evidence(
            TemporalEvidenceRequest("temporal-invalid-coverage", "occurrence-1"),
            make_facade_context(),
        )

    assert exc_info.value.code is ErrorCode.OBSERVATION_INVALID


@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_temporal_evidence_result_rejects_non_boolean_coverage_complete(
    coverage_complete,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        temporal_result(coverage_complete=coverage_complete)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize(
    "factory",
    (
        pytest.param(provider_localization_observation, id="provider"),
        pytest.param(localization_observation, id="normalized"),
    ),
)
@pytest.mark.parametrize("coverage_complete", _INVALID_COVERAGE_VALUES)
def test_localization_dtos_reject_non_boolean_coverage_complete(
    factory,
    coverage_complete,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        factory(coverage_complete=coverage_complete)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize(
    "facade_call",
    (
        lambda: VerificationFacade(
            verification_providers=(lambda *_: verification_payload(start_ms=1_000),),
            boundary_provider=lambda *_: boundary_payload(),
        ).verify_video_candidate(
            CandidateVerificationRequest("verify-1", "candidate-1"),
            make_facade_context(),
        ),
        lambda: VerificationFacade(
            verification_providers=(lambda *_: verification_payload(),),
            boundary_provider=lambda *_: boundary_payload(event_type="machine_stop"),
        ).refine_span_boundary(
            BoundaryRequest("boundary-1", "candidate-1"),
            make_facade_context(),
        ),
        lambda: EvidenceFacade(
            causal_provider=lambda *_: evidence_payload(answer="because of the warning"),
            temporal_provider=lambda *_: {
                "status": "succeeded",
                "before": (),
                "after": (),
                "coverage_complete": True,
                "gaps": (),
                "evidence_refs": ("artifact:frame-1",),
                "provenance": ("temporal:v1",),
            },
        ).retrieve_causal_evidence(
            CausalEvidenceRequest("evidence-1", "occurrence-1"),
            make_facade_context(),
        ),
    ),
)
def test_facade_field_ownership_rejects_the_entire_unauthorized_payload(facade_call) -> None:
    with pytest.raises(ContractError) as exc_info:
        facade_call()

    assert exc_info.value.code is ErrorCode.OBSERVATION_INVALID


def test_verification_preserves_partial_coverage_and_conflicts() -> None:
    facade = VerificationFacade(
        verification_providers=(
            lambda *_: verification_payload(),
            lambda *_: verification_payload(
                status="partial",
                event_status="unresolved",
                event_fields={"event_type": "machine_pause"},
                conflicts=("event_type",),
                coverage_complete=False,
                evidence_refs=("artifact:audio-2",),
                provenance=("verifier:audio-v1",),
            ),
        ),
        boundary_provider=lambda *_: boundary_payload(),
    )

    result = facade.verify_video_candidate(
        CandidateVerificationRequest("verify-partial", "candidate-1"),
        make_facade_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert result.event_status == "unresolved"
    assert result.coverage_complete is False
    assert result.gaps == (
        "provider_1:status_partial",
        "provider_1:coverage_incomplete",
    )
    assert "event_type" in result.conflicts
    assert result.scope == make_facade_context().scope


def test_boundary_refinement_changes_time_only_and_can_remain_coarse() -> None:
    facade = VerificationFacade(
        verification_providers=(lambda *_: verification_payload(),),
        boundary_provider=lambda *_: boundary_payload(precision="coarse"),
    )

    result = facade.refine_span_boundary(
        BoundaryRequest("boundary-coarse", "candidate-1"),
        make_facade_context(),
    )

    assert result.status is ExecutionStatus.SUCCEEDED
    assert result.precision is BoundaryPrecision.COARSE
    assert result.span.start_ms == 1_100
    assert not hasattr(result, "event_type")


def test_incomplete_causal_packet_stays_unresolved_and_sufficiency_does_not_recall() -> None:
    provider_calls = 0

    def provider(*_args):
        nonlocal provider_calls
        provider_calls += 1
        return evidence_payload(before=(), coverage_complete=False, gaps=("before_missing",))

    facade = EvidenceFacade(
        causal_provider=provider,
        temporal_provider=lambda *_: {
            "status": "partial",
            "before": (),
            "after": (),
            "coverage_complete": False,
            "gaps": ("provider_partial",),
            "evidence_refs": ("artifact:frame-1",),
            "provenance": ("temporal:v1",),
        },
    )
    context = make_facade_context()
    packet = facade.retrieve_causal_evidence(
        CausalEvidenceRequest("evidence-incomplete", "occurrence-1"),
        context,
    )
    decision = facade.check_causal_sufficiency(packet, context)

    assert provider_calls == 1
    assert packet.status is ExecutionStatus.PARTIAL
    assert packet.before == ()
    assert decision.sufficient is False
    assert decision.reason_code == ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value


def test_temporal_evidence_binds_scope_and_keeps_provider_gap_explicit() -> None:
    facade = EvidenceFacade(
        causal_provider=lambda *_: evidence_payload(),
        temporal_provider=lambda *_: {
            "status": "partial",
            "before": ({"event": "warning_light"},),
            "after": (),
            "coverage_complete": False,
            "gaps": ("audio_provider_unavailable",),
            "evidence_refs": ("artifact:frame-1",),
            "provenance": ("temporal:v1",),
        },
    )

    result = facade.search_temporal_evidence(
        TemporalEvidenceRequest("temporal-1", "occurrence-1"),
        make_facade_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert result.scope == make_facade_context().scope
    assert result.gaps == ("audio_provider_unavailable",)
    assert result.after == ()


@pytest.mark.parametrize(
    "status",
    (
        ExecutionStatus.PARTIAL,
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
    ),
)
def test_sufficiency_rejects_complete_packets_with_non_success_status(status) -> None:
    context = make_facade_context()
    facade = EvidenceFacade(
        causal_provider=lambda *_: evidence_payload(),
        temporal_provider=lambda *_: evidence_payload(),
    )
    packet = facade.retrieve_causal_evidence(
        CausalEvidenceRequest("evidence-status", "occurrence-1"),
        context,
    )
    packet = replace(packet, status=status)

    decision = facade.check_causal_sufficiency(packet, context)

    assert decision.sufficient is False
    assert decision.reason_code == ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE.value
    assert "status_not_succeeded" in decision.missing_requirements


def test_partial_verifier_cannot_retain_confirmed_event_status() -> None:
    facade = VerificationFacade(
        verification_providers=(
            lambda *_: verification_payload(),
            lambda *_: verification_payload(status="partial"),
        ),
        boundary_provider=lambda *_: boundary_payload(),
    )

    result = facade.verify_video_candidate(
        CandidateVerificationRequest("verify-partial-confirmed", "candidate-1"),
        make_facade_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert result.event_status == "unresolved"
    assert result.coverage_complete is False
    assert result.gaps == ("provider_1:status_partial",)


def test_verifier_transport_failure_preserves_earlier_payload_as_explicit_gap() -> None:
    def unavailable(*_args):
        raise ConnectionError("verifier unavailable")

    facade = VerificationFacade(
        verification_providers=(lambda *_: verification_payload(), unavailable),
        boundary_provider=lambda *_: boundary_payload(),
    )

    result = facade.verify_video_candidate(
        CandidateVerificationRequest("verify-transport", "candidate-1"),
        make_facade_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert result.event_status == "unresolved"
    assert result.evidence_refs == ("artifact:frame-1",)
    assert result.gaps == ("provider_1:provider_unavailable",)
