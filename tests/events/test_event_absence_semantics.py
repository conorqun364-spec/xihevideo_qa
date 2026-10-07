from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.events.canonical_event import OccurrenceStaleStatus
from xihevideo_causal_qa.events.observation import Coverage, CoverageStatus, VerificationStatus
from xihevideo_causal_qa.events.occurrence_matrix import (
    AnswerEligibility,
    derive_coverage_aware_status,
)
from xihevideo_causal_qa.events.provider_projection import ProviderStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.events.repository_support import make_cluster, make_verification
from xihevideo_causal_qa.events.canonical_event import EventOccurrence


def _complete_coverage() -> Coverage:
    return Coverage.complete((GlobalTimeSpan(0, 60_000),))


def test_event_absent_requires_complete_coverage_and_normal_verifier() -> None:
    result = derive_coverage_aware_status(
        _complete_coverage(),
        ProviderStatus.SUCCEEDED,
        (),
        verifier_completed=True,
        verifier_exclusion_confirmed=True,
        question_scope_bounded=True,
    )

    assert result.status is AnswerEligibility.EVENT_ABSENT
    assert result.event_absent_eligible is True


def test_partial_provider_failure_never_becomes_event_absent() -> None:
    coverage = Coverage(
        ranges=(GlobalTimeSpan(0, 30_000),),
        gap_ranges=(GlobalTimeSpan(30_000, 60_000),),
        status=CoverageStatus.PARTIAL,
        provenance=("provider:partial",),
    )

    result = derive_coverage_aware_status(
        coverage,
        ProviderStatus.PARTIAL,
        (),
        verifier_completed=True,
        verifier_exclusion_confirmed=True,
        question_scope_bounded=True,
    )

    assert result.status is AnswerEligibility.UNRESOLVED
    assert result.event_absent_eligible is False
    assert "coverage_incomplete" in result.reason_codes


def test_confirmed_fresh_candidate_is_answered_with_limitations_when_partial() -> None:
    cluster = make_cluster()
    occurrence = EventOccurrence.from_cluster(
        cluster,
        make_verification(cluster),
    )
    partial = Coverage(
        ranges=(GlobalTimeSpan(0, 11_000),),
        gap_ranges=(GlobalTimeSpan(11_000, 20_000),),
        status=CoverageStatus.PARTIAL,
        provenance=("provider:partial",),
    )

    result = derive_coverage_aware_status(
        partial,
        ProviderStatus.PARTIAL,
        (occurrence,),
    )

    assert occurrence.stale_status is OccurrenceStaleStatus.FRESH
    assert result.status is AnswerEligibility.ANSWERED_WITH_LIMITATIONS
    assert result.event_absent_eligible is False


@pytest.mark.parametrize("freshness", list(OccurrenceStaleStatus))
@pytest.mark.parametrize("verification", list(VerificationStatus))
def test_absence_gates_cannot_overrule_unresolved_or_obsolete_candidates(
    freshness, verification,
) -> None:
    cluster = make_cluster()
    candidate = replace(
        EventOccurrence.from_cluster(cluster, make_verification(cluster)),
        stale_status=freshness,
        verification_status=verification,
    )
    result = derive_coverage_aware_status(
        _complete_coverage(), ProviderStatus.SUCCEEDED, (candidate,),
        verifier_completed=True, verifier_exclusion_confirmed=True,
        question_scope_bounded=True,
    )
    expected = AnswerEligibility.UNRESOLVED
    if freshness is OccurrenceStaleStatus.FRESH:
        if verification is VerificationStatus.CONFIRMED:
            expected = AnswerEligibility.ANSWERED
        elif verification is VerificationStatus.EXCLUDED:
            expected = AnswerEligibility.EVENT_ABSENT
    assert result.status is expected
    assert result.event_absent_eligible == (expected is AnswerEligibility.EVENT_ABSENT)
    if expected is AnswerEligibility.UNRESOLVED:
        assert "no_fresh_confirmed_occurrence" in result.reason_codes


@pytest.mark.parametrize("freshness", [OccurrenceStaleStatus.STALE, OccurrenceStaleStatus.INVALID])
def test_fresh_result_with_obsolete_candidate_discloses_limitations(freshness) -> None:
    cluster = make_cluster()
    fresh = EventOccurrence.from_cluster(cluster, make_verification(cluster))
    obsolete = replace(fresh, occurrence_id="other-occurrence", stale_status=freshness)
    result = derive_coverage_aware_status(
        _complete_coverage(), ProviderStatus.SUCCEEDED, (fresh, obsolete),
    )
    assert result.status is AnswerEligibility.ANSWERED_WITH_LIMITATIONS
    assert result.eligible_occurrence_ids == (fresh.occurrence_id,)
    assert "candidate_stale_or_invalid" in result.reason_codes


@pytest.mark.parametrize("status", [s for s in CoverageStatus if s is not CoverageStatus.SEARCHED_COMPLETE])
@pytest.mark.parametrize("provider", list(ProviderStatus))
def test_every_incomplete_coverage_status_blocks_absence(status, provider) -> None:
    coverage = Coverage(
        ranges=(GlobalTimeSpan(0, 60_000),), gap_ranges=(), status=status,
        provenance=("acceptance:technical-failure",),
    )
    result = derive_coverage_aware_status(
        coverage, provider, (), verifier_completed=True,
        verifier_exclusion_confirmed=True, question_scope_bounded=True,
    )
    assert result.status is AnswerEligibility.UNRESOLVED
    assert not result.event_absent_eligible


@pytest.mark.parametrize("ranges", [((0, 1000),), ((10_000, 10_400), (10_600, 11_000))])
def test_publication_rejects_complete_label_without_actual_temporal_coverage(ranges) -> None:
    cluster = make_cluster()
    verification = replace(
        make_verification(cluster),
        coverage=Coverage.complete(tuple(GlobalTimeSpan(*span) for span in ranges)),
    )
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

    with pytest.raises(ContractError) as error:
        EventOccurrence.from_cluster(cluster, verification)
    assert error.value.code is ErrorCode.CANDIDATE_UNVERIFIED
    assert error.value.details["reason_code"] == "verification_temporal_coverage_incomplete"


def test_a_stale_successor_prevents_its_old_fresh_revision_from_answering() -> None:
    cluster = make_cluster()
    old = EventOccurrence.from_cluster(cluster, make_verification(cluster))
    successor = old.next_revision(stale_status=OccurrenceStaleStatus.STALE)
    for candidates in ((old, successor), (successor, old)):
        result = derive_coverage_aware_status(
            _complete_coverage(), ProviderStatus.SUCCEEDED, candidates,
            verifier_completed=True, verifier_exclusion_confirmed=True,
            question_scope_bounded=True,
        )
        assert result.status is AnswerEligibility.UNRESOLVED
        assert result.eligible_occurrence_ids == ()


def test_out_of_coverage_confirmed_candidate_is_not_an_eligible_answer() -> None:
    cluster = make_cluster()
    occurrence = EventOccurrence.from_cluster(cluster, make_verification(cluster))
    result = derive_coverage_aware_status(
        Coverage.complete((GlobalTimeSpan(0, 1000),)), ProviderStatus.SUCCEEDED,
        (occurrence,), verifier_completed=True, verifier_exclusion_confirmed=True,
        question_scope_bounded=True,
    )
    assert result.status is AnswerEligibility.UNRESOLVED
    assert result.eligible_occurrence_ids == ()
    assert "candidate_outside_coverage" in result.reason_codes


def test_publication_rejects_confirmed_label_with_an_unresolved_conflict() -> None:
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

    cluster = make_cluster()
    verification = replace(make_verification(cluster), conflict_summary="Action type remains disputed")
    with pytest.raises(ContractError) as error:
        EventOccurrence.from_cluster(cluster, verification)
    assert error.value.code is ErrorCode.CANDIDATE_UNVERIFIED
    assert error.value.details["reason_code"] == "verification_conflict_unresolved"


def test_publication_accepts_adjacent_coverage_atoms_without_a_gap() -> None:
    cluster = make_cluster()
    verification = replace(make_verification(cluster), coverage=Coverage.complete((
        GlobalTimeSpan(10_500, 11_000), GlobalTimeSpan(10_000, 10_500),
    )))
    occurrence = EventOccurrence.from_cluster(cluster, verification)
    assert occurrence.global_span == cluster.span
