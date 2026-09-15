from __future__ import annotations

from xihevideo_causal_qa.events.canonical_event import OccurrenceStaleStatus
from xihevideo_causal_qa.events.observation import Coverage, CoverageStatus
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
