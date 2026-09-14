from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.events.merge_profile import (
    ActionMergeProfile,
    PairwiseDisposition,
    hard_negative_reasons,
    load_merge_profile,
    pairwise_merge_decision,
)
from xihevideo_causal_qa.events.observation import ActionPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

from tests.events.test_observation_contracts import make_observation


def observation(
    observation_id: str,
    *,
    start_ms: int = 10_000,
    end_ms: int = 11_000,
    phase: ActionPhase = ActionPhase.ONGOING,
    subject_refs: tuple[str, ...] = ("vehicle-1",),
    object_refs: tuple[str, ...] = (),
    track_refs: tuple[str, ...] = ("track-1",),
    provenance: tuple[str, ...] = (),
):
    base = make_observation()
    return replace(
        base,
        observation_id=observation_id,
        analysis_window_id=f"window-{observation_id}",
        global_start_ms=start_ms,
        global_end_ms=end_ms,
        action_phase=phase,
        subject_refs=subject_refs,
        object_refs=object_refs,
        track_refs=track_refs,
        idempotency_key=f"key-{observation_id}",
        provenance=tuple((*base.provenance, *provenance)),
    )


def test_profile_requires_checksum_and_version() -> None:
    profile = load_merge_profile("continuous", "1.0.0")

    assert profile.profile_id == "continuous-action"
    assert profile.max_gap_ms == 1_500
    assert profile.minimum_tiou == 0.20
    assert profile.maximum_merged_duration_ms == 120_000
    assert profile.profile_checksum.startswith("sha256:")

    with pytest.raises(ContractError) as checksum_error:
        replace(profile, profile_checksum="sha256:tampered")
    assert checksum_error.value.code is ErrorCode.CONTRACT_INVALID
    assert checksum_error.value.details["field"] == "profile_checksum"

    with pytest.raises(ContractError) as version_error:
        load_merge_profile("continuous", "")
    assert version_error.value.details["reason_code"] == "merge_profile_unavailable"


def test_different_subject_and_terminal_transition_are_hard_negative() -> None:
    profile = load_merge_profile("short", "1.0.0")
    first = observation("observation-a", subject_refs=("person-1",))
    other_subject = observation("observation-b", subject_refs=("person-2",))

    assert hard_negative_reasons(first, other_subject, profile) == (
        "different_explicit_subject",
    )
    assert (
        pairwise_merge_decision(first, other_subject, profile).disposition
        is PairwiseDisposition.REJECT
    )

    terminal = observation(
        "observation-terminal",
        start_ms=20_000,
        end_ms=20_500,
        phase=ActionPhase.TERMINAL,
    )
    new_onset = observation(
        "observation-onset",
        start_ms=20_600,
        end_ms=21_000,
        phase=ActionPhase.ONSET,
    )
    assert "terminal_then_new_onset" in hard_negative_reasons(
        terminal,
        new_onset,
        profile,
    )


def test_unknown_subject_continuity_is_unresolved_when_required() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    known = observation("observation-known", subject_refs=("person-1",))
    unknown = observation(
        "observation-unknown",
        start_ms=11_100,
        end_ms=12_000,
        subject_refs=(),
        track_refs=(),
    )

    decision = pairwise_merge_decision(known, unknown, profile)

    assert decision.disposition is PairwiseDisposition.UNRESOLVED
    assert decision.reason_codes == ("subject_continuity_unresolved",)


def test_maximum_duration_prevents_bridge_merge() -> None:
    profile = load_merge_profile("short", "1.0.0")
    first = observation("observation-a", start_ms=0, end_ms=500)
    last = observation("observation-b", start_ms=9_900, end_ms=10_100)

    decision = pairwise_merge_decision(first, last, profile)

    assert decision.disposition is PairwiseDisposition.REJECT
    assert "maximum_merged_duration_exceeded" in decision.reason_codes
    assert decision.features.merged_duration_ms == 10_100


def test_replay_policy_keeps_media_occurrences_separate() -> None:
    profile = load_merge_profile("long", "1.0.0")
    original = observation(
        "observation-original",
        provenance=("canonical-event:accident-1",),
    )
    replay = observation(
        "observation-replay",
        start_ms=10_050,
        end_ms=10_950,
        provenance=("canonical-event:accident-1", "replay:true"),
    )

    decision = pairwise_merge_decision(original, replay, profile)

    assert decision.disposition is PairwiseDisposition.REJECT
    assert "replay_media_occurrence_separation" in decision.reason_codes


def test_profile_change_creates_new_revision_identity() -> None:
    first = observation("observation-a")
    second = observation("observation-b", start_ms=10_500, end_ms=11_500)
    original_profile = load_merge_profile("continuous", "1.0.0")
    changed_profile = ActionMergeProfile.build(
        profile_id=original_profile.profile_id,
        version="1.1.0",
        action_category=original_profile.action_category,
        max_gap_ms=1_600,
        minimum_tiou=original_profile.minimum_tiou,
        minimum_containment=original_profile.minimum_containment,
        maximum_merged_duration_ms=original_profile.maximum_merged_duration_ms,
        subject_continuity_required=original_profile.subject_continuity_required,
        object_continuity_policy=original_profile.object_continuity_policy,
        trajectory_continuity_threshold=(
            original_profile.trajectory_continuity_threshold
        ),
        minimum_medoid_consistency=original_profile.minimum_medoid_consistency,
        ambiguity_margin=original_profile.ambiguity_margin,
        hard_cut_policy=original_profile.hard_cut_policy,
        state_transition_policy=original_profile.state_transition_policy,
        replay_policy=original_profile.replay_policy,
        required_verifier=original_profile.required_verifier,
        boundary_refinement_profile=original_profile.boundary_refinement_profile,
        clustering_algorithm=original_profile.clustering_algorithm,
    )

    original = pairwise_merge_decision(first, second, original_profile)
    changed = pairwise_merge_decision(first, second, changed_profile)

    assert original.profile_revision_id != changed.profile_revision_id
    assert original.decision_id != changed.decision_id
    assert original.digest() != changed.digest()
