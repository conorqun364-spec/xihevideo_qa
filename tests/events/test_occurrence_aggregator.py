from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.occurrence_aggregator import (
    JoinDisposition,
    aggregate_occurrences,
    can_join,
)

from tests.events.occurrence_support import occurrence_observation


def test_continuous_action_across_two_shards_forms_one_occurrence() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation("observation-a", start_ms=10_000, end_ms=11_000),
        occurrence_observation("observation-b", start_ms=10_900, end_ms=12_000),
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert len(result.clusters) == 1
    assert result.clusters[0].member_observation_ids == (
        "observation-a",
        "observation-b",
    )
    assert result.clusters[0].start_ms == 10_000
    assert result.clusters[0].end_ms == 12_000
    assert result.unresolved_observation_ids == ()


def test_continuous_action_across_three_or_more_shards_forms_one_occurrence() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = tuple(
        occurrence_observation(
            f"observation-{index}",
            start_ms=10_000 + index * 900,
            end_ms=11_500 + index * 900,
        )
        for index in range(4)
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert len(result.clusters) == 1
    assert result.clusters[0].member_observation_ids == tuple(
        f"observation-{index}" for index in range(4)
    )
    assert result.clusters[0].start_ms == 10_000
    assert result.clusters[0].end_ms == 14_200


def test_two_temporally_separated_actions_remain_two_occurrences() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation("observation-a", start_ms=10_000, end_ms=11_000),
        occurrence_observation("observation-b", start_ms=20_000, end_ms=21_000),
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert tuple(cluster.member_observation_ids for cluster in result.clusters) == (
        ("observation-a",),
        ("observation-b",),
    )


def test_same_action_by_different_subjects_remains_separate() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation(
            "observation-a",
            subject_refs=("person-1",),
            track_refs=("track-1",),
        ),
        occurrence_observation(
            "observation-b",
            start_ms=10_500,
            end_ms=11_500,
            subject_refs=("person-2",),
            track_refs=("track-2",),
        ),
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert len(result.clusters) == 2
    assert result.clusters[0].member_observation_ids == ("observation-a",)
    assert result.clusters[1].member_observation_ids == ("observation-b",)


def test_ambiguous_cluster_assignment_is_unresolved() -> None:
    profile = load_merge_profile("short", "1.0.0")
    first = occurrence_observation(
        "observation-a",
        start_ms=10_000,
        end_ms=12_000,
        provenance=("scene:one",),
    )
    second = occurrence_observation(
        "observation-b",
        start_ms=11_000,
        end_ms=13_000,
        provenance=("scene:two",),
    )
    candidate = occurrence_observation(
        "observation-c",
        start_ms=11_500,
        end_ms=12_500,
    )

    result = aggregate_occurrences((first, second, candidate), profile, "cluster-v1")

    assert result.unresolved_observation_ids == ("observation-c",)
    assert any(
        decision.reason_codes == ("ambiguous_cluster_assignment",)
        for decision in result.cluster_decisions
    )


def test_overlap_window_duplicates_keep_all_members() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation("observation-a", start_ms=10_000, end_ms=11_000),
        occurrence_observation("observation-b", start_ms=10_100, end_ms=10_900),
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert len(result.clusters) == 1
    assert result.clusters[0].member_observation_ids == (
        "observation-a",
        "observation-b",
    )
    assert result.clusters[0].canonical_observation_id == "observation-a"


def test_aggregation_retry_is_idempotent() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation("observation-b", start_ms=10_900, end_ms=12_000),
        occurrence_observation("observation-a", start_ms=10_000, end_ms=11_000),
    )

    first = aggregate_occurrences(observations, profile, "cluster-v1")
    second = aggregate_occurrences(tuple(reversed(observations)), profile, "cluster-v1")

    assert first.aggregation_id == second.aggregation_id
    assert first.digest() == second.digest()
    assert first.clusters == second.clusters


def test_can_join_requires_all_existing_members_and_real_medoid() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = tuple(
        occurrence_observation(
            f"observation-{index}",
            start_ms=10_000 + index * 900,
            end_ms=11_000 + index * 900,
        )
        for index in range(2)
    )
    result = aggregate_occurrences(observations, profile, "cluster-v1")
    cluster = result.clusters[0]
    candidate = occurrence_observation("observation-c", start_ms=11_800, end_ms=12_800)

    decision = can_join(cluster, candidate, profile)

    assert decision.disposition is JoinDisposition.JOIN
    assert decision.medoid_observation_id in cluster.member_observation_ids
    assert decision.pairwise_decisions


def test_mixed_source_revision_is_excluded_from_fresh_aggregation() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    current = occurrence_observation("observation-current")
    stale_revision = replace(
        occurrence_observation("observation-old", start_ms=10_500, end_ms=11_500),
        original_video_revision_id="revision-old",
        timeline_version="timeline-old",
        source_checksum="sha256:" + "b" * 64,
    )

    result = aggregate_occurrences((current, stale_revision), profile, "cluster-v1")

    assert result.excluded_observation_ids == ("observation-old",)
    assert result.clusters[0].member_observation_ids == ("observation-current",)
    assert any(
        decision.reason_codes == ("cross_timeline_mapping_rejected",)
        for decision in result.cluster_decisions
        if decision.observation_id == "observation-old"
    )
