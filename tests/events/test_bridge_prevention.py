from __future__ import annotations

from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events.occurrence_aggregator import aggregate_occurrences

from tests.events.occurrence_support import occurrence_observation


def test_connected_component_bridge_is_split_by_complete_link() -> None:
    profile = load_merge_profile("short", "1.0.0")
    observations = (
        occurrence_observation("observation-a", start_ms=10_000, end_ms=11_000),
        occurrence_observation("observation-b", start_ms=10_900, end_ms=11_900),
        occurrence_observation("observation-c", start_ms=11_800, end_ms=12_800),
    )

    result = aggregate_occurrences(observations, profile, "cluster-v1")

    assert tuple(cluster.member_observation_ids for cluster in result.clusters) == (
        ("observation-a", "observation-b"),
        ("observation-c",),
    )
    assert any(
        "complete_link_pair_rejected" in decision.reason_codes
        for decision in result.join_decisions
    )
