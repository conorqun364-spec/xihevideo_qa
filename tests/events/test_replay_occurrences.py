from __future__ import annotations

from xihevideo_causal_qa.events.canonical_event import EventTimePrecision

from tests.events.repository_support import (
    make_cluster,
    make_repository,
    make_verification,
)


def test_replay_has_two_media_occurrences_and_one_canonical_event() -> None:
    _connection, repository = make_repository()
    original_cluster = make_cluster(
        ("observation-original",),
        start_ms=10_000,
        end_ms=11_000,
    )
    replay_cluster = make_cluster(
        ("observation-replay",),
        start_ms=18_000,
        end_ms=19_000,
        provenance=("replay:true", "replay_group:accident-1"),
    )
    repository.append_observations(
        (*original_cluster.observations, *replay_cluster.observations)
    )
    original = repository.publish_occurrence(
        original_cluster,
        make_verification(original_cluster),
    )
    replay = repository.publish_occurrence(
        replay_cluster,
        make_verification(replay_cluster),
    )
    canonical = repository.create_canonical_event(
        repository.build_canonical_event(
            normalized_event_type="vehicle_stop",
            event_time_precision=EventTimePrecision.INTERVAL,
            event_time_start=10_000,
            event_time_end=11_000,
            time_source="verified_source",
            review_status="reviewed",
        )
    )
    linked_original = repository.link_canonical_event(original.occurrence_id, canonical)
    linked_replay = repository.link_canonical_event(replay.occurrence_id, canonical)

    fresh = repository.list_fresh_occurrences(
        original.video_id,
        original.original_video_revision_id,
        original.timeline_version,
    )
    assert len(fresh) == 2
    assert {item.occurrence_id for item in fresh} == {
        linked_original.occurrence_id,
        linked_replay.occurrence_id,
    }
    assert {item.canonical_event_id for item in fresh} == {
        canonical.canonical_event_id,
    }
    assert {item.is_replay for item in fresh} == {False, True}
    assert linked_replay.start_ms > linked_original.start_ms
