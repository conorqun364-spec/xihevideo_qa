from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.events.evidence_families import (
    DedupeProfile,
    EvidenceRef,
    derive_root_evidence_family,
    fold_duplicate_observations,
)
from xihevideo_causal_qa.storage.occurrence_repository import (
    InMemoryOccurrenceRepository,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

from tests.events.test_observation_contracts import make_observation


def root_family() -> str:
    return derive_root_evidence_family(
        (
            EvidenceRef(
                evidence_id="evidence-source-1",
                root_family_seed="source-frame-184000",
                source_digest="sha256:source-frame",
                source_checksum="sha256:" + "a" * 64,
                original_video_revision_id="revision-1",
                timeline_version="timeline-v1",
            ),
        )
    )


def observation(
    observation_id: str,
    *,
    start_ms: int = 10_100,
    end_ms: int = 10_300,
    subject_refs: tuple[str, ...] = ("vehicle-1",),
    revision_id: str = "revision-1",
    checksum: str = "sha256:" + "a" * 64,
    timeline_version: str = "timeline-v1",
    root: str | None = None,
):
    base = make_observation()
    return replace(
        base,
        observation_id=observation_id,
        original_video_revision_id=revision_id,
        source_checksum=checksum,
        timeline_version=timeline_version,
        analysis_window_id=f"window-{observation_id}",
        local_start_ms=start_ms - 10_000,
        local_end_ms=end_ms - 10_000,
        global_start_ms=start_ms,
        global_end_ms=end_ms,
        subject_refs=subject_refs,
        root_evidence_family_ids=(root or root_family(),),
        idempotency_key=f"key-{observation_id}",
    )


def test_same_root_family_from_overlapping_windows_folds_members_only() -> None:
    family = root_family()
    first = observation("observation-a", root=family, start_ms=10_100, end_ms=10_420)
    second = observation("observation-b", root=family, start_ms=10_120, end_ms=10_400)

    result = fold_duplicate_observations(
        (second, first),
        DedupeProfile.default(),
    )

    assert result.canonical_observation_ids == ("observation-a",)
    assert result.preserved_observation_ids == ("observation-a", "observation-b")
    assert len(result.duplicate_groups) == 1
    assert result.duplicate_groups[0].member_observation_ids == (
        "observation-a",
        "observation-b",
    )
    assert result.duplicate_groups[0].fold_reason == "same_root_overlapping_window"


def test_different_subjects_are_not_folded() -> None:
    family = root_family()
    result = fold_duplicate_observations(
        (
            observation("observation-a", root=family, subject_refs=("person-1",)),
            observation("observation-b", root=family, subject_refs=("person-2",)),
        ),
        DedupeProfile.default(),
    )

    assert result.canonical_observation_ids == ("observation-a", "observation-b")
    assert result.duplicate_groups == ()
    assert result.unresolved_observation_ids == ()


def test_different_revision_or_checksum_is_not_folded() -> None:
    family = root_family()
    result = fold_duplicate_observations(
        (
            observation("observation-a", root=family),
            observation(
                "observation-b",
                root=family,
                revision_id="revision-2",
                checksum="sha256:" + "c" * 64,
                timeline_version="timeline-v2",
            ),
        ),
        DedupeProfile.default(),
    )

    assert result.canonical_observation_ids == ("observation-a", "observation-b")
    assert result.duplicate_groups == ()


def test_ambiguous_identity_is_unresolved() -> None:
    family = root_family()
    result = fold_duplicate_observations(
        (
            observation("observation-a", root=family, subject_refs=("person-1",)),
            observation("observation-b", root=family, subject_refs=()),
        ),
        DedupeProfile.default(),
    )

    assert result.canonical_observation_ids == ("observation-a", "observation-b")
    assert result.unresolved_observation_ids == ("observation-b",)
    assert result.decisions[-1].reason_code == "dedupe_identity_unresolved"


def test_raw_observations_remain_queryable_after_fold() -> None:
    family = root_family()
    observations = (
        observation("observation-a", root=family),
        observation("observation-b", root=family, start_ms=10_110, end_ms=10_290),
    )
    result = fold_duplicate_observations(observations, DedupeProfile.default())
    repository = InMemoryOccurrenceRepository()
    repository.append_observations(observations)

    repository.persist_duplicate_members(result)

    assert repository.observation_count == 2
    assert repository.get_observation("observation-a") == observations[0]
    assert repository.get_observation("observation-b") == observations[1]
    assert repository.list_duplicate_members("observation-a") == (
        "observation-a",
        "observation-b",
    )


def test_dedupe_replay_is_idempotent() -> None:
    family = root_family()
    observations = (
        observation("observation-a", root=family),
        observation("observation-b", root=family, start_ms=10_110, end_ms=10_290),
    )
    profile = DedupeProfile.default()
    first = fold_duplicate_observations(observations, profile)
    second = fold_duplicate_observations(tuple(reversed(observations)), profile)
    repository = InMemoryOccurrenceRepository()
    repository.append_observations(observations)

    repository.persist_duplicate_members(first)
    repository.persist_duplicate_members(second)

    assert first.dedupe_result_id == second.dedupe_result_id
    assert first.digest() == second.digest()
    assert repository.duplicate_relation_count == 2


def test_inmemory_observation_idempotency_key_is_unique() -> None:
    first = observation("observation-a")
    repository = InMemoryOccurrenceRepository()
    repository.append_observations((first,))
    repository.append_observations((first,))

    assert repository.observation_count == 1

    conflicting = replace(
        first,
        observation_id="observation-b",
        idempotency_key=first.idempotency_key,
    )
    with pytest.raises(ContractError) as exc_info:
        repository.append_observations((conflicting,))

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT
