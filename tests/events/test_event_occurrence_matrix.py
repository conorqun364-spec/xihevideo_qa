from __future__ import annotations

from xihevideo_causal_qa.events.merge_profile import load_merge_profile
from xihevideo_causal_qa.events import run_occurrence_matrix_case

from tests.events.occurrence_support import occurrence_observation


def test_matrix_case_contains_replayable_cluster_and_mapping_digests() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (
        occurrence_observation(
            "observation-a",
            start_ms=10_000,
            end_ms=11_000,
            provenance=("replay:false",),
        ),
        occurrence_observation(
            "observation-b",
            start_ms=10_900,
            end_ms=12_000,
            provenance=("replay:false",),
        ),
    )

    first = run_occurrence_matrix_case("1", observations, profile)
    second = run_occurrence_matrix_case("1", tuple(reversed(observations)), profile)

    assert first.case_id == "1"
    assert first.input_observation_ids == ("observation-a", "observation-b")
    assert first.mapping_digest.startswith("sha256:")
    assert first.cluster_decision_digest.startswith("sha256:")
    assert first.cluster_member_observation_ids == (
        ("observation-a", "observation-b"),
    )
    assert first.occurrence_revision_ids
    assert first.digest() == second.digest()


def test_matrix_rejects_unknown_case_ids() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (occurrence_observation("observation-a"),)

    try:
        run_occurrence_matrix_case("19", observations, profile)
    except ValueError as exc:
        assert "case_id" in str(exc)
    else:
        raise AssertionError("unknown matrix case id must be rejected")
