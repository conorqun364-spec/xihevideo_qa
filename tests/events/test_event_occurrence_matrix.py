from __future__ import annotations

import pytest

from dataclasses import replace

from tests.events.matrix_support import FIXTURE, FIXTURE_PATH, execute_case, observations_for, profile_for, stable_artifact
from xihevideo_causal_qa.events import Coverage, CoverageStatus, aggregate_occurrences
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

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
    assert first.occurrence_revision_ids == ()
    assert first.digest() == second.digest()


def test_fixture_covers_exactly_the_eighteen_plan_rows() -> None:
    assert FIXTURE["schema_version"] == "1.0.0"
    assert [case["id"] for case in FIXTURE["cases"]] == [str(i) for i in range(1, 19)]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"] + "-" + c["name"])
def test_matrix_cases_1_to_18_match_expected_occurrence_members_and_spans(case) -> None:
    result = execute_case(case)
    assert result.matrix.cluster_member_observation_ids == tuple(tuple(c["members"]) for c in case["expected_clusters"])
    assert result.matrix.cluster_spans == tuple(tuple(c["global_range"]) for c in case["expected_clusters"])
    assert result.matrix.excluded_observation_ids == tuple(case["expected_excluded"])
    assert result.matrix.coverage_ranges == tuple(tuple(r) for r in case["coverage"]["ranges"])
    assert result.matrix.coverage_gaps == tuple(tuple(r) for r in case["coverage"]["gaps"])
    actual = [
        {
            "members": list(o.member_observation_ids), "global_range": [o.start_ms, o.end_ms],
            "verification_status": o.verification_status.value,
            "boundary_precision": o.boundary_precision.value, "subject_refs": list(o.subject_refs),
            "is_replay": o.is_replay, "revision": o.occurrence_revision,
            "canonical_linked": o.canonical_event_id is not None, "event_time": o.event_time_start,
        }
        for o in result.occurrences
    ]
    assert actual == case["expected_occurrences"]
    assert result.matrix.occurrence_revision_ids == tuple(o.occurrence_revision_id for o in result.occurrences)
    assert result.matrix.verification_statuses == tuple(o.verification_status.value for o in result.occurrences)
    assert result.matrix.boundary_precisions == tuple(o.boundary_precision.value for o in result.occurrences)
    assert result.answer == case["expected_answer"]
    assert result.answer["status"] != "event_absent"
    duplicates = [] if result.dedupe is None else [list(g.member_observation_ids) for g in result.dedupe.duplicate_groups]
    assert duplicates == case["duplicate_groups"]
    reasons = {reason for d in result.aggregation.cluster_decisions for reason in d.reason_codes}
    reasons.update(reason for join in result.aggregation.join_decisions for pair in join.pairwise_decisions for reason in pair.reason_codes)
    assert set(case["required_rejection_reasons"]) <= reasons
    assert len(result.verification_failures) == sum(v["status"] != "confirmed" for v in case["verifications"])
    assert all(failure["code"] == "candidate_unverified" for failure in result.verification_failures)
    for join in result.aggregation.join_decisions:
        assert join.profile_revision_id == result.profile.profile_revision_id
        assert join.medoid_observation_id
        assert join.pairwise_decisions
        if join.disposition.value == "join":
            assert all(p.disposition.value == "merge" for p in join.pairwise_decisions)
    replay = execute_case(case, reverse=True)
    assert replay.matrix.digest() == result.matrix.digest()
    assert replay.answer == result.answer
    assert stable_artifact(replay.artifacts) == stable_artifact(result.artifacts)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"])
def test_release_artifacts_replay_exactly(case) -> None:
    import json

    saved = json.loads((FIXTURE_PATH.parent / "occurrence_matrix_v1" / f"case_{case['id']:0>2}.json").read_text(encoding="utf-8"))
    assert saved["fixture_version"] == FIXTURE["fixture_version"]
    assert stable_artifact(execute_case(case).artifacts) == saved["artifacts"]


def test_matrix_rejects_unknown_case_ids() -> None:
    profile = load_merge_profile("continuous", "1.0.0")
    observations = (occurrence_observation("observation-a"),)

    try:
        run_occurrence_matrix_case("19", observations, profile)
    except ValueError as exc:
        assert "case_id" in str(exc)
    else:
        raise AssertionError("unknown matrix case id must be rejected")


def test_long_action_cannot_bridge_an_unsearched_middle_shard() -> None:
    case = FIXTURE["cases"][6]
    observations = tuple(o for o in observations_for(case) if o.observation_id != "c7-E")
    coverage = Coverage(
        ranges=(GlobalTimeSpan(0, 5_400_000),),
        gap_ranges=(GlobalTimeSpan(2_400_000, 3_000_000),),
        status=CoverageStatus.PARTIAL, provenance=("acceptance:missing-middle-shard",),
    )
    result = aggregate_occurrences(observations, profile_for(case), "occurrence-matrix-v1", coverage=coverage)
    assert len(result.clusters) > 1
    assert all(not (c.start_ms < 2_400_000 and c.end_ms > 3_000_000) for c in result.clusters)
    assert any("coverage_incomplete_between_members" in d.reason_codes for d in result.join_decisions)
    assert result.excluded_observation_ids == ()


def test_long_action_still_enforces_the_frozen_profile_duration_cap() -> None:
    from xihevideo_causal_qa.events import ActionMergeProfile

    case = FIXTURE["cases"][6]
    profile = ActionMergeProfile.build(**{
        **profile_for(case).checksum_payload(),
        "profile_id": "acceptance-duration-limit", "maximum_merged_duration_ms": 3_600_000,
    })
    result = aggregate_occurrences(observations_for(case), profile, "occurrence-matrix-v1")
    assert len(result.clusters) > 1
    assert all(c.end_ms - c.start_ms <= 3_600_000 for c in result.clusters)


def test_rejected_pairs_remain_reachable_from_the_cluster_decision() -> None:
    case = FIXTURE["cases"][3]
    result = aggregate_occurrences(observations_for(case), profile_for(case), "occurrence-matrix-v1")
    rejected = result.join_decisions[0]
    decision = next(d for d in result.cluster_decisions if d.observation_id == rejected.observation_id)
    assert rejected.decision_id in decision.join_decision_ids
    assert rejected.cluster_id in decision.candidate_cluster_ids


@pytest.mark.parametrize("case_id", ["10", "16"])
def test_pts_mapping_is_validated_and_requested_start_formula_is_rejected(case_id) -> None:
    from xihevideo_causal_qa.media.timeline import AnalysisWindowMapping, LocalTimeSpan, TimelineContext
    from xihevideo_causal_qa.services.revision_contracts import OriginalVideoRevision, TimeBasis
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

    case = next(c for c in FIXTURE["cases"] if c["id"] == case_id)
    observation = observations_for(case)[0]
    mapping = AnalysisWindowMapping(
        physical_segment_id=observation.physical_segment_id,
        context=TimelineContext("revision-1", observation.source_checksum, "timeline-v1"),
        local_range=LocalTimeSpan(0, 30_480, TimeBasis.ANALYSIS_WINDOW_LOCAL),
        global_range=GlobalTimeSpan(179_520, 210_000),
        timestamp_mapping_version="mapping-v1", policy_config_hash="sha256:acceptance",
    )
    revision = OriginalVideoRevision(
        revision_id="revision-1", video_id="video-1", source_checksum=observation.source_checksum,
        media_fingerprint="sha256:acceptance", timeline_version="timeline-v1", provenance=("fixture:v1",),
    )
    observation.validate_fresh(revision, mapping)
    assert (observation.local_start_ms, observation.local_end_ms) == (4000, 7000)
    wrong = replace(observation, global_start_ms=184_000, global_end_ms=187_000)
    with pytest.raises(ContractError) as error:
        wrong.validate_fresh(revision, mapping)
    assert error.value.code is ErrorCode.MAPPING_INVALID
