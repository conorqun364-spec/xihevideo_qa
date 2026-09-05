from __future__ import annotations

from datetime import datetime, timezone

from xihevideo_causal_qa.query.causal.contracts import (
    CausalRole,
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
    validate_tool_observation,
)

from tests.media.test_revision_scope_contract import make_scope


def test_query_snapshot_preserves_original_query_and_keeps_rewrites_auxiliary() -> None:
    request = QueryRequest(
        run_id="run-1",
        original_user_query_text="Why did the vehicle stop?",
        optional_query_rewrites=("vehicle braking reason",),
        scope=make_scope(),
        media_fingerprint="sha256:media-a",
        base_index_revision="base-7",
        index_generations=("generation-7",),
        created_at=datetime(2026, 9, 5, 11, 0, tzinfo=timezone.utc),
    )
    policy = PolicySnapshot(
        policy_version="policy-v1",
        retrieval_profile_version="retrieval-v1",
        adaptive_candidate_policy_id="adaptive-v1",
        adaptive_candidate_policy_version="1",
        sufficiency_policy_version="sufficiency-v1",
        main_model_id="model-main",
        main_model_version="1",
        allowed_tools_digest="sha256:tools",
        deadline=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc),
        budget={"tool_calls": 12},
    )

    snapshot = build_query_snapshot(request, policy)

    assert snapshot.original_user_query_text == "Why did the vehicle stop?"
    assert snapshot.optional_query_rewrites == ("vehicle braking reason",)
    assert snapshot.original_user_query_digest != snapshot.rewrite_digests[0]
    assert snapshot.base_index_revision == "base-7"


def test_success_status_cannot_advance_without_role_specific_fields() -> None:
    validation = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {"status": "succeeded", "coverage": {"complete": True}},
    )

    assert not validation.valid
    assert set(validation.missing_fields) == {
        "localization_observations",
        "provenance",
        "retrieval_seeds",
        "source_refs",
    }


def test_localization_observation_cannot_claim_confirmation_or_answer() -> None:
    validation = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {
            "status": "succeeded",
            "localization_observations": [],
            "retrieval_seeds": [],
            "coverage": {"complete": True},
            "provenance": ["locator:action"],
            "source_refs": ["frame:1"],
            "confirmed": True,
            "answer": "It stopped.",
        },
    )

    assert not validation.valid
    assert set(validation.forbidden_fields) == {"answer", "confirmed"}
