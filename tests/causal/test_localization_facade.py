from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Barrier, Lock
from time import sleep

import pytest

from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.query.causal.contracts import (
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ScopeContext
from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.asr_adapter import AsrLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.object_adapter import ObjectLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.ocr_adapter import OcrLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.sound_adapter import SoundLocalizationAdapter
from xihevideo_causal_qa.tools.causal.adapters.task_adapter import TaskLocalizationAdapter
from xihevideo_causal_qa.tools.causal.contracts import LocalizationRequest, TrustedQueryContext
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade


def make_context() -> TrustedQueryContext:
    now = datetime(2026, 9, 6, 8, 0, tzinfo=UTC)
    scope = ScopeContext(
        tenant_id="tenant-1",
        organization_id="org-1",
        video_id="video-1",
        source_checksum="sha256:source-1",
        revision_id="revision-1",
        timeline_version="pts-v1",
        provenance=("fixture:scope",),
    )
    request = QueryRequest(
        run_id="run-1",
        original_user_query_text="Why did the operator stop the machine?",
        optional_query_rewrites=("machine stop cause",),
        scope=scope,
        search_span=GlobalTimeSpan(0, 20_000),
        media_fingerprint="media-1",
        base_index_revision="base-1",
        index_generations=("generation-1",),
        created_at=now,
    )
    policy = PolicySnapshot(
        policy_version="policy-v1",
        retrieval_profile_version="retrieval-v1",
        adaptive_candidate_policy_id="adaptive-1",
        adaptive_candidate_policy_version="adaptive-v1",
        sufficiency_policy_version="sufficiency-v1",
        main_model_id="model-1",
        main_model_version="1",
        allowed_tools_digest="sha256:tools",
        deadline=now + timedelta(minutes=1),
        budget={"tool_calls": 20},
    )
    snapshot = build_query_snapshot(request, policy)
    root = create_phase0_authority_root(
        root_id="root-1",
        provenance=("fixture:root",),
    )
    observation_authority = root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observations-1",
        provenance=("fixture:localization",),
    )
    seed_authority = root.create_localization_seed_authority(
        snapshot,
        observation_authority=observation_authority,
        authority_id="localization-seeds-1",
        provenance=("fixture:seeds",),
    )
    return TrustedQueryContext(
        snapshot=snapshot,
        authority_root=root,
        localization_observation_authority=observation_authority,
        localization_seed_authority=seed_authority,
        allowed_tool_names=frozenset({"locate_video_candidates"}),
        allowed_locator_roles=frozenset({"action", "task", "object", "ocr", "asr", "sound"}),
        provider_versions={"fixture": "1"},
        created_at=now,
    )


def observation(role: str, start_ms: int, *, score: float = 0.8) -> dict[str, object]:
    return {
        "source_observation_id": f"{role}-{start_ms}",
        "start_ms": start_ms,
        "end_ms": start_ms + 1_000,
        "subject": "operator",
        "object_ref": "machine",
        "raw_score": score,
        "channel": role,
        "model_id": f"{role}-model",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "metric": "cosine",
        "similarity_contract_id": "similarity-v1",
        "index_generation": "generation-1",
        "coverage_complete": True,
        "source_checksum": "sha256:source-1",
        "provenance": (f"provider:{role}",),
    }


def test_localization_collects_providers_concurrently_and_sorts_canonically() -> None:
    barrier = Barrier(6)
    lock = Lock()
    active = 0
    max_active = 0

    def provider(role: str, start_ms: int):
        def run(_request, _context):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            barrier.wait(timeout=2)
            sleep(0.01)
            with lock:
                active -= 1
            return (observation(role, start_ms),)

        return run

    adapters = (
        SoundLocalizationAdapter("sound-provider", provider("sound", 6_000)),
        OcrLocalizationAdapter("ocr-provider", provider("ocr", 4_000)),
        TaskLocalizationAdapter("task-provider", provider("task", 2_000)),
        AsrLocalizationAdapter("asr-provider", provider("asr", 5_000)),
        ObjectLocalizationAdapter("object-provider", provider("object", 3_000)),
        ActionLocalizationAdapter("action-provider", provider("action", 1_000)),
    )

    result = LocalizationFacade(adapters).locate_video_candidates(
        LocalizationRequest(request_id="locate-1"),
        make_context(),
    )

    assert max_active > 1
    assert result.status is ExecutionStatus.SUCCEEDED
    assert tuple(item.locator_role for item in result.localization_observations) == (
        "action",
        "task",
        "object",
        "ocr",
        "asr",
        "sound",
    )
    assert len(result.retrieval_seeds) == 6
    assert all(seed.query_snapshot_id == make_context().snapshot.query_snapshot_id for seed in result.retrieval_seeds)


@pytest.mark.parametrize(
    "field,value",
    (
        ("subject", ""),
        ("source_checksum", ""),
        ("coverage_complete", None),
    ),
)
def test_localization_rejects_missing_subject_coverage_or_source_checksum(field, value) -> None:
    payload = observation("action", 1_000)
    payload[field] = value
    facade = LocalizationFacade(
        (ActionLocalizationAdapter("action-provider", lambda *_: (payload,)),)
    )

    result = facade.locate_video_candidates(
        LocalizationRequest(request_id="locate-invalid"),
        make_context(),
    )

    assert result.status is ExecutionStatus.PROVIDER_UNAVAILABLE
    assert result.localization_observations == ()
    assert result.retrieval_seeds == ()
    assert result.gaps[0].reason_code == "contract_invalid"


def test_partial_provider_failure_keeps_valid_localization_seed() -> None:
    valid = ActionLocalizationAdapter(
        "action-provider",
        lambda *_: (observation("action", 1_000),),
    )

    def unavailable(*_args):
        raise TimeoutError("provider timed out")

    failed = AsrLocalizationAdapter("asr-provider", unavailable)

    result = LocalizationFacade((failed, valid)).locate_video_candidates(
        LocalizationRequest(
            request_id="locate-partial",
            locator_roles=("action", "asr"),
        ),
        make_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert len(result.localization_observations) == 1
    assert len(result.retrieval_seeds) == 1
    assert result.gaps[0].provider_id == "asr-provider"
    assert result.gaps[0].reason_code == "timeout"


def test_localization_output_never_promotes_confirmation_or_answer_fields() -> None:
    payload = observation("action", 1_000)
    payload["confirmed"] = True
    facade = LocalizationFacade(
        (ActionLocalizationAdapter("action-provider", lambda *_: (payload,)),)
    )

    result = facade.locate_video_candidates(
        LocalizationRequest(request_id="locate-forbidden"),
        make_context(),
    )

    assert result.status is ExecutionStatus.PROVIDER_UNAVAILABLE
    observation_payload = result.to_observation()
    assert "confirmed" not in observation_payload
    assert "answer" not in observation_payload


def test_requested_role_without_adapter_is_an_explicit_coverage_gap() -> None:
    facade = LocalizationFacade(
        (
            ActionLocalizationAdapter(
                "action-provider",
                lambda *_: (observation("action", 1_000),),
            ),
        )
    )

    result = facade.locate_video_candidates(
        LocalizationRequest(
            request_id="locate-missing-role",
            locator_roles=("action", "asr"),
        ),
        make_context(),
    )

    assert result.status is ExecutionStatus.PARTIAL
    assert tuple((gap.locator_role, gap.reason_code) for gap in result.gaps) == (
        ("asr", "provider_not_configured"),
    )
    assert result.to_observation()["coverage"]["complete"] is False


@pytest.mark.parametrize(
    ("payload", "reason_code"),
    (
        (
            observation("action", 1_000) | {"coverage_complete": False},
            "coverage_incomplete",
        ),
        (observation("action", 1_000, score=-1.0), "no_valid_seed"),
    ),
)
def test_requested_role_without_valid_seed_is_an_explicit_gap(payload, reason_code) -> None:
    facade = LocalizationFacade(
        (ActionLocalizationAdapter("action-provider", lambda *_: (payload,)),)
    )

    result = facade.locate_video_candidates(
        LocalizationRequest(
            request_id="locate-invalid-seed",
            locator_roles=("action",),
        ),
        make_context(),
    )

    assert result.status is ExecutionStatus.PROVIDER_UNAVAILABLE
    assert result.retrieval_seeds == ()
    assert result.gaps[0].locator_role == "action"
    assert result.gaps[0].reason_code == reason_code


def test_trusted_context_canonicalizes_alias_allowlist_and_provider_versions() -> None:
    context = replace(
        make_context(),
        allowed_tool_names=frozenset({"locate_with_small_model"}),
        provider_versions={"locate_with_small_model": "localizer-v1"},
    )
    facade = LocalizationFacade(
        (
            ActionLocalizationAdapter(
                "action-provider",
                lambda *_: (observation("action", 1_000),),
            ),
        )
    )

    result = facade.locate_video_candidates(
        LocalizationRequest(
            request_id="locate-alias",
            locator_roles=("action",),
        ),
        context,
    )

    assert context.allowed_tool_names == frozenset({"locate_video_candidates"})
    assert dict(context.provider_versions) == {
        "locate_video_candidates": "localizer-v1"
    }
    assert result.status is ExecutionStatus.SUCCEEDED


def test_trusted_context_rejects_conflicting_alias_provider_versions() -> None:
    with pytest.raises(ContractError) as exc_info:
        replace(
            make_context(),
            provider_versions={
                "locate_video_candidates": "localizer-v1",
                "locate_with_small_model": "localizer-v2",
            },
        )

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
