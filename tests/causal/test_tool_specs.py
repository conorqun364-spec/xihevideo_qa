from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.base import ResourceClass, RetryPolicy
from xihevideo_causal_qa.tools.causal.tool_specs import (
    CAUSAL_TOOL_SPECS,
    build_tool_index,
    resolve_canonical_tool,
)


EXPECTED_NAMES = (
    "locate_video_candidates",
    "search_video_embeddings",
    "expand_similar_occurrences",
    "verify_video_candidate",
    "verify_video_candidates",
    "refine_span_boundary",
    "retrieve_causal_evidence",
    "search_temporal_evidence",
    "check_causal_sufficiency",
)


def test_canonical_tool_specs_freeze_complete_execution_contracts() -> None:
    assert tuple(spec.canonical_name for spec in CAUSAL_TOOL_SPECS) == EXPECTED_NAMES

    for spec in CAUSAL_TOOL_SPECS:
        assert isinstance(spec.role, CausalRole)
        assert spec.allowed_phases
        assert all(isinstance(phase, CausalPhase) for phase in spec.allowed_phases)
        assert spec.input_schema_version
        assert spec.output_schema_version
        assert spec.timeout_ms > 0
        assert isinstance(spec.resource_class, ResourceClass)
        assert spec.idempotency_key_fields
        assert isinstance(spec.retry_policy, RetryPolicy)
        assert spec.evidence_kind
        assert spec.revision_policy == "exact_query_snapshot"
        assert spec.projection_version


def test_user_trajectory_alias_resolves_to_the_exact_canonical_spec() -> None:
    canonical = resolve_canonical_tool("locate_video_candidates")
    alias = resolve_canonical_tool("locate_with_small_model")

    assert alias.requested_name == "locate_with_small_model"
    assert alias.canonical_name == canonical.canonical_name
    assert alias.spec is canonical.spec
    assert alias.spec.allowed_phases == canonical.spec.allowed_phases
    assert alias.spec.role is canonical.spec.role


def test_unknown_alias_fails_closed() -> None:
    with pytest.raises(ContractError) as exc_info:
        resolve_canonical_tool("get_evidence")

    assert exc_info.value.code is ErrorCode.UNKNOWN_TOOL_ALIAS


def test_duplicate_alias_cannot_expand_acl_or_phase_access() -> None:
    localization = CAUSAL_TOOL_SPECS[0]
    widened = replace(
        localization,
        canonical_name="unsafe_localizer",
        aliases=("locate_with_small_model",),
        allowed_phases=(CausalPhase.ANSWER_COMPOSE,),
    )

    with pytest.raises(ContractError) as exc_info:
        build_tool_index((localization, widened))

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID


def test_tool_spec_audit_record_contains_frozen_operational_fields() -> None:
    audit = resolve_canonical_tool("verify_candidate").spec.audit_record()

    assert audit["canonical_name"] == "verify_video_candidate"
    assert audit["role"] == CausalRole.VERIFICATION.value
    assert audit["allowed_phases"] == (CausalPhase.ANCHOR_CONFIRM.value,)
    assert audit["input_schema_version"]
    assert audit["output_schema_version"]
    assert audit["timeout_ms"] > 0
    assert audit["resource_class"] == ResourceClass.MODEL.value
    assert audit["retry_policy"] == RetryPolicy.IDEMPOTENT_ONCE.value
    assert audit["projection_version"] == "causal-observation-v1"
