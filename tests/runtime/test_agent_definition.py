from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from types import ModuleType

import pytest

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import ErrorCode

from tests.media.test_revision_scope_contract import make_scope


def definitions_module() -> ModuleType:
    return import_module("xihevideo_causal_qa.runtime.definitions")


def make_definition(module: ModuleType, **overrides: object) -> object:
    values: dict[str, object] = {
        "name": "video_qa_orchestrator",
        "version": "1.0.0",
        "description": "Coordinate scoped causal video evidence collection.",
        "model_id": "orchestrator-model",
        "model_version": "2026-09-05",
        "tools": ("locate_video_candidates", "verify_video_candidate"),
        "disallowed_tools": (),
        "allowed_roles": (CausalRole.LOCALIZATION, CausalRole.VERIFICATION),
        "allowed_phases": (
            CausalPhase.ANCHOR_LOCALIZE,
            CausalPhase.ANCHOR_CONFIRM,
        ),
        "scope": make_scope(),
        "permission_policy_id": "causal-read-only-v1",
        "permissions": module.AgentPermissions(),
        "resource_budget": {
            "model_turns": 8,
            "tokens": 4_096,
            "tool_calls": 8,
            "provider_cost": 1.0,
            "media_bytes": 1_024,
            "gpu_seconds": 10.0,
            "wall_time_ms": 30_000,
        },
        "max_turns": 8,
        "max_depth": 2,
        "timeout_ms": 30_000,
        "token_budget": 4_096,
        "can_spawn_child": True,
        "output_kind": module.AgentOutputKind.EVIDENCE_PROPOSAL,
        "is_child": False,
        "provenance": ("definition:test",),
    }
    values.update(overrides)
    return module.AgentDefinition.create(**values)


def make_context(
    module: ModuleType,
    *,
    definitions: tuple[object, ...],
    **overrides: object,
) -> object:
    values: dict[str, object] = {
        "scope": make_scope(),
        "phase": CausalPhase.ANCHOR_LOCALIZE,
        "allowed_tools": ("locate_video_candidates", "verify_video_candidate"),
        "allowed_roles": (CausalRole.LOCALIZATION, CausalRole.VERIFICATION),
        "resource_budget": {
            "model_turns": 8,
            "tokens": 4_096,
            "tool_calls": 8,
            "provider_cost": 1.0,
            "media_bytes": 1_024,
            "gpu_seconds": 10.0,
            "wall_time_ms": 30_000,
        },
        "current_depth": 0,
        "max_depth": 2,
        "definitions": definitions,
    }
    values.update(overrides)
    return module.DefinitionContext(**values)


@pytest.mark.parametrize("missing", ["name", "version", "definition_hash"])
def test_definition_requires_name_version_and_hash(missing: str) -> None:
    module = definitions_module()
    definition = make_definition(module)
    payload = definition.to_mapping()
    payload.pop(missing)

    with pytest.raises(ValueError) as exc_info:
        module.AgentDefinition.from_mapping(payload)

    assert getattr(exc_info.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_definition_rejects_none_unknown_and_wildcard_tools() -> None:
    module = definitions_module()
    definition = make_definition(module)
    payload = definition.to_mapping()
    payload["tools"] = None

    with pytest.raises(ValueError) as missing_tools:
        module.AgentDefinition.from_mapping(payload)
    assert getattr(missing_tools.value, "code", None) is ErrorCode.DEFINITION_INVALID

    for tools in (("search_events",), ("*",)):
        with pytest.raises(ValueError) as invalid_tool:
            make_definition(module, tools=tools)
        assert getattr(invalid_tool.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_definition_hash_is_canonical_and_tamper_evident() -> None:
    module = definitions_module()
    first = make_definition(module)
    second = make_definition(module)
    changed = make_definition(module, max_turns=7)

    assert first.definition_hash == second.definition_hash
    assert first.definition_hash.startswith("sha256:")
    assert first.definition_hash != changed.definition_hash
    assert module.AgentDefinition.from_mapping(first.to_mapping()) == first

    with pytest.raises(ValueError) as tampered:
        replace(first, max_turns=7)
    assert getattr(tampered.value, "code", None) is ErrorCode.DEFINITION_INVALID


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_turns": 9},
        {"token_budget": 4_097},
        {"timeout_ms": 30_001},
    ],
)
def test_definition_explicit_limits_cannot_exceed_its_resource_budget(
    overrides: dict[str, object],
) -> None:
    module = definitions_module()

    with pytest.raises(ValueError) as invalid:
        make_definition(module, **overrides)

    assert getattr(invalid.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_resolve_agent_definition_enforces_version_phase_scope_and_policy() -> None:
    module = definitions_module()
    definition = make_definition(module)
    context = make_context(module, definitions=(definition,))

    resolved = module.resolve_agent_definition(
        "video_qa_orchestrator",
        "1.0.0",
        context,
    )

    assert resolved is definition

    invalid_contexts = (
        make_context(
            module,
            definitions=(definition,),
            phase=CausalPhase.ANSWER_COMPOSE,
        ),
        make_context(
            module,
            definitions=(definition,),
            scope=make_scope(revision_id="revision-2"),
        ),
        make_context(
            module,
            definitions=(definition,),
            allowed_tools=("locate_video_candidates",),
        ),
        make_context(
            module,
            definitions=(definition,),
            allowed_roles=(CausalRole.LOCALIZATION,),
        ),
        make_context(
            module,
            definitions=(definition,),
            resource_budget={
                "model_turns": 7,
                "tokens": 4_096,
                "tool_calls": 8,
                "provider_cost": 1.0,
                "media_bytes": 1_024,
                "gpu_seconds": 10.0,
                "wall_time_ms": 30_000,
            },
        ),
    )
    for invalid_context in invalid_contexts:
        with pytest.raises(ValueError) as denied:
            module.resolve_agent_definition(
                "video_qa_orchestrator",
                "1.0.0",
                invalid_context,
            )
        assert getattr(denied.value, "code", None) is ErrorCode.DEFINITION_INVALID

    for name, version in (
        ("", "1.0.0"),
        ("video_qa_orchestrator", ""),
        ("missing-agent", "1.0.0"),
        ("video_qa_orchestrator", "2.0.0"),
    ):
        with pytest.raises(ValueError) as missing:
            module.resolve_agent_definition(name, version, context)
        assert getattr(missing.value, "code", None) is ErrorCode.DEFINITION_INVALID


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        (
            {"scope": make_scope(revision_id="revision-2")},
            "scope_expansion",
        ),
        (
            {
                "allowed_phases": (
                    CausalPhase.ANCHOR_CONFIRM,
                    CausalPhase.ANSWER_COMPOSE,
                )
            },
            "phase_expansion",
        ),
        (
            {
                "tools": ("verify_video_candidate", "refine_span_boundary"),
                "allowed_roles": (
                    CausalRole.VERIFICATION,
                    CausalRole.BOUNDARY_REFINEMENT,
                ),
            },
            "tool_expansion",
        ),
        (
            {
                "allowed_roles": (
                    CausalRole.VERIFICATION,
                    CausalRole.CAUSAL_EVIDENCE,
                )
            },
            "role_expansion",
        ),
        (
            {
                "resource_budget": {
                    "model_turns": 4,
                    "tokens": 2_048,
                    "tool_calls": 9,
                    "provider_cost": 0.5,
                    "media_bytes": 512,
                    "gpu_seconds": 5.0,
                    "wall_time_ms": 15_000,
                }
            },
            "resource_budget_expansion",
        ),
        ({"max_depth": 3}, "max_depth_expansion"),
    ],
)
def test_child_definition_cannot_expand_parent_authority(
    overrides: dict[str, object],
    expected_reason: str,
) -> None:
    module = definitions_module()
    parent = make_definition(module)
    child_values: dict[str, object] = {
        "name": "verification",
        "description": "Verify one scoped candidate.",
        "model_id": "verification-model",
        "model_version": "2026-09-05",
        "tools": ("verify_video_candidate",),
        "allowed_roles": (CausalRole.VERIFICATION,),
        "allowed_phases": (CausalPhase.ANCHOR_CONFIRM,),
        "resource_budget": {
            "model_turns": 4,
            "tokens": 2_048,
            "tool_calls": 4,
            "provider_cost": 0.5,
            "media_bytes": 512,
            "gpu_seconds": 5.0,
            "wall_time_ms": 15_000,
        },
        "max_turns": 4,
        "max_depth": 1,
        "timeout_ms": 15_000,
        "token_budget": 2_048,
        "can_spawn_child": False,
        "output_kind": module.AgentOutputKind.OBSERVATION,
        "is_child": True,
    }
    child_values.update(overrides)
    child = make_definition(module, **child_values)

    decision = module.validate_child_definition(parent, child)

    assert not decision.allowed
    assert decision.error_code is ErrorCode.DEFINITION_INVALID
    assert expected_reason in decision.reasons


def test_child_definition_can_narrow_parent_authority() -> None:
    module = definitions_module()
    parent = make_definition(module)
    child = make_definition(
        module,
        name="verification",
        description="Verify one scoped candidate.",
        model_id="verification-model",
        tools=("verify_video_candidate",),
        allowed_roles=(CausalRole.VERIFICATION,),
        allowed_phases=(CausalPhase.ANCHOR_CONFIRM,),
        resource_budget={
            "model_turns": 4,
            "tokens": 2_048,
            "tool_calls": 4,
            "provider_cost": 0.5,
            "media_bytes": 512,
            "gpu_seconds": 5.0,
            "wall_time_ms": 15_000,
        },
        max_turns=4,
        max_depth=1,
        timeout_ms=15_000,
        token_budget=2_048,
        can_spawn_child=False,
        output_kind=module.AgentOutputKind.OBSERVATION,
        is_child=True,
    )

    decision = module.validate_child_definition(parent, child)

    assert decision.allowed
    assert decision.error_code is None
    assert decision.reasons == ()
    assert decision.parent_definition_hash == parent.definition_hash
    assert decision.child_definition_hash == child.definition_hash


@pytest.mark.parametrize(
    "permission_name",
    [
        "publish_answer",
        "write_revision",
        "write_active_index",
        "write_confirmed",
    ],
)
def test_child_definition_cannot_write_authoritative_state(
    permission_name: str,
) -> None:
    module = definitions_module()
    permissions = module.AgentPermissions(**{permission_name: True})

    with pytest.raises(ValueError) as forbidden:
        make_definition(
            module,
            name="forbidden-child",
            permissions=permissions,
            is_child=True,
            can_spawn_child=False,
        )

    assert getattr(forbidden.value, "code", None) is ErrorCode.DEFINITION_INVALID


@pytest.mark.parametrize("output_kind", ["answer", "AnswerEnvelope"])
def test_child_definition_cannot_publish_answer_envelopes(output_kind: str) -> None:
    module = definitions_module()

    with pytest.raises(ValueError) as forbidden:
        make_definition(
            module,
            name="answering-child",
            output_kind=output_kind,
            is_child=True,
            can_spawn_child=False,
        )

    assert getattr(forbidden.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_legacy_agent_service_definition_is_adapted_to_an_explicit_version() -> None:
    module = definitions_module()
    context = make_context(
        module,
        definitions=(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        allowed_tools=("verify_video_candidate",),
        allowed_roles=(CausalRole.VERIFICATION,),
    )

    definition = module.adapt_legacy_agent_definition(
        {
            "agentType": "video_review_subagent",
            "description": "Legacy verification worker.",
            "tools": ["verify_candidate"],
            "disallowedTools": ["refine_span_boundary"],
            "model": "legacy-verifier",
            "permissionMode": "read_only",
            "maxTurns": 4,
            "source": "legacy-agent-service",
        },
        context,
    )

    assert definition.name == "video-review"
    assert definition.version == module.LEGACY_AGENT_DEFINITION_VERSION
    assert definition.tools == ("verify_video_candidate",)
    assert definition.disallowed_tools == ("refine_span_boundary",)
    assert definition.allowed_roles == (CausalRole.VERIFICATION,)
    assert definition.scope == context.scope
    assert definition.is_child
    assert not definition.can_spawn_child
    assert definition.output_kind is module.AgentOutputKind.OBSERVATION
    assert not definition.permissions.has_authoritative_writes
    assert definition.definition_hash.startswith("sha256:")


@pytest.mark.parametrize(
    "legacy_override",
    [
        {"tools": None},
        {"tools": ["*"]},
        {"tools": ["search_events"]},
        {"permissionMode": "bubble"},
    ],
)
def test_legacy_agent_service_adapter_fails_closed(
    legacy_override: dict[str, object],
) -> None:
    module = definitions_module()
    context = make_context(
        module,
        definitions=(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        allowed_tools=("verify_video_candidate",),
        allowed_roles=(CausalRole.VERIFICATION,),
    )
    legacy: dict[str, object] = {
        "agentType": "verification",
        "description": "Legacy verification worker.",
        "tools": ["verify_candidate"],
        "model": "legacy-verifier",
        "permissionMode": "read_only",
        "maxTurns": 4,
    }
    legacy.update(legacy_override)

    with pytest.raises(ValueError) as invalid:
        module.adapt_legacy_agent_definition(legacy, context)

    assert getattr(invalid.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_definition_schema_snapshot_and_runtime_exports_are_stable() -> None:
    module = definitions_module()
    runtime = import_module("xihevideo_causal_qa.runtime")
    definition = make_definition(module)
    snapshot = definition.snapshot()

    assert module.AGENT_DEFINITION_SCHEMA_VERSION == "1.0.0"
    assert module.AGENT_DEFINITION_SCHEMA_DIGEST == sha256_digest(
        module.AGENT_DEFINITION_SCHEMA_SNAPSHOT
    )
    assert snapshot["name"] == "video_qa_orchestrator"
    assert snapshot["version"] == "1.0.0"
    assert snapshot["definition_hash"] == definition.definition_hash
    assert snapshot["scope_digest"] == make_scope().digest()
    assert snapshot["tools"] == (
        "locate_video_candidates",
        "verify_video_candidate",
    )
    assert set(snapshot["permissions"]) == {
        "mode",
        "publish_answer",
        "write_revision",
        "write_active_index",
        "write_confirmed",
    }
    assert runtime.AgentDefinition is module.AgentDefinition
    assert runtime.AgentOutputKind is module.AgentOutputKind
    assert runtime.DefinitionContext is module.DefinitionContext
    assert runtime.resolve_agent_definition is module.resolve_agent_definition
    assert runtime.validate_child_definition is module.validate_child_definition
