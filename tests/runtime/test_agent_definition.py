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
        "permission_policy_id": "causal-read-only-v1",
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


def grant_tampered_sufficiency_authority(
    module: ModuleType,
    value: object,
) -> None:
    tool_field = "tools" if hasattr(value, "tools") else "allowed_tools"
    object.__setattr__(
        value,
        tool_field,
        tuple(
            sorted(
                (*getattr(value, tool_field), "check_causal_sufficiency")
            )
        ),
    )
    object.__setattr__(
        value,
        "allowed_roles",
        tuple(
            sorted(
                (*value.allowed_roles, CausalRole.SUFFICIENCY),
                key=lambda role: role.value,
            )
        ),
    )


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


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "tools": (
                "locate_video_candidates",
                "check_causal_sufficiency",
            ),
            "allowed_roles": (
                CausalRole.LOCALIZATION,
                CausalRole.SUFFICIENCY,
            ),
        },
        {
            "allowed_roles": (
                CausalRole.LOCALIZATION,
                CausalRole.VERIFICATION,
                CausalRole.SUFFICIENCY,
            )
        },
    ],
)
def test_definition_rejects_controller_only_sufficiency_authority(
    overrides: dict[str, object],
) -> None:
    module = definitions_module()

    with pytest.raises(ValueError) as forbidden:
        make_definition(module, **overrides)

    assert getattr(forbidden.value, "code", None) is ErrorCode.DEFINITION_INVALID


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


def test_resource_budgets_normalize_every_resource_key_with_zero_defaults() -> None:
    module = definitions_module()
    partial_budget = {
        "model_turns": 8,
        "tokens": 4_096,
        "wall_time_ms": 30_000,
    }

    definition = make_definition(module, resource_budget=partial_budget)
    context = make_context(
        module,
        definitions=(definition,),
        resource_budget={},
    )

    assert set(definition.resource_budget) == module.RESOURCE_BUDGET_KEYS
    assert definition.resource_budget["tool_calls"] == 0
    assert definition.resource_budget["provider_cost"] == 0
    assert set(context.resource_budget) == module.RESOURCE_BUDGET_KEYS
    assert all(value == 0 for value in context.resource_budget.values())


@pytest.mark.parametrize(
    "omitted_resource",
    ["model_turns", "tokens", "wall_time_ms"],
)
def test_omitted_explicit_budget_resources_are_zero_not_unlimited(
    omitted_resource: str,
) -> None:
    module = definitions_module()
    budget = {
        "model_turns": 8,
        "tokens": 4_096,
        "tool_calls": 8,
        "provider_cost": 1.0,
        "media_bytes": 1_024,
        "gpu_seconds": 10.0,
        "wall_time_ms": 30_000,
    }
    budget.pop(omitted_resource)

    with pytest.raises(ValueError) as invalid:
        make_definition(module, resource_budget=budget)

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


def test_resolve_agent_definition_requires_the_context_permission_policy() -> None:
    module = definitions_module()
    definition = make_definition(
        module,
        permission_policy_id="untrusted-read-only-policy",
    )
    context = make_context(module, definitions=(definition,))

    with pytest.raises(ValueError) as denied:
        module.resolve_agent_definition(
            "video_qa_orchestrator",
            "1.0.0",
            context,
        )

    assert getattr(denied.value, "code", None) is ErrorCode.DEFINITION_INVALID
    assert "permission_policy_out_of_context" in denied.value.details["reasons"]


def test_resolution_rejects_tampered_controller_only_sufficiency_authority() -> None:
    module = definitions_module()
    definition = make_definition(module)
    context = make_context(module, definitions=(definition,))
    grant_tampered_sufficiency_authority(module, definition)
    grant_tampered_sufficiency_authority(module, context)

    with pytest.raises(ValueError) as denied:
        module.resolve_agent_definition(
            "video_qa_orchestrator",
            "1.0.0",
            context,
        )

    assert getattr(denied.value, "code", None) is ErrorCode.DEFINITION_INVALID
    assert "controller_only_tool_forbidden" in denied.value.details["reasons"]
    assert "controller_only_role_forbidden" in denied.value.details["reasons"]


def test_registered_spawner_cannot_resolve_at_effective_max_depth() -> None:
    module = definitions_module()
    spawner = make_definition(module, can_spawn_child=True)
    exhausted_context = make_context(
        module,
        definitions=(spawner,),
        current_depth=2,
        max_depth=2,
    )

    with pytest.raises(ValueError) as denied:
        module.resolve_agent_definition(
            "video_qa_orchestrator",
            "1.0.0",
            exhausted_context,
        )

    assert getattr(denied.value, "code", None) is ErrorCode.DEFINITION_INVALID
    assert "child_spawn_depth_exhausted" in denied.value.details["reasons"]

    non_spawner = make_definition(module, can_spawn_child=False)
    allowed_context = make_context(
        module,
        definitions=(non_spawner,),
        current_depth=2,
        max_depth=2,
    )

    assert (
        module.resolve_agent_definition(
            "video_qa_orchestrator",
            "1.0.0",
            allowed_context,
        )
        is non_spawner
    )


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
    assert set(child.resource_budget) == module.RESOURCE_BUDGET_KEYS
    assert child.resource_budget["tool_calls"] == 0
    assert decision.parent_definition_hash == parent.definition_hash
    assert decision.child_definition_hash == child.definition_hash


def test_child_definition_cannot_switch_permission_policy() -> None:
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
        permission_policy_id="different-read-only-policy",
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

    assert not decision.allowed
    assert decision.error_code is ErrorCode.DEFINITION_INVALID
    assert "permission_policy_expansion" in decision.reasons


def test_child_validation_rejects_tampered_controller_only_authority() -> None:
    module = definitions_module()
    parent = make_definition(module)
    child = make_definition(
        module,
        name="verification",
        can_spawn_child=False,
        output_kind=module.AgentOutputKind.OBSERVATION,
        is_child=True,
    )
    grant_tampered_sufficiency_authority(module, parent)
    grant_tampered_sufficiency_authority(module, child)

    decision = module.validate_child_definition(parent, child)

    assert not decision.allowed
    assert decision.error_code is ErrorCode.DEFINITION_INVALID
    assert "controller_only_tool_forbidden" in decision.reasons
    assert "controller_only_role_forbidden" in decision.reasons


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


LEGACY_BUILTIN_PAYLOADS: tuple[dict[str, object], ...] = (
    {
        "agentType": "general-purpose",
        "description": "General-purpose isolated video intelligence subagent.",
        "tools": None,
        "disallowedTools": ["agent", "create_event"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 100,
        "source": "builtin",
    },
    {
        "agentType": "video-review",
        "description": "Focused visual review subagent for candidate video events.",
        "tools": [
            "get_video_metadata",
            "search_events",
            "get_evidence",
            "extract_frames",
            "recognize_video_actions",
            "recognize_ocr",
            "crop_clip",
            "vlm_analyze_clip",
            "rule_evaluate",
        ],
        "disallowedTools": ["agent", "create_event"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 100,
        "source": "builtin",
    },
    {
        "agentType": "audio-evidence",
        "description": "Focused audio/transcript evidence subagent.",
        "tools": [
            "get_video_metadata",
            "extract_audio",
            "transcribe_audio",
            "detect_keywords",
            "detect_sound_events",
            "audio_visual_fusion",
            "search_events",
            "get_evidence",
        ],
        "disallowedTools": ["agent", "create_event"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 60,
        "source": "builtin",
    },
    {
        "agentType": "verification",
        "description": "Evidence verification subagent.",
        "tools": [
            "get_video_metadata",
            "search_events",
            "get_evidence",
            "recognize_video_actions",
            "crop_clip",
            "vlm_analyze_clip",
            "rule_evaluate",
        ],
        "disallowedTools": ["agent", "create_event"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 80,
        "source": "builtin",
    },
    {
        "agentType": "plan",
        "description": "Planning-only subagent.",
        "tools": ["get_video_metadata", "search_events", "get_evidence"],
        "disallowedTools": ["agent", "create_event", "vlm_analyze_clip"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 30,
        "source": "builtin",
    },
    {
        "agentType": "explore",
        "description": "Exploration subagent for low-risk context gathering.",
        "tools": [
            "get_video_metadata",
            "search_events",
            "get_evidence",
            "recognize_ocr",
        ],
        "disallowedTools": ["agent", "create_event"],
        "model": "",
        "permissionMode": "read_only",
        "maxTurns": 50,
        "source": "builtin",
    },
)

LEGACY_CANONICAL_TOOLS = {
    "general-purpose": (
        "locate_video_candidates",
        "retrieve_causal_evidence",
    ),
    "video-review": (
        "locate_video_candidates",
        "refine_span_boundary",
        "verify_video_candidate",
    ),
    "audio-evidence": (
        "locate_video_candidates",
        "retrieve_causal_evidence",
    ),
    "verification": ("verify_video_candidate",),
    "plan": ("locate_video_candidates",),
    "explore": ("locate_video_candidates",),
}


@pytest.mark.parametrize(
    "legacy",
    LEGACY_BUILTIN_PAYLOADS,
    ids=lambda payload: str(payload["agentType"]),
)
def test_real_legacy_builtin_agent_definitions_use_the_frozen_safe_matrix(
    legacy: dict[str, object],
) -> None:
    module = definitions_module()
    agent_type = str(legacy["agentType"])
    expected_tools = LEGACY_CANONICAL_TOOLS[agent_type]
    expected_roles = tuple(
        sorted(
            {module.TOOL_ROLE_BY_NAME[tool] for tool in expected_tools},
            key=lambda role: role.value,
        )
    )
    context = make_context(
        module,
        definitions=(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        allowed_tools=expected_tools,
        allowed_roles=expected_roles,
        resource_budget={
            "model_turns": 100,
            "tokens": 4_096,
            "tool_calls": 100,
            "provider_cost": 10.0,
            "media_bytes": 1_024,
            "gpu_seconds": 100.0,
            "wall_time_ms": 30_000,
        },
    )

    definition = module.adapt_legacy_agent_definition(legacy, context)

    assert set(module.LEGACY_AGENT_COMPATIBILITY_MATRIX) == set(
        LEGACY_CANONICAL_TOOLS
    )
    assert definition.name == agent_type
    assert definition.version == module.LEGACY_AGENT_DEFINITION_VERSION
    assert definition.tools == expected_tools
    assert definition.disallowed_tools == tuple(
        sorted(set(module.TOOL_ROLE_BY_NAME).difference(expected_tools))
    )
    assert definition.allowed_roles == expected_roles
    assert definition.permission_policy_id == context.permission_policy_id
    assert definition.max_turns == legacy["maxTurns"]
    assert definition.scope == context.scope
    assert definition.is_child
    assert not definition.can_spawn_child
    assert definition.output_kind is module.AgentOutputKind.OBSERVATION
    assert not definition.permissions.has_authoritative_writes
    assert definition.definition_hash.startswith("sha256:")


def test_legacy_adapter_rejects_unknown_compatibility_version() -> None:
    module = definitions_module()
    legacy = dict(LEGACY_BUILTIN_PAYLOADS[1])
    expected_tools = LEGACY_CANONICAL_TOOLS["video-review"]
    expected_roles = tuple(
        sorted(
            {module.TOOL_ROLE_BY_NAME[tool] for tool in expected_tools},
            key=lambda role: role.value,
        )
    )
    context = make_context(
        module,
        definitions=(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        allowed_tools=expected_tools,
        allowed_roles=expected_roles,
        resource_budget={
            "model_turns": 100,
            "tokens": 4_096,
            "tool_calls": 100,
            "provider_cost": 10.0,
            "media_bytes": 1_024,
            "gpu_seconds": 100.0,
            "wall_time_ms": 30_000,
        },
    )

    with pytest.raises(ValueError) as invalid:
        module.adapt_legacy_agent_definition(
            legacy,
            context,
            version="legacy-v2",
        )

    assert getattr(invalid.value, "code", None) is ErrorCode.DEFINITION_INVALID


@pytest.mark.parametrize(
    "legacy_override",
    [
        {"agentType": "unknown-worker"},
        {
            "tools": [
                "get_video_metadata",
                "search_events",
                "get_evidence",
                "extract_frames",
                "recognize_video_actions",
                "recognize_ocr",
                "crop_clip",
                "vlm_analyze_clip",
                "rule_evaluate",
                "delete_event",
            ]
        },
        {
            "tools": [
                "get_video_metadata",
                "search_events",
                "get_evidence",
                "extract_frames",
                "recognize_video_actions",
                "recognize_ocr",
                "crop_clip",
                "vlm_analyze_clip",
            ]
        },
        {"disallowedTools": ["agent"]},
        {"permissionMode": "bubble"},
        {"maxTurns": 101},
    ],
)
def test_legacy_agent_service_adapter_fails_closed(
    legacy_override: dict[str, object],
) -> None:
    module = definitions_module()
    legacy = dict(LEGACY_BUILTIN_PAYLOADS[1])
    legacy.update(legacy_override)
    expected_tools = LEGACY_CANONICAL_TOOLS["video-review"]
    expected_roles = tuple(
        sorted(
            {module.TOOL_ROLE_BY_NAME[tool] for tool in expected_tools},
            key=lambda role: role.value,
        )
    )
    context = make_context(
        module,
        definitions=(),
        phase=CausalPhase.ANCHOR_CONFIRM,
        allowed_tools=expected_tools,
        allowed_roles=expected_roles,
        resource_budget={
            "model_turns": 100,
            "tokens": 4_096,
            "tool_calls": 100,
            "provider_cost": 10.0,
            "media_bytes": 1_024,
            "gpu_seconds": 100.0,
            "wall_time_ms": 30_000,
        },
    )

    with pytest.raises(ValueError) as invalid:
        module.adapt_legacy_agent_definition(legacy, context)

    assert getattr(invalid.value, "code", None) is ErrorCode.DEFINITION_INVALID


def test_definition_schema_and_legacy_matrix_are_deeply_immutable() -> None:
    module = definitions_module()

    with pytest.raises(TypeError):
        module.AGENT_DEFINITION_SCHEMA_SNAPSHOT["version"] = "changed"
    with pytest.raises(TypeError):
        module.AGENT_DEFINITION_SCHEMA_SNAPSHOT["tool_roles"][
            "locate_video_candidates"
        ] = "changed"
    with pytest.raises(TypeError):
        module.LEGACY_AGENT_COMPATIBILITY_MATRIX["plan"]["max_turns"] = 999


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
    assert (
        runtime.LEGACY_AGENT_COMPATIBILITY_MATRIX
        is module.LEGACY_AGENT_COMPATIBILITY_MATRIX
    )
    assert runtime.resolve_agent_definition is module.resolve_agent_definition
    assert runtime.validate_child_definition is module.validate_child_definition
