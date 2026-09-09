from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.query.intent_router import Intent
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.registry import ToolPool


_HARD_CAUSAL_ROLES = (
    CausalRole.LOCALIZATION,
    CausalRole.VERIFICATION,
    CausalRole.CAUSAL_EVIDENCE,
)
_INTERNAL_CONTROLLED_TOOLS = (
    "refine_span_boundary",
    "check_causal_sufficiency",
)
_REQUIRED_INTERNAL_TOOLS = ("check_causal_sufficiency",)


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    intent: Intent
    available: bool
    available_tool_names: tuple[str, ...]
    model_tool_names: tuple[str, ...]
    internal_tool_names: tuple[str, ...]
    missing_roles: tuple[CausalRole, ...]
    missing_internal_tools: tuple[str, ...]
    unavailable_tools: Mapping[str, tuple[str, ...]]
    error_code: ErrorCode | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "intent", Intent(self.intent))
        if not isinstance(self.available, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "capability availability must be boolean")
        for name in (
            "available_tool_names",
            "model_tool_names",
            "internal_tool_names",
            "missing_internal_tools",
        ):
            values = tuple(getattr(self, name))
            if len(values) != len(set(values)) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must contain unique non-empty names",
                )
            object.__setattr__(self, name, values)
        roles = tuple(CausalRole(role) for role in self.missing_roles)
        object.__setattr__(self, "missing_roles", roles)
        unavailable = {
            name: tuple(reasons)
            for name, reasons in self.unavailable_tools.items()
        }
        object.__setattr__(self, "unavailable_tools", MappingProxyType(unavailable))
        if self.available and self.error_code is not None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "available capabilities cannot carry a terminal error",
            )
        if not self.available and self.error_code is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "unavailable capabilities require a structured error",
            )


def filter_tools_for_intent(intent: Intent | str, tools: ToolPool) -> CapabilityReport:
    resolved_intent = Intent(intent)
    if not isinstance(tools, ToolPool):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "capability filtering requires a typed ToolPool",
        )
    if resolved_intent is Intent.GENERAL:
        return CapabilityReport(
            intent=resolved_intent,
            available=True,
            available_tool_names=(),
            model_tool_names=(),
            internal_tool_names=(),
            missing_roles=(),
            missing_internal_tools=(),
            unavailable_tools={},
            error_code=None,
        )

    available_registrations = tuple(
        registration for registration in tools.registrations if registration.available
    )
    available_names = tuple(
        registration.spec.canonical_name for registration in available_registrations
    )
    available_name_set = set(available_names)
    available_roles = {registration.spec.role for registration in available_registrations}
    missing_roles = tuple(role for role in _HARD_CAUSAL_ROLES if role not in available_roles)
    missing_internal = tuple(
        name for name in _REQUIRED_INTERNAL_TOOLS if name not in available_name_set
    )
    internal_tools = tuple(
        name for name in _INTERNAL_CONTROLLED_TOOLS if name in available_name_set
    )
    model_tools = tuple(
        name for name in available_names if name not in _INTERNAL_CONTROLLED_TOOLS
    )
    unavailable = {
        registration.spec.canonical_name: registration.unavailability_reasons
        for registration in tools.registrations
        if not registration.available
    }
    capability_available = not missing_roles and not missing_internal
    return CapabilityReport(
        intent=resolved_intent,
        available=capability_available,
        available_tool_names=available_names,
        model_tool_names=model_tools,
        internal_tool_names=internal_tools,
        missing_roles=missing_roles,
        missing_internal_tools=missing_internal,
        unavailable_tools=unavailable,
        error_code=None if capability_available else ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
    )


__all__ = ["CapabilityReport", "filter_tools_for_intent"]
