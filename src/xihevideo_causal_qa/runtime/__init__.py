"""Durable agent runtime primitives."""
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ContractError,
    ErrorCode,
    ExecutionStatus,
)

_TRACE_EXPORTS = frozenset(
    {
        "AbsenceQuestionType",
        "EventAbsenceProof",
        "EventAbsenceProofAuthority",
        "SearchCoverageAuthority",
        "SearchCoverageReceipt",
        "QueryTrace",
        "QueryTraceEvent",
        "SemanticOutcome",
        "TraceEventKind",
        "VerifierExclusionAuthority",
        "VerifierExclusionReceipt",
    }
)

_DEFINITION_EXPORTS = frozenset(
    {
        "AGENT_DEFINITION_SCHEMA_DIGEST",
        "AGENT_DEFINITION_SCHEMA_SNAPSHOT",
        "AGENT_DEFINITION_SCHEMA_VERSION",
        "BUILTIN_AGENT_DEFINITION_VERSION",
        "CONTROLLER_ONLY_ROLES",
        "CONTROLLER_ONLY_TOOL_NAMES",
        "LEGACY_AGENT_COMPATIBILITY_MATRIX",
        "LEGACY_AGENT_DEFINITION_VERSION",
        "AgentDefinition",
        "AgentOutputKind",
        "AgentPermissionMode",
        "AgentPermissions",
        "DefinitionContext",
        "DefinitionDecision",
        "adapt_legacy_agent_definition",
        "resolve_agent_definition",
        "resolve_legacy_agent_definition",
        "validate_child_definition",
    }
)


def __getattr__(name: str) -> object:
    if name in _DEFINITION_EXPORTS:
        from xihevideo_causal_qa.runtime import definitions

        return getattr(definitions, name)
    if name in _TRACE_EXPORTS:
        from xihevideo_causal_qa.runtime import trace_contracts

        return getattr(trace_contracts, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AGENT_DEFINITION_SCHEMA_DIGEST",
    "AGENT_DEFINITION_SCHEMA_SNAPSHOT",
    "AGENT_DEFINITION_SCHEMA_VERSION",
    "AbsenceQuestionType",
    "AgentDefinition",
    "AgentOutputKind",
    "AgentPermissionMode",
    "AgentPermissions",
    "BUILTIN_AGENT_DEFINITION_VERSION",
    "CausalQAError",
    "CONTROLLER_ONLY_ROLES",
    "CONTROLLER_ONLY_TOOL_NAMES",
    "ContractError",
    "DefinitionContext",
    "DefinitionDecision",
    "ErrorCode",
    "EventAbsenceProof",
    "EventAbsenceProofAuthority",
    "ExecutionStatus",
    "LEGACY_AGENT_COMPATIBILITY_MATRIX",
    "LEGACY_AGENT_DEFINITION_VERSION",
    "QueryTrace",
    "QueryTraceEvent",
    "SemanticOutcome",
    "SearchCoverageAuthority",
    "SearchCoverageReceipt",
    "TraceEventKind",
    "VerifierExclusionAuthority",
    "VerifierExclusionReceipt",
    "adapt_legacy_agent_definition",
    "resolve_agent_definition",
    "resolve_legacy_agent_definition",
    "validate_child_definition",
]
