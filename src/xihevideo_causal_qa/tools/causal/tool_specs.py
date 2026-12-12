from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Sequence

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalRole
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.base import CanonicalToolSpec, ResourceClass, RetryPolicy
from xihevideo_causal_qa.tools.causal.contracts import CanonicalToolRef


_COMMON_IDEMPOTENCY_FIELDS = (
    "query_snapshot_id",
    "scope_digest",
    "input_digest",
)


CAUSAL_TOOL_SPECS = (
    CanonicalToolSpec(
        canonical_name="locate_video_candidates",
        aliases=("locate_with_small_model", "locate_candidate"),
        role=CausalRole.LOCALIZATION,
        allowed_phases=(CausalPhase.ANCHOR_LOCALIZE,),
        input_schema_version="localization-request-v1",
        output_schema_version="localization-result-v1",
        timeout_ms=8_000,
        resource_class=ResourceClass.MODEL,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="localization_observation",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="search_video_embeddings",
        aliases=(),
        role=CausalRole.RETRIEVAL,
        allowed_phases=(CausalPhase.EMBEDDING_DECISION,),
        input_schema_version="embedding-search-request-v1",
        output_schema_version="candidate-search-result-v1",
        timeout_ms=4_000,
        resource_class=ResourceClass.VECTOR,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="candidate_span",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="expand_similar_occurrences",
        aliases=(),
        role=CausalRole.RETRIEVAL,
        allowed_phases=(
            CausalPhase.EMBEDDING_DECISION,
            CausalPhase.EXPAND_SIMILAR_OCCURRENCES,
        ),
        input_schema_version="embedding-expansion-request-v1",
        output_schema_version="candidate-search-result-v1",
        timeout_ms=5_000,
        resource_class=ResourceClass.VECTOR,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="candidate_span",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="verify_video_candidate",
        aliases=("verify_candidate",),
        role=CausalRole.VERIFICATION,
        allowed_phases=(CausalPhase.ANCHOR_CONFIRM,),
        input_schema_version="candidate-verification-request-v1",
        output_schema_version="verification-aggregate-v1",
        timeout_ms=12_000,
        resource_class=ResourceClass.MODEL,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="verification_evidence",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="verify_video_candidates",
        aliases=(),
        role=CausalRole.VERIFICATION,
        allowed_phases=(CausalPhase.ANCHOR_CONFIRM,),
        input_schema_version="candidate-verification-batch-request-v1",
        output_schema_version="verification-batch-result-v1",
        timeout_ms=48_000,
        resource_class=ResourceClass.MODEL,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="verification_evidence_batch",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="refine_span_boundary",
        aliases=(),
        role=CausalRole.BOUNDARY_REFINEMENT,
        allowed_phases=(CausalPhase.BOUNDARY_REFINE,),
        input_schema_version="boundary-request-v1",
        output_schema_version="boundary-refinement-v1",
        timeout_ms=8_000,
        resource_class=ResourceClass.MODEL,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="boundary_refinement",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="retrieve_causal_evidence",
        aliases=(),
        role=CausalRole.CAUSAL_EVIDENCE,
        allowed_phases=(CausalPhase.EVIDENCE_ASSEMBLE,),
        input_schema_version="causal-evidence-request-v1",
        output_schema_version="causal-evidence-packet-v1",
        timeout_ms=10_000,
        resource_class=ResourceClass.MODEL,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="causal_evidence",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="search_temporal_evidence",
        aliases=(),
        role=CausalRole.CAUSAL_EVIDENCE,
        allowed_phases=(CausalPhase.TEMPORAL_EXPAND, CausalPhase.EVIDENCE_ASSEMBLE),
        input_schema_version="temporal-evidence-request-v1",
        output_schema_version="temporal-evidence-result-v1",
        timeout_ms=6_000,
        resource_class=ResourceClass.IO,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.IDEMPOTENT_ONCE,
        evidence_kind="temporal_evidence",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
    CanonicalToolSpec(
        canonical_name="check_causal_sufficiency",
        aliases=(),
        role=CausalRole.SUFFICIENCY,
        allowed_phases=(
            CausalPhase.SUFFICIENCY_DECISION,
            CausalPhase.SUFFICIENCY_DECISION_ONCE,
        ),
        input_schema_version="causal-evidence-packet-v1",
        output_schema_version="sufficiency-proposal-v1",
        timeout_ms=1_000,
        resource_class=ResourceClass.CPU,
        idempotency_key_fields=_COMMON_IDEMPOTENCY_FIELDS,
        retry_policy=RetryPolicy.NEVER,
        evidence_kind="sufficiency_proposal",
        revision_policy="exact_query_snapshot",
        projection_version="causal-observation-v1",
    ),
)


def build_tool_index(
    specs: Sequence[CanonicalToolSpec],
) -> Mapping[str, CanonicalToolSpec]:
    index: dict[str, CanonicalToolSpec] = {}
    canonical_names: set[str] = set()
    for spec in specs:
        if not isinstance(spec, CanonicalToolSpec):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool registry entries must be CanonicalToolSpec objects",
            )
        if spec.canonical_name in canonical_names:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool names must be unique",
                details={"canonical_name": spec.canonical_name},
            )
        canonical_names.add(spec.canonical_name)
        for name in (spec.canonical_name, *spec.aliases):
            if name in index:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool aliases cannot identify more than one canonical spec",
                    details={"duplicate_name": name},
                )
            index[name] = spec
    return MappingProxyType(index)


CAUSAL_TOOL_INDEX = build_tool_index(CAUSAL_TOOL_SPECS)


def resolve_canonical_tool(name_or_alias: str) -> CanonicalToolRef:
    if not isinstance(name_or_alias, str) or not name_or_alias.strip():
        raise ContractError(
            ErrorCode.UNKNOWN_TOOL_ALIAS,
            "tool name or alias must be non-empty",
        )
    spec = CAUSAL_TOOL_INDEX.get(name_or_alias)
    if spec is None:
        raise ContractError(
            ErrorCode.UNKNOWN_TOOL_ALIAS,
            "tool name or alias is not present in the causal registry",
            details={"name_or_alias": name_or_alias},
        )
    return CanonicalToolRef(
        requested_name=name_or_alias,
        canonical_name=spec.canonical_name,
        spec=spec,
    )


__all__ = [
    "CAUSAL_TOOL_INDEX",
    "CAUSAL_TOOL_SPECS",
    "build_tool_index",
    "resolve_canonical_tool",
]
