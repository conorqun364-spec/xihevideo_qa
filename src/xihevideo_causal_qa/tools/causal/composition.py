from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import signature
from types import MappingProxyType
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.causal.evidence_facade import EvidenceFacade
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS


CausalToolHandler = Callable[[object, object], object]


@dataclass(frozen=True, slots=True)
class UnavailableProviderAdapter:
    canonical_tool_name: str

    def __call__(self, _request: object, _context: object) -> object:
        raise ContractError(
            ErrorCode.PROVIDER_UNAVAILABLE,
            "causal tool provider is not configured",
            details={
                "canonical_tool_name": self.canonical_tool_name,
                "reason_code": "provider_not_configured",
            },
        )


@dataclass(frozen=True, slots=True)
class SufficiencyPolicyAdapter:
    def __call__(self, packet: object, context: object) -> object:
        return EvidenceFacade.check_causal_sufficiency(packet, context)


def _bind_handler(
    canonical_tool_name: str,
    facade: object | None,
    method_name: str,
) -> CausalToolHandler:
    if facade is None:
        return UnavailableProviderAdapter(canonical_tool_name)
    handler = getattr(facade, method_name, None)
    if not callable(handler):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal facade does not expose its required handler",
            details={
                "canonical_tool_name": canonical_tool_name,
                "method_name": method_name,
            },
        )
    try:
        signature(handler).bind(object(), object())
    except (TypeError, ValueError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal facade handler must accept exactly the request and trusted context boundary",
            details={"canonical_tool_name": canonical_tool_name},
        ) from exc
    return handler


@dataclass(frozen=True, slots=True)
class CausalToolComposition:
    handlers: Mapping[str, CausalToolHandler]

    def __post_init__(self) -> None:
        handlers = dict(self.handlers)
        canonical_names = {
            spec.canonical_name for spec in CAUSAL_TOOL_SPECS
        }
        if set(handlers) != canonical_names or any(
            not callable(handler) for handler in handlers.values()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal composition must bind every canonical production handler",
            )
        object.__setattr__(self, "handlers", MappingProxyType(handlers))

    @classmethod
    def create(
        cls,
        *,
        localization_facade: object | None = None,
        embedding_facade: object | None = None,
        verification_facade: object | None = None,
        evidence_facade: object | None = None,
    ) -> "CausalToolComposition":
        return cls(
            handlers={
                "locate_video_candidates": _bind_handler(
                    "locate_video_candidates",
                    localization_facade,
                    "locate_video_candidates",
                ),
                "search_video_embeddings": _bind_handler(
                    "search_video_embeddings",
                    embedding_facade,
                    "search_video_embeddings",
                ),
                "expand_similar_occurrences": _bind_handler(
                    "expand_similar_occurrences",
                    embedding_facade,
                    "expand_similar_occurrences",
                ),
                "verify_video_candidate": _bind_handler(
                    "verify_video_candidate",
                    verification_facade,
                    "verify_video_candidate",
                ),
                "refine_span_boundary": _bind_handler(
                    "refine_span_boundary",
                    verification_facade,
                    "refine_span_boundary",
                ),
                "retrieve_causal_evidence": _bind_handler(
                    "retrieve_causal_evidence",
                    evidence_facade,
                    "retrieve_causal_evidence",
                ),
                "search_temporal_evidence": _bind_handler(
                    "search_temporal_evidence",
                    evidence_facade,
                    "search_temporal_evidence",
                ),
                "check_causal_sufficiency": (
                    _bind_handler(
                        "check_causal_sufficiency",
                        evidence_facade,
                        "check_causal_sufficiency",
                    )
                    if evidence_facade is not None
                    else SufficiencyPolicyAdapter()
                ),
            }
        )


PRODUCTION_CAUSAL_COMPOSITION = CausalToolComposition.create()


__all__ = [
    "CausalToolComposition",
    "PRODUCTION_CAUSAL_COMPOSITION",
    "UnavailableProviderAdapter",
]
