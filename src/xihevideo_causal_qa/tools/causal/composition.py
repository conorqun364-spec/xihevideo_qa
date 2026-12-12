from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import Parameter, signature
from types import MappingProxyType

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.causal.evidence_facade import EvidenceFacade
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS


CausalToolHandler = Callable[[object, object], object]
_COMPOSITION_FACTORY_TOKEN = object()


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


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


@dataclass(frozen=True, slots=True)
class _BoundCausalHandler:
    canonical_tool_name: str
    delegate: CausalToolHandler
    provider_identity: str
    provider_version: str
    configured: bool

    def __post_init__(self) -> None:
        _require_text("canonical_tool_name", self.canonical_tool_name)
        if not callable(self.delegate):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal provider binding requires a callable delegate",
            )
        _require_text("provider_identity", self.provider_identity)
        _require_text("provider_version", self.provider_version)
        if type(self.configured) is not bool:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal provider configured state must be boolean",
            )

    def __call__(self, request: object, context: object) -> object:
        return self.delegate(request, context)


def _validate_exact_handler_signature(
    canonical_tool_name: str,
    handler: CausalToolHandler,
) -> None:
    try:
        parameters = tuple(signature(handler).parameters.values())
    except (TypeError, ValueError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal facade handler signature is not inspectable",
            details={"canonical_tool_name": canonical_tool_name},
        ) from exc
    positional_kinds = {
        Parameter.POSITIONAL_ONLY,
        Parameter.POSITIONAL_OR_KEYWORD,
    }
    if len(parameters) != 2 or any(
        parameter.kind not in positional_kinds
        or parameter.default is not Parameter.empty
        for parameter in parameters
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal facade handler must expose exactly two required positional parameters",
            details={"canonical_tool_name": canonical_tool_name},
        )


def _provider_metadata(
    canonical_tool_name: str,
    provider: object,
) -> tuple[str, str]:
    default = f"{canonical_tool_name}-v1"
    identity = _require_text(
        "provider_identity",
        getattr(provider, "provider_identity", default),
    )
    version = _require_text(
        "provider_version",
        getattr(provider, "provider_version", default),
    )
    return identity, version


def _bind_callable(
    canonical_tool_name: str,
    handler: CausalToolHandler,
    *,
    provider: object,
    configured: bool,
) -> _BoundCausalHandler:
    _validate_exact_handler_signature(canonical_tool_name, handler)
    provider_identity, provider_version = _provider_metadata(
        canonical_tool_name,
        provider,
    )
    return _BoundCausalHandler(
        canonical_tool_name=canonical_tool_name,
        delegate=handler,
        provider_identity=provider_identity,
        provider_version=provider_version,
        configured=configured,
    )


def _bind_handler(
    canonical_tool_name: str,
    facade: object | None,
    method_name: str,
) -> _BoundCausalHandler:
    if facade is None:
        adapter = UnavailableProviderAdapter(canonical_tool_name)
        return _bind_callable(
            canonical_tool_name,
            adapter,
            provider=adapter,
            configured=False,
        )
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
    return _bind_callable(
        canonical_tool_name,
        handler,
        provider=facade,
        configured=True,
    )


@dataclass(frozen=True, slots=True, init=False)
class CausalToolComposition:
    handlers: Mapping[str, CausalToolHandler]
    provider_identities: Mapping[str, str]
    provider_versions: Mapping[str, str]
    configured_tool_names: frozenset[str]

    def __init__(
        self,
        *,
        _factory_token: object | None = None,
        _bindings: Mapping[str, _BoundCausalHandler] | None = None,
        **_forbidden: object,
    ) -> None:
        if (
            _factory_token is not _COMPOSITION_FACTORY_TOKEN
            or _bindings is None
            or _forbidden
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal composition must be created by the reviewed production factory",
            )
        bindings = dict(_bindings)
        canonical_names = {
            spec.canonical_name for spec in CAUSAL_TOOL_SPECS
        }
        if set(bindings) != canonical_names or any(
            not isinstance(binding, _BoundCausalHandler)
            or binding.canonical_tool_name != name
            for name, binding in bindings.items()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "causal composition must bind every canonical production handler",
            )
        object.__setattr__(
            self,
            "handlers",
            MappingProxyType(
                {name: binding for name, binding in bindings.items()}
            ),
        )
        object.__setattr__(
            self,
            "provider_identities",
            MappingProxyType(
                {
                    name: binding.provider_identity
                    for name, binding in bindings.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "provider_versions",
            MappingProxyType(
                {
                    name: binding.provider_version
                    for name, binding in bindings.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "configured_tool_names",
            frozenset(
                name for name, binding in bindings.items() if binding.configured
            ),
        )

    @classmethod
    def create(
        cls,
        *,
        localization_facade: object | None = None,
        embedding_facade: object | None = None,
        verification_facade: object | None = None,
        evidence_facade: object | None = None,
    ) -> "CausalToolComposition":
        sufficiency_adapter = SufficiencyPolicyAdapter()
        return cls(
            _factory_token=_COMPOSITION_FACTORY_TOKEN,
            _bindings={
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
                "verify_video_candidates": _bind_handler(
                    "verify_video_candidates",
                    verification_facade
                    if callable(getattr(verification_facade, "verify_video_candidates", None))
                    and getattr(verification_facade, "batch_provider_configured", True) is True
                    else None,
                    "verify_video_candidates",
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
                    else _bind_callable(
                        "check_causal_sufficiency",
                        sufficiency_adapter,
                        provider=sufficiency_adapter,
                        configured=True,
                    )
                ),
            }
        )


PRODUCTION_CAUSAL_COMPOSITION = CausalToolComposition.create()


__all__ = [
    "CausalToolComposition",
    "PRODUCTION_CAUSAL_COMPOSITION",
    "UnavailableProviderAdapter",
]
