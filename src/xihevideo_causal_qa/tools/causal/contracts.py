from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.tools.base import CanonicalToolSpec


@dataclass(frozen=True, slots=True)
class CanonicalToolRef:
    requested_name: str
    canonical_name: str
    spec: CanonicalToolSpec

    def __post_init__(self) -> None:
        if not isinstance(self.requested_name, str) or not self.requested_name.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "requested tool name must be non-empty",
            )
        if self.canonical_name != self.spec.canonical_name:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool reference must retain the indexed spec identity",
            )


__all__ = ["CanonicalToolRef"]
