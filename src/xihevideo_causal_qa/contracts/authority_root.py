from __future__ import annotations

import weakref
from typing import Any

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


_ROOT_CAPABILITY = object()
_TRUSTED_ROOTS: weakref.WeakSet["Phase0AuthorityRoot"] = weakref.WeakSet()


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_provenance(provenance: tuple[str, ...]) -> tuple[str, ...]:
    frozen = tuple(provenance)
    if not frozen or any(
        not isinstance(item, str) or not item.strip() for item in frozen
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "authority root provenance must contain at least one reference",
        )
    return frozen


class Phase0AuthorityRoot:
    """Composition-root registry for Phase 0 authority objects."""

    def __init__(
        self,
        *,
        root_id: str,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> None:
        if _capability is not _ROOT_CAPABILITY:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "Phase0AuthorityRoot must be issued by the trusted factory",
            )
        _require_text("root_id", root_id)
        self._root_id = root_id
        self._provenance = _freeze_provenance(provenance)
        self._authorities: dict[str, dict[int, object]] = {}
        _TRUSTED_ROOTS.add(self)

    @property
    def root_id(self) -> str:
        return self._root_id

    def _authority_provenance(
        self,
        provenance: tuple[str, ...],
    ) -> tuple[str, ...]:
        self._require_trusted()
        return tuple(
            dict.fromkeys(
                (*self._provenance, *provenance, f"authority_root:{self._root_id}")
            )
        )

    def _register_authority(
        self,
        kind: str,
        authority: object,
        *,
        _capability: object | None = None,
    ) -> None:
        if not _is_phase0_root_capability(self, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "authority registration requires the internal root capability",
            )
        _require_text("kind", kind)
        self._authorities.setdefault(kind, {})[id(authority)] = authority

    def owns_authority(self, kind: str, authority: object) -> bool:
        self._require_trusted()
        return self._authorities.get(kind, {}).get(id(authority)) is authority

    def _require_trusted(self, capability: object | None = None) -> None:
        if not _is_trusted_phase0_root(self) or (
            capability is not None and capability is not _ROOT_CAPABILITY
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "authority operations require a factory-issued Phase 0 root",
            )

    def create_localization_observation_authority(
        self,
        snapshot: Any,
        *,
        authority_id: str,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.retrieval.contracts import (
            LocalizationObservationAuthority,
        )

        return LocalizationObservationAuthority._create(
            self,
            snapshot,
            authority_id=authority_id,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )

    def create_localization_seed_authority(
        self,
        snapshot: Any,
        *,
        observation_authority: Any,
        authority_id: str,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.retrieval.contracts import (
            LocalizationObservationAuthority,
            LocalizationSeedAuthority,
        )

        if (
            type(observation_authority) is not LocalizationObservationAuthority
            or not self.owns_authority(
                "localization_observation", observation_authority
            )
            or observation_authority._snapshot is not snapshot
        ):
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "seed authority requires a root-issued observation authority for the same snapshot",
            )
        return LocalizationSeedAuthority._create(
            self,
            snapshot,
            observation_authority=observation_authority,
            authority_id=authority_id,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )

    def create_occurrence_verification_authority(
        self,
        snapshot: Any,
        *,
        trace_id: str,
        authority_id: str,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.query.causal.contracts import (
            OccurrenceVerificationAuthority,
        )

        return OccurrenceVerificationAuthority._create(
            self,
            snapshot,
            trace_id=trace_id,
            authority_id=authority_id,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )

    def create_search_coverage_authority(
        self,
        snapshot: Any,
        *,
        trace_id: str,
        authority_id: str,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.runtime.trace_contracts import (
            SearchCoverageAuthority,
        )

        return SearchCoverageAuthority._create(
            self,
            snapshot,
            trace_id=trace_id,
            authority_id=authority_id,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )

    def create_verifier_exclusion_authority(
        self,
        snapshot: Any,
        *,
        trace_id: str,
        authority_id: str,
        verifier_id: str,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.runtime.trace_contracts import (
            VerifierExclusionAuthority,
        )

        return VerifierExclusionAuthority._create(
            self,
            snapshot,
            trace_id=trace_id,
            authority_id=authority_id,
            verifier_id=verifier_id,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )

    def create_event_absence_proof_authority(
        self,
        snapshot: Any,
        *,
        trace_id: str,
        authority_id: str,
        verifier_id: str,
        coverage_authority: Any,
        verifier_authority: Any,
        provenance: tuple[str, ...],
    ) -> Any:
        self._require_trusted()
        from xihevideo_causal_qa.runtime.trace_contracts import (
            EventAbsenceProofAuthority,
            SearchCoverageAuthority,
            VerifierExclusionAuthority,
        )

        if (
            type(coverage_authority) is not SearchCoverageAuthority
            or not self.owns_authority("search_coverage", coverage_authority)
            or coverage_authority._snapshot is not snapshot
            or coverage_authority._trace_id != trace_id
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires root-issued coverage for the same query trace",
            )
        if (
            type(verifier_authority) is not VerifierExclusionAuthority
            or not self.owns_authority("verifier_exclusion", verifier_authority)
            or verifier_authority._snapshot is not snapshot
            or verifier_authority._trace_id != trace_id
            or verifier_authority._verifier_id != verifier_id
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires root-issued verifier exclusion for the same query trace",
            )
        return EventAbsenceProofAuthority._create(
            self,
            snapshot,
            trace_id=trace_id,
            authority_id=authority_id,
            verifier_id=verifier_id,
            coverage_authority=coverage_authority,
            verifier_authority=verifier_authority,
            provenance=self._authority_provenance(provenance),
            _capability=_ROOT_CAPABILITY,
        )


def _is_phase0_root_capability(
    root: object,
    capability: object | None = None,
) -> bool:
    return (
        _is_trusted_phase0_root(root)
        and capability is _ROOT_CAPABILITY
    )


def _is_trusted_phase0_root(root: object) -> bool:
    return type(root) is Phase0AuthorityRoot and root in _TRUSTED_ROOTS


def create_phase0_authority_root(
    *,
    root_id: str,
    provenance: tuple[str, ...],
) -> Phase0AuthorityRoot:
    """Issue a trusted root for a composition boundary."""

    return Phase0AuthorityRoot(
        root_id=root_id,
        provenance=provenance,
        _capability=_ROOT_CAPABILITY,
    )


__all__ = ["Phase0AuthorityRoot", "create_phase0_authority_root"]
