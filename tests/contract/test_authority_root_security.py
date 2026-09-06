from __future__ import annotations

import pytest

from xihevideo_causal_qa.contracts import (
    Phase0AuthorityRoot,
    create_phase0_authority_root,
)
from xihevideo_causal_qa.query.causal.contracts import OccurrenceVerificationAuthority
from xihevideo_causal_qa.runtime.errors import ErrorCode

from tests.causal.test_phase_transition_contract import make_snapshot


def test_phase0_authority_root_cannot_be_forged_through_public_constructor() -> None:
    with pytest.raises(ValueError) as exc_info:
        Phase0AuthorityRoot(
            root_id="forged-root",
            provenance=("caller:untrusted",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_leaf_authority_private_creation_path_requires_internal_capability() -> None:
    root = create_phase0_authority_root(
        root_id="forged-root",
        provenance=("caller:untrusted",),
    )

    with pytest.raises(ValueError) as exc_info:
        OccurrenceVerificationAuthority._create(
            root,
            make_snapshot(),
            trace_id="trace-1",
            authority_id="forged-authority",
            provenance=("caller:untrusted",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_authority_registry_cannot_be_mutated_without_internal_capability() -> None:
    root = create_phase0_authority_root(
        root_id="registry-root",
        provenance=("composition-root:v1",),
    )

    with pytest.raises(ValueError) as exc_info:
        root._register_authority("forged", object())

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID
