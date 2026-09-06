from __future__ import annotations

from dataclasses import replace

import pytest

from xihevideo_causal_qa import contracts as contract_core
from xihevideo_causal_qa.retrieval import contracts as retrieval_contracts
from xihevideo_causal_qa.retrieval.contracts import LocalizationSeedAuthority
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.retrieval.test_query_seed_contract import (
    RecordingPort,
    make_policy,
    make_snapshot,
)


class AcceptAllAuthority:
    def is_issued_seed(self, _seed: object) -> bool:
        return True

    def is_active_query_embedding_contract(self, _contract: object) -> bool:
        return True


def test_localization_authorities_require_a_phase0_authority_root() -> None:
    assert hasattr(contract_core, "Phase0AuthorityRoot")
    snapshot = make_snapshot()

    with pytest.raises(ValueError) as observation_error:
        retrieval_contracts.LocalizationObservationAuthority(
            snapshot,
            authority_id="forged-observation-authority",
            provenance=("caller:untrusted",),
        )
    assert getattr(observation_error.value, "code", None) is ErrorCode.CONTRACT_INVALID

    root = contract_core.create_phase0_authority_root(
        root_id="phase0-root-1",
        provenance=("composition-root:v1",),
    )
    observation_authority = root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observation-authority-1",
        provenance=("localization-controller:v1",),
    )
    seed_authority = root.create_localization_seed_authority(
        snapshot,
        observation_authority=observation_authority,
        authority_id="localization-seed-authority-1",
        provenance=("retrieval-controller:v1",),
    )

    assert seed_authority.issue_seed(issue_observation(observation_authority)).qualified


def issue_observation(authority: object) -> object:
    return authority.issue_receipt(
        source_observation_id="observation-1",
        span=GlobalTimeSpan(1_000, 2_000),
        channel="frame_visual",
        model_id="clip",
        model_version="1",
        dimension=768,
        normalization="l2",
        metric="cosine",
        similarity_contract_id="clip-v1",
        index_generation="generation-1",
        quality_score=0.9,
        coverage_complete=True,
        provenance=("locator:action",),
    )


def test_seed_authority_consumes_only_receipts_from_a_separate_observation_authority() -> None:
    assert hasattr(retrieval_contracts, "LocalizationObservationAuthority")
    snapshot = make_snapshot()
    root = contract_core.create_phase0_authority_root(
        root_id="phase0-root-separate-authorities",
        provenance=("composition-root:v1",),
    )
    observation_authority = root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observation-authority-1",
        provenance=("localization-controller:v1",),
    )
    seed_authority = root.create_localization_seed_authority(
        snapshot,
        observation_authority=observation_authority,
        authority_id="localization-seed-authority-1",
        provenance=("retrieval-controller:v1",),
    )
    receipt = issue_observation(observation_authority)

    assert not hasattr(seed_authority, "issue_observation_receipt")
    assert seed_authority.issue_seed(receipt).source_observation_id == "observation-1"
    with pytest.raises(ValueError) as exc_info:
        seed_authority.issue_seed(replace(receipt))

    assert getattr(exc_info.value, "code", None) is ErrorCode.RETRIEVAL_CONTRACT_MISMATCH


@pytest.mark.parametrize("authority_name", ["seed_authority", "manifest_authority"])
def test_embedding_service_rejects_duck_typed_phase0_authorities(
    authority_name: str,
) -> None:
    kwargs = {authority_name: AcceptAllAuthority()}

    with pytest.raises(ValueError) as exc_info:
        EmbeddingRetrievalService(RecordingPort(), **kwargs)

    assert getattr(exc_info.value, "code", None) is ErrorCode.RETRIEVAL_CONTRACT_MISMATCH


def make_authority_and_seed() -> tuple[object, LocalizationSeedAuthority, object]:
    snapshot = make_snapshot()
    root = contract_core.create_phase0_authority_root(
        root_id="phase0-root-authority-and-seed",
        provenance=("composition-root:v1",),
    )
    observation_authority = root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observation-authority-1",
        provenance=("localization-controller:v1",),
    )
    authority = root.create_localization_seed_authority(
        snapshot,
        observation_authority=observation_authority,
        authority_id="localization-seed-authority-1",
        provenance=("retrieval-controller:v1",),
    )
    receipt = issue_observation(observation_authority)
    return snapshot, authority, authority.issue_seed(receipt)


def test_embedding_service_accepts_only_registered_localization_seed_identity() -> None:
    snapshot, authority, seed = make_authority_and_seed()
    port = RecordingPort()
    service = EmbeddingRetrievalService(port, seed_authority=authority)
    synthetic = replace(seed)

    rejected = service.expand_similar_occurrences(snapshot, (synthetic,), make_policy())
    accepted = service.expand_similar_occurrences(snapshot, (seed,), make_policy())

    assert rejected.decision.reason_code == "no_qualified_retrieval_seed"
    assert accepted.decision.reason_code == "qualified_retrieval_seed"
    assert port.seed_calls == 1


def test_seed_authority_rejects_receipt_from_another_localization_authority() -> None:
    snapshot, first, _ = make_authority_and_seed()
    second_root = contract_core.create_phase0_authority_root(
        root_id="phase0-root-second-authority",
        provenance=("composition-root:v1",),
    )
    second_observation_authority = second_root.create_localization_observation_authority(
        snapshot,
        authority_id="localization-observation-authority-2",
        provenance=("localization-controller:v1",),
    )
    second = second_root.create_localization_seed_authority(
        snapshot,
        observation_authority=second_observation_authority,
        authority_id="localization-seed-authority-2",
        provenance=("retrieval-controller:v1",),
    )
    foreign_observation_authority = first._observation_authority
    foreign_receipt = foreign_observation_authority.issue_receipt(
        source_observation_id="observation-2",
        span=GlobalTimeSpan(2_000, 3_000),
        channel="frame_visual",
        model_id="clip",
        model_version="1",
        dimension=768,
        normalization="l2",
        metric="cosine",
        similarity_contract_id="clip-v1",
        index_generation="generation-1",
        quality_score=0.8,
        coverage_complete=True,
        provenance=("locator:action",),
    )

    try:
        second.issue_seed(foreign_receipt)
    except ValueError as exc:
        assert getattr(exc, "code", None) is not None
    else:
        raise AssertionError("foreign localization receipt was accepted")
