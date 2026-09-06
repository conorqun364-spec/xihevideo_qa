from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xihevideo_causal_qa.retrieval.contracts import QueryEmbeddingContract
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.index_manifest_contracts import (
    BaseIndexRevision,
    BaseIndexStatus,
    IndexManifestAuthority,
    ManifestValidationReceipt,
)

from tests.indexing.test_storage_contract import (
    make_entry,
    make_manifest,
    make_snapshot,
)
from tests.media.test_revision_scope_contract import make_scope
from tests.retrieval.test_retrieval_contracts import make_record


NOW = datetime(2026, 9, 5, 1, 2, tzinfo=timezone.utc)


def make_base_revision(
    revision: str,
    manifest_id: str,
    generation: str,
    *,
    predecessor: str | None,
    status: BaseIndexStatus = BaseIndexStatus.STAGED,
    extra_generations: tuple[str, ...] = (),
) -> BaseIndexRevision:
    return BaseIndexRevision(
        base_index_revision=revision,
        scope=make_scope(),
        required_manifest_ids=(manifest_id,),
        index_generations=(generation, *extra_generations),
        canonical_evidence_revision=f"evidence-{revision}",
        coverage_digest=f"sha256:coverage-{revision}",
        status=status,
        predecessor=predecessor,
        provenance=(f"publisher:{revision}",),
    )


def validate_publication(
    authority: IndexManifestAuthority,
    *,
    revision: str = "base-2",
    manifest_id: str = "manifest-2",
    generation: str = "generation-2",
    channel: str = "frame_visual",
) -> tuple[object, object, ManifestValidationReceipt]:
    manifest = make_manifest(
        manifest_id=manifest_id,
        base_index_revision=revision,
        index_generation=generation,
        channel=channel,
        status="validating",
    )
    snapshot = make_snapshot(
        base_index_revision=revision,
        index_generation=generation,
    )
    receipt = authority.validate_manifest_integrity(
        manifest,
        (
            make_record(
                embedding_record_id=f"embedding-{generation}",
                vector_primary_key=f"vector-{generation}",
                channel=channel,
                base_index_revision=revision,
                index_generation=generation,
            ),
        ),
        (
            make_entry(
                vector_index_entry_id=f"entry-{generation}",
                embedding_record_id=f"embedding-{generation}",
                primary_key=f"vector-{generation}",
                base_index_revision=revision,
                index_generation=generation,
            ),
        ),
        snapshot,
    )
    assert receipt.ready
    return manifest, snapshot, receipt


def test_manifest_cas_rejects_structurally_identical_unregistered_receipt() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest, snapshot, receipt = validate_publication(authority)
    synthetic = ManifestValidationReceipt.create(
        authority_id=receipt.authority_id,
        manifest_id=receipt.manifest_id,
        scope=receipt.scope,
        base_index_revision=receipt.base_index_revision,
        index_generation=receipt.index_generation,
        manifest_digest=receipt.manifest_digest,
        snapshot_digest=receipt.snapshot_digest,
        ready=receipt.ready,
        issues=receipt.issues,
        validated_at=receipt.validated_at,
        provenance=receipt.provenance,
    )

    result = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision("base-2", "manifest-2", "generation-2", predecessor=None),
        (synthetic,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
    )

    assert not result.published
    assert result.error_code is ErrorCode.INDEX_NOT_READY


def test_cas_rejects_unpublished_extra_or_duplicate_generations() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest, snapshot, receipt = validate_publication(authority)

    extra = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision(
            "base-2",
            "manifest-2",
            "generation-2",
            predecessor=None,
            extra_generations=("generation-extra",),
        ),
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
    )
    duplicate = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision(
            "base-2",
            "manifest-2",
            "generation-2",
            predecessor=None,
            extra_generations=("generation-2",),
        ),
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
    )

    assert not extra.published
    assert extra.error_code is ErrorCode.INDEX_NOT_READY
    assert not duplicate.published
    assert duplicate.error_code is ErrorCode.INDEX_NOT_READY


def test_only_currently_active_authority_contract_is_resolvable() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest_2, snapshot_2, receipt_2 = validate_publication(authority)
    base_2 = make_base_revision("base-2", "manifest-2", "generation-2", predecessor=None)
    first = authority.compare_and_swap_active_index(
        None,
        None,
        base_2,
        (receipt_2,),
        manifests={manifest_2.manifest_id: manifest_2},
        snapshots={manifest_2.manifest_id: snapshot_2},
    )
    assert first.published
    contract_2 = authority.issue_query_embedding_contract("manifest-2")
    synthetic = QueryEmbeddingContract.create(
        authority_id=contract_2.authority_id,
        manifest_id=contract_2.manifest_id,
        manifest_digest=contract_2.manifest_digest,
        scope=contract_2.scope,
        channel=contract_2.channel,
        model_id=contract_2.model_id,
        model_version=contract_2.model_version,
        dimension=contract_2.dimension,
        normalization=contract_2.normalization,
        metric=contract_2.metric,
        similarity_contract_id=contract_2.similarity_contract_id,
        index_generation=contract_2.index_generation,
        base_index_revision=contract_2.base_index_revision,
        provenance=contract_2.provenance,
    )

    assert authority.is_active_query_embedding_contract(contract_2)
    assert not authority.is_active_query_embedding_contract(synthetic)

    manifest_3, snapshot_3, receipt_3 = validate_publication(
        authority,
        revision="base-3",
        manifest_id="manifest-3",
        generation="generation-3",
    )
    second = authority.compare_and_swap_active_index(
        first.active_revision,
        "base-2",
        make_base_revision("base-3", "manifest-3", "generation-3", predecessor="base-2"),
        (receipt_3,),
        manifests={manifest_3.manifest_id: manifest_3},
        snapshots={manifest_3.manifest_id: snapshot_3},
    )

    assert second.published
    assert not authority.is_active_query_embedding_contract(contract_2)
    assert authority.is_active_query_embedding_contract(
        authority.issue_query_embedding_contract("manifest-3")
    )


def test_new_base_revision_invalidates_contracts_for_channels_it_drops() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest_2, snapshot_2, receipt_2 = validate_publication(authority)
    first = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision("base-2", "manifest-2", "generation-2", predecessor=None),
        (receipt_2,),
        manifests={manifest_2.manifest_id: manifest_2},
        snapshots={manifest_2.manifest_id: snapshot_2},
    )
    assert first.published
    old_contract = authority.issue_query_embedding_contract("manifest-2")

    manifest_3, snapshot_3, receipt_3 = validate_publication(
        authority,
        revision="base-3",
        manifest_id="manifest-audio-3",
        generation="generation-audio-3",
        channel="audio",
    )
    second = authority.compare_and_swap_active_index(
        first.active_revision,
        "base-2",
        make_base_revision(
            "base-3",
            "manifest-audio-3",
            "generation-audio-3",
            predecessor="base-2",
        ),
        (receipt_3,),
        manifests={manifest_3.manifest_id: manifest_3},
        snapshots={manifest_3.manifest_id: snapshot_3},
    )

    assert second.published
    assert not authority.is_active_query_embedding_contract(old_contract)


def test_authority_rejects_publication_from_a_stale_caller_pointer() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest_2, snapshot_2, receipt_2 = validate_publication(authority)
    first = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision("base-2", "manifest-2", "generation-2", predecessor=None),
        (receipt_2,),
        manifests={manifest_2.manifest_id: manifest_2},
        snapshots={manifest_2.manifest_id: snapshot_2},
    )
    assert first.published

    manifest_3, snapshot_3, receipt_3 = validate_publication(
        authority,
        revision="base-3",
        manifest_id="manifest-3",
        generation="generation-3",
    )
    second = authority.compare_and_swap_active_index(
        first.active_revision,
        "base-2",
        make_base_revision("base-3", "manifest-3", "generation-3", predecessor="base-2"),
        (receipt_3,),
        manifests={manifest_3.manifest_id: manifest_3},
        snapshots={manifest_3.manifest_id: snapshot_3},
    )
    assert second.published

    manifest_4, snapshot_4, receipt_4 = validate_publication(
        authority,
        revision="base-4",
        manifest_id="manifest-4",
        generation="generation-4",
    )
    stale = authority.compare_and_swap_active_index(
        first.active_revision,
        "base-2",
        make_base_revision("base-4", "manifest-4", "generation-4", predecessor="base-2"),
        (receipt_4,),
        manifests={manifest_4.manifest_id: manifest_4},
        snapshots={manifest_4.manifest_id: snapshot_4},
    )

    assert not stale.published
    assert stale.error_code is ErrorCode.CAS_CONFLICT
    assert stale.active_revision is second.active_revision


def test_repeated_query_contract_issuance_is_idempotent() -> None:
    authority = IndexManifestAuthority("index-authority-1")
    manifest, snapshot, receipt = validate_publication(authority)
    published = authority.compare_and_swap_active_index(
        None,
        None,
        make_base_revision("base-2", "manifest-2", "generation-2", predecessor=None),
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
    )
    assert published.published

    first = authority.issue_query_embedding_contract("manifest-2")
    second = authority.issue_query_embedding_contract("manifest-2")

    assert second is first
    assert authority.is_active_query_embedding_contract(first)
