from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, fields, replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services import index_manifest_contracts as index_contracts
from xihevideo_causal_qa.services.index_manifest_contracts import (
    BaseIndexRevision,
    BaseIndexStatus,
    INDEX_SCHEMA_VERSION,
    IndexManifest,
    IndexManifestAuthority,
    IndexManifestStatus,
    IndexPublishStatus,
    IndexVisibilityError,
    ManifestValidationReceipt,
    MilvusGenerationSnapshot,
    VectorIndexEntry,
    compare_and_swap_active_index,
    validate_index_visibility,
    validate_manifest_integrity,
)

from tests.media.test_revision_scope_contract import make_scope
from tests.retrieval.test_retrieval_contracts import make_record


def make_manifest(**overrides: object) -> IndexManifest:
    values: dict[str, object] = {
        "manifest_id": "manifest-1",
        "scope": make_scope(),
        "base_index_revision": "base-1",
        "channel": "frame_visual",
        "index_generation": "generation-1",
        "milvus_database": "xihe",
        "collection_name": "video_embeddings",
        "partition_names": ("tenant-1",),
        "schema_version": "1",
        "vector_field_name": "embedding",
        "filter_fields_digest": "sha256:filters",
        "model_id": "clip",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "similarity_contract_id": "clip-v1",
        "metric": "cosine",
        "ann_index_type": "HNSW",
        "ann_params": {"M": 16},
        "expected_row_count": 1,
        "actual_row_count": 1,
        "content_digest": "sha256:content",
        "status": IndexManifestStatus.READY,
        "load_status": "loaded",
        "publish_status": IndexPublishStatus.STAGED,
        "provenance": ("index-builder:manifest-1",),
        "created_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
        "validated_at": datetime(2026, 9, 5, 1, 1, tzinfo=timezone.utc),
        "published_at": None,
    }
    values.update(overrides)
    return IndexManifest(**values)


def make_entry(**overrides: object) -> VectorIndexEntry:
    values: dict[str, object] = {
        "vector_index_entry_id": "entry-1",
        "embedding_record_id": "embedding-1",
        "scope": make_scope(),
        "base_index_revision": "base-1",
        "milvus_database": "xihe",
        "collection_name": "video_embeddings",
        "partition_name": "tenant-1",
        "primary_key": "vector-1",
        "index_generation": "generation-1",
        "schema_version": "1",
        "vector_field_name": "embedding",
        "filter_scope_digest": make_scope().digest(),
        "vector_checksum": "sha256:vector",
        "write_status": "ready",
        "provenance": ("milvus-writer:entry-1",),
        "written_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return VectorIndexEntry(**values)


def make_snapshot(**overrides: object) -> MilvusGenerationSnapshot:
    values: dict[str, object] = {
        "scope": make_scope(),
        "base_index_revision": "base-1",
        "milvus_database": "xihe",
        "collection_name": "video_embeddings",
        "partition_names": ("tenant-1",),
        "index_generation": "generation-1",
        "schema_version": "1",
        "vector_field_name": "embedding",
        "filter_fields_digest": "sha256:filters",
        "model_id": "clip",
        "model_version": "1",
        "dimension": 768,
        "normalization": "l2",
        "similarity_contract_id": "clip-v1",
        "metric": "cosine",
        "ann_index_type": "HNSW",
        "ann_params": {"M": 16},
        "row_count": 1,
        "content_digest": "sha256:content",
        "queryable": True,
        "provenance": ("milvus-snapshot:generation-1",),
    }
    values.update(overrides)
    return MilvusGenerationSnapshot(**values)


def test_ready_record_requires_ready_matching_manifest() -> None:
    validate_index_visibility(
        make_record(),
        make_manifest(
            publish_status=IndexPublishStatus.ACTIVE,
            published_at=datetime(2026, 9, 5, 1, 2, tzinfo=timezone.utc),
        ),
    )

    with pytest.raises(IndexVisibilityError) as exc_info:
        validate_index_visibility(
            make_record(index_generation="generation-2"),
            make_manifest(),
        )

    assert exc_info.value.code is ErrorCode.INDEX_NOT_READY


def test_index_contract_version_tracks_manifest_cas_upgrade() -> None:
    assert INDEX_SCHEMA_VERSION == "2.0.0"


def test_online_visibility_requires_an_actively_published_manifest() -> None:
    with pytest.raises(IndexVisibilityError) as exc_info:
        validate_index_visibility(make_record(), make_manifest())

    assert exc_info.value.code is ErrorCode.INDEX_NOT_READY
    assert "manifest_not_active" in exc_info.value.details["issues"]


def test_index_objects_bind_scope_revision_generation_and_provenance() -> None:
    required = {"scope", "base_index_revision", "provenance"}

    assert required.issubset({field.name for field in fields(VectorIndexEntry)})
    assert required.issubset({field.name for field in fields(IndexManifest)})
    assert required.issubset({field.name for field in fields(MilvusGenerationSnapshot)})
    assert {
        "scope",
        "index_generations",
        "provenance",
    }.issubset({field.name for field in fields(BaseIndexRevision)})


def test_manifest_validation_uses_an_immutable_receipt_contract() -> None:
    assert hasattr(index_contracts, "ManifestValidationReceipt")
    receipt = validate_manifest_integrity(
        make_manifest(status=IndexManifestStatus.VALIDATING),
        (make_record(),),
        (make_entry(),),
        make_snapshot(),
    )

    assert isinstance(receipt, ManifestValidationReceipt)
    assert receipt.ready
    with pytest.raises(FrozenInstanceError):
        receipt.ready = False  # type: ignore[misc]
    with pytest.raises(ValueError) as tampered:
        replace(receipt, ready=False, issues=("tampered",))
    assert getattr(tampered.value, "code", None) is ErrorCode.CONTRACT_INVALID

    invalid_state = validate_manifest_integrity(
        make_manifest(status=IndexManifestStatus.READY),
        (make_record(),),
        (make_entry(),),
        make_snapshot(),
    )
    assert not invalid_state.ready
    assert "manifest_not_validating" in invalid_state.issues


def test_manifest_rejects_duplicate_primary_keys_and_orphans() -> None:
    records = (make_record(),)
    entries = (
        make_entry(),
        make_entry(
            vector_index_entry_id="entry-2",
            embedding_record_id="embedding-orphan",
        ),
    )

    validation = validate_manifest_integrity(
        make_manifest(
            actual_row_count=2,
            expected_row_count=2,
            status=IndexManifestStatus.VALIDATING,
        ),
        records,
        entries,
        make_snapshot(row_count=2),
    )

    assert not validation.ready
    assert "duplicate_primary_key:vector-1" in validation.issues
    assert "orphan_entry:entry-2" in validation.issues


def test_manifest_requires_full_generation_health_match() -> None:
    validation = validate_manifest_integrity(
        make_manifest(status=IndexManifestStatus.VALIDATING),
        (make_record(),),
        (make_entry(),),
        make_snapshot(queryable=False, dimension=512),
    )

    assert not validation.ready
    assert "milvus_not_queryable" in validation.issues
    assert "dimension_mismatch" in validation.issues


def test_query_embedding_contract_is_derived_from_an_active_manifest() -> None:
    assert hasattr(index_contracts, "build_query_embedding_contract")
    authority = IndexManifestAuthority("index-authority-1")
    manifest, snapshot, receipt = make_validated_publication(authority=authority)
    published = authority.compare_and_swap_active_index(
        None,
        None,
        BaseIndexRevision(
            base_index_revision="base-2",
            scope=make_scope(),
            required_manifest_ids=(manifest.manifest_id,),
            index_generations=(manifest.index_generation,),
            canonical_evidence_revision="evidence-revision-2",
            coverage_digest="sha256:coverage-2",
            status=BaseIndexStatus.STAGED,
            predecessor=None,
            provenance=("publisher:base-2",),
        ),
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
    )
    assert published.published

    contract = index_contracts.build_query_embedding_contract(
        manifest,
        authority=authority,
    )

    assert contract.manifest_id == manifest.manifest_id
    assert contract.base_index_revision == manifest.base_index_revision
    assert contract.index_generation == manifest.index_generation
    assert authority.is_active_query_embedding_contract(contract)

    with pytest.raises(IndexVisibilityError):
        index_contracts.build_query_embedding_contract(make_manifest())


def test_manifest_validation_rejects_entry_location_scope_and_status_mismatch() -> None:
    validation = validate_manifest_integrity(
        make_manifest(status=IndexManifestStatus.VALIDATING),
        (make_record(),),
        (
            make_entry(
                collection_name="other_collection",
                partition_name="other_partition",
                write_status="pending",
                scope=make_scope(revision_id="revision-2"),
            ),
        ),
        make_snapshot(),
    )

    assert not validation.ready
    assert "entry_collection_name_mismatch:entry-1" in validation.issues
    assert "entry_partition_mismatch:entry-1" in validation.issues
    assert "entry_scope_mismatch:entry-1" in validation.issues
    assert "entry_not_ready:entry-1" in validation.issues


def make_receipt(**overrides: object) -> ManifestValidationReceipt:
    values: dict[str, object] = {
        "manifest_id": "manifest-2",
        "scope": make_scope(),
        "base_index_revision": "base-2",
        "index_generation": "generation-2",
        "manifest_digest": "sha256:manifest-2",
        "snapshot_digest": "sha256:snapshot-2",
        "ready": True,
        "issues": (),
        "validated_at": datetime(2026, 9, 5, 1, 1, tzinfo=timezone.utc),
        "provenance": ("manifest-validator:v1",),
    }
    values.update(overrides)
    return ManifestValidationReceipt.create(**values)


def make_validated_publication(
    *,
    manifest_id: str = "manifest-2",
    generation: str = "generation-2",
    embedding_record_id: str = "embedding-2",
    vector_entry_id: str = "entry-2",
    primary_key: str = "vector-2",
    authority: IndexManifestAuthority | None = None,
) -> tuple[IndexManifest, MilvusGenerationSnapshot, ManifestValidationReceipt]:
    manifest = make_manifest(
        manifest_id=manifest_id,
        base_index_revision="base-2",
        index_generation=generation,
        status=IndexManifestStatus.VALIDATING,
    )
    snapshot = make_snapshot(
        base_index_revision="base-2",
        index_generation=generation,
    )
    validate = (
        authority.validate_manifest_integrity
        if authority is not None
        else validate_manifest_integrity
    )
    receipt = validate(
        manifest,
        (
            make_record(
                embedding_record_id=embedding_record_id,
                vector_primary_key=primary_key,
                base_index_revision="base-2",
                index_generation=generation,
            ),
        ),
        (
            make_entry(
                vector_index_entry_id=vector_entry_id,
                embedding_record_id=embedding_record_id,
                primary_key=primary_key,
                base_index_revision="base-2",
                index_generation=generation,
            ),
        ),
        snapshot,
    )
    assert receipt.ready
    return manifest, snapshot, receipt


def test_base_index_cas_conflict_preserves_previous_pointer() -> None:
    current = BaseIndexRevision(
        base_index_revision="base-1",
        scope=make_scope(),
        required_manifest_ids=("manifest-1",),
        index_generations=("generation-1",),
        canonical_evidence_revision="evidence-revision-1",
        coverage_digest="sha256:coverage-1",
        status=BaseIndexStatus.ACTIVE,
        predecessor=None,
        provenance=("publisher:base-1",),
    )
    candidate = BaseIndexRevision(
        base_index_revision="base-2",
        scope=make_scope(),
        required_manifest_ids=("manifest-2",),
        index_generations=("generation-2",),
        canonical_evidence_revision="evidence-revision-2",
        coverage_digest="sha256:coverage-2",
        status=BaseIndexStatus.STAGED,
        predecessor="base-0",
        provenance=("publisher:base-2",),
    )

    result = compare_and_swap_active_index(current, "base-0", candidate, ())

    assert not result.published
    assert result.active_revision is current
    assert result.error_code is ErrorCode.CAS_CONFLICT


def test_base_index_cas_requires_success_receipts_for_every_manifest() -> None:
    current = BaseIndexRevision(
        base_index_revision="base-1",
        scope=make_scope(),
        required_manifest_ids=("manifest-1",),
        index_generations=("generation-1",),
        canonical_evidence_revision="evidence-revision-1",
        coverage_digest="sha256:coverage-1",
        status=BaseIndexStatus.ACTIVE,
        predecessor=None,
        provenance=("publisher:base-1",),
    )
    authority = IndexManifestAuthority(
        "index-authority-1",
        active_revisions=(current,),
    )
    candidate = BaseIndexRevision(
        base_index_revision="base-2",
        scope=make_scope(),
        required_manifest_ids=("manifest-2", "manifest-3"),
        index_generations=("generation-2", "generation-3"),
        canonical_evidence_revision="evidence-revision-2",
        coverage_digest="sha256:coverage-2",
        status=BaseIndexStatus.STAGED,
        predecessor="base-1",
        provenance=("publisher:base-2",),
    )
    manifest_2, snapshot_2, receipt_2 = make_validated_publication(
        authority=authority
    )
    manifest_3, snapshot_3, receipt_3 = make_validated_publication(
        manifest_id="manifest-3",
        generation="generation-3",
        embedding_record_id="embedding-3",
        vector_entry_id="entry-3",
        primary_key="vector-3",
        authority=authority,
    )

    missing = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (receipt_2,),
        manifests={manifest_2.manifest_id: manifest_2},
        snapshots={manifest_2.manifest_id: snapshot_2},
        authority=authority,
    )
    complete = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (receipt_2, receipt_3),
        manifests={
            manifest_2.manifest_id: manifest_2,
            manifest_3.manifest_id: manifest_3,
        },
        snapshots={
            manifest_2.manifest_id: snapshot_2,
            manifest_3.manifest_id: snapshot_3,
        },
        authority=authority,
    )

    assert not missing.published
    assert missing.active_revision is current
    assert missing.error_code is ErrorCode.INDEX_NOT_READY
    assert complete.published
    assert complete.active_revision is not None
    assert complete.active_revision.status is BaseIndexStatus.ACTIVE


def test_base_index_cas_rejects_synthetic_receipt_digests() -> None:
    current = BaseIndexRevision(
        base_index_revision="base-1",
        scope=make_scope(),
        required_manifest_ids=("manifest-1",),
        index_generations=("generation-1",),
        canonical_evidence_revision="evidence-revision-1",
        coverage_digest="sha256:coverage-1",
        status=BaseIndexStatus.ACTIVE,
        predecessor=None,
        provenance=("publisher:base-1",),
    )
    candidate = BaseIndexRevision(
        base_index_revision="base-2",
        scope=make_scope(),
        required_manifest_ids=("manifest-2",),
        index_generations=("generation-2",),
        canonical_evidence_revision="evidence-revision-2",
        coverage_digest="sha256:coverage-2",
        status=BaseIndexStatus.STAGED,
        predecessor="base-1",
        provenance=("publisher:base-2",),
    )

    result = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (make_receipt(),),
    )

    assert not result.published
    assert result.active_revision is current
    assert result.error_code is ErrorCode.INDEX_NOT_READY


def test_base_index_cas_verifies_receipts_against_actual_artifacts() -> None:
    parameters = inspect.signature(compare_and_swap_active_index).parameters
    assert {"manifests", "snapshots"}.issubset(parameters)

    current = BaseIndexRevision(
        base_index_revision="base-1",
        scope=make_scope(),
        required_manifest_ids=("manifest-1",),
        index_generations=("generation-1",),
        canonical_evidence_revision="evidence-revision-1",
        coverage_digest="sha256:coverage-1",
        status=BaseIndexStatus.ACTIVE,
        predecessor=None,
        provenance=("publisher:base-1",),
    )
    candidate = BaseIndexRevision(
        base_index_revision="base-2",
        scope=make_scope(),
        required_manifest_ids=("manifest-2",),
        index_generations=("generation-2",),
        canonical_evidence_revision="evidence-revision-2",
        coverage_digest="sha256:coverage-2",
        status=BaseIndexStatus.STAGED,
        predecessor="base-1",
        provenance=("publisher:base-2",),
    )
    authority = IndexManifestAuthority(
        "index-authority-1",
        active_revisions=(current,),
    )
    manifest, snapshot, receipt = make_validated_publication(authority=authority)

    stale_manifest = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (receipt,),
        manifests={manifest.manifest_id: replace(manifest, content_digest="sha256:changed")},
        snapshots={manifest.manifest_id: snapshot},
        authority=authority,
    )
    stale_snapshot = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={
            manifest.manifest_id: replace(snapshot, content_digest="sha256:changed")
        },
        authority=authority,
    )
    published = compare_and_swap_active_index(
        current,
        "base-1",
        candidate,
        (receipt,),
        manifests={manifest.manifest_id: manifest},
        snapshots={manifest.manifest_id: snapshot},
        authority=authority,
    )

    assert published.published
    assert not stale_manifest.published
    assert stale_manifest.error_code is ErrorCode.INDEX_NOT_READY
    assert not stale_snapshot.published
    assert stale_snapshot.error_code is ErrorCode.INDEX_NOT_READY
