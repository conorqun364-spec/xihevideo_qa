from __future__ import annotations

from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.index_manifest_contracts import (
    BaseIndexRevision,
    BaseIndexStatus,
    IndexManifest,
    IndexManifestStatus,
    IndexPublishStatus,
    IndexVisibilityError,
    MilvusGenerationSnapshot,
    VectorIndexEntry,
    compare_and_swap_active_index,
    validate_index_visibility,
    validate_manifest_integrity,
)

from tests.retrieval.test_retrieval_contracts import make_record


def make_manifest(**overrides: object) -> IndexManifest:
    values: dict[str, object] = {
        "manifest_id": "manifest-1",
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
        "created_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
        "validated_at": datetime(2026, 9, 5, 1, 1, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return IndexManifest(**values)


def make_entry(**overrides: object) -> VectorIndexEntry:
    values: dict[str, object] = {
        "vector_index_entry_id": "entry-1",
        "embedding_record_id": "embedding-1",
        "milvus_database": "xihe",
        "collection_name": "video_embeddings",
        "partition_name": "tenant-1",
        "primary_key": "vector-1",
        "index_generation": "generation-1",
        "schema_version": "1",
        "vector_field_name": "embedding",
        "filter_scope_digest": "sha256:scope",
        "vector_checksum": "sha256:vector",
        "write_status": "ready",
        "written_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return VectorIndexEntry(**values)


def make_snapshot(**overrides: object) -> MilvusGenerationSnapshot:
    values: dict[str, object] = {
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
    }
    values.update(overrides)
    return MilvusGenerationSnapshot(**values)


def test_ready_record_requires_ready_matching_manifest() -> None:
    validate_index_visibility(make_record(), make_manifest())

    with pytest.raises(IndexVisibilityError) as exc_info:
        validate_index_visibility(
            make_record(index_generation="generation-2"),
            make_manifest(),
        )

    assert exc_info.value.code is ErrorCode.INDEX_NOT_READY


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
        make_manifest(actual_row_count=2, expected_row_count=2),
        records,
        entries,
        make_snapshot(row_count=2),
    )

    assert not validation.ready
    assert "duplicate_primary_key:vector-1" in validation.issues
    assert "orphan_entry:entry-2" in validation.issues


def test_manifest_requires_full_generation_health_match() -> None:
    validation = validate_manifest_integrity(
        make_manifest(),
        (make_record(),),
        (make_entry(),),
        make_snapshot(queryable=False, dimension=512),
    )

    assert not validation.ready
    assert "milvus_not_queryable" in validation.issues
    assert "dimension_mismatch" in validation.issues


def test_base_index_cas_conflict_preserves_previous_pointer() -> None:
    current = BaseIndexRevision(
        base_index_revision="base-1",
        required_manifest_ids=("manifest-1",),
        canonical_evidence_revision="evidence-revision-1",
        coverage_digest="sha256:coverage-1",
        status=BaseIndexStatus.ACTIVE,
        predecessor=None,
    )
    candidate = BaseIndexRevision(
        base_index_revision="base-2",
        required_manifest_ids=("manifest-2",),
        canonical_evidence_revision="evidence-revision-2",
        coverage_digest="sha256:coverage-2",
        status=BaseIndexStatus.STAGED,
        predecessor="base-0",
    )

    result = compare_and_swap_active_index(current, "base-0", candidate)

    assert not result.published
    assert result.active_revision is current
    assert result.error_code is ErrorCode.CAS_CONFLICT
