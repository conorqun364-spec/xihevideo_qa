from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.retrieval.contracts import EmbeddingRecord, EmbeddingRecordStatus
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


INDEX_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


class IndexManifestStatus(str, Enum):
    BUILDING = "building"
    VALIDATING = "validating"
    READY = "ready"
    FAILED = "failed"


class IndexPublishStatus(str, Enum):
    STAGED = "staged"
    ACTIVE = "active"
    FAILED = "failed"


class BaseIndexStatus(str, Enum):
    STAGED = "staged"
    ACTIVE = "active"
    FAILED = "failed"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class VectorIndexEntry:
    vector_index_entry_id: str
    embedding_record_id: str
    milvus_database: str
    collection_name: str
    partition_name: str
    primary_key: str
    index_generation: str
    schema_version: str
    vector_field_name: str
    filter_scope_digest: str
    vector_checksum: str
    write_status: str
    written_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "vector_index_entry_id",
            "embedding_record_id",
            "milvus_database",
            "collection_name",
            "partition_name",
            "primary_key",
            "index_generation",
            "schema_version",
            "vector_field_name",
            "filter_scope_digest",
            "vector_checksum",
            "write_status",
        ):
            _require_text(name, getattr(self, name))
        if self.written_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "written_at must be timezone-aware",
            )


@dataclass(frozen=True, slots=True)
class IndexManifest:
    manifest_id: str
    channel: str
    index_generation: str
    milvus_database: str
    collection_name: str
    partition_names: tuple[str, ...]
    schema_version: str
    vector_field_name: str
    filter_fields_digest: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    similarity_contract_id: str
    metric: str
    ann_index_type: str
    ann_params: Mapping[str, Any]
    expected_row_count: int
    actual_row_count: int
    content_digest: str
    status: IndexManifestStatus
    load_status: str
    publish_status: IndexPublishStatus
    created_at: datetime
    validated_at: datetime | None = None
    published_at: datetime | None = None

    def __post_init__(self) -> None:
        for name in (
            "manifest_id",
            "channel",
            "index_generation",
            "milvus_database",
            "collection_name",
            "schema_version",
            "vector_field_name",
            "filter_fields_digest",
            "model_id",
            "model_version",
            "normalization",
            "similarity_contract_id",
            "metric",
            "ann_index_type",
            "content_digest",
            "load_status",
        ):
            _require_text(name, getattr(self, name))
        partitions = tuple(self.partition_names)
        if not partitions or any(not item for item in partitions):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "partition_names must contain at least one partition",
            )
        object.__setattr__(self, "partition_names", partitions)
        object.__setattr__(self, "ann_params", freeze_value(dict(self.ann_params)))
        object.__setattr__(self, "status", IndexManifestStatus(self.status))
        object.__setattr__(self, "publish_status", IndexPublishStatus(self.publish_status))
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension <= 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "dimension must be positive")
        if self.expected_row_count < 0 or self.actual_row_count < 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "row counts cannot be negative")
        for name in ("created_at", "validated_at", "published_at"):
            value = getattr(self, name)
            if value is not None and value.tzinfo is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must be timezone-aware",
                )

    def transition(self, target: IndexManifestStatus) -> "IndexManifest":
        target_status = IndexManifestStatus(target)
        allowed = {
            IndexManifestStatus.BUILDING: {
                IndexManifestStatus.VALIDATING,
                IndexManifestStatus.FAILED,
            },
            IndexManifestStatus.VALIDATING: {
                IndexManifestStatus.READY,
                IndexManifestStatus.FAILED,
            },
            IndexManifestStatus.READY: set(),
            IndexManifestStatus.FAILED: set(),
        }
        if target_status not in allowed[self.status]:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "manifest status transition is not allowed",
                details={"current": self.status.value, "target": target_status.value},
            )
        return replace(self, status=target_status)


@dataclass(frozen=True, slots=True)
class MilvusGenerationSnapshot:
    milvus_database: str
    collection_name: str
    partition_names: tuple[str, ...]
    index_generation: str
    schema_version: str
    vector_field_name: str
    filter_fields_digest: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    similarity_contract_id: str
    metric: str
    ann_index_type: str
    ann_params: Mapping[str, Any]
    row_count: int
    content_digest: str
    queryable: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "partition_names", tuple(self.partition_names))
        object.__setattr__(self, "ann_params", freeze_value(dict(self.ann_params)))


class IndexVisibilityError(ContractError):
    pass


def validate_index_visibility(record: EmbeddingRecord, manifest: IndexManifest) -> None:
    mismatches = []
    if record.status is not EmbeddingRecordStatus.READY:
        mismatches.append("record_not_ready")
    if manifest.status is not IndexManifestStatus.READY:
        mismatches.append("manifest_not_ready")
    if manifest.load_status != "loaded":
        mismatches.append("manifest_not_loaded")
    if manifest.expected_row_count != manifest.actual_row_count:
        mismatches.append("manifest_row_count_mismatch")
    for record_field, manifest_field in (
        ("channel", "channel"),
        ("index_generation", "index_generation"),
        ("model_id", "model_id"),
        ("model_version", "model_version"),
        ("dimension", "dimension"),
        ("normalization", "normalization"),
        ("similarity_contract_id", "similarity_contract_id"),
        ("metric", "metric"),
    ):
        if getattr(record, record_field) != getattr(manifest, manifest_field):
            mismatches.append(f"{record_field}_mismatch")
    if mismatches:
        raise IndexVisibilityError(
            ErrorCode.INDEX_NOT_READY,
            "embedding record is not visible through the requested manifest",
            details={"issues": tuple(mismatches)},
        )


@dataclass(frozen=True, slots=True)
class ManifestValidation:
    ready: bool
    issues: tuple[str, ...]


def validate_manifest_integrity(
    manifest: IndexManifest,
    records: Sequence[EmbeddingRecord],
    entries: Sequence[VectorIndexEntry],
    snapshot: MilvusGenerationSnapshot,
) -> ManifestValidation:
    issues: list[str] = []
    records_by_id = {record.embedding_record_id: record for record in records}
    entries_by_record: dict[str, list[VectorIndexEntry]] = {}
    primary_keys: dict[str, list[VectorIndexEntry]] = {}
    for entry in entries:
        entries_by_record.setdefault(entry.embedding_record_id, []).append(entry)
        primary_keys.setdefault(entry.primary_key, []).append(entry)
        if entry.embedding_record_id not in records_by_id:
            issues.append(f"orphan_entry:{entry.vector_index_entry_id}")
    for primary_key, mapped_entries in primary_keys.items():
        if len(mapped_entries) > 1:
            issues.append(f"duplicate_primary_key:{primary_key}")
    for record in records:
        mapped = entries_by_record.get(record.embedding_record_id, [])
        if len(mapped) == 0:
            issues.append(f"missing_entry:{record.embedding_record_id}")
        elif len(mapped) > 1:
            issues.append(f"duplicate_mapping:{record.embedding_record_id}")
        elif mapped[0].primary_key != record.vector_primary_key:
            issues.append(f"primary_key_mismatch:{record.embedding_record_id}")
        try:
            validate_index_visibility(record, manifest)
        except IndexVisibilityError as exc:
            issues.extend(exc.details.get("issues", ("record_not_visible",)))

    if manifest.expected_row_count != len(records):
        issues.append("expected_record_count_mismatch")
    if manifest.actual_row_count != len(entries):
        issues.append("actual_entry_count_mismatch")
    if snapshot.row_count != manifest.actual_row_count:
        issues.append("milvus_row_count_mismatch")
    if not snapshot.queryable:
        issues.append("milvus_not_queryable")
    comparable_fields = (
        "milvus_database",
        "collection_name",
        "partition_names",
        "index_generation",
        "schema_version",
        "vector_field_name",
        "filter_fields_digest",
        "model_id",
        "model_version",
        "dimension",
        "normalization",
        "similarity_contract_id",
        "metric",
        "ann_index_type",
        "ann_params",
        "content_digest",
    )
    for field in comparable_fields:
        if getattr(manifest, field) != getattr(snapshot, field):
            issues.append(f"{field}_mismatch")
    deduplicated = tuple(dict.fromkeys(issues))
    return ManifestValidation(ready=not deduplicated, issues=deduplicated)


@dataclass(frozen=True, slots=True)
class BaseIndexRevision:
    base_index_revision: str
    required_manifest_ids: tuple[str, ...]
    canonical_evidence_revision: str
    coverage_digest: str
    status: BaseIndexStatus
    predecessor: str | None

    def __post_init__(self) -> None:
        for name in (
            "base_index_revision",
            "canonical_evidence_revision",
            "coverage_digest",
        ):
            _require_text(name, getattr(self, name))
        manifests = tuple(self.required_manifest_ids)
        if not manifests or any(not item for item in manifests):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "required_manifest_ids cannot be empty",
            )
        object.__setattr__(self, "required_manifest_ids", manifests)
        object.__setattr__(self, "status", BaseIndexStatus(self.status))


@dataclass(frozen=True, slots=True)
class IndexPublishResult:
    published: bool
    active_revision: BaseIndexRevision | None
    previous_revision: BaseIndexRevision | None
    error_code: ErrorCode | None


def compare_and_swap_active_index(
    current: BaseIndexRevision | None,
    expected_active_revision: str | None,
    candidate: BaseIndexRevision,
) -> IndexPublishResult:
    current_id = current.base_index_revision if current is not None else None
    if current_id != expected_active_revision or candidate.predecessor != expected_active_revision:
        return IndexPublishResult(
            published=False,
            active_revision=current,
            previous_revision=current,
            error_code=ErrorCode.CAS_CONFLICT,
        )
    if candidate.status is not BaseIndexStatus.STAGED:
        return IndexPublishResult(
            published=False,
            active_revision=current,
            previous_revision=current,
            error_code=ErrorCode.INDEX_NOT_READY,
        )
    active = replace(candidate, status=BaseIndexStatus.ACTIVE)
    return IndexPublishResult(
        published=True,
        active_revision=active,
        previous_revision=current,
        error_code=None,
    )


INDEX_SCHEMA_DIGEST = sha256_digest(
    {
        "version": INDEX_SCHEMA_VERSION,
        "vector_entry_fields": tuple(VectorIndexEntry.__dataclass_fields__),
        "manifest_fields": tuple(IndexManifest.__dataclass_fields__),
        "base_index_fields": tuple(BaseIndexRevision.__dataclass_fields__),
        "manifest_states": tuple(item.value for item in IndexManifestStatus),
    }
)


__all__ = [
    "BaseIndexRevision",
    "BaseIndexStatus",
    "INDEX_SCHEMA_DIGEST",
    "INDEX_SCHEMA_VERSION",
    "IndexManifest",
    "IndexManifestStatus",
    "IndexPublishResult",
    "IndexPublishStatus",
    "IndexVisibilityError",
    "ManifestValidation",
    "MilvusGenerationSnapshot",
    "VectorIndexEntry",
    "compare_and_swap_active_index",
    "validate_index_visibility",
    "validate_manifest_integrity",
]
