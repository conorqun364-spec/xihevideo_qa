from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.retrieval.contracts import (
    EmbeddingRecord,
    EmbeddingRecordStatus,
    QueryEmbeddingContract,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    RevisionMismatchError,
    ScopeContext,
    validate_revision_scope,
)


INDEX_SCHEMA_VERSION = "2.0.0"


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
        not isinstance(item, str) or not item.strip()
        for item in frozen
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "provenance must contain at least one non-empty reference",
        )
    return frozen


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
    scope: ScopeContext
    base_index_revision: str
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
    provenance: tuple[str, ...]
    written_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "vector_index_entry_id",
            "embedding_record_id",
            "base_index_revision",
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
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "vector index entries require a typed revision scope",
            )
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))
        if self.written_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "written_at must be timezone-aware",
            )


@dataclass(frozen=True, slots=True)
class IndexManifest:
    manifest_id: str
    scope: ScopeContext
    base_index_revision: str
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
    provenance: tuple[str, ...]
    created_at: datetime
    validated_at: datetime | None = None
    published_at: datetime | None = None

    def __post_init__(self) -> None:
        for name in (
            "manifest_id",
            "base_index_revision",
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
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "index manifests require a typed revision scope",
            )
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
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))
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

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class MilvusGenerationSnapshot:
    scope: ScopeContext
    base_index_revision: str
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
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("base_index_revision", self.base_index_revision)
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "Milvus generation snapshots require a typed revision scope",
            )
        object.__setattr__(self, "partition_names", tuple(self.partition_names))
        object.__setattr__(self, "ann_params", freeze_value(dict(self.ann_params)))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))

    def digest(self) -> str:
        return sha256_digest(self)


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
    if manifest.publish_status is not IndexPublishStatus.ACTIVE:
        mismatches.append("manifest_not_active")
    if manifest.published_at is None:
        mismatches.append("manifest_missing_published_at")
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
        ("base_index_revision", "base_index_revision"),
    ):
        if getattr(record, record_field) != getattr(manifest, manifest_field):
            mismatches.append(f"{record_field}_mismatch")
    try:
        validate_revision_scope(manifest.scope, record.scope)
    except RevisionMismatchError as exc:
        mismatches.extend(
            f"scope_{field}_mismatch"
            for field in exc.details.get("mismatched_fields", ("scope",))
        )
    if mismatches:
        raise IndexVisibilityError(
            ErrorCode.INDEX_NOT_READY,
            "embedding record is not visible through the requested manifest",
            details={"issues": tuple(mismatches)},
        )


def build_query_embedding_contract(
    manifest: IndexManifest,
    *,
    authority: "IndexManifestAuthority | None" = None,
) -> QueryEmbeddingContract:
    if authority is None:
        raise IndexVisibilityError(
            ErrorCode.INDEX_NOT_READY,
            "query embedding contracts require the active index authority",
        )
    return authority.issue_query_embedding_contract(manifest.manifest_id)


def _build_query_embedding_contract(
    manifest: IndexManifest,
    *,
    authority_id: str,
) -> QueryEmbeddingContract:
    issues: list[str] = []
    if manifest.status is not IndexManifestStatus.READY:
        issues.append("manifest_not_ready")
    if manifest.publish_status is not IndexPublishStatus.ACTIVE:
        issues.append("manifest_not_active")
    if manifest.load_status != "loaded":
        issues.append("manifest_not_loaded")
    if manifest.published_at is None:
        issues.append("manifest_missing_published_at")
    if manifest.expected_row_count != manifest.actual_row_count:
        issues.append("manifest_row_count_mismatch")
    if issues:
        raise IndexVisibilityError(
            ErrorCode.INDEX_NOT_READY,
            "query embedding contracts require an active manifest",
            details={"issues": tuple(issues)},
        )
    return QueryEmbeddingContract.create(
        authority_id=authority_id,
        manifest_id=manifest.manifest_id,
        manifest_digest=manifest.digest(),
        scope=manifest.scope,
        channel=manifest.channel,
        model_id=manifest.model_id,
        model_version=manifest.model_version,
        dimension=manifest.dimension,
        normalization=manifest.normalization,
        metric=manifest.metric,
        similarity_contract_id=manifest.similarity_contract_id,
        index_generation=manifest.index_generation,
        base_index_revision=manifest.base_index_revision,
        provenance=tuple(
            dict.fromkeys((*manifest.provenance, "index-controller:query-contract-v1"))
        ),
    )


@dataclass(frozen=True, slots=True)
class ManifestValidationReceipt:
    receipt_id: str
    manifest_id: str
    scope: ScopeContext
    base_index_revision: str
    index_generation: str
    manifest_digest: str
    snapshot_digest: str
    ready: bool
    issues: tuple[str, ...]
    validated_at: datetime
    provenance: tuple[str, ...]
    authority_id: str = "unbound"

    @classmethod
    def create(
        cls,
        *,
        manifest_id: str,
        scope: ScopeContext,
        base_index_revision: str,
        index_generation: str,
        manifest_digest: str,
        snapshot_digest: str,
        ready: bool,
        issues: tuple[str, ...],
        validated_at: datetime,
        provenance: tuple[str, ...],
        authority_id: str = "unbound",
    ) -> "ManifestValidationReceipt":
        identity_payload = {
            "authority_id": authority_id,
            "manifest_id": manifest_id,
            "scope": scope,
            "base_index_revision": base_index_revision,
            "index_generation": index_generation,
            "manifest_digest": manifest_digest,
            "snapshot_digest": snapshot_digest,
            "ready": ready,
            "issues": tuple(issues),
            "validated_at": validated_at,
        }
        receipt_digest = sha256_digest(identity_payload)
        return cls(
            receipt_id=f"manifest-validation-{receipt_digest.split(':', 1)[1][:24]}",
            provenance=provenance,
            **identity_payload,
        )

    def __post_init__(self) -> None:
        for name in (
            "receipt_id",
            "manifest_id",
            "base_index_revision",
            "index_generation",
            "manifest_digest",
            "snapshot_digest",
            "authority_id",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "manifest receipts require a typed revision scope",
            )
        if not isinstance(self.ready, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "ready must be a boolean")
        issues = tuple(self.issues)
        if any(not isinstance(issue, str) or not issue.strip() for issue in issues):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "manifest receipt issues must be non-empty strings",
            )
        if self.ready == bool(issues):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ready receipts cannot contain issues and failed receipts require issues",
            )
        if self.validated_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "validated_at must be timezone-aware",
            )
        object.__setattr__(self, "issues", issues)
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))
        identity_payload = {
            "authority_id": self.authority_id,
            "manifest_id": self.manifest_id,
            "scope": self.scope,
            "base_index_revision": self.base_index_revision,
            "index_generation": self.index_generation,
            "manifest_digest": self.manifest_digest,
            "snapshot_digest": self.snapshot_digest,
            "ready": self.ready,
            "issues": issues,
            "validated_at": self.validated_at,
        }
        receipt_digest = sha256_digest(identity_payload)
        expected_receipt_id = (
            f"manifest-validation-{receipt_digest.split(':', 1)[1][:24]}"
        )
        if self.receipt_id != expected_receipt_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "manifest validation receipt identity does not match its contents",
                details={
                    "expected_receipt_id": expected_receipt_id,
                    "actual_receipt_id": self.receipt_id,
                },
            )


def validate_manifest_integrity(
    manifest: IndexManifest,
    records: Sequence[EmbeddingRecord],
    entries: Sequence[VectorIndexEntry],
    snapshot: MilvusGenerationSnapshot,
) -> ManifestValidationReceipt:
    return _validate_manifest_integrity(
        manifest,
        records,
        entries,
        snapshot,
        authority_id="unbound",
    )


def _validate_manifest_integrity(
    manifest: IndexManifest,
    records: Sequence[EmbeddingRecord],
    entries: Sequence[VectorIndexEntry],
    snapshot: MilvusGenerationSnapshot,
    *,
    authority_id: str,
) -> ManifestValidationReceipt:
    issues: list[str] = []
    if manifest.status is not IndexManifestStatus.VALIDATING:
        issues.append("manifest_not_validating")
    if manifest.publish_status is not IndexPublishStatus.STAGED:
        issues.append("manifest_already_published")
    if manifest.load_status != "loaded":
        issues.append("manifest_not_loaded")
    if manifest.validated_at is None:
        issues.append("manifest_missing_validated_at")
    records_by_id = {record.embedding_record_id: record for record in records}
    entries_by_record: dict[str, list[VectorIndexEntry]] = {}
    primary_keys: dict[str, list[VectorIndexEntry]] = {}
    for entry in entries:
        entries_by_record.setdefault(entry.embedding_record_id, []).append(entry)
        primary_keys.setdefault(entry.primary_key, []).append(entry)
        if entry.embedding_record_id not in records_by_id:
            issues.append(f"orphan_entry:{entry.vector_index_entry_id}")
        try:
            validate_revision_scope(manifest.scope, entry.scope)
        except RevisionMismatchError:
            issues.append(f"entry_scope_mismatch:{entry.vector_index_entry_id}")
        for entry_field, manifest_field in (
            ("base_index_revision", "base_index_revision"),
            ("milvus_database", "milvus_database"),
            ("collection_name", "collection_name"),
            ("index_generation", "index_generation"),
            ("schema_version", "schema_version"),
            ("vector_field_name", "vector_field_name"),
        ):
            if getattr(entry, entry_field) != getattr(manifest, manifest_field):
                issues.append(
                    f"entry_{entry_field}_mismatch:{entry.vector_index_entry_id}"
                )
        if entry.partition_name not in manifest.partition_names:
            issues.append(f"entry_partition_mismatch:{entry.vector_index_entry_id}")
        if entry.filter_scope_digest != manifest.scope.digest():
            issues.append(f"entry_filter_scope_mismatch:{entry.vector_index_entry_id}")
        if entry.write_status != "ready":
            issues.append(f"entry_not_ready:{entry.vector_index_entry_id}")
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
        if record.status is not EmbeddingRecordStatus.READY:
            issues.append(f"record_not_ready:{record.embedding_record_id}")
        try:
            validate_revision_scope(manifest.scope, record.scope)
        except RevisionMismatchError:
            issues.append(f"record_scope_mismatch:{record.embedding_record_id}")
        for record_field, manifest_field in (
            ("channel", "channel"),
            ("index_generation", "index_generation"),
            ("base_index_revision", "base_index_revision"),
            ("model_id", "model_id"),
            ("model_version", "model_version"),
            ("dimension", "dimension"),
            ("normalization", "normalization"),
            ("similarity_contract_id", "similarity_contract_id"),
            ("metric", "metric"),
        ):
            if getattr(record, record_field) != getattr(manifest, manifest_field):
                issues.append(
                    f"record_{record_field}_mismatch:{record.embedding_record_id}"
                )

    if manifest.expected_row_count != len(records):
        issues.append("expected_record_count_mismatch")
    if manifest.actual_row_count != len(entries):
        issues.append("actual_entry_count_mismatch")
    if snapshot.row_count != manifest.actual_row_count:
        issues.append("milvus_row_count_mismatch")
    if not snapshot.queryable:
        issues.append("milvus_not_queryable")
    try:
        validate_revision_scope(manifest.scope, snapshot.scope)
    except RevisionMismatchError:
        issues.append("milvus_scope_mismatch")
    if snapshot.base_index_revision != manifest.base_index_revision:
        issues.append("base_index_revision_mismatch")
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
    validated_at = manifest.validated_at or manifest.created_at
    receipt_payload = {
        "manifest_id": manifest.manifest_id,
        "scope": manifest.scope,
        "base_index_revision": manifest.base_index_revision,
        "index_generation": manifest.index_generation,
        "manifest_digest": manifest.digest(),
        "snapshot_digest": snapshot.digest(),
        "ready": not deduplicated,
        "issues": deduplicated,
        "validated_at": validated_at,
    }
    return ManifestValidationReceipt.create(
        authority_id=authority_id,
        provenance=tuple(
            dict.fromkeys(
                (*manifest.provenance, *snapshot.provenance, "manifest_validator:v1")
            )
        ),
        **receipt_payload,
    )


@dataclass(frozen=True, slots=True)
class BaseIndexRevision:
    base_index_revision: str
    scope: ScopeContext
    required_manifest_ids: tuple[str, ...]
    index_generations: tuple[str, ...]
    canonical_evidence_revision: str
    coverage_digest: str
    status: BaseIndexStatus
    predecessor: str | None
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "base_index_revision",
            "canonical_evidence_revision",
            "coverage_digest",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "base index revisions require a typed revision scope",
            )
        manifests = tuple(self.required_manifest_ids)
        if not manifests or any(not item for item in manifests):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "required_manifest_ids cannot be empty",
            )
        object.__setattr__(self, "required_manifest_ids", manifests)
        generations = tuple(self.index_generations)
        if not generations or any(not item for item in generations):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "index_generations cannot be empty",
            )
        object.__setattr__(self, "index_generations", generations)
        object.__setattr__(self, "status", BaseIndexStatus(self.status))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))


@dataclass(frozen=True, slots=True)
class IndexPublishResult:
    published: bool
    active_revision: BaseIndexRevision | None
    previous_revision: BaseIndexRevision | None
    error_code: ErrorCode | None


def _compare_and_swap_active_index(
    current: BaseIndexRevision | None,
    expected_active_revision: str | None,
    candidate: BaseIndexRevision,
    validation_receipts: Sequence[ManifestValidationReceipt],
    *,
    manifests: Mapping[str, IndexManifest] | None = None,
    snapshots: Mapping[str, MilvusGenerationSnapshot] | None = None,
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
    receipts = tuple(validation_receipts)
    receipt_ids = tuple(receipt.manifest_id for receipt in receipts)
    if (
        len(receipt_ids) != len(set(receipt_ids))
        or set(receipt_ids) != set(candidate.required_manifest_ids)
    ):
        return IndexPublishResult(
            published=False,
            active_revision=current,
            previous_revision=current,
            error_code=ErrorCode.INDEX_NOT_READY,
        )
    manifest_map = dict(manifests or {})
    snapshot_map = dict(snapshots or {})
    required_manifest_ids = set(candidate.required_manifest_ids)
    if (
        set(manifest_map) != required_manifest_ids
        or set(snapshot_map) != required_manifest_ids
    ):
        return IndexPublishResult(
            published=False,
            active_revision=current,
            previous_revision=current,
            error_code=ErrorCode.INDEX_NOT_READY,
        )
    for receipt in receipts:
        manifest = manifest_map[receipt.manifest_id]
        snapshot = snapshot_map[receipt.manifest_id]
        try:
            validate_revision_scope(candidate.scope, receipt.scope)
            validate_revision_scope(candidate.scope, manifest.scope)
            validate_revision_scope(candidate.scope, snapshot.scope)
        except RevisionMismatchError:
            return IndexPublishResult(
                published=False,
                active_revision=current,
                previous_revision=current,
                error_code=ErrorCode.INDEX_NOT_READY,
            )
        if (
            not receipt.ready
            or receipt.issues
            or manifest.manifest_id != receipt.manifest_id
            or receipt.manifest_digest != manifest.digest()
            or receipt.snapshot_digest != snapshot.digest()
            or receipt.base_index_revision != candidate.base_index_revision
            or receipt.index_generation not in candidate.index_generations
            or manifest.base_index_revision != candidate.base_index_revision
            or manifest.index_generation != receipt.index_generation
            or snapshot.base_index_revision != candidate.base_index_revision
            or snapshot.index_generation != receipt.index_generation
            or manifest.status is not IndexManifestStatus.VALIDATING
            or manifest.publish_status is not IndexPublishStatus.STAGED
            or manifest.load_status != "loaded"
            or manifest.validated_at is None
            or manifest.expected_row_count != manifest.actual_row_count
            or snapshot.row_count != manifest.actual_row_count
            or not snapshot.queryable
        ):
            return IndexPublishResult(
                published=False,
                active_revision=current,
                previous_revision=current,
                error_code=ErrorCode.INDEX_NOT_READY,
            )
        for field in (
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
        ):
            if getattr(manifest, field) != getattr(snapshot, field):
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


class IndexManifestAuthority:
    def __init__(
        self,
        authority_id: str,
        *,
        active_revisions: Sequence[BaseIndexRevision] = (),
    ) -> None:
        _require_text("authority_id", authority_id)
        self._authority_id = authority_id
        self._validations: dict[
            str,
            tuple[
                ManifestValidationReceipt,
                IndexManifest,
                MilvusGenerationSnapshot,
            ],
        ] = {}
        self._active_manifests: dict[str, IndexManifest] = {}
        self._active_by_channel: dict[tuple[str, str], IndexManifest] = {}
        self._active_revisions: dict[str, BaseIndexRevision] = {}
        for revision in active_revisions:
            if not isinstance(revision, BaseIndexRevision) or (
                revision.status is not BaseIndexStatus.ACTIVE
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "restored index revisions must be typed active revisions",
                )
            scope_digest = revision.scope.digest()
            if scope_digest in self._active_revisions:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "only one active index revision may be restored per scope",
                )
            self._active_revisions[scope_digest] = revision
        self._query_contracts: dict[str, QueryEmbeddingContract] = {}

    def validate_manifest_integrity(
        self,
        manifest: IndexManifest,
        records: Sequence[EmbeddingRecord],
        entries: Sequence[VectorIndexEntry],
        snapshot: MilvusGenerationSnapshot,
    ) -> ManifestValidationReceipt:
        receipt = _validate_manifest_integrity(
            manifest,
            records,
            entries,
            snapshot,
            authority_id=self._authority_id,
        )
        self._validations[receipt.receipt_id] = (receipt, manifest, snapshot)
        return receipt

    def compare_and_swap_active_index(
        self,
        current: BaseIndexRevision | None,
        expected_active_revision: str | None,
        candidate: BaseIndexRevision,
        validation_receipts: Sequence[ManifestValidationReceipt],
        *,
        manifests: Mapping[str, IndexManifest] | None = None,
        snapshots: Mapping[str, MilvusGenerationSnapshot] | None = None,
    ) -> IndexPublishResult:
        receipts = tuple(validation_receipts)
        manifest_map = dict(manifests or {})
        snapshot_map = dict(snapshots or {})
        scope_digest = candidate.scope.digest()
        registered_current = self._active_revisions.get(scope_digest)
        registered_current_id = (
            registered_current.base_index_revision
            if registered_current is not None
            else None
        )
        if (
            current is not registered_current
            or expected_active_revision != registered_current_id
            or candidate.predecessor != registered_current_id
        ):
            return IndexPublishResult(
                published=False,
                active_revision=registered_current,
                previous_revision=registered_current,
                error_code=ErrorCode.CAS_CONFLICT,
            )
        if (
            len(candidate.required_manifest_ids)
            != len(set(candidate.required_manifest_ids))
            or len(candidate.index_generations) != len(set(candidate.index_generations))
            or len(candidate.required_manifest_ids) != len(candidate.index_generations)
        ):
            return IndexPublishResult(
                published=False,
                active_revision=current,
                previous_revision=current,
                error_code=ErrorCode.INDEX_NOT_READY,
            )
        published_generations = {
            manifest.index_generation for manifest in manifest_map.values()
        }
        if published_generations != set(candidate.index_generations):
            return IndexPublishResult(
                published=False,
                active_revision=current,
                previous_revision=current,
                error_code=ErrorCode.INDEX_NOT_READY,
            )
        for receipt in receipts:
            registered = self._validations.get(receipt.receipt_id)
            if (
                registered is None
                or registered[0] is not receipt
                or receipt.authority_id != self._authority_id
                or manifest_map.get(receipt.manifest_id) is not registered[1]
                or snapshot_map.get(receipt.manifest_id) is not registered[2]
            ):
                return IndexPublishResult(
                    published=False,
                    active_revision=current,
                    previous_revision=current,
                    error_code=ErrorCode.INDEX_NOT_READY,
                )
        result = _compare_and_swap_active_index(
            registered_current,
            expected_active_revision,
            candidate,
            receipts,
            manifests=manifest_map,
            snapshots=snapshot_map,
        )
        if not result.published:
            return result
        assert result.active_revision is not None
        self._active_revisions[scope_digest] = result.active_revision
        for channel_key, previous in tuple(self._active_by_channel.items()):
            if channel_key[0] != scope_digest:
                continue
            self._active_by_channel.pop(channel_key, None)
            self._active_manifests.pop(previous.manifest_id, None)
        for receipt in receipts:
            staged = manifest_map[receipt.manifest_id]
            active = replace(
                staged,
                status=IndexManifestStatus.READY,
                publish_status=IndexPublishStatus.ACTIVE,
                published_at=receipt.validated_at,
            )
            channel_key = (active.scope.digest(), active.channel)
            self._active_by_channel[channel_key] = active
            self._active_manifests[active.manifest_id] = active
        return result

    def issue_query_embedding_contract(
        self,
        manifest_id: str,
    ) -> QueryEmbeddingContract:
        _require_text("manifest_id", manifest_id)
        manifest = self._active_manifests.get(manifest_id)
        if manifest is None:
            raise IndexVisibilityError(
                ErrorCode.INDEX_NOT_READY,
                "query embedding contract manifest is not currently active",
                details={"manifest_id": manifest_id},
            )
        contract = _build_query_embedding_contract(
            manifest,
            authority_id=self._authority_id,
        )
        existing = self._query_contracts.get(contract.query_embedding_contract_id)
        if existing is not None:
            if existing != contract:
                raise IndexVisibilityError(
                    ErrorCode.CONTRACT_INVALID,
                    "query embedding contract identity collision",
                    details={"manifest_id": manifest_id},
                )
            return existing
        self._query_contracts[contract.query_embedding_contract_id] = contract
        return contract

    def is_active_query_embedding_contract(self, contract: object) -> bool:
        if not isinstance(contract, QueryEmbeddingContract):
            return False
        registered = self._query_contracts.get(contract.query_embedding_contract_id)
        active = self._active_manifests.get(contract.manifest_id)
        return (
            registered is contract
            and active is not None
            and contract.authority_id == self._authority_id
            and contract.manifest_digest == active.digest()
            and contract.base_index_revision == active.base_index_revision
            and contract.index_generation == active.index_generation
        )


def compare_and_swap_active_index(
    current: BaseIndexRevision | None,
    expected_active_revision: str | None,
    candidate: BaseIndexRevision,
    validation_receipts: Sequence[ManifestValidationReceipt],
    *,
    manifests: Mapping[str, IndexManifest] | None = None,
    snapshots: Mapping[str, MilvusGenerationSnapshot] | None = None,
    authority: IndexManifestAuthority | None = None,
) -> IndexPublishResult:
    if authority is None:
        return IndexPublishResult(
            published=False,
            active_revision=current,
            previous_revision=current,
            error_code=(
                ErrorCode.CAS_CONFLICT
                if (current.base_index_revision if current is not None else None)
                != expected_active_revision
                or candidate.predecessor != expected_active_revision
                else ErrorCode.INDEX_NOT_READY
            ),
        )
    return authority.compare_and_swap_active_index(
        current,
        expected_active_revision,
        candidate,
        validation_receipts,
        manifests=manifests,
        snapshots=snapshots,
    )


INDEX_SCHEMA_DIGEST = sha256_digest(
    {
        "version": INDEX_SCHEMA_VERSION,
        "vector_entry_fields": tuple(VectorIndexEntry.__dataclass_fields__),
        "manifest_fields": tuple(IndexManifest.__dataclass_fields__),
        "snapshot_fields": tuple(MilvusGenerationSnapshot.__dataclass_fields__),
        "validation_receipt_fields": tuple(ManifestValidationReceipt.__dataclass_fields__),
        "base_index_fields": tuple(BaseIndexRevision.__dataclass_fields__),
        "manifest_states": tuple(item.value for item in IndexManifestStatus),
        "publish_states": tuple(item.value for item in IndexPublishStatus),
        "validation_source_state": IndexManifestStatus.VALIDATING.value,
        "online_visibility": ("ready", "loaded", "active"),
        "cas_requires_all_validation_receipts": True,
        "cas_authority_rule": "registered_receipt_object_identity",
        "query_contract_rule": "currently_active_authority_manifest_only",
    }
)


__all__ = [
    "BaseIndexRevision",
    "BaseIndexStatus",
    "INDEX_SCHEMA_DIGEST",
    "INDEX_SCHEMA_VERSION",
    "IndexManifest",
    "IndexManifestAuthority",
    "IndexManifestStatus",
    "IndexPublishResult",
    "IndexPublishStatus",
    "IndexVisibilityError",
    "ManifestValidationReceipt",
    "MilvusGenerationSnapshot",
    "VectorIndexEntry",
    "build_query_embedding_contract",
    "compare_and_swap_active_index",
    "validate_index_visibility",
    "validate_manifest_integrity",
]
