from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from xihevideo_causal_qa.events.observation import Coverage, CoverageStatus
from xihevideo_causal_qa.events.provider_projection import (
    ProjectionCommit,
    ProjectionContext,
    ProjectionResult,
    ProjectionStatus,
    ProviderStatus,
    RawProviderArtifact,
    project_provider_payload,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.storage.object_store import ObjectStorePort


@runtime_checkable
class ProjectionRepositoryPort(Protocol):
    def load_projection_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> ProjectionResult | None: ...

    def save_projection(
        self,
        projection: ProjectionResult,
        idempotency_key: str,
    ) -> ProjectionResult: ...


class VideoAnalysisService:
    def __init__(
        self,
        object_store: ObjectStorePort,
        repository: ProjectionRepositoryPort,
    ) -> None:
        if not isinstance(object_store, ObjectStorePort):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "video analysis requires an object-store port",
            )
        if not isinstance(repository, ProjectionRepositoryPort):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "video analysis requires a projection repository port",
            )
        self._object_store = object_store
        self._repository = repository

    def process_provider_artifact(
        self,
        artifact: RawProviderArtifact,
        context: ProjectionContext,
    ) -> ProjectionCommit:
        self._validate_binding(artifact, context)
        self._object_store.put(artifact.reference.storage_key, artifact.payload)
        try:
            payload = artifact.decode()
        except ContractError:
            projection = ProjectionResult.create(
                context=context,
                provider_status=ProviderStatus.FAILED_TERMINAL,
                status=ProjectionStatus.PROJECTION_INVALID,
                coverage=Coverage(
                    ranges=(context.mapping.global_range,),
                    gap_ranges=(context.mapping.global_range,),
                    status=CoverageStatus.UNRESOLVED,
                    provenance=("projection:invalid-json",),
                ),
                reason_codes=("projection_invalid",),
            )
        else:
            projection = project_provider_payload(
                artifact.provider_name,
                payload,
                context,
            )
        return self._commit_projection(artifact, projection)

    def persist_artifact_and_projection(
        self,
        artifact: RawProviderArtifact,
        projection: ProjectionResult,
    ) -> ProjectionCommit:
        if not isinstance(artifact, RawProviderArtifact) or not isinstance(
            projection, ProjectionResult
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact persistence requires typed raw and projection contracts",
            )
        if artifact.reference.artifact_id != projection.artifact_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "projection references another raw provider artifact",
                details={"reason_code": "projection_artifact_mismatch"},
            )
        self._object_store.put(artifact.reference.storage_key, artifact.payload)
        return self._commit_projection(artifact, projection)

    def _commit_projection(
        self,
        artifact: RawProviderArtifact,
        projection: ProjectionResult,
    ) -> ProjectionCommit:
        existing = self._repository.load_projection_by_idempotency_key(
            artifact.idempotency_key
        )
        if existing is not None:
            if existing.digest() != projection.digest():
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "projection idempotency key refers to different immutable content",
                    details={"reason_code": "projection_idempotency_conflict"},
                )
            return ProjectionCommit.create(
                existing,
                artifact.idempotency_key,
                idempotent_replay=True,
                committed_at=datetime.now(timezone.utc),
            )
        saved = self._repository.save_projection(
            projection,
            artifact.idempotency_key,
        )
        if not isinstance(saved, ProjectionResult) or saved.digest() != projection.digest():
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "projection repository returned divergent content",
                details={"reason_code": "projection_commit_mismatch"},
            )
        return ProjectionCommit.create(
            saved,
            artifact.idempotency_key,
            idempotent_replay=False,
            committed_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _validate_binding(
        artifact: RawProviderArtifact,
        context: ProjectionContext,
    ) -> None:
        if not isinstance(artifact, RawProviderArtifact) or not isinstance(
            context, ProjectionContext
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "provider processing requires typed artifact and context contracts",
            )
        mismatched = tuple(
            name
            for name, expected, actual in (
                ("artifact_id", artifact.reference.artifact_id, context.raw_artifact_ref.artifact_id),
                ("provider_name", artifact.provider_name, context.provider_name),
                (
                    "source_schema_version",
                    artifact.source_schema_version,
                    context.source_schema_version,
                ),
            )
            if expected != actual
        )
        if mismatched:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "raw provider artifact differs from the frozen projection context",
                details={"mismatched_fields": mismatched},
            )


__all__ = ["ProjectionRepositoryPort", "VideoAnalysisService"]
