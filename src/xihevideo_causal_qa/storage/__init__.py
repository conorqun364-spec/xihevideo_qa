"""Storage contracts and adapters."""

from xihevideo_causal_qa.storage.artifact_contracts import (
    ARTIFACT_SCHEMA_DIGEST,
    ARTIFACT_SCHEMA_VERSION,
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
    ArtifactRetentionReader,
    ArtifactRetentionSnapshot,
    ArtifactStorePort,
    CleanupReport,
)


def __getattr__(name: str) -> object:
    if name in {"InMemoryOccurrenceRepository", "OccurrenceRepository"}:
        from xihevideo_causal_qa.storage.occurrence_repository import (
            InMemoryOccurrenceRepository,
            OccurrenceRepository,
        )

        return {
            "InMemoryOccurrenceRepository": InMemoryOccurrenceRepository,
            "OccurrenceRepository": OccurrenceRepository,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ARTIFACT_SCHEMA_DIGEST",
    "ARTIFACT_SCHEMA_VERSION",
    "ArtifactKind",
    "ArtifactLease",
    "ArtifactRef",
    "ArtifactRetentionReader",
    "ArtifactRetentionSnapshot",
    "ArtifactStorePort",
    "CleanupReport",
    "InMemoryOccurrenceRepository",
    "OccurrenceRepository",
]
