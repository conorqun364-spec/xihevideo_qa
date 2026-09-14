from __future__ import annotations

import json
from datetime import datetime, timezone

from xihevideo_causal_qa.events.provider_projection import (
    ProjectionContext,
    ProjectionResult,
    RawProviderArtifact,
)
from xihevideo_causal_qa.media.timeline import (
    AnalysisWindowMapping,
    LocalTimeSpan,
    TimelineContext,
)
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ScopeContext,
    TimeBasis,
)
from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind,
    ArtifactRef,
)


NOW = datetime(2026, 9, 14, 9, 0, tzinfo=timezone.utc)
CHECKSUM = "sha256:" + "b" * 64


def make_revision() -> OriginalVideoRevision:
    return OriginalVideoRevision(
        revision_id="revision-projection-1",
        video_id="video-projection-1",
        source_checksum=CHECKSUM,
        media_fingerprint="sha256:projection-media",
        timeline_version="timeline-projection-v1",
        provenance=("upload:projection-source",),
    )


def make_mapping() -> AnalysisWindowMapping:
    return AnalysisWindowMapping(
        physical_segment_id="segment-projection-1",
        context=TimelineContext(
            "revision-projection-1",
            CHECKSUM,
            "timeline-projection-v1",
        ),
        local_range=LocalTimeSpan(0, 10_040, TimeBasis.ANALYSIS_WINDOW_LOCAL),
        global_range=GlobalTimeSpan(179_520, 189_560),
        timestamp_mapping_version="pts-stream-copy-v1",
        policy_config_hash="sha256:projection-policy",
    )


def make_artifact_ref(storage_key: str = "evidence/provider/action-1.json") -> ArtifactRef:
    scope = ScopeContext(
        tenant_id="tenant-1",
        organization_id="org-1",
        video_id="video-projection-1",
        source_checksum=CHECKSUM,
        revision_id="revision-projection-1",
        timeline_version="timeline-projection-v1",
        provenance=("scope:projection",),
    )
    return ArtifactRef.create(
        kind=ArtifactKind.EVIDENCE,
        scope=scope,
        storage_key=storage_key,
        content_digest="sha256:raw-provider-artifact",
        size_bytes=256,
        media_type="application/json",
        source_refs=("analysis-window:window-projection-1",),
        provenance=("provider:action",),
        created_at=NOW,
    )


def make_context(
    *,
    provider_name: str = "action",
    source_schema_version: str = "provider-v2",
    artifact_ref: ArtifactRef | None = None,
) -> ProjectionContext:
    return ProjectionContext(
        provider_name=provider_name,
        revision=make_revision(),
        mapping=make_mapping(),
        processing_shard_id="shard-projection-1",
        analysis_window_id="window-projection-1",
        physical_segment_id="segment-projection-1",
        requested_start_ms=180_000,
        requested_end_ms=189_560,
        actual_first_pts_ms=179_520,
        actual_last_pts_ms=189_560,
        timeline_origin_ms=179_520,
        source_timebase="1/90000",
        source_model=f"{provider_name}-model",
        model_version="2.1.0",
        source_schema_version=source_schema_version,
        raw_artifact_ref=artifact_ref or make_artifact_ref(),
        provenance=(f"provider:{provider_name}",),
        created_at=NOW,
    )


def make_raw_artifact(
    payload: dict[str, object],
    *,
    provider_name: str = "action",
    idempotency_key: str = "projection-request-1",
) -> RawProviderArtifact:
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    reference = make_artifact_ref(f"evidence/provider/{idempotency_key}.json")
    return RawProviderArtifact(
        reference=reference,
        provider_name=provider_name,
        source_schema_version="provider-v2",
        payload=encoded,
        idempotency_key=idempotency_key,
    )


class RecordingProjectionRepository:
    def __init__(self, *, failures_remaining: int = 0) -> None:
        self.failures_remaining = failures_remaining
        self.by_key: dict[str, ProjectionResult] = {}
        self.save_calls = 0

    def load_projection_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> ProjectionResult | None:
        return self.by_key.get(idempotency_key)

    def save_projection(
        self,
        projection: ProjectionResult,
        idempotency_key: str,
    ) -> ProjectionResult:
        self.save_calls += 1
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise TimeoutError("injected database timeout")
        self.by_key[idempotency_key] = projection
        return projection
