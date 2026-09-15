from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Callable, Mapping, Protocol, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.frames.contracts import FrameSelectionBatch
from xihevideo_causal_qa.frames.strategy_registry import FrameStrategyRegistry
from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    ProcessingShard,
    ScanManifest,
    ScanStatus,
    SegmentPlan,
    scan_config_hash,
)
from xihevideo_causal_qa.providers.video_providers import (
    EffectiveStrategy,
    dispatch_frame_strategy,
)
from xihevideo_causal_qa.runtime.cancellation import (
    CancellationToken,
    release_resources,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
)


PIPELINE_VERSION = "preprocessing-pipeline-v1"
_STAGES = (
    "revision_validate",
    "lightweight_scan",
    "segment_plan",
    "shard_plan",
    "analysis_window",
    "frame_selection",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _freeze_stage_status(value: Mapping[str, str]) -> Mapping[str, str]:
    resolved = {str(key): str(item) for key, item in value.items()}
    if set(resolved).difference(_STAGES):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "preprocessing job contains an unknown stage",
        )
    return MappingProxyType(resolved)


@dataclass(frozen=True, slots=True)
class StageReadiness:
    job_id: str
    basic_ready: bool
    stage_status: Mapping[str, str]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("job_id", self.job_id)
        if not isinstance(self.basic_ready, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "basic_ready must be boolean",
            )
        object.__setattr__(self, "stage_status", _freeze_stage_status(self.stage_status))
        gaps = tuple(self.gap_ranges)
        if any(not isinstance(item, GlobalTimeSpan) for item in gaps):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing readiness gaps must use global time",
            )
        object.__setattr__(self, "gap_ranges", gaps)
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))


@dataclass(frozen=True, slots=True)
class PreprocessingJob:
    job_id: str
    original_video_revision_id: str
    policy_snapshot_id: str
    policy_hash: str
    status: str
    basic_ready: bool
    stage_status: Mapping[str, str]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    reason_codes: tuple[str, ...]
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "job_id",
            "original_video_revision_id",
            "policy_snapshot_id",
            "policy_hash",
            "status",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.basic_ready, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "basic_ready must be boolean")
        object.__setattr__(self, "stage_status", _freeze_stage_status(self.stage_status))
        object.__setattr__(self, "gap_ranges", tuple(self.gap_ranges))
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        if self.created_at.tzinfo is None or self.updated_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "preprocessing job timestamps must be timezone-aware",
            )

    @property
    def readiness(self) -> StageReadiness:
        return StageReadiness(
            job_id=self.job_id,
            basic_ready=self.basic_ready,
            stage_status=self.stage_status,
            gap_ranges=self.gap_ranges,
            reason_codes=self.reason_codes,
        )


@dataclass(frozen=True, slots=True)
class PreparedVideo:
    job_id: str
    revision: OriginalVideoRevision
    snapshot: ProcessingPolicySnapshot
    duration_ms: int

    def __post_init__(self) -> None:
        _require_text("job_id", self.job_id)
        if not isinstance(self.revision, OriginalVideoRevision) or not isinstance(
            self.snapshot, ProcessingPolicySnapshot
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "prepared video requires immutable revision and policy contracts",
            )
        if (
            isinstance(self.duration_ms, bool)
            or not isinstance(self.duration_ms, int)
            or self.duration_ms <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "prepared video duration must be positive",
            )


@dataclass(frozen=True, slots=True)
class PreprocessingCheckpoint:
    checkpoint_id: str
    job_id: str
    original_video_revision_id: str
    policy_hash: str
    manifest_digest: str
    plan_digest: str
    stage: str
    processed_shard_ordinals: tuple[int, ...]
    strategy_hash: str
    attempt: int
    artifact_refs: tuple[str, ...]
    checkpoint_digest: str
    created_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_id",
            "job_id",
            "original_video_revision_id",
            "policy_hash",
            "manifest_digest",
            "plan_digest",
            "stage",
            "strategy_hash",
            "checkpoint_digest",
        ):
            _require_text(name, getattr(self, name))
        ordinals = tuple(self.processed_shard_ordinals)
        if (
            any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in ordinals)
            or ordinals != tuple(sorted(set(ordinals)))
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "checkpoint shard ordinals must be sorted and unique",
            )
        object.__setattr__(self, "processed_shard_ordinals", ordinals)
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "checkpoint attempt must be a non-negative integer",
            )
        object.__setattr__(self, "artifact_refs", tuple(self.artifact_refs))
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "checkpoint timestamp must be timezone-aware",
            )

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        revision_id: str,
        policy_hash: str,
        manifest_digest: str,
        plan_digest: str,
        stage: str,
        processed_shard_ordinals: Sequence[int],
        strategy_hash: str,
        attempt: int,
        artifact_refs: Sequence[str],
    ) -> "PreprocessingCheckpoint":
        identity = {
            "job_id": job_id,
            "revision_id": revision_id,
            "policy_hash": policy_hash,
            "manifest_digest": manifest_digest,
            "plan_digest": plan_digest,
            "stage": stage,
            "processed_shard_ordinals": tuple(sorted(set(processed_shard_ordinals))),
            "strategy_hash": strategy_hash,
            "attempt": attempt,
            "artifact_refs": tuple(artifact_refs),
        }
        digest = sha256_digest(identity)
        return cls(
            checkpoint_id=f"preprocessing-checkpoint-{digest.split(':', 1)[1][:24]}",
            job_id=job_id,
            original_video_revision_id=revision_id,
            policy_hash=policy_hash,
            manifest_digest=manifest_digest,
            plan_digest=plan_digest,
            stage=stage,
            processed_shard_ordinals=tuple(sorted(set(processed_shard_ordinals))),
            strategy_hash=strategy_hash,
            attempt=attempt,
            artifact_refs=tuple(artifact_refs),
            checkpoint_digest=digest,
            created_at=_now(),
        )


@dataclass(frozen=True, slots=True)
class PreprocessingResult:
    job_id: str
    status: str
    manifest: ScanManifest | None
    segment_plan: SegmentPlan | None
    shards: tuple[ProcessingShard, ...]
    analysis_windows: tuple[AnalysisWindow, ...]
    frame_batches: tuple[FrameSelectionBatch, ...]
    checkpoint: PreprocessingCheckpoint
    readiness: StageReadiness


class PipelineRepository(Protocol):
    def load_scan_manifest(self, revision_id: str, scan_version: str, config_hash: str): ...
    def save_scan_manifest(self, manifest: ScanManifest): ...
    def save_segment_plan(self, plan: SegmentPlan): ...
    def save_processing_shards(self, segment_plan_id: str, shards: Sequence[ProcessingShard]): ...
    def save_analysis_windows(self, windows: Sequence[AnalysisWindow]): ...
    def save_frame_selection_batch(self, batch: FrameSelectionBatch): ...
    def create_preprocessing_job(self, job: PreprocessingJob): ...
    def update_preprocessing_job(self, job: PreprocessingJob): ...
    def load_preprocessing_job(self, job_id: str): ...
    def save_preprocessing_checkpoint(self, checkpoint: PreprocessingCheckpoint): ...
    def load_preprocessing_checkpoint(self, checkpoint_id: str): ...


class PreprocessingPipeline:
    def __init__(
        self,
        *,
        repository: PipelineRepository,
        revision_loader: Callable[[str], OriginalVideoRevision],
        policy_loader: Callable[[str], ProcessingPolicySnapshot],
        duration_loader: Callable[[str], int],
        scanner: Callable[[OriginalVideoRevision, ProcessingPolicySnapshot], ScanManifest],
        segment_planner: Callable[[ScanManifest, ProcessingPolicySnapshot, int], SegmentPlan],
        shard_planner: Callable[[SegmentPlan, int], tuple[ProcessingShard, ...]],
        window_builder: Callable[
            [Sequence[ProcessingShard], int, int, int],
            tuple[AnalysisWindow, ...],
        ],
        strategy_registry: FrameStrategyRegistry,
        curvestream_available: bool | Callable[[], bool] = True,
    ) -> None:
        self._repository = repository
        self._revision_loader = revision_loader
        self._policy_loader = policy_loader
        self._duration_loader = duration_loader
        self._scanner = scanner
        self._segment_planner = segment_planner
        self._shard_planner = shard_planner
        self._window_builder = window_builder
        self._strategy_registry = strategy_registry
        self._curvestream_available = curvestream_available

    def prepare_video_revision(
        self,
        revision_id: str,
        snapshot_id: str,
    ) -> PreparedVideo:
        revision = self._revision_loader(_require_text("revision_id", revision_id))
        snapshot = self._policy_loader(_require_text("snapshot_id", snapshot_id))
        duration_ms = self._duration_loader(revision.revision_id)
        identity = {
            "revision_id": revision.revision_id,
            "policy_snapshot_id": snapshot.policy_snapshot_id,
            "policy_hash": snapshot.config_hash,
            "pipeline_version": PIPELINE_VERSION,
        }
        job_id = f"preprocessing-job-{sha256_digest(identity).split(':', 1)[1][:24]}"
        now = _now()
        job = PreprocessingJob(
            job_id=job_id,
            original_video_revision_id=revision.revision_id,
            policy_snapshot_id=snapshot.policy_snapshot_id,
            policy_hash=snapshot.config_hash,
            status="pending",
            basic_ready=False,
            stage_status={stage: "pending" for stage in _STAGES},
            gap_ranges=(),
            reason_codes=(),
            created_at=now,
            updated_at=now,
        )
        self._repository.create_preprocessing_job(job)
        return PreparedVideo(job_id, revision, snapshot, duration_ms)

    def run_preprocessing(
        self,
        prepared: PreparedVideo,
        resume_from: PreprocessingCheckpoint | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> PreprocessingResult:
        if not isinstance(prepared, PreparedVideo):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "run_preprocessing requires a prepared video",
            )
        stage_status = {stage: "pending" for stage in _STAGES}
        reasons: list[str] = []
        manifest: ScanManifest | None = None
        plan: SegmentPlan | None = None
        shards: tuple[ProcessingShard, ...] = ()
        windows: tuple[AnalysisWindow, ...] = ()
        frame_batches: list[FrameSelectionBatch] = []
        artifact_refs: list[str] = []
        processed: set[int] = set()
        attempt = 0 if resume_from is None else resume_from.attempt + 1

        initial_resume_valid = resume_from is not None and all(
            (
                resume_from.job_id == prepared.job_id,
                resume_from.original_video_revision_id == prepared.revision.revision_id,
                resume_from.policy_hash == prepared.snapshot.config_hash,
            )
        )
        if resume_from is not None and not initial_resume_valid:
            reasons.append("checkpoint_invalidated")

        try:
            if cancellation_token is not None:
                cancellation_token.guard_new_work()
            stage_status["revision_validate"] = "succeeded"
            scan_version = str(prepared.snapshot.settings.get("scan_version", "scan-v1"))
            manifest = self._repository.load_scan_manifest(
                prepared.revision.revision_id,
                scan_version,
                scan_config_hash(prepared.snapshot),
            )
            if manifest is None:
                manifest = self._scanner(prepared.revision, prepared.snapshot)
                manifest.validate_for(prepared.revision, prepared.snapshot)
                manifest = self._repository.save_scan_manifest(manifest)
            else:
                manifest.validate_for(prepared.revision, prepared.snapshot)
            stage_status["lightweight_scan"] = (
                "succeeded" if manifest.status is ScanStatus.SUCCEEDED else manifest.status.value
            )

            if cancellation_token is not None:
                cancellation_token.guard_new_work()
            plan = self._segment_planner(manifest, prepared.snapshot, prepared.duration_ms)
            self._repository.save_segment_plan(plan)
            stage_status["segment_plan"] = (
                "succeeded" if plan.status == "ready" else plan.status
            )
            shard_duration_ms = int(
                prepared.snapshot.settings.get("shard_duration_ms", 120_000)
            )
            shards = self._shard_planner(plan, shard_duration_ms)
            self._repository.save_processing_shards(plan.segment_plan_id, shards)
            stage_status["shard_plan"] = "succeeded"
            before_ms = int(
                prepared.snapshot.settings.get("analysis_context_before_ms", 0)
            )
            after_ms = int(
                prepared.snapshot.settings.get("analysis_context_after_ms", 0)
            )
            windows = self._window_builder(
                shards,
                before_ms,
                after_ms,
                prepared.duration_ms,
            )
            if len(windows) != len(shards):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "each processing shard requires one analysis window",
                    details={"reason_code": "analysis_window_coverage_invalid"},
                )
            self._repository.save_analysis_windows(windows)
            stage_status["analysis_window"] = "succeeded"

            requested = str(prepared.snapshot.settings["frame_sampling_method"])
            availability = (
                self._curvestream_available()
                if callable(self._curvestream_available)
                else self._curvestream_available
            )
            strategy, effective = dispatch_frame_strategy(
                requested,
                prepared.snapshot,
                registry=self._strategy_registry,
                curvestream_available=bool(availability),
            )
            manifest_digest = manifest.digest()
            plan_digest = plan.digest()
            resume_valid = initial_resume_valid and resume_from is not None and all(
                (
                    resume_from.manifest_digest == manifest_digest,
                    resume_from.plan_digest == plan_digest,
                    resume_from.strategy_hash == effective.effective_profile_hash,
                )
            )
            if resume_from is not None and initial_resume_valid and not resume_valid:
                reasons.append("checkpoint_invalidated")
            if resume_valid and resume_from is not None:
                processed.update(resume_from.processed_shard_ordinals)
                artifact_refs.extend(resume_from.artifact_refs)

            for shard, window in zip(shards, windows):
                if shard.ordinal in processed:
                    continue
                if cancellation_token is not None:
                    cancellation_token.guard_new_work()
                try:
                    batch = strategy.extract(window, prepared.snapshot, manifest)
                    batch = self._apply_effective_strategy(batch, effective)
                    self._repository.save_frame_selection_batch(batch)
                except Exception:
                    if (
                        cancellation_token is not None
                        and cancellation_token.cancel_requested
                    ):
                        raise
                    stage_status["frame_selection"] = "failed"
                    reasons.append(f"shard_failed:{shard.ordinal}")
                    checkpoint = self._checkpoint(
                        prepared=prepared,
                        manifest_digest=manifest_digest,
                        plan_digest=plan_digest,
                        stage="frame_selection",
                        processed=processed,
                        strategy_hash=effective.effective_profile_hash,
                        attempt=attempt,
                        artifact_refs=artifact_refs,
                    )
                    return self._finish(
                        prepared=prepared,
                        status="incomplete",
                        stage_status=stage_status,
                        gaps=manifest.gap_ranges,
                        reasons=reasons,
                        manifest=manifest,
                        plan=plan,
                        shards=shards,
                        windows=windows,
                        frame_batches=frame_batches,
                        checkpoint=checkpoint,
                    )
                processed.add(shard.ordinal)
                frame_batches.append(batch)
                artifact_refs.append(batch.frame_selection_batch_id)
                self._repository.save_preprocessing_checkpoint(
                    self._checkpoint(
                        prepared=prepared,
                        manifest_digest=manifest_digest,
                        plan_digest=plan_digest,
                        stage="frame_selection",
                        processed=processed,
                        strategy_hash=effective.effective_profile_hash,
                        attempt=attempt,
                        artifact_refs=artifact_refs,
                    )
                )

            stage_status["frame_selection"] = "succeeded"
            reasons.extend(plan.reason_codes)
            reasons = list(dict.fromkeys(reasons))
            basic_ready = (
                manifest.status is ScanStatus.SUCCEEDED
                and not manifest.gap_ranges
                and plan.exhaustive_ready
                and len(processed) == len(shards)
                and all(stage_status[stage] == "succeeded" for stage in _STAGES)
            )
            status = "succeeded" if basic_ready else "incomplete"
            checkpoint = self._checkpoint(
                prepared=prepared,
                manifest_digest=manifest_digest,
                plan_digest=plan_digest,
                stage="frame_selection",
                processed=processed,
                strategy_hash=effective.effective_profile_hash,
                attempt=attempt,
                artifact_refs=artifact_refs,
            )
            return self._finish(
                prepared=prepared,
                status=status,
                stage_status=stage_status,
                gaps=manifest.gap_ranges,
                reasons=reasons,
                manifest=manifest,
                plan=plan,
                shards=shards,
                windows=windows,
                frame_batches=frame_batches,
                checkpoint=checkpoint,
                basic_ready=basic_ready,
            )
        except ContractError as exc:
            if cancellation_token is None or not cancellation_token.cancel_requested:
                raise
            release_resources(cancellation_token)
            stage_status["frame_selection"] = "cancelled"
            reasons.append(exc.code.value)
            checkpoint = self._checkpoint(
                prepared=prepared,
                manifest_digest=manifest.digest() if manifest is not None else "sha256:unavailable",
                plan_digest=plan.digest() if plan is not None else "sha256:unavailable",
                stage="frame_selection",
                processed=processed,
                strategy_hash="sha256:unavailable",
                attempt=attempt,
                artifact_refs=artifact_refs,
            )
            return self._finish(
                prepared=prepared,
                status="cancelled",
                stage_status=stage_status,
                gaps=manifest.gap_ranges if manifest is not None else (),
                reasons=reasons,
                manifest=manifest,
                plan=plan,
                shards=shards,
                windows=windows,
                frame_batches=frame_batches,
                checkpoint=checkpoint,
            )

    def resume_preprocessing(
        self,
        job_id: str,
        checkpoint_id: str,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> PreprocessingResult:
        job = self._repository.load_preprocessing_job(job_id)
        checkpoint = self._repository.load_preprocessing_checkpoint(checkpoint_id)
        prepared = self.prepare_video_revision(
            job.original_video_revision_id,
            job.policy_snapshot_id,
        )
        return self.run_preprocessing(
            prepared,
            resume_from=checkpoint,
            cancellation_token=cancellation_token,
        )

    def preprocessing_readiness(self, job_id: str) -> StageReadiness:
        return self._repository.load_preprocessing_job(job_id).readiness

    @staticmethod
    def _apply_effective_strategy(
        batch: FrameSelectionBatch,
        effective: EffectiveStrategy,
    ) -> FrameSelectionBatch:
        if effective.fallback_reason is None:
            return batch
        checkpoint_identity = sha256_digest(
            {
                "source_checkpoint_identity": batch.checkpoint_identity,
                "effective_profile_hash": effective.effective_profile_hash,
                "fallback_reason": effective.fallback_reason,
            }
        )
        batch_id = "frame-batch-" + sha256_digest(
            {
                "source_batch_id": batch.frame_selection_batch_id,
                "checkpoint_identity": checkpoint_identity,
            }
        ).split(":", 1)[1][:24]
        return replace(
            batch,
            frame_selection_batch_id=batch_id,
            requested_strategy_name=effective.requested_strategy_name,
            effective_strategy_name=effective.effective_strategy_name,
            strategy_profile_hash=effective.effective_profile_hash,
            fallback_reason=effective.fallback_reason,
            checkpoint_identity=checkpoint_identity,
            provenance=(
                *batch.provenance,
                f"fallback:{effective.fallback_reason}",
                f"dispatch-checkpoint:{effective.checkpoint_identity}",
            ),
        )

    def _checkpoint(
        self,
        *,
        prepared: PreparedVideo,
        manifest_digest: str,
        plan_digest: str,
        stage: str,
        processed: set[int],
        strategy_hash: str,
        attempt: int,
        artifact_refs: Sequence[str],
    ) -> PreprocessingCheckpoint:
        return PreprocessingCheckpoint.create(
            job_id=prepared.job_id,
            revision_id=prepared.revision.revision_id,
            policy_hash=prepared.snapshot.config_hash,
            manifest_digest=manifest_digest,
            plan_digest=plan_digest,
            stage=stage,
            processed_shard_ordinals=tuple(sorted(processed)),
            strategy_hash=strategy_hash,
            attempt=attempt,
            artifact_refs=tuple(dict.fromkeys(artifact_refs)),
        )

    def _finish(
        self,
        *,
        prepared: PreparedVideo,
        status: str,
        stage_status: Mapping[str, str],
        gaps: Sequence[GlobalTimeSpan],
        reasons: Sequence[str],
        manifest: ScanManifest | None,
        plan: SegmentPlan | None,
        shards: Sequence[ProcessingShard],
        windows: Sequence[AnalysisWindow],
        frame_batches: Sequence[FrameSelectionBatch],
        checkpoint: PreprocessingCheckpoint,
        basic_ready: bool = False,
    ) -> PreprocessingResult:
        self._repository.save_preprocessing_checkpoint(checkpoint)
        existing = self._repository.load_preprocessing_job(prepared.job_id)
        job = replace(
            existing,
            status=status,
            basic_ready=basic_ready,
            stage_status=dict(stage_status),
            gap_ranges=tuple(gaps),
            reason_codes=tuple(dict.fromkeys(reasons)),
            updated_at=_now(),
        )
        self._repository.update_preprocessing_job(job)
        return PreprocessingResult(
            job_id=prepared.job_id,
            status=status,
            manifest=manifest,
            segment_plan=plan,
            shards=tuple(shards),
            analysis_windows=tuple(windows),
            frame_batches=tuple(frame_batches),
            checkpoint=checkpoint,
            readiness=job.readiness,
        )


__all__ = [
    "PIPELINE_VERSION",
    "PreparedVideo",
    "PreprocessingCheckpoint",
    "PreprocessingJob",
    "PreprocessingPipeline",
    "PreprocessingResult",
    "StageReadiness",
]
