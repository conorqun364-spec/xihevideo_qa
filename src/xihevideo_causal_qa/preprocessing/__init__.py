"""One-pass scan, segmentation, and preprocessing contracts."""

from xihevideo_causal_qa.preprocessing.contracts import (
    AnalysisWindow,
    BoundaryDecision,
    BoundaryDecisionKind,
    CoverageValidation,
    MotionPeakGroup,
    MotionPeakMethod,
    MotionSample,
    PREPROCESSING_SCHEMA_DIGEST,
    PREPROCESSING_SCHEMA_VERSION,
    ProcessingShard,
    ScanManifest,
    ScanStatus,
    Segment,
    SegmentPlan,
    ShardStatus,
    scan_config_hash,
)


def __getattr__(name: str) -> object:
    if name in {
        "PreparedVideo",
        "PreprocessingCheckpoint",
        "PreprocessingPipeline",
        "PreprocessingResult",
        "StageReadiness",
    }:
        from xihevideo_causal_qa.preprocessing import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AnalysisWindow",
    "BoundaryDecision",
    "BoundaryDecisionKind",
    "CoverageValidation",
    "MotionPeakGroup",
    "MotionPeakMethod",
    "MotionSample",
    "PREPROCESSING_SCHEMA_DIGEST",
    "PREPROCESSING_SCHEMA_VERSION",
    "PreparedVideo",
    "PreprocessingCheckpoint",
    "PreprocessingPipeline",
    "PreprocessingResult",
    "ProcessingShard",
    "ScanManifest",
    "ScanStatus",
    "Segment",
    "SegmentPlan",
    "ShardStatus",
    "StageReadiness",
    "scan_config_hash",
]
