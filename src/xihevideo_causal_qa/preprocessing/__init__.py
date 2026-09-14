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
    "ProcessingShard",
    "ScanManifest",
    "ScanStatus",
    "Segment",
    "SegmentPlan",
    "ShardStatus",
    "scan_config_hash",
]
