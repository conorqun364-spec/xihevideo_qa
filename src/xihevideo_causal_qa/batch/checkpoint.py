from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping
import math

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef
from .contracts import WorkItem, require, text, validate_work_scope


@dataclass(frozen=True, slots=True, kw_only=True)
class StageResult:
    output_digest: str
    state: Mapping[str, Any] = field(default_factory=dict)
    artifacts: tuple[ArtifactRef, ...] = ()
    coverage: float = 1.0
    next_state: str = "complete"
    generation: str | None = None

    def __post_init__(self):
        require(text(self.output_digest) and text(self.next_state), "stage result requires digest and next state")
        require(isinstance(self.coverage, (int, float)) and math.isfinite(self.coverage)
                and 0 <= self.coverage <= 1, "invalid coverage")
        require(isinstance(self.state, Mapping), "checkpoint state must be a mapping")
        require(all(isinstance(a, ArtifactRef) for a in self.artifacts), "expected ArtifactRef")
        object.__setattr__(self, "state", freeze_value(dict(self.state)))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))


@dataclass(frozen=True, slots=True)
class Checkpoint:
    checkpoint_id: str
    work_id: str
    scope_digest: str
    input_digest: str
    stage_version: str
    policy_digest: str
    attempt_id: str
    state: Mapping[str, Any]
    artifacts: tuple[ArtifactRef, ...]
    coverage: float
    next_state: str
    created_at: datetime
    schema_version: str = "1"

    def __post_init__(self):
        object.__setattr__(self, "state", freeze_value(dict(self.state)))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))

    def digest(self):
        return sha256_digest(self)


def resume_stage(checkpoint: Checkpoint, current_scope: WorkItem):
    work = current_scope
    require(checkpoint.schema_version == "1" and checkpoint.work_id == work.work_id
            and checkpoint.scope_digest == work.scope.digest()
            and checkpoint.input_digest == work.input_digest
            and checkpoint.stage_version == work.stage_version
            and checkpoint.policy_digest == work.policy.digest(),
            "checkpoint scope/schema is stale", ErrorCode.REVISION_MISMATCH)
    for artifact in checkpoint.artifacts:
        validate_work_scope(work, artifact.scope)
    return work
