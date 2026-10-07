from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.preprocessing.contracts import ProcessingShard
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import (
    ProcessingPolicySnapshot, ScopeContext, validate_revision_scope,
)


class ResourceClass(str, Enum):
    GPU = "gpu"
    CPU = "cpu"
    IO = "io"
    FFMPEG = "ffmpeg"
    ASR = "asr"
    VLM = "vlm"


ACTIVE = frozenset({ExecutionStatus.PENDING, ExecutionStatus.RUNNING, ExecutionStatus.FAILED_RETRYABLE})
TERMINAL = frozenset(set(ExecutionStatus) - ACTIVE)


def require(condition: bool, message: str, code=ErrorCode.CONTRACT_INVALID):
    if not condition:
        raise ContractError(code, message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def positive(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def aware(value):
    require(isinstance(value, datetime) and value.tzinfo is not None, "timestamp must be timezone aware")
    return value.timestamp()


def validate_transition(previous, following):
    allowed = {
        ExecutionStatus.PENDING: {ExecutionStatus.RUNNING, *TERMINAL},
        ExecutionStatus.RUNNING: {ExecutionStatus.FAILED_RETRYABLE, *TERMINAL},
        ExecutionStatus.FAILED_RETRYABLE: {ExecutionStatus.RUNNING, *TERMINAL},
    }
    require(following in allowed.get(previous, ()), "invalid work transition", ErrorCode.INVALID_PHASE_TRANSITION)


class _WorkIdentity:
    # Cache outside dataclass fields so persisted payloads and digests stay stable.
    __slots__ = ("_identity_digest",)


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkItem(_WorkIdentity):
    batch_id: str
    scope: ScopeContext
    policy: ProcessingPolicySnapshot
    shard_id: str
    stage: str
    stage_version: str
    input_digest: str
    deadline: datetime
    resources: Mapping[str, int]
    dependencies: tuple[str, ...] = ()
    priority: int = 0
    max_attempts: int = 3
    retry_safe: bool = False
    generation: str | None = None
    runtime_run_id: str | None = None

    def __post_init__(self):
        require(isinstance(self.scope, ScopeContext) and isinstance(self.policy, ProcessingPolicySnapshot),
                "work requires frozen scope and policy")
        for name in ("batch_id", "shard_id", "stage", "stage_version", "input_digest"):
            require(text(getattr(self, name)), f"{name} must be nonempty")
        aware(self.deadline)
        require(positive(self.max_attempts), "max_attempts must be positive")
        require(isinstance(self.priority, int) and not isinstance(self.priority, bool), "priority must be integer")
        require(isinstance(self.retry_safe, bool), "retry_safe must be boolean")
        require(bool(self.resources) and all(k in ResourceClass._value2member_map_ and positive(v)
                                           for k, v in self.resources.items()), "invalid resource requirements")
        require(all(text(v) for v in self.dependencies) and len(set(self.dependencies)) == len(self.dependencies),
                "dependencies must be unique work ids")
        for value in (self.generation, self.runtime_run_id):
            require(value is None or text(value), "optional identifiers must be nonempty")
        object.__setattr__(self, "resources", freeze_value(dict(self.resources)))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "_identity_digest", idempotency_key_for(self))

    @property
    def tenant_id(self):
        return self.scope.tenant_id

    @property
    def video_id(self):
        return self.scope.video_id

    @property
    def revision_id(self):
        return self.scope.revision_id

    @property
    def policy_snapshot_id(self):
        return self.policy.policy_snapshot_id

    @property
    def idempotency_key(self):
        return self._identity_digest

    @property
    def work_id(self):
        return "work-" + self.idempotency_key.split(":")[1]


def idempotency_key_for(item):
    return sha256_digest({"scope": item.scope, "policy": item.policy,
                          "shard": item.shard_id, "stage": item.stage,
                          "stage_version": item.stage_version, "input": item.input_digest,
                          "generation": item.generation})


def validate_work_scope(item, scope):
    validate_revision_scope(scope, item.scope)


def make_work_item(*, batch_id, scope, policy, shard: ProcessingShard, stage, **values):
    require(isinstance(shard, ProcessingShard), "expected ProcessingShard")
    return WorkItem(batch_id=batch_id, scope=scope, policy=policy,
                    shard_id=shard.processing_shard_id, stage=stage, **values)


@dataclass(frozen=True, slots=True)
class PublicationRequest:
    scope: ScopeContext
    expected_active: str | None
    required_stages: tuple[str, ...]
    required_work_ids: tuple[str, ...]
    generation: str | None = None

    def __post_init__(self):
        require(isinstance(self.scope, ScopeContext), "publication requires scope")
        for name in ("required_stages", "required_work_ids"):
            values = tuple(getattr(self, name))
            require(bool(values) and all(text(v) for v in values) and len(set(values)) == len(values),
                    f"{name} must be nonempty and unique")
            object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class BatchRequest:
    batch_id: str
    items: tuple[WorkItem, ...]
    publications: tuple[PublicationRequest, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "publications", tuple(self.publications))
        require(text(self.batch_id) and bool(self.items), "batch must contain work")
        require(all(isinstance(w, WorkItem) and w.batch_id == self.batch_id for w in self.items),
                "work belongs to another batch")
        by_id = {w.work_id: w for w in self.items}
        require(len(by_id) == len(self.items), "duplicate work identity")
        for work in self.items:
            for dependency in work.dependencies:
                require(dependency in by_id, "unknown dependency")
                validate_work_scope(by_id[dependency], work.scope)
                require(by_id[dependency].policy == work.policy, "dependency policy mismatch")
        remaining = {w.work_id: set(w.dependencies) for w in self.items}
        while remaining:
            ready = {key for key, deps in remaining.items() if not deps}
            require(bool(ready), "cyclic work dependencies")
            remaining = {key: deps - ready for key, deps in remaining.items() if key not in ready}
        require(len({p.scope.digest() for p in self.publications}) == len(self.publications),
                "duplicate publication scope")
        for publication in self.publications:
            require(set(publication.required_work_ids) <= by_id.keys(), "unknown required work")
            required = [by_id[key] for key in publication.required_work_ids]
            for work in required:
                validate_work_scope(work, publication.scope)
                require(work.generation == publication.generation, "generation mismatch")
            require(set(publication.required_stages) == {w.stage for w in required}, "missing required stage")
            # A caller cannot omit another shard of a declared required stage.
            expected = {w.work_id for w in self.items if w.scope == publication.scope
                        and w.stage in publication.required_stages}
            require(expected == set(publication.required_work_ids), "missing required shard")


@dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerLimits:
    max_running: int = 8
    max_per_tenant: int = 4
    max_per_video: int = 2
    max_per_shard: int = 1
    queue_capacity: int = 1000
    capacities: Mapping[str, int] = field(default_factory=lambda: {"cpu": 4})
    tenant_weights: Mapping[str, int] = field(default_factory=dict)
    lease_seconds: float = 30
    starvation_seconds: float = 60

    def __post_init__(self):
        for name in ("max_running", "max_per_tenant", "max_per_video", "max_per_shard", "queue_capacity"):
            require(positive(getattr(self, name)), f"{name} must be positive")
        require(bool(self.capacities) and all(k in ResourceClass._value2member_map_ and positive(v)
                                            for k, v in self.capacities.items()), "invalid capacities")
        require(all(text(k) and positive(v) for k, v in self.tenant_weights.items()), "invalid weights")
        for value in (self.lease_seconds, self.starvation_seconds):
            require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0, "invalid duration")
        object.__setattr__(self, "capacities", freeze_value(dict(self.capacities)))
        object.__setattr__(self, "tenant_weights", freeze_value(dict(self.tenant_weights)))


@dataclass(frozen=True, slots=True)
class WorkRecord:
    item: WorkItem
    status: ExecutionStatus
    attempt: int
    version: int
    reason: str | None
    output_digest: str | None


@dataclass(frozen=True, slots=True)
class BatchRun:
    batch_id: str
    status: ExecutionStatus
    counts: Mapping[str, int]
    publication_states: tuple[str, ...] = ()
