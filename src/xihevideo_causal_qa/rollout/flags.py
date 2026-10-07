from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


@dataclass(frozen=True, slots=True)
class FeatureFlags:
    progressive_indexing_enabled: bool = False
    hybrid_video_retrieval_enabled: bool = False
    progressive_causal_qa_enabled: bool = False
    causal_media_enrichment_enabled: bool = False
    new_scheduler_enabled: bool = False

    def __post_init__(self):
        if any(type(value) is not bool for value in asdict(self).values()):
            raise ValueError("feature flags must be booleans")

    def to_mapping(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RolloutPolicy:
    version: str
    flags: FeatureFlags = FeatureFlags()
    tenant_allowlist: tuple[str, ...] = ()
    percentage: float = 0
    emergency_off: bool = False
    salt: str = "xihevideo-canary-v1"

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("rollout policy version required")
        if not isinstance(self.flags, FeatureFlags) or type(self.emergency_off) is not bool:
            raise ValueError("invalid rollout flags")
        if (isinstance(self.percentage, bool) or not isinstance(self.percentage, (int, float))
                or not math.isfinite(self.percentage) or not 0 <= self.percentage <= 100):
            raise ValueError("canary percentage must be in [0,100]")
        if isinstance(self.tenant_allowlist, str) or any(
            not isinstance(item, str) or not item.strip() for item in self.tenant_allowlist
        ):
            raise ValueError("tenant allowlist must contain tenant identities")
        if not isinstance(self.salt, str) or not self.salt:
            raise ValueError("canary salt required")
        object.__setattr__(self, "tenant_allowlist", tuple(sorted(set(self.tenant_allowlist))))


@dataclass(frozen=True, slots=True)
class RolloutContext:
    request_id: str
    scope: ScopeContext
    base_index_revision: str
    index_generations: tuple[str, ...]
    policy_version: str
    flags: FeatureFlags
    selected: bool
    bucket: int
    reason: str

    def __post_init__(self):
        if type(self.selected) is not bool or not isinstance(self.flags, FeatureFlags):
            raise ValueError("rollout context requires boolean selection and typed flags")
        # Every consumer, including the query bridge, sees only effective flags.
        if not self.selected:
            object.__setattr__(self, "flags", FeatureFlags())
        object.__setattr__(self, "index_generations", tuple(self.index_generations))

    def digest(self) -> str:
        return sha256_digest(self)


def resolve_rollout_context(
    policy: RolloutPolicy | None, *, request_id: str, scope: ScopeContext,
    base_index_revision: str, index_generations: tuple[str, ...], paused: bool = False,
) -> RolloutContext:
    if not isinstance(scope, ScopeContext) or not isinstance(request_id, str) or not request_id:
        raise ValueError("rollout requires trusted scope and request id")
    if not isinstance(base_index_revision, str) or not base_index_revision:
        raise ValueError("rollout requires a frozen base index revision")
    if isinstance(index_generations, str) or not index_generations or any(
        not isinstance(g, str) or not g for g in index_generations
    ):
        raise ValueError("rollout requires frozen index generations")
    if type(paused) is not bool:
        raise ValueError("paused must be boolean")
    if policy is not None and not isinstance(policy, RolloutPolicy):
        raise ValueError("rollout requires a typed server policy")
    available = policy is not None
    policy = policy or RolloutPolicy("unavailable")
    identity = (policy.salt, scope.tenant_id, scope.organization_id, scope.video_id, request_id)
    bucket = int(sha256_digest(identity).split(":")[1][:16], 16) % 10_000
    selected = (available and not paused and not policy.emergency_off
                and scope.tenant_id in policy.tenant_allowlist and bucket < policy.percentage * 100)
    reason = ("flag_service_unavailable" if not available else "rollout_paused" if paused else
              "emergency_off" if policy.emergency_off else "canary_selected" if selected else
              "outside_canary")
    return RolloutContext(request_id, scope, base_index_revision, tuple(index_generations),
                          policy.version, policy.flags if selected else FeatureFlags(),
                          selected, bucket, reason)
