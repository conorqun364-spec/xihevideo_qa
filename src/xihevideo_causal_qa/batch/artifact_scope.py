from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ErrorCode
from .contracts import require, validate_work_scope
from .orphan_gc import OrphanCandidate, ReconcileReport, reconcile_orphans


def component(value):
    return sha256_digest(value).split(":")[1]


@dataclass(frozen=True, slots=True)
class ArtifactScope:
    prefix: str
    idempotency_key: str

    def key(self, name):
        require(isinstance(name, str) and bool(name) and name not in (".", "..")
                and "/" not in name and "\\" not in name and ":" not in name,
                "artifact name must be a single safe component")
        return self.prefix + name


def artifact_scope_for(item, attempt_id):
    parts = (item.tenant_id, item.scope.organization_id, item.video_id, item.revision_id,
             item.policy.digest(), item.shard_id, item.stage, item.stage_version,
             item.input_digest, item.generation, attempt_id)
    return ArtifactScope("scheduler/" + "/".join(component(value) for value in parts) + "/", item.idempotency_key)


def validate_artifacts(claim, artifacts, *, inherited=()):
    """Inherited refs must come from a repository-validated checkpoint."""
    scope = artifact_scope_for(claim.item, claim.attempt_id)
    keys = set()
    for artifact in artifacts:
        validate_work_scope(claim.item, artifact.scope)
        if artifact not in inherited:
            require(artifact.storage_key.startswith(scope.prefix), "artifact escaped attempt scope", ErrorCode.REVISION_MISMATCH)
            suffix = artifact.storage_key[len(scope.prefix):]
            require(scope.key(suffix) == artifact.storage_key, "unsafe artifact key")
        require(artifact.storage_key not in keys, "duplicate artifact key")
        keys.add(artifact.storage_key)
