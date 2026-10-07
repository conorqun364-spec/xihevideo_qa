# Release Checklist

This is an executable release contract, not a record of production approval.
`rollout.release.validate_release_candidate` rejects missing, failed, stale,
wrong-commit, or wrong-environment evidence. `CanaryController.publish` additionally
checks artifact contents through the configured verifier, target scope/generation,
fresh rollout metrics, pause state, and the publication CAS result.

Each evidence artifact must identify the release commit, environment, timestamp,
scope, input fixture/version, command, and actual result. Required check IDs are:

- phase0_4_tests
- occurrence_matrix_18
- react_trace
- migration_upgrade
- postgres_metadata
- milvus_live
- object_storage
- scoped_ann
- manifest_cas
- query_seed
- failure_closed
- scheduler_recovery
- shadow_isolation
- canary_drill
- rollback_drill
- claim_provenance

Architecture, operations, data, and security sign-offs bind the candidate content
digest (including target scope and generation). Sign-offs from another commit or
candidate cannot be reused. Local fake-provider tests do not satisfy live Milvus,
PostgreSQL, object storage, or staging canary/rollback requirements.

Current implementation has a SQLite metadata adapter. A production PostgreSQL
adapter and deployment-specific storage/provider composition must be verified
before signing the corresponding live checks. Never run SQLite trigger DDL against
PostgreSQL or record an unexecuted environment check as passed.

The checked-in rollout configuration defaults every feature to off. This delivery
does not supply human signatures or enable production traffic.
