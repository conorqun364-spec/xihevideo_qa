# Rollout Runbook

## Prepare

1. Run `uv sync --extra dev --extra milvus` and the full pytest suite.
2. Apply packaged migrations to a disposable metadata database first. Verify an
   upgrade from 0005, repeated application, checksums and foreign keys.
3. Start the local Milvus stack with
   `docker compose -f deploy/compose.milvus.yaml up -d`. Ports bind to localhost.
   This local integration stack uses Milvus-managed local storage and etcd;
   it does not configure production media object storage or production hosting.
   Enable the isolated live test with `$env:XIHE_TEST_MILVUS_URI='http://127.0.0.1:19530'`
   and `uv run pytest tests/indexing/test_live_milvus.py -q`. If the shell uses a
   proxy, include `127.0.0.1,localhost` in `no_proxy` and `no_grpc_proxy` for that
   process. The smoke creates a unique collection and removes only that collection.
4. Configure the real Milvus client and production encoder/artifact providers.
   Index a staging generation; reconcile every vector key/digest/contract/scope
   against metadata; verify loaded/queryable collection and ANN prefilters.
5. Complete the staging checks in `docs/superpowers/plans/phases/release-checklist.md`.
   PostgreSQL metadata and deployment-specific object storage require their own
   environment validation; the local SQLite suite cannot substitute for them.

## Shadow and Canary

Use `ShadowRunner` with a trusted factory that composes repositories and engines
from its disposable workspace. Do not capture production write repositories in
that factory. Its object-store wrapper confines writes to `shadow/<digest>/`.
Provider clients may be shared only when read-only and independently budgeted.
Shadow reports are redacted metadata artifacts and never user-visible answers.

Use `build_shadow_revision` and `backfill_revisions` with immutable build IDs.
Reusing a successful build ID returns its stored trace; an interrupted build
requires a new attempt identity. Compare source, timeline, coverage, counts,
PTS error and lineage before staging publication.

Freeze `CanaryController.resolve_rollout_context` once per request. Set tenant
allowlist and percentage explicitly; keep flags independently controlled. Attach
the context digest to query audit. Run `evaluate_window` on complete, recent
metrics. Missing telemetry pauses expansion; safety degradation triggers rollback.
Only `publish` with verified artifacts and candidate-bound human signatures may
invoke the index publication port. Providers must implement server-side CAS.

`AgentService` accepts `query_config` and `rollout_policy_provider`. Its registered
QueryEngine uses the rollout checkpoint saved at run creation, including after
service reconstruction. Call `service.run_query(run_id, trusted_context, ports=...)`;
the context must hold that engine's exact snapshot. A missing or failing flag
provider selects the legacy path. A global emergency-off affects new runs only.

## Rollback

1. Call `RollbackController.rollback_active_revision` with a unique operation ID,
   audited operator/reason, expected current revision and previously validated target.
2. The controller durably pauses new requests and freezes the suspect generation
   before calling the restore port. Existing query snapshots stay unchanged.
3. Check the stored result: `restored` confirms the old pointer; `manual_reconcile`
   keeps traffic paused. Do not force an unconditional pointer overwrite.
4. If the process stopped after issuing CAS, read the actual active pointer and
   audit before deciding a new operation. Never replay an uncertain CAS blindly.
5. Retain old occurrence/evidence/trace and all generations referenced by running
   or historical queries. Re-enable through a newly validated, reviewed rollout.

## Cleanup

Scheduler lease expiry requests resource revocation; it does not prove that a
worker or provider has stopped. Inspect `BatchRepository.cleanup_reservations()`
and use a trusted resource manager through `confirm_lease_revocation` to release
abandoned capacity only after termination is confirmed. A live owner heartbeats
cleanup separately and acknowledges termination after awaiting child finalizers.
Never extend the original execution deadline to keep cleanup alive, or reset a
retry's execution budget. Quarantined cleanup remains held without confirmation.

`repair_orphan_artifacts` defaults to dry-run. Its cleanup port must atomically
recheck active references, historical answer dependencies and live leases at
deletion time, and may delete only unreferenced derived artifacts. The controller
does not delete canonical metadata. Review reconciliation output before executing
cleanup; do not remove Docker volumes containing evidence needed for audit.
