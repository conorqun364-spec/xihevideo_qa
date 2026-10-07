# xihevideo_causal_qa

Standalone implementation of the contract, causal tool facade, media timeline,
and agent runtime layers defined by the XiheVideo + XiHeRAG phased causal QA
architecture.

The existing `XiheVideo` and `XiHeRAG` repositories are read-only references.
This repository owns its package, tests, migration history, and implementation
documents.

## Delivery scope

- Batch 0: standalone implementation-document paths and migration ownership.
- Batch 1: Phase 0 contracts and baseline fixtures.
- Batch 2: Phase 1 causal tool pool, Phase 3A media timeline, and Phase 4A runtime.
- Batch 3: Phase 3B one-pass preprocessing, smart segmentation, checkpointed
  analysis windows, and explicit `fps_change`/`curvestream` frame strategies.
- Batch 4: Phase 3C evidence projection, append-only observations, occurrence
  aggregation, stale revisions, canonical events, and coverage-aware semantics.
- Batch 5: Phase 3D Milvus indexes, scoped ANN, generation manifests, reconciliation,
  publication CAS, independent Query/Seed retrieval and dynamic candidate selection.
- Batch 6: Phase 2 ReAct through the existing QueryEngine, localization-first,
  verification, one fallback, directional evidence and code-owned answer gates.
- Batch 7: Phase 4B bounded multi-video scheduling, fenced leases, tenant fairness,
  backpressure, retries, cancellation, checkpoint recovery and publication gates.
- Batch 8: Phase 5 frozen canary flags, isolated shadow runs, release evidence,
  metric gates, reversible publication, rollback and protected cleanup.

Phase 3C exposes a storage-to-query adapter that issues only fresh, confirmed
occurrences through the root-issued Phase 2 verification authority. Production
vector operations use Milvus with no local vector fallback. Metadata repositories
currently use the local SQLite adapter. Production PostgreSQL and media object
storage adapters must be supplied and validated before release.

All deployment flags default off. Local tests do not authorize a production
release: deployment evidence and architecture, operations, data and security
signoffs are checked by the release gate. See [rollout runbook](docs/rollout-runbook.md).

See `.superpowers/sdd/progress.md` for the verified implementation status.

## Development

```powershell
uv sync --extra dev
uv run pytest -q
```

For Milvus integration, use `uv sync --extra dev --extra milvus` and
`docker compose -f deploy/compose.milvus.yaml up -d`. The local stack binds
Milvus to `127.0.0.1:19530`; real encoder and artifact providers remain explicit.

## Query Entry Point

`AgentService(..., query_config=QueryConfig(...), rollout_policy_provider=...)`
freezes a server-owned rollout decision when `start_run(...)` reserves and starts
a run. Bind `TrustedQueryContext` to the exact `service.query_engine(run_id).snapshot`
and root-issued localization authorities, then call
`service.run_query(run_id, context, ports=QueryPorts(...))`.

The facade instances passed in `QueryPorts` must also be registered in the
existing `CausalFacadeExecutor`. For embedding, compose
`EmbeddingFacade(index_runtime.for_snapshot(snapshot,
seed_authority=context.localization_seed_authority), adaptive_policy)`.
The legacy handler retains its return protocol when causal routing is disabled.
Missing flag configuration fails closed; running queries keep their frozen flags.

`services.batch_service.BatchService` freezes per-scope rollout contexts before
submitting work to `VideoBatchScheduler`. Multi-video batches pass a mapping from
scope digest to context. Index work additionally requires the indexing flag.
Use `IndexPublicationPort(index_runtime)` to publish only after all required stages
and shards complete. Recovery reads durable publication receipts without repeating
an uncertain CAS. Stage/provider implementations remain explicit `VideoWorker`
adapters with scoped artifacts, cancellation and idempotency.

The causal answer contract is now version `2.1.0`. The Phase 0 report and fixtures
remain immutable at `2.0.0`; the compatibility tests verify the explicit upgrade.
