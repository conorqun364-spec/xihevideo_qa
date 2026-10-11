# xihevideo_causal_qa

Standalone video analysis and causal QA application with a browser workspace,
FastAPI server, durable background jobs, real model/media adapters and the
contract-driven XiheVideo + XiHeRAG causal QA runtime.

## Start the Application

Python 3.11+, [uv](https://docs.astral.sh/uv/), FFmpeg/ffprobe and Docker Desktop
are required. Configure a vision chat service and text embedding service in
`.env` using `.env.example`. An optional agent service uses the same chat API;
model names must match the target service's catalog.

```powershell
uv sync --extra dev --extra milvus
docker compose -p xihevideo-causal-qa-test -f deploy/compose.milvus.yaml up -d --wait
$env:no_proxy='127.0.0.1,localhost'
$env:no_grpc_proxy='127.0.0.1,localhost'
uv run xihevideo serve --config-file .env
```

Open [the video workspace](http://127.0.0.1:8765). Upload one or more videos,
start analysis, inspect timestamped evidence, and ask a question. Processing and
query history persist in `data/`. Answers distinguish supported observations,
evidence gaps and uncertain boundaries. No sample answers or local fake vectors
are used when model services are unavailable.

On Windows, `./scripts/start.ps1 -ConfigFile .env` installs the locked dependencies,
starts the local Milvus stack, and runs the application in the current terminal.
Stop the application with Ctrl+C. An occupied port is reported; use `-Port 8766`
or another free port. This does not stop other projects or remove volumes.

For a background instance started by this project's script, use
`./scripts/stop.ps1 -Port 8765` (`-WhatIf` previews the target). It checks that the
listener runs this checkout's `xihevideo serve` command and refuses unrelated
processes. Ctrl+C is the graceful option; the stop script terminates the process,
and interrupted jobs are recovered on restart. Milvus and stored data are retained.

Etcd requires low-latency durable writes. When Docker's disk is on an HDD,
`-EtcdDataDirectory C:/path/to/dedicated-etcd` selects the optional SSD bind
mount in `deploy/compose.milvus.ssd.yaml`; vectors remain in the Docker volume.
For existing data, stop this project's stack and copy `/etcd` from its stopped
container into that directory before switching mounts. Keep the old volume for
rollback. Do not point the override at an empty directory for an existing index.

Existing XiheVideo/XiHeRAG server configuration can be explicitly reused without
copying credentials:

```powershell
$env:XIHE_AGENT_MODEL='deepseek-flash' # Use a model actually served by your endpoint.
$env:XIHE_ASR_PROTOCOL='websocket'
$env:XIHE_ASR_MODEL='asr-wss'
./scripts/start.ps1 -ReuseReferenceConfig
```

The reference option reads `E:/code/my_code/XiHeRAG/.env` and
`E:/code/my_code/XiheVideo/.env`, in that order. Use `--config-file` repeatedly for
other locations. Environment variables override files, and `XIHE_` application
names take precedence over legacy names within a layer. The generic application
never searches other projects for credentials automatically.
The startup script also loads the project's optional `.env` after reference files
and before explicitly supplied `-ConfigFile` files.

```powershell
uv run xihevideo check --config-file .env
uv run python scripts/smoke_application.py path/to/video.mp4 --question "When does the event occur?"
```

`check` validates executables and remote model catalogs/Milvus connectivity; it
does not assert that every inference endpoint works. The smoke script uploads a
real video, waits for analysis, verifies streaming byte ranges and submits real
queries. It consumes the configured model service and retains the uploaded video.

## Configuration and Storage

- `XIHE_HOST=127.0.0.1`, `XIHE_PORT=8765`, `XIHE_DATA_DIR=data`.
- `XIHE_MAX_WORKERS=2`, `XIHE_MAX_UPLOAD_BYTES=536870912`,
  `XIHE_MAX_DURATION_SECONDS=1800`, `XIHE_TIMEOUT=120`.
- `XIHE_MODEL_BASE_URL`, `XIHE_MODEL_API_KEY`, `XIHE_VLM_MODEL`,
  `XIHE_EMBEDDING_MODEL`, `XIHE_ASR_MODEL` configure real model services.
- `XIHE_AGENT_BASE_URL`, `XIHE_AGENT_API_KEY`, `XIHE_AGENT_MODEL` configure the
  optional separate proposal model. The runtime retains answer authority.
- `XIHE_MILVUS_URI=http://127.0.0.1:19530`; vectors remain in Milvus.
- `XIHE_TLS_VERIFY=true` by default. Reference configurations may explicitly
  override this setting; install the deployment CA for production TLS.
- `XIHE_API_TOKEN` is mandatory for an external listener. Browser login uses an
  HttpOnly SameSite session cookie; scripts may use a Bearer token. Run one
  application process per local data directory; job ownership is fenced.

The default object store is a private filesystem directory. Immutable evidence,
raw provider responses and runtime artifacts carry content digests. Leases and
active references protect retained artifacts. Original uploads and derived
evidence are separated from application metadata.

For PostgreSQL, install `uv sync --extra milvus --extra postgres` and set
`XIHE_DATABASE_URL` to the connection string. Startup applies the separate
PostgreSQL baseline, checks its source migration hashes and takes an exclusive
application ownership lock. This backend keeps the existing repository contracts
and deliberately serializes write transactions; it does not claim distributed
worker deployment or unrestricted SQLite SQL compatibility.

For S3-compatible storage, install `--extra s3`, set `XIHE_OBJECT_STORE=s3`,
`XIHE_S3_ENDPOINT`, `XIHE_S3_BUCKET`, and credentials through the corresponding
`XIHE_S3_*` variables or the standard AWS credential chain. The bucket must exist
and support conditional immutable writes. Source/media materialization uses a
private local cache for FFmpeg and HTTP Range; cache misses fetch durable objects
from S3. Do not use the cache as the sole backup of metadata.

ASR defaults to OpenAI-compatible audio transcription. Select
`XIHE_ASR_PROTOCOL=websocket` and `XIHE_ASR_MODEL=asr-wss` for the adjacent
service's WebSocket protocol at `/v1/ws`, with
`XIHE_ASR_BASE_URL`, `XIHE_ASR_ENDPOINT_PATH`, `XIHE_ASR_PROTOCOL_MODEL` and
`XIHE_ASR_LANGUAGE` for deployment differences. Missing transcription is recorded
as an explicit audio coverage gap; it never becomes invented transcript text.

For a container deployment, populate `.env`, supply `XIHE_API_TOKEN`, then run:

```powershell
docker compose --env-file .env -f deploy/compose.application.yaml up -d --build
```

The application, etcd and Milvus use persistent named volumes. Only the application
port is exposed on loopback. The Docker recipe is a deployable local stack;
production traffic still requires the release evidence described below.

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
use SQLite by default, with an optional PostgreSQL adapter and immutable
filesystem/S3 media storage. Deployment-specific validation remains required
before production release.

All deployment flags default off. Local tests do not authorize a production
release: deployment evidence and architecture, operations, data and security
signoffs are checked by the release gate. See [rollout runbook](docs/rollout-runbook.md).

See `.superpowers/sdd/progress.md` for the verified implementation status.
The current local application results, restart commands and remaining production
requirements are in [the acceptance report](reports/application-verification.md).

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
