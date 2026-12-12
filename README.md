# xihevideo_causal_qa

Standalone video analysis and causal QA application with a browser workspace,
FastAPI server, durable background jobs, real model/media adapters and the
contract-driven XiheVideo + XiHeRAG causal QA runtime.

## Start the Application

Python 3.11+, [uv](https://docs.astral.sh/uv/) and FFmpeg/ffprobe are required.
Vectors are stored locally in SQLite + sqlite-vec; normal startup needs no Docker
or Milvus server. Embeddings still come from the configured remote model service.
Configure a vision chat service and text embedding service in
`.env` using `.env.example`. An optional agent service uses the same chat API;
model names must match the target service's catalog.

```powershell
uv sync --extra dev
uv run xihevideo serve --config-file .env
```

Open [the video workspace](http://127.0.0.1:8765). Upload one or more videos,
start analysis, inspect timestamped evidence, and ask a question. Processing and
query history persist in `data/`. Answers distinguish supported observations,
evidence gaps and uncertain boundaries. No sample answers or local fake vectors
are used when model services are unavailable.

New application answers are composed by the agent model from the original
question, source descriptions, verified observations, timestamps and evidence
gaps. The model chooses the prose; the application preserves it without fixed
answer sentences. Evidence-insufficiency explanations also come from the model;
timeouts, cancellation and service errors remain operational messages. The
generation prompt and response are retained with the query, citations still
resolve to verified sources, and reopening history does not call the model.
Generation adds one model request, measured as `query.answer_generation`.
Low-level core callers without an `answer_generator` port retain the legacy
renderer for compatibility; the browser/API application always binds the model.

New video analysis samples at 3 frames per second (one source frame per
1/3-second bucket), without stretching the interval to fit a 120-frame limit.
Timestamps remain original source PTS: low-frame-rate or variable-frame-rate
videos can have uneven intervals or fewer frames; no synthetic frames are added.
Model captioning still runs in batches of four images. Compared with the former
one-frame-per-two-seconds setting, analysis and index size can grow roughly sixfold.
Re-run analysis for previously indexed videos to build the denser evidence;
existing query history is not rewritten. Query-time first-occurrence verification
retains its separate bounded source-frame scan.

The production frame selector can be changed before analysis with
`XIHE_FRAME_SAMPLING_METHOD=curvestream`. `curvestream` uses motion and curvature
features from the decoded source frames, records its state and thresholds in
selection provenance, and is available in the local preprocessing registry.
Use `fps_change` for regular 3 FPS sampling throughout the video, including static
text and low-motion scenes. The local validation launcher uses this mode.
CurveStream v2 retains earlier accepted frames when its history queue rotates;
its final frame budget is distributed across timestamps, keeping the first and
last accepted frames when the budget is at least two. CurveStream remains an
adaptive selection and does not guarantee a sample in every 1/3-second bucket.
The updated strategy/profile versions invalidate v1 selection checkpoints.
Videos already indexed with v1 must be analysed again to replace their evidence
and active index; the source video and historical answers are preserved.

### Analysis Performance

Captioning keeps four source images per request and publishes results in source
order. `XIHE_CAPTION_CONCURRENCY=2` allows at most two in-flight caption requests
across this ingestion service, capped by `XIHE_MAX_WORKERS`. The configurable
range is 1-8; use 1 when the provider throttles concurrent requests. Cancellation
waits for submitted requests to finish before releasing scheduler resources.
Valid cached caption responses are reused on retry. Sampling density and
timestamp validation are unchanged.

`XIHE_EMBEDDING_BATCH_SIZE=32` batches text embeddings and vector writes (range
1-128, also bounded by 128 KiB of input text; an oversized input runs alone).
Existing matching local vectors are reused. Staging verifies individual vector
keys rather than repeatedly scanning an entire generation; final publication
still performs full reconciliation and compare-and-swap checks. The 65-input
regression fixture uses three embedding calls and three writes instead of 65.
This is a request-count reduction, not a measured end-to-end speedup guarantee.

Analysis jobs expose elapsed time and preparation, resource-wait, preprocessing,
caption, transcription and indexing durations. `model.vlm`, `model.asr`,
`model.embedding`, `media.process` and database timings identify lower-level
costs in `GET /api/jobs` diagnostics. Concurrent/parent timings overlap and must
not be summed as wall-clock time. Metrics persist in `analysis-metrics/` beside
the metadata database and contain no prompts, credentials or media arguments.

On local SQLite startup, abandoned application ingestion work is cancelled only
after exclusive application ownership and, for historical media stages without
process receipts, proof that the host rebooted after the last work/lease activity.
This covers custom-named executables; process names or expiry alone are not proof.
Existing job history and cancellation reasons are retained;
unrelated scheduler batches are not recovered. Mixed ownership or missing
termination proof fails closed. Uncertain failures within the same application
process are not automatically recovered on resubmission; restart is required,
and legacy media reservations from the same host boot remain blocked until
termination can be proven (a host restart supplies that proof). PostgreSQL stale-work recovery
requires authoritative previous-host termination proof and is not automated by
this local recovery path. GPU decoding and overlapping ASR with visual analysis
are not part of this optimization.

On Windows, `./scripts/start.ps1 -ConfigFile .env` installs the locked dependencies,
selects SQLite vectors, and runs the application in the current terminal.
The script's `-VectorBackend` option defaults to `sqlite` and overrides backend
values in the environment/configuration files. It does not start Docker or install
the Milvus extra in this mode.
Stop the application with Ctrl+C. An occupied port is reported; use `-Port 8766`
or another free port. This does not stop other projects or remove volumes.

For the opt-in query optimization, run:

    ./scripts/start-optimized.ps1 -ReuseReferenceConfig -Port 8766

Ordinary factual and time-location questions search the existing full-video index
first, then verify bounded source candidates with up to two requests in flight
and two candidates per batch. Unsuccessful retrieval can still trigger bounded
localization. First-occurrence, exhaustive and causal questions retain their
existing workflow and timeout budget. The optimized path has a 45-second model
call limit and a 180-second query budget; these are bounds, not latency guarantees.
Full-span ingestion and stored evidence remain unchanged. Add -LegacyQueryFlow
to the same launcher to use the previous query workflow after a service restart.
Wait for active jobs to finish before restarting. Per-query diagnostics next to
the metadata database include bounded stage timings and .calls.jsonl records
without prompts, credentials or images.

Loaded videos can be removed from the workspace using the current video's
Delete Video button. A confirmation names the selected video and explains that
its evidence, questions, and tasks will no longer be visible or reachable through
their application URLs. This is persistent workspace soft deletion: original
objects, vector/index data, and immutable audit history remain on disk. It does
not reclaim storage. DELETE /api/videos/{id} returns204 on success or repeated
removal,404 for an unknown ID, and409 while analysis/query work is pending or
running. Job admission is serialized with deletion. Previously admitted direct
model-tool invocations may finish with retained audit output but cannot restore
workspace visibility. Browser assets revalidate after feature updates.

For a background instance started by this project's script, use
`./scripts/stop.ps1 -Port 8765` (`-WhatIf` previews the target). It checks that the
listener runs this checkout's `xihevideo serve` command and refuses unrelated
processes. Ctrl+C is the graceful option; the stop script terminates the process,
and interrupted jobs are recovered on restart. Stored data are retained.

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

`check` validates executables, remote model catalogs and the selected vector store.
The default `sqlite_vec` health entry is shown as "本地向量数据库" in the workspace.
It remains unchecked until a real SQLite + sqlite-vec availability probe succeeds;
failures report `local_vector_database_unavailable` without exposing filesystem
paths or credentials. A healthy vector store does not assert that every remote
inference endpoint works. The smoke script uploads a
real video, waits for analysis, verifies streaming byte ranges and submits real
queries. It consumes the configured model service and retains the uploaded video.

## Configuration and Storage

- `XIHE_HOST=127.0.0.1`, `XIHE_PORT=8765`, `XIHE_DATA_DIR=data`.
- `XIHE_DATABASE_PATH` and `XIHE_OBJECTS_DIR` optionally place SQLite metadata
  and filesystem objects on a separate disk. Defaults remain under `data/`.
  Prefer SSD storage for metadata/audit writes. Stop the app and use a SQLite
  backup plus verified object copy before changing paths for existing data.
- `XIHE_MAX_WORKERS=2`, `XIHE_MAX_UPLOAD_BYTES=536870912`,
  `XIHE_MAX_DURATION_SECONDS=1800`, `XIHE_TIMEOUT=120`.
- `XIHE_MODEL_BASE_URL`, `XIHE_MODEL_API_KEY`, `XIHE_VLM_MODEL`,
  `XIHE_EMBEDDING_MODEL`, `XIHE_ASR_MODEL` configure real model services.
- `XIHE_AGENT_BASE_URL`, `XIHE_AGENT_API_KEY`, `XIHE_AGENT_MODEL` configure the
  optional separate proposal model. The runtime retains answer authority.
- `XIHE_VECTOR_BACKEND=sqlite` stores vectors in `data/vectors.sqlite3` by default.
  `XIHE_VECTOR_DATABASE_PATH` overrides that location independently of metadata;
  an empty value uses `XIHE_DATA_DIR/vectors.sqlite3`. SQLite + sqlite-vec performs
  exact vector search after scope and timestamp filtering. Back up this database
  along with application metadata and objects. Changing paths does not move data.
- `XIHE_VECTOR_BACKEND=milvus` explicitly selects the legacy backend and requires
  the `milvus` dependency extra and `XIHE_MILVUS_URI` (default
  `http://127.0.0.1:19530`). A legacy URI alone does not select Milvus.
- `XIHE_TLS_VERIFY=true` by default. Reference configurations may explicitly
  override this setting; install the deployment CA for production TLS.
- `XIHE_API_TOKEN` is mandatory for an external listener. Browser login uses an
  HttpOnly SameSite session cookie; scripts may use a Bearer token. Run one
  application process per local data directory; job ownership is fenced.

The default object store is a private filesystem directory. Immutable evidence,
raw provider responses and runtime artifacts carry content digests. Leases and
active references protect retained artifacts. Original uploads and derived
evidence are separated from application metadata.

Questions require a video with completed analysis. The workspace distinguishes
answers with sampling/precision limitations, unresolved evidence, and technical
service failures. Query status includes a live stage, elapsed time, and bounded
per-operation timings under `diagnostics`. Timings persist in `query-metrics/`
beside the database; nested operation timings overlap and must not be summed.

The query workflow opens the selected vector store when vector retrieval is needed.
The default uses the local SQLite file and never connects to Milvus. Embedding
generation and query embedding still call the configured remote embedding service.
Fixed workflow steps do not call the proposal model. Failed temporal/event
verification can trigger one bounded source-frame refinement (up to eight frames
in a 12-second window); explicit speech questions transcribe source audio.
New evidence remains scoped to its query, with original timestamps and frozen
replay dependencies. These bounded observations do not prove complete coverage,
unseen movement or event causes. Missing causal support remains unresolved.

For PostgreSQL metadata, install `uv sync --extra postgres` and set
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

This optional container deployment runs only the application, with SQLite vectors,
metadata and objects persisted in the `application-data` volume at `/data`.
It does not start etcd or Milvus; only the application port is exposed on loopback.
Production traffic still requires the release evidence described below.

### Existing Vector Indexes

Existing Milvus indexes are not automatically copied into the local database.
Finish active preprocessing/query jobs before migration and coordinate the service
restart separately. Preserve the current metadata, immutable evidence and old
Milvus volumes for recovery. With the same explicit model/storage configuration,
rebuild local indexes from retained evidence:

```powershell
$env:XIHE_VECTOR_BACKEND='sqlite'
uv run --no-sync xihevideo reindex-local --config-file .env
# Optional: rebuild one video.
uv run --no-sync xihevideo reindex-local --config-file .env --video-id VIDEO_ID
```

The command uses the current real embedding service, creates new reconciled
generations and publishes them only after validation. It does not connect to
Milvus or overwrite historical generations. It can be rerun to resume interrupted
work; retained original evidence and remote embedding availability are required.
Use the same `XIHE_VECTOR_DATABASE_PATH` for migration and the application.

Legacy Milvus remains an explicit compatibility option. On Windows,
`./scripts/start.ps1 -ConfigFile .env -VectorBackend milvus` installs the Milvus
extra and starts the legacy Docker stack. Add `-SkipMilvus` to use an already
managed server. The legacy-only `-EtcdDataDirectory` option selects the SSD bind
mount in `deploy/compose.milvus.ssd.yaml`; preserve and migrate existing etcd data
before changing that mount. These options are unnecessary for SQLite startup.

The existing `XiheVideo` and `XiHeRAG` repositories are read-only references.
This repository owns its package, tests, migration history, and implementation
documents.

## Migrated model tools

The XiheVideo model tools are available through authenticated application APIs:

- `GET /api/model-tools` lists tools, configured backends and the most recent invocation state in this process without loading heavyweight models. Actual upstream model IDs, when returned by the service, are recorded in each result's `inference_models`.
- `POST /api/videos/{video_id}/model-tools/{tool_name}` invokes a tool against an analyzed video. JSON accepts a bounded source-time interval, frame IDs, labels or question depending on the tool. Client filesystem paths and model overrides are rejected.
- `GET /api/videos/{video_id}/model-tool-results/{artifact_id}` replays the immutable result without inference.

Tools include object detection/tracking, vehicle features, plates, sensitive-content
classification, faces, traffic accidents, OCR, Slow R50 AVA person actions, VLM
clip analysis, ASR, transcript keywords, audio-energy peaks and temporal overlap
of prior audio/visual results. These outputs are observations; they do not acquire
the causal QA workflow's verification authority. Audio-energy peaks do not identify
specific sounds, and temporal overlap does not establish causality. Remote chat
implementations are identified in result provenance. The source project's object
detection, tracking and vehicle-feature adapters can use a vision/chat model;
their tool names alone do not prove a dedicated YOLO, ByteTrack or ReID model ran.
This migration exposes callable APIs. Automatic selection by the QA agent and
additional web controls are not part of this API migration.

For example, call object detection with `{"start_ms":0,"end_ms":6000,"max_frames":6}`
or actions with `{"start_ms":0,"end_ms":6000,"labels":["walk"]}`. One call covers
at most 12 seconds and 12 stored source frames; outputs keep actual frame PTS,
not the requested sampling timestamp. Action inference may decode additional
source frames inside the requested window. `transcribe_audio` accepts
`"backend":"local"` for Chinese Vosk; the default reuses the configured ASR
protocol, including the existing WebSocket adapter.

Install optional local inference dependencies with:

```powershell
uv sync --inexact --extra dev --extra postgres --extra s3 --extra local-models
./scripts/import-model-bundles.ps1 -SourceModelStore 'E:\code\my_code\XiheVideo\modelstore'
```

The importer copies and SHA-256-verifies the active AVA and Vosk bundles into
this project's ignored `modelstore/`. It preserves the source and refuses to
overwrite differing destination files. Runtime modules do not import the old
repository. Set `XIHE_MODEL_STORE_DIR` for another explicit model location;
OCR/chat endpoint options are documented in `.env.example`. Model configuration,
installed files and completed inference are separate states.

Run reproducible live checks with the explicit configuration files and an already
analyzed video (the command stores new observation artifacts but does not reindex it):

```powershell
uv run --no-sync python scripts/verify-model-tools.py --config .env --video-id VIDEO_ID --output reports/model-tools-live.json
```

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
vector operations use SQLite + sqlite-vec by default, with Milvus retained only
as an explicitly selected legacy backend. Metadata repositories
use SQLite by default, with an optional PostgreSQL adapter and immutable
filesystem/S3 media storage. Deployment-specific validation remains required
before production release.

All deployment flags default off. Local tests do not authorize a production
release: deployment evidence and architecture, operations, data and security
signoffs are checked by the release gate. See [rollout runbook](docs/rollout-runbook.md).

See `.superpowers/sdd/progress.md` for the verified implementation status.
The current local application results, restart commands and remaining production
requirements are in [the acceptance report](reports/application-verification.md).

## Storage And Metadata Maintenance

The local vector backend stores float32 vectors as BLOBs in
`data/vectors.sqlite3`, with scoped metadata for evidence lookup. The application
SQLite database stores video/revision records, exact source timestamps, evidence,
jobs, query history, and index publication manifests. Object storage contains
the source media, frames, and immutable JSON observation/provenance artifacts.
`analysis-metrics/*.json` and `query-metrics/*.json` are small, bounded timing
summaries; they do not store embeddings or replace the vector database.

New timestamp mappings use `original_pts_mapping.v2`: shared mapping metadata
and the complete timestamp list appear once per mapping group. Other rows contain
their own exact coordinates and a scope/content digest. The reader supports old
v1 groups and checks v2 group completeness and content before returning them.
This removes the old per-frame duplication of the complete timestamp list without
changing row identities, timestamps, evidence links, or migration checksums.

For existing SQLite metadata, stop the application and hold its canonical job
lock through backup, validation, and replacement. Back up metadata, vectors, and
objects. Build a separate candidate from the metadata backup:

```powershell
uv run --no-sync python scripts/compact-mapping-metadata.py --source BACKUP.sqlite3 --output CANDIDATE.sqlite3 --report REPORT.json
```

The tool opens the source read-only, refuses existing output/report files,
validates each conversion, compares all non-provenance values and table counts,
and runs integrity/foreign-key checks before and after VACUUM. It never activates
a candidate. Only a report with `status: validated` permits proceeding to an
offline replacement with the original and SQLite sidecars retained for rollback.
A failed candidate must not be activated. Retained backups still consume their
original disk space. Restart and verify ready videos and vector retrieval after
replacement. The tool is for SQLite only; it does not rewrite PostgreSQL data.

## Development

For the independent road vehicle/person detector dataset and training workflow,
see [the training runbook](training/road-detector/README.md). Start with
`python scripts/road-detector.py sources`; data preparation does not require a GPU.
Training uses a separate optional environment and does not activate a new application provider.

```powershell
uv sync --extra dev
uv run pytest -q
```

For legacy Milvus integration, use `uv sync --extra dev --extra milvus`, select
`XIHE_VECTOR_BACKEND=milvus`, and run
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
