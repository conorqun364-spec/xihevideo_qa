# Complete Application Implementation Plan

> **For agentic workers:** Use subagent-driven-development or executing-plans. The user authorized implementation and reuse of adjacent model configuration; proceed through implementation and verification in this session.

**Goal:** Deliver a runnable standalone video analysis and causal QA application, including browser UI, HTTP API, real media/model adapters, persistent jobs and evidence, deployment configuration and end-to-end verification.

**Architecture:** FastAPI serves the workspace UI and a same-origin API. The application composes existing revisions, preprocessing, evidence, Milvus, scheduler and QueryEngine services. Provider adapters call configured real services; missing providers yield explicit degraded or failed states, never synthetic success.

**Tech Stack:** Python 3.11+, FastAPI/Uvicorn, HTTPX, FFmpeg/ffprobe, Pillow, existing SQLite repositories and Milvus SDK; disk and optional S3 object storage; browser ES modules with local Lucide assets.

## Global Constraints

- Independent project at E:/code/my/_code/xihevideo_causal_qa; reference projects remain read-only.
- Preserve the user's three modified root files; work in the existing isolated worktree and integrate without reverting their edits.
- Secrets load server-side from environment or explicitly configured reference dotenv files; never log or return them, and never commit live credentials.
- Existing QueryEngine remains answer authority. No production imports from tests, no fake vectors or model outputs in the application.
- Existing migrations remain immutable. The coordinator owns 0010_application.sql and app API contracts.
- Bind local development to loopback; require authentication before external bind. Validate uploads, filenames, byte/duration limits, scope, and media range requests.
- Persist jobs and query history; interrupted work recovers or reports a retryable interruption, never remains silently running forever.
- UI: Chinese operational workspace with video library, job progress, player, timestamped evidence, question/answer history and provider status; no marketing page.
- Production rollout still requires environment evidence and named human signoffs. Do not manufacture these approvals.

## Design and Alternatives

The chosen thin application layer preserves the verified core and provides a complete user workflow. A CLI-only wrapper would leave video and evidence interaction awkward. Importing an adjacent application would violate independent ownership and reintroduce a second answer loop. Persistent original media and immutable evidence are shared through storage ports; API IDs never expose filesystem paths. Real-provider failures are stored as failures with retry actions, while the library's conservative answer gates remain active.

## Task 1: Real Provider and Media Adapters

Files: app/settings.py, app/providers.py, app/media.py; tests/app/test_settings.py, test_providers.py, test_media.py.

Interfaces: Settings.from_env() resolves local defaults and reference configuration. ModelClient(settings) exposes chat(messages, *, model=None, json_mode=False), embed(texts), transcribe(path), health(). MediaProcessor(settings) exposes probe(path), frames(path, directory, *, interval_seconds=2, max_frames=120), audio(path, output), with typed metadata/frame records and checked subprocess timeouts.

- [x] Write and run failing tests for secret-free configuration, real endpoint payloads/errors, corrupted media and real FFmpeg timestamp extraction.
- [x] Implement bounded HTTP and subprocess calls; pin source timestamps, preserve error identity and cancellation boundaries.
- [x] Verify with synthetic real media and adjacent real provider health/small calls.

## Task 2: Durable Object Storage

Files: storage/filesystem_store.py, storage/s3_store.py; tests/storage/test_filesystem_store.py, test_s3_store.py.

Interfaces: FileSystemObjectStore(root) and S3ObjectStore(...) implement put/read/delete; file store additionally exposes path_for(key). FileSystemArtifactStore(objects, media_repository) implements runtime ArtifactStorePort using the existing artifact metadata and lease contracts.

- [x] Test traversal, symlinks, immutable collisions, atomic writes, integrity verification, missing objects, and durable replay. Two symlink tests remain skipped on Windows without creation privileges.
- [x] Implement disk and S3 providers with bounded IO and no metadata deletion.
- [x] Validate with real disk storage and optional local S3 integration.

## Task 3: Application State and Ingestion

Files: app/repository.py, app/ingestion.py, app/jobs.py, migrations/0010_application.sql; tests/app/test_repository.py, test_ingestion.py, test_jobs.py.

Application records: video(id, name, storage_key, duration_ms, status, created_at, revision_id, metadata), job(id, video_id, kind, status, stage, progress, error, created_at, updated_at), evidence(id, video_id, start_ms, end_ms, description, thumbnail_url, modality), query(id, video_id, question, status, answer, citations, gaps, created_at, run_id).

- [x] Test persistent upload/job creation, deduplicated retries, cancellation and restart recovery before implementation.
- [x] Bind real FFmpeg/provider outputs to existing revision, evidence and index APIs. Use bounded scheduling; publish only complete generations.
- [x] Verify real uploaded media produces persisted PTS evidence and Milvus retrieval after restart.

## Task 4: Query Composition and API

Files: app/query_service.py, app/api.py, app/__main__.py, app/__init__.py; tests/app/test_api.py, test_query_service.py.

API: GET /api/status; GET/POST /api/videos (multipart files); GET /api/videos/{id}; GET /api/videos/{id}/media; GET /api/videos/{id}/evidence; POST /api/videos/{id}/analyze; GET /api/jobs; POST /api/jobs/{id}/cancel; GET/POST /api/videos/{id}/queries (question JSON); GET /api/queries/{id}; GET /api/artifacts/{id}; POST /api/session; DELETE /api/session.

Responses: lists use {items: [...]}; upload returns {items: [...]}; analysis returns a job; query creation returns a persisted query (poll until terminal). Status returns {status, version, providers, active_jobs, storage, authentication_required}. Errors use {detail: readable string, code: stable string}.

- [x] Test HTTP validation, authentication, video streaming/ranges, cross-record isolation, missing provider failures and query history/replay.
- [x] Compose real localization, verification, directional evidence and embedding facades through existing AgentService/QueryEngine. Render only audited answer claims and cited intervals. Model semantic accuracy still requires deployment-data evaluation.
- [x] Add startup/shutdown resource lifecycle, one-command CLI and packaged UI assets.

## Task 5: Browser Workspace

Files: app/static/index.html, app/static/app.js, app/static/styles.css, app/static/vendor/*; UI smoke tests outside core package.

- [x] Build responsive video library/workspace with upload/dropzone, progress, retry/cancel, player, evidence thumbnails/timestamps, question composer/history and actual provider status.
- [x] Support empty/loading/failure/disabled states and accessible labeled controls. All actions call the API above; no fabricated results.
- [x] Verify real upload/query flows plus desktop/mobile screenshots, console errors, overflow and evidence seeking.

## Task 6: Deployment and Delivery

Files: pyproject.toml, .gitignore, README.md, .env.example, deploy/Dockerfile, deploy/compose.application.yaml, scripts/start.ps1, scripts/stop.ps1, reports/application-verification.md.

- [x] Install and lock runtime dependencies, package UI/migrations and add local startup/check/stop commands.
- [x] Run full regression and live Milvus, real provider ingestion/query, restart/replay, API authentication and browser workflows.
- [x] Review source for secrets, unused fake paths, unhandled task failures and production deployment assumptions; fix findings.
- [x] Integrate into root, retain user edits, start the actual application and provide its verified URL.

## Acceptance

A browser user can upload a real video, monitor or cancel processing, reload without losing it, play video, inspect timestamped evidence, submit a question, read an audited answer or explicit evidence gap, and revisit query history. The server starts with documented configuration, validates dependencies, and exposes truthful health. Missing model services cannot masquerade as finished analysis. Automated and real-service evidence is archived separately from release authorization.

## Acceptance Evidence

Final root regression: **1893 passed, 2 skipped** with real PostgreSQL, Milvus
and S3 configured. Root code includes application commit `d2bfefc` plus final
cancellation, smoke and operational fixes. The exact local verification,
restart/cold-cache results, known model/disk limitations and machine startup
command are recorded in `reports/application-verification.md`.
Production release remains pending target-environment evidence and named signoffs.
