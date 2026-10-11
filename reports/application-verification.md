# Application Delivery Verification

Date: 2026-10-11. Checkout: `E:/code/my/_code/xihevideo_causal_qa`.

The standalone application is implemented and running locally at
<http://127.0.0.1:8765>. This is local acceptance evidence, not authorization
to deploy production traffic. The original three user-modified core files
remain separate from the application delivery changes.

## Delivered Workflow

- Chinese responsive workspace: upload, library, processing progress, cancel,
  retry, video playback, evidence thumbnails, timestamp seeking and QA history.
- FastAPI/CLI with bounded uploads, same-origin checks, optional local auth,
  mandatory external-bind auth, media ranges and redacted diagnostics.
- Real FFmpeg/ffprobe, VLM, embeddings, WebSocket ASR and ReAct model adapters.
  Model settings are read from explicitly selected reference files; no live
  credential is copied into tracked source or the browser.
- Persistent jobs, source revisions, original PTS, evidence/EventOccurrence,
  Milvus generation publication and the existing audited QueryEngine.
- SQLite/filesystem defaults plus PostgreSQL and S3 backends, immutable
  artifacts, restart recovery and frozen query/evidence replay.
- Windows startup/stop commands, container recipes, locked dependencies,
  packaged browser assets/migrations, release gates and rollback controls.

## Automated Evidence

| Verification | Result | Evidence |
| --- | --- | --- |
| Full root regression with real PostgreSQL, Milvus and S3 | **1893 passed, 2 skipped**, 443.28 seconds | `application-final-pytest.xml` |
| Cancellation and durable jobs after the internal-stop fix | 50 passed, 3 backend cases skipped in this focused run; later covered by the full live-backend suite | `application-cancellation-pytest.xml` |
| Smoke script distinguishes provider failure from valid evidence gaps | 3 passed; regressions failed before the fix | `tests/app/test_smoke_application.py` |
| Frontend contracts | 8 passed | `node --experimental-default-type=module --test tests/frontend/contracts.test.mjs` |
| Live desktop/mobile browser after restart | Actual playback/pause, 3 loaded thumbnails, seek to 2 seconds, no overflow, zero console errors | `screenshots/delivery-restart/desktop-ui-fixed.png`, `screenshots/delivery-restart/mobile-ui-fixed.png` |
| Packaging | Wheel and source distribution built; UI and all 12 SQL migration files included; no `.env` or `data/` members | `data/distribution/` (ignored) |
| Windows stop/start | Process preview, no-listener case, foreign-listener refusal, root stop and successful persistent replay | `scripts/stop.ps1`, private `data/application-final-state.json` |
| Secret exclusion | 476 prospective tracked files and both archives scanned against configured credential values, without printing them; no matches | Private `data/verification-temp/audit_delivery.py` |

The two final skips require Windows symlink-creation privileges. The only
pytest warning is the existing Starlette/httpx test-client deprecation. Test
temporary databases were on the C: SSD; PostgreSQL used a separate regression
database so it could not conflict with the application ownership lease.
The build also emits a setuptools license-table deprecation warning.

Independent ingestion/query/runtime review findings were closed before root
integration; their historical reports remain beside this one. The coordinator
reviewed the final cancellation, smoke, UI and operations diff. A further fresh
reviewer could not be started because of the session's agent limit; this last
pass is self-review plus the listed regression/live evidence. `git diff --check`
passed. The only unrelated dirty paths are the user's three preserved core files.

The private runner `data/verification-temp/run_final_regression.py` resolves
local test credentials without printing them. A portable rerun uses the
documented `XIHE_TEST_POSTGRES_URL`, `XIHE_TEST_MILVUS_URI`,
`XIHEVIDEO_TEST_S3_ENDPOINT`, `XIHEVIDEO_TEST_S3_BUCKET` and AWS credential
environment variables, then `python -m pytest -q`.

## Real Application and Storage

The root SQLite application processed video
`c4e99a55ad4c447f9529fef3f3f2ec08`: four evidence rows, playable HTTP 206 ranges,
and cited visual/temporal answers. Its history survived restart. Causal query
`91f24fb0a1274e7583f25ec5fe4b7c28` correctly remained unresolved with a complete
audit trace because the synthetic clip does not establish a causal explanation.
Its core execution status is `failed_terminal` with `candidate_unverified` and
partial verification gaps. This is retained refusal/failure evidence, not a
successful causal inference or a passing smoke-query result.

The spoken-audio fixture `3f8c54e8ff574a5c8beb5e3a75838a6d` initially hit
`database_unavailable` during heavy HDD activity. Its retained failure is
retryable. Retry job `7631f5a6a9a9407a89f78c0bef68cfc7` completed successfully.
No failure record was deleted or rewritten to claim success.
Its Chinese visual question `fdc30502932a4884a37dec7493cfd197` succeeded with a
green-square observation, an image/time citation and a complete `succeeded`
trace. Sampling and coarse-boundary limitations remain explicit.
The root stop/start operation then passed: the complete video/job lists, this
query and trace, the retained causal refusal, evidence rows and media-range hash
matched their pre-restart snapshot. There were no pending/running jobs at stop.
The stop command was also exercised on an unrelated HTTP listener and refused
it; that listener remained available. Private replay snapshot:
`data/application-final-state.json`.

A separate real application on port 8776 used PostgreSQL 17 and RustFS/S3
together. Video `b4145e1624404a71b764c035604f5b52` completed ingestion with
four evidence rows and three thumbnails. Query
`d795578899424301904ddeb75cd25382` and its complete execution trace succeeded.
After stopping this instance and moving its local object cache aside:

- Video, evidence, query, trace and job records matched their saved values.
- S3 restored the media cache; HTTP 206 bytes matched the previous SHA-256.
- All three thumbnails were fetched and matched their previous SHA-256 values.

Full local evidence is preserved in the ignored files
`data/storage-delivery-ssd/e2e-before-restart.json` and
`data/storage-delivery-ssd/e2e-after-restart.json`. The temporary verification
application was then stopped. Main port 8765 uses SQLite/filesystem, not this
test PostgreSQL schema.

## Machine Storage and Recovery

The authorized Docker migration retains images and data on
`E:/docker-data/disk/docker_data.vhdx`. Docker's original `wsl/disk` path is a
junction to that directory. The original approximately 17.1 GB virtual disk
is retained at
`C:/Users/hl/AppData/Local/Docker/wsl/disk.original-before-e-drive-migration`.
Do not remove the junction or the active disk as a cleanup operation.

E: is an HDD. Measured multi-second etcd fsync stalls caused Milvus lease loss
under disk contention. The current compose project
`xihevideo-causal-qa-final-clean` therefore keeps only etcd's small metadata
directory on the SSD at
`C:/Users/hl/AppData/Local/XiheVideo/etcd-final-clean`. Its previous volume is
preserved, and bulk Milvus vector data remains on E:. Both current containers
passed health checks after this change. The older stopped stack/volumes are
retained as recovery material. C: had approximately 11.3 GB free at final review.

The isolated PostgreSQL verification cluster also uses the SSD, on port 55434,
with its DSN in ignored `data/ssd-postgres.env`. Earlier test clusters and
failed HDD verification artifacts remain intact. Unrelated containers were
not removed.

## Run This Checkout

For this machine, the saved credential-free launcher selects the existing
compose project and SSD metadata automatically:

```powershell
Set-Location E:/code/my/_code/xihevideo_causal_qa
./data/start-local.ps1
```

Equivalent checked-in command:

```powershell
./scripts/start.ps1 -ReuseReferenceConfig `
  -MilvusProject xihevideo-causal-qa-final-clean `
  -EtcdDataDirectory C:/Users/hl/AppData/Local/XiheVideo/etcd-final-clean
```

The current instance already occupies port 8765. Stop an interactive instance
with Ctrl+C. For this checkout's background instance, use
`./scripts/stop.ps1 -Port 8765`; `-WhatIf` previews the verified process.
Process termination can interrupt jobs; durable recovery handles them on the
next start. The script refuses other programs and keeps Milvus/data intact.
Application logs are in ignored `data/application.stdout.log` and
`data/application.stderr.log`. Opening port 8765 directly requires no local
login; external binding requires `XIHE_API_TOKEN`.

## Limits and Release Status

- Live model quality is not certified by transport/integration success. One
  verified visual answer included an unsupported no-audio phrase despite ASR
  evidence. Candidate coverage can remain partial. Evaluate representative
  real videos and modality-specific claims before production use.
- A separate live Agent call returned `invalid_response`. Its trace remained
  `provider_unavailable`; the smoke script now rejects that outcome instead
  of counting it as a valid evidence-only answer.
- Catalog checks and a WebSocket handshake do not prove future inference.
  Health reports `unchecked` until the corresponding inference is observed.
- High HDD contention still affects the default SQLite data directory.
  Multi-video production throughput needs target hardware/load validation.
- The all-in-one application container recipe has not been accepted as a
  production deployment. Local native application/backend checks do not
  replace TLS/auth deployment checks, backups, retention, rollback drills,
  shadow metric windows or named architecture/operations/data/security signoffs.

Production flags and the release authorization gate remain closed pending
that deployment evidence. See `phase5-deployment-readiness.md` and
`docs/rollout-runbook.md`.
